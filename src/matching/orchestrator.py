"""
Phase 3 Matching Orchestrator

Main entry point for matching Phase 1 image anchors to Phase 2 library images.

Orchestrates:
1. Anchor extraction from Phase 1 GenerationResult
2. Candidate retrieval from Phase 2 NeurosurgicalLibrary
3. Semantic matching via ImpeccableMatcherV3
4. Diversity constraints (prevent image over-reuse)
5. MatchReport generation for Phase 4

Usage:
    from src.matching import MatchOrchestrator, MatchingConfig
    from src.research import ProcedureGenerator

    # Phase 1: Generate procedure
    generator = ProcedureGenerator()
    result = await generator.generate("Far Lateral Approach for Foramen Magnum Meningioma")

    # Phase 3: Match images
    orchestrator = MatchOrchestrator(
        library_path=Path.home() / "neurosurg_library",
        procedure_type="far_lateral"
    )
    report = await orchestrator.match_procedure(result)

    print(report.summary())
    # Matched 87/92 anchors (94.6% coverage)
    # Avg similarity: 0.78
"""

import asyncio
import logging
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any, Tuple
import time

import numpy as np

from .schemas import (
    AnchorContext,
    LandmarkMatchDetail,
    MatchResult,
    MatchReport,
    MatchingConfig,
)

logger = logging.getLogger(__name__)


@dataclass
class LibraryImage:
    """Image from Phase 2 library with metadata."""
    id: str
    file_path: str
    embedding: Optional[np.ndarray] = None
    embedding_index: int = -1  # Index in embeddings matrix

    # Metadata from SQLite index
    category: str = ""
    subcategory: str = ""
    structures: List[str] = field(default_factory=list)
    source_type: str = ""
    source_url: Optional[str] = None
    quality_score: float = 0.7
    resolution: Optional[Tuple[int, int]] = None

    # For matching
    description: str = ""
    landmarks: List[str] = field(default_factory=list)
    license: str = ""
    attribution: str = ""


class MatchOrchestrator:
    """
    Orchestrates Phase 1 → Phase 3 image matching.

    Responsibilities:
    1. Extract all image_anchors from Phase 1 result with context
    2. Load candidate images from Phase 2 library
    3. Run ImpeccableMatcherV3 for each anchor
    4. Apply diversity constraints
    5. Generate MatchReport for Phase 4

    Threading: Async-first design for I/O bound operations.
    """

    def __init__(
        self,
        library_path: Optional[Path] = None,
        procedure_type: Optional[str] = None,
        indexer=None,
        vlm_client=None,
        config: Optional[MatchingConfig] = None
    ):
        """
        Initialize orchestrator.

        Args:
            library_path: Path to neurosurg_library. Defaults to ~/neurosurg_library
            procedure_type: Surgical approach for weight adjustment
            indexer: BiomedCLIP indexer (lazy loaded if None)
            vlm_client: VLM client for deep verification (optional)
            config: Matching configuration
        """
        self.library_path = library_path or Path.home() / "neurosurg_library"
        self.procedure_type = procedure_type
        self._indexer = indexer
        self.vlm_client = vlm_client
        self.config = config or MatchingConfig()

        # Lazy-loaded components
        self._library = None
        self._index = None
        self._matcher = None
        self._embeddings = None
        self._images: List[LibraryImage] = []

    @property
    def indexer(self):
        """Lazy load BiomedCLIP indexer."""
        if self._indexer is None and self.config.enable_biomedclip:
            try:
                from ..library.biomedclip_indexer import BiomedCLIPIndexer
                self._indexer = BiomedCLIPIndexer()
                logger.info("BiomedCLIP indexer loaded")
            except ImportError:
                logger.warning("BiomedCLIP not available, using ontology-only matching")
        return self._indexer

    def _ensure_library_loaded(self):
        """Ensure library and index are loaded."""
        if self._index is not None:
            return

        # Import from Phase 2
        from ..scraper.library import NeurosurgicalLibrary, LibraryConfig
        from ..scraper.index import ImageIndex

        # Create library with config
        library_config = LibraryConfig(base_path=self.library_path)
        self._library = NeurosurgicalLibrary(config=library_config)

        # Initialize index
        index_path = self.library_path / "_index" / "metadata.sqlite"
        self._index = ImageIndex(index_path)
        self._index.initialize()

        logger.info(f"Library loaded from {self.library_path}")

    def _ensure_matcher_ready(self):
        """Ensure ImpeccableMatcherV3 is initialized."""
        if self._matcher is not None:
            return

        from .impeccable_matcher_v3 import ImpeccableMatcherV3
        from .visual_verifier import VisualVerifier

        # Create library wrapper for matcher
        library_wrapper = type('LibraryWrapper', (), {
            'embeddings': self._embeddings
        })()

        verifier = VisualVerifier(
            indexer=self.indexer if self.config.enable_biomedclip else None,
            vlm_client=self.vlm_client if self.config.enable_vlm else None
        )

        self._matcher = ImpeccableMatcherV3(
            library=library_wrapper,
            indexer=self.indexer,
            visual_verifier=verifier,
            procedure_type=self.procedure_type,
            vlm_client=self.vlm_client
        )

        logger.info(f"Matcher initialized for procedure type: {self.procedure_type}")

    async def match_procedure(
        self,
        phase1_result,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> MatchReport:
        """
        Match all image anchors in Phase 1 result.

        Args:
            phase1_result: GenerationResult from Phase 1
            on_progress: Progress callback (message: str) -> None

        Returns:
            MatchReport with all matches and metrics
        """
        start_time = time.time()

        def progress(msg: str):
            if on_progress:
                on_progress(msg)
            logger.info(msg)

        progress("Starting Phase 3 matching...")

        # 1. Load library
        progress("Loading image library...")
        self._ensure_library_loaded()

        # 2. Load candidate images
        progress("Loading candidate images with embeddings...")
        await self._load_candidate_images()
        progress(f"Loaded {len(self._images)} candidate images")

        # 3. Initialize matcher
        progress("Initializing semantic matcher...")
        self._ensure_matcher_ready()

        # 4. Extract anchors from Phase 1
        progress("Extracting image anchors from Phase 1 result...")
        anchors = self._extract_anchors(phase1_result)
        progress(f"Extracted {len(anchors)} image anchors")

        # 5. Match each anchor
        matches: List[MatchResult] = []
        unmatched: List[str] = []
        image_usage: Dict[str, List[str]] = defaultdict(list)  # image_id → anchor_ids

        for i, anchor in enumerate(anchors):
            if i % 10 == 0:
                progress(f"Matching anchor {i+1}/{len(anchors)}...")

            match = await self._match_anchor(anchor, image_usage)
            if match:
                matches.append(match)
                image_usage[match.matched_image_id].append(anchor.anchor_id)
            else:
                unmatched.append(anchor.anchor_id)

        progress(f"Matching complete: {len(matches)} matched, {len(unmatched)} unmatched")

        # 6. Build report
        duration = time.time() - start_time
        report = self._build_report(
            phase1_result=phase1_result,
            matches=matches,
            unmatched=unmatched,
            image_usage=image_usage,
            duration=duration
        )

        progress(f"Phase 3 complete in {duration:.1f}s")
        return report

    async def _load_candidate_images(self):
        """Load images from library with their embeddings."""
        # Get images with embeddings from index
        rows = self._index.get_with_embeddings(limit=10000)

        # Also get images without embeddings (can still do text-based matching)
        all_rows = self._index.get_all(limit=10000)
        existing_ids = {r["id"] for r in rows}
        for row in all_rows:
            if row["id"] not in existing_ids:
                rows.append(row)

        # Load embeddings
        embeddings_list = []
        self._images = []

        for row in rows:
            # Load embedding if available
            emb_path = row.get("embedding_path")
            embedding = None
            if emb_path and Path(emb_path).exists():
                try:
                    embedding = np.load(emb_path)
                    embeddings_list.append(embedding)
                except Exception as e:
                    logger.warning(f"Failed to load embedding {emb_path}: {e}")

            # Parse structures
            structures = []
            if row.get("structures"):
                try:
                    structures = json.loads(row["structures"])
                except:
                    structures = []

            image = LibraryImage(
                id=row["id"],
                file_path=row["local_path"],
                embedding=embedding,
                embedding_index=len(embeddings_list) - 1 if embedding is not None else -1,
                category=row.get("category", ""),
                subcategory=row.get("subcategory", ""),
                structures=structures,
                landmarks=structures,  # Alias for matcher
                source_type=row.get("source_type", ""),
                source_url=row.get("source_url"),
                quality_score=row.get("quality_score", 0.7),
                resolution=(row.get("width", 0), row.get("height", 0)),
                license=row.get("license", ""),
                attribution=row.get("attribution", ""),
                description=" ".join(structures) if structures else ""
            )
            self._images.append(image)

        # Stack embeddings into matrix
        if embeddings_list:
            self._embeddings = np.vstack(embeddings_list)
        else:
            self._embeddings = None

        logger.info(f"Loaded {len(self._images)} images, {len(embeddings_list)} with embeddings")

    def _extract_anchors(self, phase1_result) -> List[AnchorContext]:
        """Extract all image anchors with their context."""
        anchors = []

        # Get procedure data - handle multiple input formats
        procedure = getattr(phase1_result, 'procedure', None)
        if procedure is None:
            # Try dict access for wrapped format {'procedure': {...}}
            if isinstance(phase1_result, dict):
                procedure = phase1_result.get('procedure', phase1_result)
            else:
                procedure = phase1_result

        phases = getattr(procedure, 'phases', [])
        if not phases:
            # Try dict access
            if isinstance(procedure, dict):
                phases = procedure.get('phases', [])

        for phase_idx, phase in enumerate(phases):
            phase_id = str(phase_idx + 1)
            phase_name = getattr(phase, 'name', None) or (phase.get('name') if isinstance(phase, dict) else f"Phase {phase_id}")

            steps = getattr(phase, 'steps', [])
            if not steps and isinstance(phase, dict):
                steps = phase.get('steps', [])

            for step_idx, step in enumerate(steps):
                step_id = f"{phase_id}.{step_idx + 1}"

                # Extract step context
                if isinstance(step, dict):
                    visual_target = step.get('visual_target', '')
                    instrument = step.get('instrument', '')
                    danger_zones = step.get('danger_zones', [])
                    image_anchors = step.get('image_anchors', [])
                else:
                    visual_target = getattr(step, 'visual_target', '')
                    instrument = getattr(step, 'instrument', '')
                    danger_zones = getattr(step, 'danger_zones', [])
                    image_anchors = getattr(step, 'image_anchors', [])

                # Parse danger zone references
                dz_refs = []
                if isinstance(danger_zones, list):
                    for dz in danger_zones:
                        if isinstance(dz, str):
                            # Extract DZ-XX pattern
                            matches = re.findall(r'DZ[-_]?\d+', dz, re.IGNORECASE)
                            dz_refs.extend(matches)
                        elif isinstance(dz, dict):
                            dz_id = dz.get('id', '')
                            if dz_id:
                                dz_refs.append(dz_id)

                # Extract visual landmarks from visual_target
                visual_landmarks = self._extract_landmarks_from_text(visual_target)

                # Process each image anchor
                for anchor_idx, anchor in enumerate(image_anchors):
                    anchor_id = f"{step_id}.{anchor_idx + 1}"

                    if isinstance(anchor, dict):
                        structure = anchor.get('structure', '') or anchor.get('name', '')
                        view_type = anchor.get('view_type', '')
                        context = anchor.get('context', '')
                    else:
                        structure = getattr(anchor, 'structure', '') or getattr(anchor, 'name', '')
                        view_type = getattr(anchor, 'view_type', '')
                        context = getattr(anchor, 'context', '')

                    # Add structure to landmarks if not already present
                    all_landmarks = list(visual_landmarks)
                    if structure and structure.lower() not in [l.lower() for l in all_landmarks]:
                        all_landmarks.insert(0, structure)

                    anchor_ctx = AnchorContext(
                        anchor_id=anchor_id,
                        step_id=step_id,
                        phase_id=phase_id,
                        structure=structure,
                        view_type=view_type,
                        context=context,
                        visual_target=visual_target,
                        visual_landmarks=all_landmarks,
                        instrument=instrument,
                        danger_zone_refs=dz_refs,
                        phase_name=phase_name,
                        surgical_stage=self._normalize_stage(phase_name)
                    )
                    anchors.append(anchor_ctx)

        return anchors

    def _extract_landmarks_from_text(self, text: str) -> List[str]:
        """Extract anatomical landmarks from visual target text."""
        if not text:
            return []

        landmarks = []

        # Known anatomical terms to look for
        anatomical_patterns = [
            r'(?:pearly\s+white\s+)?(\w+\s+nerve)',
            r'(\w+\s+artery)',
            r'(\w+\s+vein)',
            r'(\w+\s+fissure)',
            r'(\w+\s+sulcus)',
            r'(dura\s*(?:mater)?)',
            r'(arachnoid)',
            r'(\w+\s+cistern)',
            r'(foramen\s+\w+)',
            r'(\w+\s+condyle)',
            r'(C[1-7]\s+(?:lateral\s+mass|vertebra)?)',
        ]

        text_lower = text.lower()
        for pattern in anatomical_patterns:
            matches = re.findall(pattern, text_lower)
            landmarks.extend(matches)

        # Also check for known structures from ontology
        from .ontology_expansion import ABBREVIATION_MAP, LITERATURE_SYNONYMS

        for abbrev in ABBREVIATION_MAP:
            if abbrev.lower() in text_lower or abbrev in text:
                landmarks.append(ABBREVIATION_MAP[abbrev])

        for canonical in LITERATURE_SYNONYMS:
            if canonical.lower() in text_lower:
                landmarks.append(canonical)

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for lm in landmarks:
            lm_clean = lm.strip().lower()
            if lm_clean and lm_clean not in seen:
                seen.add(lm_clean)
                unique.append(lm.strip())

        return unique[:10]  # Limit to top 10

    def _normalize_stage(self, phase_name: str) -> str:
        """Normalize phase name to surgical stage for matching."""
        if not phase_name:
            return "core"

        name_lower = phase_name.lower()

        stage_mapping = {
            "position": "exposure",
            "approach": "approach",
            "craniotomy": "approach",
            "exposure": "exposure",
            "dissection": "dissection",
            "core": "core",
            "resection": "core",
            "clip": "core",
            "reconstruct": "closure",
            "closure": "closure",
        }

        for key, stage in stage_mapping.items():
            if key in name_lower:
                return stage

        return "core"  # Default

    async def _match_anchor(
        self,
        anchor: AnchorContext,
        image_usage: Dict[str, List[str]]
    ) -> Optional[MatchResult]:
        """Match a single anchor to best image."""
        if not self._images:
            return None

        # Build query embedding if we have indexer
        query_embedding = None
        if self.indexer and anchor.visual_landmarks:
            query_text = " ".join(anchor.visual_landmarks[:5])
            if anchor.view_type:
                query_text = f"{anchor.view_type} view of {query_text}"
            try:
                query_embedding = self.indexer.encode_text(query_text)
            except Exception as e:
                logger.warning(f"Failed to encode query: {e}")

        # Score all candidate images
        scored_images: List[Tuple[LibraryImage, Any]] = []

        for image in self._images:
            # Skip over-used images
            if len(image_usage.get(image.id, [])) >= self.config.max_image_reuse:
                continue

            # Skip low-quality images
            if image.quality_score < self.config.min_quality_score:
                continue

            # Compute score via matcher
            try:
                score = self._matcher._compute_score(
                    image=image,
                    query_embedding=query_embedding if query_embedding is not None else np.zeros(512),
                    visual_landmarks=anchor.visual_landmarks,
                    danger_zone_refs=anchor.danger_zone_refs,
                    instrument=anchor.instrument or "",
                    target_phase=anchor.surgical_stage
                )
                if score.total >= self.config.min_similarity:
                    scored_images.append((image, score))
            except Exception as e:
                logger.warning(f"Scoring failed for image {image.id}: {e}")

        if not scored_images:
            return None

        # Sort by total score descending
        scored_images.sort(key=lambda x: x[1].total, reverse=True)

        # Take best match
        best_image, best_score = scored_images[0]

        # Build landmark match details
        landmark_details = [
            LandmarkMatchDetail(
                target_landmark=d.get("target", ""),
                matched_landmark=d.get("match"),
                match_type=d.get("type", "none"),
                similarity_score=d.get("score", 0.0)
            )
            for d in best_score.landmark_match_details
        ]

        # Build alternatives
        alternatives = [
            {
                "image_id": img.id,
                "score": sc.total,
                "image_path": img.file_path
            }
            for img, sc in scored_images[1:self.config.max_per_anchor]
        ]

        return MatchResult(
            anchor_id=anchor.anchor_id,
            step_id=anchor.step_id,
            phase_id=anchor.phase_id,
            matched_image_id=best_image.id,
            image_path=best_image.file_path,
            total_score=best_score.total,
            semantic_similarity=best_score.semantic_similarity,
            landmark_overlap=best_score.landmark_overlap,
            verification_method=best_score.verification_method,
            verification_target=best_score.verification_target,
            verification_boost=best_score.verification_boost,
            vlm_confidence=best_score.vlm_confidence,
            landmark_details=landmark_details,
            attribution=best_image.attribution or f"From {best_image.source_type}",
            license=best_image.license,
            source_type=best_image.source_type,
            source_url=best_image.source_url,
            alt_text=f"{anchor.structure} - {anchor.view_type or 'surgical view'}",
            image_quality=best_image.quality_score,
            resolution=best_image.resolution,
            alternatives=alternatives
        )

    def _build_report(
        self,
        phase1_result,
        matches: List[MatchResult],
        unmatched: List[str],
        image_usage: Dict[str, List[str]],
        duration: float
    ) -> MatchReport:
        """Build comprehensive match report."""
        # Get procedure name
        procedure_name = "Unknown Procedure"
        if hasattr(phase1_result, 'topic'):
            procedure_name = phase1_result.topic
        elif hasattr(phase1_result, 'procedure') and hasattr(phase1_result.procedure, 'name'):
            procedure_name = phase1_result.procedure.name

        # Organize matches by step and phase
        matches_by_step: Dict[str, List[MatchResult]] = defaultdict(list)
        matches_by_phase: Dict[str, List[MatchResult]] = defaultdict(list)

        for match in matches:
            matches_by_step[match.step_id].append(match)
            matches_by_phase[match.phase_id].append(match)

        # Calculate metrics
        total_anchors = len(matches) + len(unmatched)
        scores = [m.total_score for m in matches]
        avg_sim = sum(scores) / len(scores) if scores else 0.0
        min_sim = min(scores) if scores else 0.0
        max_sim = max(scores) if scores else 0.0

        # Verification stats
        verification_stats = {"none": 0, "biomedclip": 0, "vlm": 0}
        for match in matches:
            method = match.verification_method or "none"
            verification_stats[method] = verification_stats.get(method, 0) + 1

        # Low confidence warnings
        low_confidence = [m.anchor_id for m in matches if m.total_score < 0.6]

        # Duplicate usage warnings
        duplicate_usage = {
            img_id: anchor_ids
            for img_id, anchor_ids in image_usage.items()
            if len(anchor_ids) > 1
        }

        # Coverage by phase
        # Calculate based on matched vs total in each phase
        # (We don't have total per phase without re-extracting, so estimate)
        coverage_by_phase = {}
        for phase_id, phase_matches in matches_by_phase.items():
            # Count unmatched in this phase
            phase_unmatched = [u for u in unmatched if u.startswith(f"{phase_id}.")]
            total_in_phase = len(phase_matches) + len(phase_unmatched)
            if total_in_phase > 0:
                coverage_by_phase[phase_id] = len(phase_matches) / total_in_phase

        return MatchReport(
            procedure_name=procedure_name,
            procedure_type=self.procedure_type,
            library_path=str(self.library_path),
            total_anchors=total_anchors,
            matched_anchors=len(matches),
            unmatched_anchors=unmatched,
            matches=matches,
            matches_by_step=dict(matches_by_step),
            matches_by_phase=dict(matches_by_phase),
            avg_similarity=avg_sim,
            min_similarity=min_sim,
            max_similarity=max_sim,
            coverage_by_phase=coverage_by_phase,
            verification_stats=verification_stats,
            low_confidence_matches=low_confidence,
            duplicate_image_usage=duplicate_usage,
            matching_duration_seconds=duration
        )


# =============================================================================
# Convenience Functions
# =============================================================================

async def match_procedure(
    phase1_result,
    library_path: Optional[Path] = None,
    procedure_type: Optional[str] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> MatchReport:
    """
    Convenience function for matching a Phase 1 result.

    Args:
        phase1_result: GenerationResult from Phase 1
        library_path: Path to library (default: ~/neurosurg_library)
        procedure_type: Surgical approach type
        on_progress: Progress callback

    Returns:
        MatchReport for Phase 4
    """
    orchestrator = MatchOrchestrator(
        library_path=library_path,
        procedure_type=procedure_type
    )
    return await orchestrator.match_procedure(phase1_result, on_progress)


def match_procedure_sync(
    phase1_result,
    library_path: Optional[Path] = None,
    procedure_type: Optional[str] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> MatchReport:
    """
    Synchronous wrapper for match_procedure.
    """
    return asyncio.run(match_procedure(
        phase1_result,
        library_path,
        procedure_type,
        on_progress
    ))

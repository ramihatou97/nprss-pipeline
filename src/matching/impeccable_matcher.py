"""
Impeccable Image Matcher

Enhanced image matching that combines:
1. BiomedCLIP semantic similarity
2. Landmark overlap scoring
3. Danger zone relevance
4. Source credibility
5. Image quality metrics

Designed to work with Impeccable 7-element format.

Usage:
    matcher = ImpeccableMatcher(library, indexer)
    
    images = await matcher.match_substep(
        substep=impeccable_substep,
        top_k=5
    )
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# Phase Relevance Scoring
# =============================================================================

# Standard phase order for adjacency calculations
PHASE_ORDER = ["Approach", "Exposure", "Core Procedure", "Closure"]


def calculate_phase_relevance(image_phase: Optional[str], target_phase: Optional[str]) -> float:
    """
    Calculate phase relevance score based on procedural phase matching.

    Scoring:
    - Same phase: 1.0
    - Adjacent phase (±1): 0.5
    - Distant phase (±2+): 0.2
    - Unknown phase: 0.5 (neutral)

    Args:
        image_phase: Phase inferred from image section
        target_phase: Phase of the target substep

    Returns:
        Relevance score between 0.0 and 1.0
    """
    # If either phase is unknown, return neutral score
    if not image_phase or not target_phase:
        return 0.5

    # Same phase - full score
    if image_phase == target_phase:
        return 1.0

    # Get phase indices
    try:
        image_idx = PHASE_ORDER.index(image_phase)
        target_idx = PHASE_ORDER.index(target_phase)
    except ValueError:
        # Unknown phase name - return neutral
        return 0.5

    # Adjacent phase (1 step away)
    if abs(image_idx - target_idx) == 1:
        return 0.5

    # Distant phase (2+ steps away)
    return 0.2


@dataclass
class MatchScore:
    """Detailed breakdown of image match scoring."""
    total: float = 0.0
    semantic_similarity: float = 0.0
    landmark_overlap: float = 0.0
    danger_zone_relevance: float = 0.0
    source_credibility: float = 0.0
    image_quality: float = 0.0
    instrument_visibility: float = 0.0
    is_3d_bonus: float = 0.0
    phase_relevance: float = 0.0  # Procedural step relevance

    def to_dict(self) -> Dict[str, float]:
        return {
            "total": self.total,
            "semantic_similarity": self.semantic_similarity,
            "landmark_overlap": self.landmark_overlap,
            "danger_zone_relevance": self.danger_zone_relevance,
            "source_credibility": self.source_credibility,
            "image_quality": self.image_quality,
            "instrument_visibility": self.instrument_visibility,
            "is_3d_bonus": self.is_3d_bonus,
            "phase_relevance": self.phase_relevance,
        }


@dataclass
class MatchedImage:
    """Image with full match scoring details."""
    # From LibraryImage
    id: str
    filename: str
    filepath: str
    source: str
    description: str
    
    # Scoring
    score: MatchScore
    rank: int = 0
    
    # Match details
    matched_landmarks: List[str] = field(default_factory=list)
    matched_danger_zones: List[str] = field(default_factory=list)
    
    # Image properties
    is_3d_model: bool = False
    viewing_angle: Optional[str] = None
    width: int = 0
    height: int = 0


@dataclass
class MatchResult:
    """Result of matching images to a substep."""
    substep_number: str
    substep_title: str
    images: List[MatchedImage]
    total_candidates: int
    query_text: str
    match_time_ms: float


class ImpeccableMatcher:
    """
    Advanced image matching using Impeccable visual descriptions.

    Scoring weights (default, configurable):
    - Semantic similarity: 0.22 (BiomedCLIP cosine similarity)
    - Landmark overlap:    0.17 (matched landmarks / total landmarks)
    - Danger zone:         0.13 (relevance to danger zones)
    - Source credibility:  0.13 (atlas > rhoton > pmc > web)
    - Phase relevance:     0.12 (correct procedural step)
    - Image quality:       0.10 (resolution, clarity)
    - Instrument:          0.08 (visibility of relevant instruments)
    - 3D model bonus:      0.05 (bonus for 3D visualizations)
    """

    DEFAULT_WEIGHTS = {
        "semantic_similarity": 0.22,
        "landmark_overlap": 0.17,
        "danger_zone_relevance": 0.13,
        "source_credibility": 0.13,
        "image_quality": 0.10,
        "instrument_visibility": 0.08,
        "is_3d_bonus": 0.05,
        "phase_relevance": 0.12,  # Procedural step relevance
    }
    
    SOURCE_CREDIBILITY = {
        "neurosurgicalatlas": 1.0,
        "atlas": 1.0,
        "rhoton_collection": 0.95,
        "rhoton": 0.95,
        "sketchfab": 0.85,
        "pmc": 0.90,
        "radiopaedia": 0.88,
        "google": 0.50,
        "bing": 0.50,
        "ddg": 0.50,
        "web": 0.40,
    }
    
    def __init__(
        self,
        library,  # ImageLibrary
        indexer,  # BiomedCLIPIndexer
        weights: Optional[Dict[str, float]] = None
    ):
        self.library = library
        self.indexer = indexer
        self.weights = weights or self.DEFAULT_WEIGHTS.copy()
        
        # Validate weights sum to 1.0
        total_weight = sum(self.weights.values())
        if abs(total_weight - 1.0) > 0.01:
            logger.warning(f"Weights sum to {total_weight}, normalizing to 1.0")
            for key in self.weights:
                self.weights[key] /= total_weight
    
    async def match_substep(
        self,
        substep,  # ImpeccableSubstep
        danger_zones: List = None,  # List of DangerZone
        target_phase: Optional[str] = None,  # Phase name for relevance scoring
        top_k: int = 5,
        min_score: float = 0.2
    ) -> MatchResult:
        """
        Match images to an Impeccable substep.

        Args:
            substep: ImpeccableSubstep with visual description
            danger_zones: Procedure danger zones for cross-referencing
            target_phase: Phase name (e.g., "Approach", "Exposure") for phase relevance scoring
            top_k: Number of images to return
            min_score: Minimum match score threshold

        Returns:
            MatchResult with ranked images
        """
        import time
        start_time = time.time()
        
        danger_zones = danger_zones or []
        
        # Extract visual description components
        visual = substep.visual
        if not visual:
            logger.warning(f"Substep {substep.number} has no visual description")
            return MatchResult(
                substep_number=substep.number,
                substep_title=substep.title,
                images=[],
                total_candidates=0,
                query_text="",
                match_time_ms=0
            )
        
        # Build query text
        query_parts = [visual.expected_view]
        if visual.landmarks:
            query_parts.append(f"showing {', '.join(visual.landmarks)}")
        if visual.color_cues:
            query_parts.append(visual.color_cues)
        
        query_text = " ".join(query_parts)
        
        # Get query embedding
        query_embedding = self.indexer.encode_text(query_text)
        
        # Get relevant danger zone locations
        relevant_dz_locations = []
        for dz_ref in substep.danger_zone_refs or []:
            for dz in danger_zones:
                if dz.id == dz_ref:
                    relevant_dz_locations.append(dz.location.lower())
                    relevant_dz_locations.extend([c.lower() for c in dz.contents])
        
        # Get instrument from THE MANEUVER
        instrument = ""
        if substep.the_maneuver:
            instrument = substep.the_maneuver.instrument.lower()
        
        # Query library for candidates
        query_result = await self.library.query_by_visual_description(
            visual_expected_view=visual.expected_view,
            visual_landmarks=visual.landmarks,
            anatomical_region=getattr(substep, 'anatomical_region', None),
            top_k=top_k * 5,  # Over-retrieve for re-ranking
            query_embedding=query_embedding
        )
        
        candidates = query_result.images
        total_candidates = query_result.total_candidates
        
        # Score each candidate
        scored_images = []
        
        for img in candidates:
            score = self._compute_score(
                image=img,
                query_embedding=query_embedding,
                visual_landmarks=visual.landmarks or [],
                danger_zone_locations=relevant_dz_locations,
                instrument=instrument,
                target_phase=target_phase
            )
            
            if score.total >= min_score:
                matched_image = MatchedImage(
                    id=img.id,
                    filename=img.filename,
                    filepath=img.filepath,
                    source=img.source,
                    description=img.description,
                    score=score,
                    matched_landmarks=img.landmark_matches,
                    matched_danger_zones=[dz for dz in relevant_dz_locations if dz in (img.description or "").lower()],
                    is_3d_model=img.is_3d_model,
                    viewing_angle=img.viewing_angle,
                    width=img.width,
                    height=img.height
                )
                scored_images.append(matched_image)
        
        # Sort by total score
        scored_images.sort(key=lambda x: x.score.total, reverse=True)
        
        # Take top_k and assign ranks
        top_images = scored_images[:top_k]
        for i, img in enumerate(top_images):
            img.rank = i + 1
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return MatchResult(
            substep_number=substep.number,
            substep_title=substep.title,
            images=top_images,
            total_candidates=total_candidates,
            query_text=query_text,
            match_time_ms=elapsed_ms
        )
    
    def _compute_score(
        self,
        image,  # LibraryImage
        query_embedding: np.ndarray,
        visual_landmarks: List[str],
        danger_zone_locations: List[str],
        instrument: str,
        target_phase: Optional[str] = None
    ) -> MatchScore:
        """Compute comprehensive match score for an image."""
        from src.library.image_library import infer_phase_from_section

        score = MatchScore()
        
        # 1. Semantic similarity (from BiomedCLIP)
        if hasattr(image, 'similarity_score') and image.similarity_score > 0:
            score.semantic_similarity = image.similarity_score
        elif image.embedding_index >= 0 and self.library.embeddings is not None:
            img_embedding = self.library.embeddings[image.embedding_index]
            similarity = float(np.dot(query_embedding, img_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(img_embedding) + 1e-8
            ))
            score.semantic_similarity = max(0, similarity)
        
        # 2. Landmark overlap
        if visual_landmarks and hasattr(image, 'landmark_matches'):
            matched = len(image.landmark_matches)
            total = len(visual_landmarks)
            score.landmark_overlap = matched / total if total > 0 else 0
        
        # 3. Danger zone relevance
        if danger_zone_locations:
            desc_lower = (image.description or "").lower()
            matches = sum(1 for loc in danger_zone_locations if loc in desc_lower)
            score.danger_zone_relevance = min(1.0, matches / len(danger_zone_locations))
        
        # 4. Source credibility
        score.source_credibility = self.SOURCE_CREDIBILITY.get(image.source, 0.5)
        
        # 5. Image quality
        if hasattr(image, 'quality_score'):
            score.image_quality = image.quality_score
        else:
            # Estimate from resolution
            pixels = image.width * image.height if image.width and image.height else 0
            if pixels > 1000000:  # > 1MP
                score.image_quality = 0.8
            elif pixels > 500000:  # > 0.5MP
                score.image_quality = 0.6
            elif pixels > 100000:  # > 0.1MP
                score.image_quality = 0.4
            else:
                score.image_quality = 0.2
        
        # 6. Instrument visibility
        if instrument:
            desc_lower = (image.description or "").lower()
            # Check for instrument or related terms
            instrument_terms = instrument.split()
            matches = sum(1 for term in instrument_terms if term in desc_lower)
            score.instrument_visibility = min(1.0, matches / len(instrument_terms)) if instrument_terms else 0
        
        # 7. 3D model bonus
        if image.is_3d_model:
            score.is_3d_bonus = 1.0

        # 8. Phase relevance (procedural step matching)
        if target_phase:
            image_phase = infer_phase_from_section(image.section)
            score.phase_relevance = calculate_phase_relevance(image_phase, target_phase)
        else:
            score.phase_relevance = 0.5  # Neutral if no phase context

        # Calculate weighted total
        score.total = (
            score.semantic_similarity * self.weights["semantic_similarity"] +
            score.landmark_overlap * self.weights["landmark_overlap"] +
            score.danger_zone_relevance * self.weights["danger_zone_relevance"] +
            score.source_credibility * self.weights["source_credibility"] +
            score.image_quality * self.weights["image_quality"] +
            score.instrument_visibility * self.weights["instrument_visibility"] +
            score.is_3d_bonus * self.weights["is_3d_bonus"] +
            score.phase_relevance * self.weights.get("phase_relevance", 0.0)
        )

        return score
    
    async def match_procedure(
        self,
        procedure,  # ImpeccableProcedure
        top_k_per_substep: int = 3
    ) -> Dict[str, MatchResult]:
        """
        Match images to all substeps in a procedure.

        Args:
            procedure: ImpeccableProcedure with phases/steps/substeps
            top_k_per_substep: Images per substep

        Returns:
            Dict mapping substep number to MatchResult
        """
        results = {}

        # Count total substeps for logging
        total_substeps = sum(
            len(substep for step in phase.steps for substep in step.substeps)
            for phase in procedure.phases
        ) if procedure.phases else len(procedure.get_all_substeps())

        logger.info(f"Matching images for procedure with {len(procedure.phases)} phases...")

        # Iterate through phases to preserve phase context
        for phase in procedure.phases:
            phase_name = phase.name

            for step in phase.steps:
                for substep in step.substeps:
                    try:
                        result = await self.match_substep(
                            substep=substep,
                            danger_zones=procedure.danger_zones,
                            target_phase=phase_name,  # Pass phase context
                            top_k=top_k_per_substep
                        )
                        results[substep.number] = result

                        if result.images:
                            logger.info(
                                f"  [{phase_name}] Substep {substep.number}: {len(result.images)} images "
                                f"(top score: {result.images[0].score.total:.2f})"
                            )
                        else:
                            logger.info(f"  [{phase_name}] Substep {substep.number}: no matches")

                    except Exception as e:
                        logger.error(f"Failed to match substep {substep.number}: {e}")
                        results[substep.number] = MatchResult(
                            substep_number=substep.number,
                            substep_title=substep.title,
                            images=[],
                            total_candidates=0,
                            query_text="",
                            match_time_ms=0
                        )

        return results


# Utility function for quick matching
async def match_images_for_visual(
    expected_view: str,
    landmarks: List[str],
    library,
    indexer,
    top_k: int = 5
) -> List[MatchedImage]:
    """
    Quick image matching without full substep.
    
    Args:
        expected_view: Visual description text
        landmarks: Anatomical landmarks
        library: ImageLibrary instance
        indexer: BiomedCLIPIndexer instance
        top_k: Number of results
        
    Returns:
        List of MatchedImage
    """
    # Create minimal substep-like object
    class MinimalVisual:
        def __init__(self, ev, lm):
            self.expected_view = ev
            self.landmarks = lm
            self.color_cues = ""
            self.warning_signs = []
    
    class MinimalSubstep:
        def __init__(self, visual):
            self.number = "0.0"
            self.title = "Quick Match"
            self.visual = visual
            self.the_maneuver = None
            self.danger_zone_refs = []
    
    visual = MinimalVisual(expected_view, landmarks)
    substep = MinimalSubstep(visual)
    
    matcher = ImpeccableMatcher(library, indexer)
    result = await matcher.match_substep(substep, top_k=top_k)
    
    return result.images

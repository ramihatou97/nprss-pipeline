"""
Phase 4 Document Orchestrator

End-to-end document assembly from Phase 1/3 outputs.

Orchestrates:
1. Adaptation of Phase 1/3 data to ImpeccableProcedure format
2. Document building with OptimalImpeccableBuilder
3. Multi-format output support (DOCX primary, PDF optional)

Usage:
    from src.document import DocumentOrchestrator

    # Full pipeline
    orchestrator = DocumentOrchestrator()
    doc_path = await orchestrator.build_document(
        generation_result=phase1_result,
        match_report=phase3_report,
        output_path="output/procedure.docx"
    )

    # Or one-shot from topic
    doc_path = await orchestrator.generate_and_build(
        topic="Far Lateral Approach for Foramen Magnum Meningioma",
        output_dir="output/"
    )
"""

import asyncio
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any, Union

from src.core.models import GenerationResult, Procedure
from src.matching.schemas import MatchReport, MatchResult

from .adapter import Phase1ToImpeccableAdapter, AdapterResult
from .models import ImpeccableProcedure
from .builder_v2 import OptimalImpeccableBuilder, build_impeccable_document

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class DocumentConfig:
    """Configuration for document generation."""

    # Output format
    output_format: str = "docx"  # "docx" or "pdf"

    # Document styling
    include_toc: bool = True
    include_cover: bool = True
    include_danger_zone_registry: bool = True
    include_equipment_list: bool = True
    include_references: bool = True

    # Image handling
    max_images_per_step: int = 3
    image_width_inches: float = 4.0
    include_captions: bool = True
    include_attribution: bool = True

    # Quality thresholds
    min_image_score: float = 0.0  # Disabled filtering - include all matched images
    warn_incomplete_elements: bool = True  # Warn if substeps missing elements

    # Metadata
    author: str = "NPRSS Pipeline"
    organization: str = "Neurosurgical Illustrated Chapter Generator"


@dataclass
class BuildResult:
    """Result of document build operation."""
    success: bool
    output_path: Optional[Path] = None
    error: Optional[str] = None

    # Stats
    procedure_name: str = ""
    phases: int = 0
    steps: int = 0
    substeps: int = 0
    images_included: int = 0
    danger_zones: int = 0
    element_completeness: float = 0.0

    # Timing
    adaptation_time: float = 0.0
    build_time: float = 0.0
    total_time: float = 0.0

    # Warnings
    warnings: List[str] = field(default_factory=list)


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================

class DocumentOrchestrator:
    """
    Orchestrates Phase 4 document assembly.

    Combines:
    - Phase1ToImpeccableAdapter for data conversion
    - OptimalImpeccableBuilder for document generation
    """

    def __init__(
        self,
        config: Optional[DocumentConfig] = None,
        output_dir: Optional[Path] = None
    ):
        """
        Initialize orchestrator.

        Args:
            config: Document configuration
            output_dir: Default output directory
        """
        self.config = config or DocumentConfig()
        self.output_dir = output_dir or Path("output")
        self.adapter = Phase1ToImpeccableAdapter()

    async def build_document(
        self,
        generation_result: GenerationResult,
        match_report: Optional[MatchReport] = None,
        output_path: Optional[Union[str, Path]] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> BuildResult:
        """
        Build document from Phase 1/3 outputs.

        Args:
            generation_result: Phase 1 output
            match_report: Phase 3 output (optional - document will have placeholders)
            output_path: Output file path
            on_progress: Progress callback

        Returns:
            BuildResult with document path and stats
        """
        start_time = time.time()
        warnings = []

        def progress(msg: str):
            if on_progress:
                on_progress(msg)
            logger.info(msg)

        try:
            # 1. Adapt Phase 1/3 to Phase 4 format
            progress("Adapting procedure data to document format...")
            adapt_start = time.time()

            adapter_result = self.adapter.adapt(generation_result, match_report)
            procedure = adapter_result.procedure
            image_assignments = adapter_result.image_assignments

            adaptation_time = time.time() - adapt_start
            warnings.extend(adapter_result.warnings)

            progress(f"Adapted: {adapter_result.stats}")

            # 2. Filter image assignments by quality threshold
            if self.config.min_image_score > 0:
                filtered_assignments = self._filter_image_assignments(
                    image_assignments,
                    self.config.min_image_score
                )
                progress(f"Filtered images: {len(image_assignments)} -> {len(filtered_assignments)}")
                image_assignments = filtered_assignments

            # 3. Warn about incomplete elements
            if self.config.warn_incomplete_elements:
                incomplete = self._check_element_completeness(procedure)
                if incomplete:
                    warnings.extend(incomplete)
                    progress(f"Element completeness warnings: {len(incomplete)}")

            # 4. Determine output path
            if output_path is None:
                output_path = self._generate_output_path(procedure)
            else:
                output_path = Path(output_path)

            # Ensure parent directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 5. Build document
            progress(f"Building document: {output_path}")
            build_start = time.time()

            builder = OptimalImpeccableBuilder()

            await builder.build(procedure, image_assignments, str(output_path))
            build_time = time.time() - build_start

            progress(f"Document built in {build_time:.1f}s")

            # 6. Collect stats
            total_images = sum(len(v) for v in image_assignments.values())
            total_time = time.time() - start_time

            return BuildResult(
                success=True,
                output_path=output_path,
                procedure_name=procedure.name,
                phases=len(procedure.phases),
                steps=sum(len(p.steps) for p in procedure.phases),
                substeps=len(procedure.get_all_substeps()),
                images_included=total_images,
                danger_zones=len(procedure.danger_zones),
                element_completeness=procedure.element_completeness(),
                adaptation_time=adaptation_time,
                build_time=build_time,
                total_time=total_time,
                warnings=warnings
            )

        except Exception as e:
            logger.exception(f"Document build failed: {e}")
            return BuildResult(
                success=False,
                error=str(e),
                total_time=time.time() - start_time,
                warnings=warnings
            )

    async def generate_and_build(
        self,
        topic: str,
        output_dir: Optional[Union[str, Path]] = None,
        library_path: Optional[Path] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> BuildResult:
        """
        Full pipeline: Generate procedure and build document.

        Args:
            topic: Procedure topic (e.g., "Far Lateral Approach")
            output_dir: Output directory
            library_path: Path to image library
            on_progress: Progress callback

        Returns:
            BuildResult with document path
        """
        start_time = time.time()

        def progress(msg: str):
            if on_progress:
                on_progress(msg)
            logger.info(msg)

        try:
            # Phase 1: Generate procedure
            progress(f"Phase 1: Generating procedure for '{topic}'...")
            from src.research import ProcedureGenerator

            generator = ProcedureGenerator()
            generation_result = await generator.generate(topic)

            if not generation_result.procedure:
                return BuildResult(
                    success=False,
                    error="Phase 1 generation failed: no procedure produced"
                )

            progress(f"Phase 1 complete: {generation_result.metrics}")

            # Phase 3: Match images (if library available)
            match_report = None
            if library_path and library_path.exists():
                progress("Phase 3: Matching images...")
                from src.matching import MatchOrchestrator

                match_orchestrator = MatchOrchestrator(
                    library_path=library_path,
                    procedure_type=self._infer_procedure_type(topic)
                )
                match_report = await match_orchestrator.match_procedure(
                    generation_result,
                    on_progress=progress
                )
                progress(f"Phase 3 complete: {match_report.summary()}")
            else:
                progress("Skipping Phase 3: No image library available")

            # Phase 4: Build document
            progress("Phase 4: Building document...")
            output_dir = Path(output_dir) if output_dir else self.output_dir
            output_path = output_dir / self._sanitize_filename(topic)

            result = await self.build_document(
                generation_result=generation_result,
                match_report=match_report,
                output_path=output_path,
                on_progress=progress
            )

            # Update timing to include all phases
            result.total_time = time.time() - start_time
            return result

        except Exception as e:
            logger.exception(f"Pipeline failed: {e}")
            return BuildResult(
                success=False,
                error=str(e),
                total_time=time.time() - start_time
            )

    def build_document_sync(
        self,
        generation_result: GenerationResult,
        match_report: Optional[MatchReport] = None,
        output_path: Optional[Union[str, Path]] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> BuildResult:
        """
        Synchronous wrapper for build_document.
        """
        return asyncio.run(self.build_document(
            generation_result=generation_result,
            match_report=match_report,
            output_path=output_path,
            on_progress=on_progress
        ))

    def _filter_image_assignments(
        self,
        assignments: Dict[str, List[Any]],
        min_score: float
    ) -> Dict[str, List[Any]]:
        """Filter image assignments by quality score."""
        filtered = {}

        for substep_num, matches in assignments.items():
            good_matches = []
            for match in matches:
                # Handle both MatchResult objects and dicts
                score = getattr(match, 'total_score', None)
                if score is None and isinstance(match, dict):
                    score = match.get('total_score', 1.0)
                if score is None:
                    score = 1.0  # Include if no score available

                if score >= min_score:
                    good_matches.append(match)

            # Limit per step
            good_matches = good_matches[:self.config.max_images_per_step]

            if good_matches:
                filtered[substep_num] = good_matches

        return filtered

    def _check_element_completeness(
        self,
        procedure: ImpeccableProcedure
    ) -> List[str]:
        """Check for substeps with incomplete 7-element coverage."""
        warnings = []

        for substep in procedure.get_all_substeps():
            count = substep.element_count()
            if count < 4:  # Less than half
                warnings.append(
                    f"Substep {substep.number} has only {count}/7 elements"
                )

        return warnings

    def _generate_output_path(self, procedure: ImpeccableProcedure) -> Path:
        """Generate output path from procedure name."""
        filename = self._sanitize_filename(procedure.name)
        return self.output_dir / filename

    def _sanitize_filename(self, name: str) -> str:
        """Sanitize procedure name for use as filename."""
        # Remove/replace invalid characters
        safe = re.sub(r'[<>:"/\\|?*]', '', name)
        safe = re.sub(r'\s+', '_', safe)
        safe = safe[:80]  # Limit length

        # Add timestamp and extension
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{safe}_{timestamp}.docx"

    def _infer_procedure_type(self, topic: str) -> Optional[str]:
        """Infer procedure type from topic for matching optimization."""
        topic_lower = topic.lower()

        type_keywords = {
            "pterional": "pterional",
            "orbitozygomatic": "orbitozygomatic",
            "far lateral": "far_lateral",
            "retrosigmoid": "retrosigmoid",
            "translabyrinthine": "translabyrinthine",
            "transsphenoidal": "transsphenoidal",
            "endonasal": "endonasal",
            "posterior fossa": "posterior_fossa",
        }

        for keyword, proc_type in type_keywords.items():
            if keyword in topic_lower:
                return proc_type

        return None


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def build_document(
    generation_result: GenerationResult,
    match_report: Optional[MatchReport] = None,
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[DocumentConfig] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> BuildResult:
    """
    Convenience function to build a document.

    Args:
        generation_result: Phase 1 output
        match_report: Phase 3 output (optional)
        output_path: Output file path
        config: Document configuration
        on_progress: Progress callback

    Returns:
        BuildResult with document path
    """
    orchestrator = DocumentOrchestrator(config=config)
    return await orchestrator.build_document(
        generation_result=generation_result,
        match_report=match_report,
        output_path=output_path,
        on_progress=on_progress
    )


def build_document_sync(
    generation_result: GenerationResult,
    match_report: Optional[MatchReport] = None,
    output_path: Optional[Union[str, Path]] = None,
    config: Optional[DocumentConfig] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> BuildResult:
    """
    Synchronous wrapper for build_document.
    """
    return asyncio.run(build_document(
        generation_result=generation_result,
        match_report=match_report,
        output_path=output_path,
        config=config,
        on_progress=on_progress
    ))


async def generate_and_build(
    topic: str,
    output_dir: Optional[Union[str, Path]] = None,
    library_path: Optional[Path] = None,
    config: Optional[DocumentConfig] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> BuildResult:
    """
    Full pipeline: Generate procedure and build document.

    Args:
        topic: Procedure topic
        output_dir: Output directory
        library_path: Path to image library
        config: Document configuration
        on_progress: Progress callback

    Returns:
        BuildResult with document path
    """
    orchestrator = DocumentOrchestrator(config=config, output_dir=Path(output_dir) if output_dir else None)
    return await orchestrator.generate_and_build(
        topic=topic,
        output_dir=output_dir,
        library_path=library_path,
        on_progress=on_progress
    )


# =============================================================================
# DIRECT BUILD FROM IMPECCABLE PROCEDURE (BYPASS ADAPTER)
# =============================================================================

async def build_from_impeccable(
    procedure: ImpeccableProcedure,
    image_assignments: Optional[Dict[str, List[Any]]] = None,
    output_path: Optional[Union[str, Path]] = None,
    on_progress: Optional[Callable[[str], None]] = None
) -> BuildResult:
    """
    Build document directly from ImpeccableProcedure.

    Use this when you already have data in Phase 4 format.

    Args:
        procedure: ImpeccableProcedure object
        image_assignments: Dict mapping substep number to image matches
        output_path: Output file path
        on_progress: Progress callback

    Returns:
        BuildResult with document path
    """
    start_time = time.time()

    def progress(msg: str):
        if on_progress:
            on_progress(msg)
        logger.info(msg)

    try:
        # Determine output path
        if output_path is None:
            safe_name = re.sub(r'[<>:"/\\|?*\s]+', '_', procedure.name)[:50]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = Path(f"output/{safe_name}_{timestamp}.docx")
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        progress(f"Building document: {output_path}")
        build_start = time.time()

        # Build document
        builder = OptimalImpeccableBuilder()

        await builder.build(procedure, image_assignments or {}, str(output_path))
        build_time = time.time() - build_start

        # Collect stats
        total_images = sum(len(v) for v in (image_assignments or {}).values())

        return BuildResult(
            success=True,
            output_path=output_path,
            procedure_name=procedure.name,
            phases=len(procedure.phases),
            steps=sum(len(p.steps) for p in procedure.phases),
            substeps=len(procedure.get_all_substeps()),
            images_included=total_images,
            danger_zones=len(procedure.danger_zones),
            element_completeness=procedure.element_completeness(),
            build_time=build_time,
            total_time=time.time() - start_time
        )

    except Exception as e:
        logger.exception(f"Build failed: {e}")
        return BuildResult(
            success=False,
            error=str(e),
            total_time=time.time() - start_time
        )

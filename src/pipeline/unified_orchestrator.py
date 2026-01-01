"""
NPRSS Unified Pipeline Orchestrator

Wires together all 4 phases of the NPRSS pipeline:
- Phase 1: Procedure Generation (src.research.procedure_generator)
- Phase 2: Image Acquisition (src.scraper) - optional
- Phase 3: Semantic Matching (src.matching.orchestrator)
- Phase 4: Document Assembly (src.document.orchestrator)

Usage:
    from src.pipeline import UnifiedPipeline

    pipeline = UnifiedPipeline()
    result = await pipeline.generate_chapter(
        topic="Pterional Craniotomy",
        output_dir="output/"
    )
"""

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Any

logger = logging.getLogger(__name__)


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class PipelineConfig:
    """Configuration for the unified pipeline."""

    # Phase 1: Generation
    complexity: str = "standard"  # "standard", "complex", "revision"
    target_level: str = "attending"  # "resident", "fellow", "attending"

    # Phase 2: Image Acquisition
    acquire_images: bool = True  # Enable web image acquisition
    images_per_query: int = 3  # Images to fetch per search query
    enable_pmc: bool = True  # PubMed Central source
    enable_radiopaedia: bool = True  # Radiopaedia source
    enable_web_search: bool = True  # Google/Bing search

    # Phase 3: Matching
    library_path: Optional[Path] = None
    min_match_score: float = 0.0  # Disabled - include all matched images
    max_images_per_step: int = 3

    # Phase 4: Document
    output_dir: Path = field(default_factory=lambda: Path("output"))
    include_toc: bool = True
    include_equipment_list: bool = True
    include_danger_zones: bool = True

    # Pipeline behavior
    skip_matching: bool = False  # Skip Phase 3 if no library
    verbose: bool = True


@dataclass
class PipelineResult:
    """Result of pipeline execution."""
    success: bool
    output_path: Optional[Path] = None
    error: Optional[str] = None

    # Procedure info
    procedure_name: str = ""
    indication: str = ""

    # Statistics
    phases_count: int = 0
    steps_count: int = 0
    substeps_count: int = 0
    danger_zones_count: int = 0
    images_matched: int = 0
    element_completeness: float = 0.0

    # Timing
    phase1_time: float = 0.0
    phase2_time: float = 0.0
    phase3_time: float = 0.0
    phase4_time: float = 0.0
    total_time: float = 0.0

    # Warnings
    warnings: List[str] = field(default_factory=list)


# =============================================================================
# UNIFIED PIPELINE
# =============================================================================

class UnifiedPipeline:
    """
    End-to-end pipeline for generating illustrated surgical chapters.

    Orchestrates:
    - Phase 1: ProcedureGenerator (Perplexity → Gemini → Claude cascade)
    - Phase 3: MatchOrchestrator (semantic image matching)
    - Phase 4: DocumentOrchestrator (DOCX assembly)
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the pipeline.

        Args:
            config: Pipeline configuration. If None, uses defaults.
        """
        self.config = config or PipelineConfig()

        # Lazy-loaded components
        self._procedure_generator = None
        self._match_orchestrator = None
        self._document_orchestrator = None

    @property
    def procedure_generator(self):
        """Lazy-load procedure generator."""
        if self._procedure_generator is None:
            from src.research.procedure_generator import ProcedureGenerator
            self._procedure_generator = ProcedureGenerator()
        return self._procedure_generator

    @property
    def match_orchestrator(self):
        """Lazy-load match orchestrator."""
        if self._match_orchestrator is None:
            if self.config.library_path and self.config.library_path.exists():
                from src.matching.orchestrator import MatchOrchestrator
                self._match_orchestrator = MatchOrchestrator(
                    library_path=self.config.library_path
                )
        return self._match_orchestrator

    @property
    def document_orchestrator(self):
        """Lazy-load document orchestrator."""
        if self._document_orchestrator is None:
            from src.document.orchestrator import DocumentOrchestrator, DocumentConfig
            doc_config = DocumentConfig(
                include_toc=self.config.include_toc,
                include_equipment_list=self.config.include_equipment_list,
                include_danger_zone_registry=self.config.include_danger_zones,
                min_image_score=self.config.min_match_score,
                max_images_per_step=self.config.max_images_per_step,
            )
            self._document_orchestrator = DocumentOrchestrator(
                config=doc_config,
                output_dir=self.config.output_dir
            )
        return self._document_orchestrator

    async def generate_chapter(
        self,
        topic: str,
        output_dir: Optional[str] = None,
        complexity: Optional[str] = None,
        target_level: Optional[str] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> PipelineResult:
        """
        Generate a complete illustrated surgical chapter.

        Args:
            topic: Procedure topic (e.g., "Pterional Craniotomy")
            output_dir: Output directory (overrides config)
            complexity: Override complexity setting
            target_level: Override target level setting
            on_progress: Progress callback function

        Returns:
            PipelineResult with document path and statistics
        """
        start_time = time.time()
        warnings = []

        def progress(msg: str):
            if on_progress:
                on_progress(msg)
            if self.config.verbose:
                logger.info(msg)

        try:
            # Override config if provided
            if output_dir:
                self.config.output_dir = Path(output_dir)
            if complexity:
                self.config.complexity = complexity
            if target_level:
                self.config.target_level = target_level

            # Ensure output directory exists
            self.config.output_dir.mkdir(parents=True, exist_ok=True)

            # =========================================================
            # PHASE 1: Procedure Generation
            # =========================================================
            progress(f"Phase 1: Generating procedure for '{topic}'...")
            phase1_start = time.time()

            from src.core.inputs import ProcedureRequest
            request = ProcedureRequest(
                topic=topic,
                complexity=self.config.complexity,
                target_level=self.config.target_level
            )

            generation_result = await self.procedure_generator.generate(request)

            if not generation_result.procedure:
                return PipelineResult(
                    success=False,
                    error="Phase 1 failed: No procedure generated",
                    total_time=time.time() - start_time
                )

            phase1_time = time.time() - phase1_start
            progress(f"Phase 1 complete: {generation_result.metrics}")

            # =========================================================
            # PHASE 2: Image Acquisition (web scraping)
            # =========================================================
            phase2_time = 0.0
            acquisition_result = None

            if self.config.acquire_images:
                progress("Phase 2: Acquiring images from web sources...")
                phase2_start = time.time()

                try:
                    from src.scraper import ImageOrchestrator, OrchestratorConfig

                    acq_config = OrchestratorConfig(
                        images_per_query=self.config.images_per_query,
                        enable_pmc=self.config.enable_pmc,
                        enable_radiopaedia=self.config.enable_radiopaedia,
                        enable_web_search=self.config.enable_web_search,
                        compute_embeddings=True,
                        deduplicate=True,
                        library_path=self.config.library_path or Path.home() / "neurosurg_library"
                    )

                    orchestrator = ImageOrchestrator(acq_config)
                    acquisition_result = await orchestrator.acquire_images(
                        generation_result,
                        images_per_query=self.config.images_per_query,
                        on_progress=progress
                    )

                    phase2_time = time.time() - phase2_start
                    progress(f"Phase 2 complete: {acquisition_result.images_downloaded} images acquired")

                    # Update library path to use the acquired library
                    if acquisition_result.library_path:
                        self.config.library_path = acquisition_result.library_path
                        # Reset match orchestrator to use new library
                        self._match_orchestrator = None

                except Exception as e:
                    logger.warning(f"Phase 2 failed: {e}")
                    warnings.append(f"Image acquisition failed: {e}")
            else:
                progress("Phase 2: Skipped (image acquisition disabled)")

            # =========================================================
            # PHASE 3: Image Matching (optional)
            # =========================================================
            match_report = None
            phase3_time = 0.0

            if not self.config.skip_matching and self.match_orchestrator:
                progress("Phase 3: Matching images...")
                phase3_start = time.time()

                try:
                    match_report = await self.match_orchestrator.match_procedure(
                        generation_result,
                        on_progress=progress
                    )
                    phase3_time = time.time() - phase3_start
                    progress(f"Phase 3 complete: {match_report.summary()}")
                except Exception as e:
                    logger.warning(f"Phase 3 failed: {e}")
                    warnings.append(f"Image matching failed: {e}")
            else:
                progress("Phase 3: Skipped (no image library)")
                warnings.append("Image matching skipped - no library available")

            # =========================================================
            # PHASE 4: Document Assembly
            # =========================================================
            progress("Phase 4: Building document...")
            phase4_start = time.time()

            build_result = await self.document_orchestrator.build_document(
                generation_result=generation_result,
                match_report=match_report,
                on_progress=progress
            )

            phase4_time = time.time() - phase4_start

            if not build_result.success:
                return PipelineResult(
                    success=False,
                    error=f"Phase 4 failed: {build_result.error}",
                    phase1_time=phase1_time,
                    phase2_time=phase2_time,
                    phase3_time=phase3_time,
                    total_time=time.time() - start_time,
                    warnings=warnings
                )

            progress(f"Phase 4 complete: {build_result.output_path}")
            warnings.extend(build_result.warnings)

            # =========================================================
            # Return Result
            # =========================================================
            total_time = time.time() - start_time

            return PipelineResult(
                success=True,
                output_path=build_result.output_path,
                procedure_name=build_result.procedure_name,
                phases_count=build_result.phases,
                steps_count=build_result.steps,
                substeps_count=build_result.substeps,
                danger_zones_count=build_result.danger_zones,
                images_matched=build_result.images_included,
                element_completeness=build_result.element_completeness,
                phase1_time=phase1_time,
                phase2_time=phase2_time,
                phase3_time=phase3_time,
                phase4_time=phase4_time,
                total_time=total_time,
                warnings=warnings
            )

        except Exception as e:
            logger.exception(f"Pipeline failed: {e}")
            return PipelineResult(
                success=False,
                error=str(e),
                total_time=time.time() - start_time,
                warnings=warnings
            )

    def generate_chapter_sync(
        self,
        topic: str,
        output_dir: Optional[str] = None,
        complexity: Optional[str] = None,
        target_level: Optional[str] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> PipelineResult:
        """
        Synchronous wrapper for generate_chapter.
        """
        return asyncio.run(self.generate_chapter(
            topic=topic,
            output_dir=output_dir,
            complexity=complexity,
            target_level=target_level,
            on_progress=on_progress
        ))


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

async def generate_chapter(
    topic: str,
    output_dir: str = "output",
    library_path: Optional[str] = None,
    complexity: str = "standard",
    target_level: str = "attending",
    on_progress: Optional[Callable[[str], None]] = None
) -> PipelineResult:
    """
    Convenience function to generate a chapter.

    Args:
        topic: Procedure topic
        output_dir: Output directory
        library_path: Path to image library (optional)
        complexity: "standard", "complex", or "revision"
        target_level: "resident", "fellow", or "attending"
        on_progress: Progress callback

    Returns:
        PipelineResult with document path
    """
    config = PipelineConfig(
        library_path=Path(library_path) if library_path else None,
        output_dir=Path(output_dir),
        complexity=complexity,
        target_level=target_level
    )

    pipeline = UnifiedPipeline(config=config)
    return await pipeline.generate_chapter(
        topic=topic,
        on_progress=on_progress
    )


def generate_chapter_sync(
    topic: str,
    output_dir: str = "output",
    library_path: Optional[str] = None,
    complexity: str = "standard",
    target_level: str = "attending",
    on_progress: Optional[Callable[[str], None]] = None
) -> PipelineResult:
    """
    Synchronous convenience function to generate a chapter.
    """
    return asyncio.run(generate_chapter(
        topic=topic,
        output_dir=output_dir,
        library_path=library_path,
        complexity=complexity,
        target_level=target_level,
        on_progress=on_progress
    ))

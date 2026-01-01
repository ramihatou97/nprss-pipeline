"""
Unified Chapter Generator

Main orchestrator that combines:
1. Procedure generation (LLM cascade)
2. Image acquisition (library + on-demand scraping)
3. Semantic matching (BiomedCLIP)
4. Document assembly (Impeccable format)

Usage:
    generator = ChapterGenerator()
    
    result = await generator.generate(
        topic="Pterional Craniotomy for MCA Aneurysm",
        mode="impeccable"
    )
    
    print(f"Generated: {result.document_path}")
"""

import os
import logging
import asyncio
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of chapter generation."""
    success: bool
    document_path: Optional[str] = None
    procedure_name: str = ""
    mode: str = ""
    
    # Statistics
    total_steps: int = 0
    total_substeps: int = 0
    total_images: int = 0
    images_from_library: int = 0
    images_from_scraping: int = 0
    
    # Timing
    procedure_generation_time: float = 0.0
    image_acquisition_time: float = 0.0
    matching_time: float = 0.0
    document_build_time: float = 0.0
    total_time: float = 0.0
    
    # Sources used
    sources_used: List[str] = field(default_factory=list)
    
    # Errors
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


class ChapterGenerator:
    """
    End-to-end pipeline for generating illustrated surgical chapters.
    
    Pipeline stages:
    1. PROCEDURE GENERATION
       - Perplexity: Initial procedure with web citations
       - Gemini: Anatomical enhancement
       - Claude: Fallback
       
    2. IMAGE ACQUISITION
       - Query pre-indexed library (fast)
       - On-demand scraping for gaps
       
    3. SEMANTIC MATCHING
       - BiomedCLIP embeddings
       - Impeccable 7-element scoring
       
    4. DOCUMENT ASSEMBLY
       - Word document with embedded images
       - Full Impeccable format
    """
    
    def __init__(
        self,
        library_path: str = "./image_library",
        output_dir: str = "./output",
        config_path: Optional[str] = None
    ):
        self.library_path = Path(library_path)
        self.output_dir = Path(output_dir)
        self.config_path = config_path
        
        # Lazy-loaded components
        self._library = None
        self._indexer = None
        self._procedure_generator = None
        self._query_generator = None
        self._matcher = None
        self._document_builder = None
        self._scraper_bridge = None
        
        # Ensure output directory exists
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    async def _ensure_components(self):
        """Lazy-load all pipeline components."""
        
        # Import here to avoid circular imports
        from ..library.image_library import ImageLibrary
        from ..library.biomedclip_indexer import BiomedCLIPIndexer
        from ..library.query_generator import QueryGenerator
        from ..matching.impeccable_matcher import ImpeccableMatcher
        from ..document.impeccable_builder import ImpeccableDocumentBuilder
        
        # Image library
        if self._library is None:
            self._library = ImageLibrary(str(self.library_path))
            await self._library.load()
            logger.info(f"Image library loaded: {await self._library.get_stats()}")
        
        # BiomedCLIP indexer
        if self._indexer is None:
            self._indexer = BiomedCLIPIndexer()
        
        # Query generator
        if self._query_generator is None:
            self._query_generator = QueryGenerator()
        
        # Matcher
        if self._matcher is None:
            self._matcher = ImpeccableMatcher(self._library, self._indexer)
        
        # Document builder
        if self._document_builder is None:
            self._document_builder = ImpeccableDocumentBuilder()
    
    async def _get_procedure_generator(self):
        """Get procedure generator (separate due to different imports)."""
        if self._procedure_generator is None:
            # Import from research module
            import sys
            sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
            
            try:
                from src.research.procedure_generator import ProcedureGenerator
                self._procedure_generator = ProcedureGenerator()
            except ImportError:
                # Fallback to local copy if available
                logger.warning("Could not import ProcedureGenerator, using stub")
                self._procedure_generator = None
        
        return self._procedure_generator
    
    async def _get_scraper_bridge(self):
        """Get scraper bridge for on-demand acquisition."""
        if self._scraper_bridge is None:
            from ..scraper.scraper_bridge import ScraperBridge
            scraper_path = Path(__file__).parent.parent / "scraper" / "scraper.js"
            self._scraper_bridge = ScraperBridge(
                scraper_path=scraper_path,
                output_dir=self.library_path / "images" / "on_demand"
            )
        return self._scraper_bridge
    
    async def generate(
        self,
        topic: str,
        mode: str = "impeccable",
        output_filename: Optional[str] = None,
        skip_scraping: bool = False,
        images_per_substep: int = 3
    ) -> GenerationResult:
        """
        Generate a complete illustrated surgical chapter.
        
        Args:
            topic: Procedure name (e.g., "Pterional Craniotomy for MCA Aneurysm")
            mode: Generation mode ("standard", "deep_research", "impeccable")
            output_filename: Custom output filename
            skip_scraping: Skip on-demand scraping (library only)
            images_per_substep: Number of images per substep
            
        Returns:
            GenerationResult with document path and statistics
        """
        import time
        start_time = time.time()
        
        result = GenerationResult(
            success=False,
            procedure_name=topic,
            mode=mode
        )
        
        logger.info(f"Starting chapter generation: {topic} [{mode}]")
        
        try:
            # Initialize components
            await self._ensure_components()
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 1: PROCEDURE GENERATION
            # ═══════════════════════════════════════════════════════════════
            logger.info("Phase 1: Generating procedure structure...")
            phase1_start = time.time()
            
            procedure = await self._generate_procedure(topic, mode)
            
            if procedure is None:
                result.errors.append("Procedure generation failed")
                return result
            
            result.procedure_generation_time = time.time() - phase1_start
            result.total_steps = sum(len(phase.steps) for phase in procedure.phases)
            result.total_substeps = len(procedure.get_all_substeps())
            
            logger.info(
                f"  Generated {result.total_steps} steps, "
                f"{result.total_substeps} substeps, "
                f"{len(procedure.danger_zones)} danger zones"
            )
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 2: IMAGE ACQUISITION
            # ═══════════════════════════════════════════════════════════════
            logger.info("Phase 2: Acquiring images...")
            phase2_start = time.time()
            
            # Generate queries for each substep
            all_substeps = procedure.get_all_substeps()
            
            queries_map = {}
            for substep in all_substeps:
                if substep.visual:
                    queries = await self._query_generator.generate_queries_from_substep(substep)
                    queries_map[substep.number] = queries
            
            # Query library for initial matches
            library_images = {}
            for substep in all_substeps:
                if substep.visual:
                    query_embedding = self._indexer.create_query_embedding(
                        expected_view=substep.visual.expected_view,
                        landmarks=substep.visual.landmarks,
                        anatomical_region=procedure.anatomical_region
                    )
                    
                    query_result = await self._library.query_by_visual_description(
                        visual_expected_view=substep.visual.expected_view,
                        visual_landmarks=substep.visual.landmarks,
                        anatomical_region=procedure.anatomical_region,
                        top_k=images_per_substep * 2,
                        query_embedding=query_embedding
                    )
                    
                    library_images[substep.number] = query_result.images
                    result.images_from_library += len(query_result.images)
            
            # On-demand scraping for gaps
            if not skip_scraping:
                for substep_num, images in library_images.items():
                    if len(images) < images_per_substep:
                        # Need more images, scrape on-demand
                        queries = queries_map.get(substep_num)
                        if queries:
                            try:
                                scraper = await self._get_scraper_bridge()
                                additional = await scraper.scrape_targeted(
                                    queries.to_dict(),
                                    max_per_source=5
                                )
                                
                                # Add to library for future use
                                for img in additional:
                                    await self._library.add_image(
                                        filepath=img.filepath,
                                        source=img.source,
                                        description=img.description,
                                        section=img.section,
                                        anatomical_region=procedure.anatomical_region
                                    )
                                
                                result.images_from_scraping += len(additional)
                                result.warnings.append(
                                    f"Scraped {len(additional)} images for substep {substep_num}"
                                )
                            except Exception as e:
                                logger.warning(f"On-demand scraping failed for {substep_num}: {e}")
            
            result.image_acquisition_time = time.time() - phase2_start
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 3: SEMANTIC MATCHING
            # ═══════════════════════════════════════════════════════════════
            logger.info("Phase 3: Matching images to substeps...")
            phase3_start = time.time()
            
            image_assignments = await self._matcher.match_procedure(
                procedure=procedure,
                top_k_per_substep=images_per_substep
            )
            
            result.matching_time = time.time() - phase3_start
            result.total_images = sum(
                len(match.images) for match in image_assignments.values()
            )
            
            # Collect sources used
            sources = set()
            for match in image_assignments.values():
                for img in match.images:
                    sources.add(img.source)
            result.sources_used = list(sources)
            
            logger.info(f"  Matched {result.total_images} images from {len(sources)} sources")
            
            # ═══════════════════════════════════════════════════════════════
            # PHASE 4: DOCUMENT ASSEMBLY
            # ═══════════════════════════════════════════════════════════════
            logger.info("Phase 4: Building document...")
            phase4_start = time.time()
            
            # Generate output filename
            if output_filename is None:
                safe_name = topic.replace(" ", "_").replace("/", "-")[:50]
                timestamp = datetime.now().strftime("%Y%m%d_%H%M")
                output_filename = f"{safe_name}_{mode}_{timestamp}.docx"
            
            output_path = self.output_dir / output_filename
            
            # Build document
            doc_path = await self._document_builder.build(
                procedure=procedure,
                image_assignments=image_assignments,
                output_path=str(output_path)
            )
            
            result.document_build_time = time.time() - phase4_start
            result.document_path = doc_path
            result.success = True
            
            # ═══════════════════════════════════════════════════════════════
            # COMPLETE
            # ═══════════════════════════════════════════════════════════════
            result.total_time = time.time() - start_time
            
            logger.info(
                f"\n{'='*60}\n"
                f"CHAPTER GENERATION COMPLETE\n"
                f"{'='*60}\n"
                f"  Document: {result.document_path}\n"
                f"  Steps: {result.total_steps}\n"
                f"  Substeps: {result.total_substeps}\n"
                f"  Images: {result.total_images}\n"
                f"  Sources: {', '.join(result.sources_used)}\n"
                f"  Total time: {result.total_time:.1f}s\n"
                f"{'='*60}"
            )
            
            return result
            
        except Exception as e:
            logger.exception(f"Chapter generation failed: {e}")
            result.errors.append(str(e))
            result.total_time = time.time() - start_time
            return result
    
    async def _generate_procedure(self, topic: str, mode: str):
        """Generate procedure using LLM cascade."""
        
        generator = await self._get_procedure_generator()
        
        if generator is None:
            # Use stub procedure for testing
            logger.warning("Using stub procedure (no generator available)")
            return self._create_stub_procedure(topic)
        
        try:
            use_enhancement = mode in ("deep_research", "impeccable")
            
            procedure_dict = await generator.generate(
                topic=topic,
                skip_enhancement=not use_enhancement
            )
            
            # Convert dict to ImpeccableProcedure
            return self._convert_to_impeccable(procedure_dict, mode)
            
        except Exception as e:
            logger.error(f"Procedure generation failed: {e}")
            return None
    
    def _convert_to_impeccable(self, procedure_dict: dict, mode: str):
        """Convert procedure dict to ImpeccableProcedure."""
        
        # Import models
        from ..core.impeccable import (
            ImpeccableProcedure, ImpeccablePhase, ImpeccableStep,
            ImpeccableSubstep, VisualDescription, TheManeuver,
            Measurement, Trajectory, InstrumentSpec, BailoutProtocol,
            DangerZone, DangerZoneSeverity
        )
        
        # Create phases from steps
        phases = []
        steps = procedure_dict.get('steps', [])
        
        # Group steps into phases (simple grouping by thirds)
        n_steps = len(steps)
        if n_steps <= 3:
            phase_groups = [steps]
            phase_names = ["Procedure"]
        else:
            third = n_steps // 3
            phase_groups = [
                steps[:third],
                steps[third:2*third],
                steps[2*third:]
            ]
            phase_names = ["Approach Phase", "Core Procedure", "Closure Phase"]
        
        for phase_name, phase_steps in zip(phase_names, phase_groups):
            impeccable_steps = []
            
            for step_dict in phase_steps:
                # Create substeps (one per step for now)
                substep = ImpeccableSubstep(
                    number=f"{step_dict.get('number', 0)}.1",
                    title=step_dict.get('title', 'Untitled'),
                    
                    # Visual description
                    visual=VisualDescription(
                        expected_view=step_dict.get('description', ''),
                        landmarks=step_dict.get('anatomical_structures', [])[:5],
                        color_cues="",
                        warning_signs=step_dict.get('safety_notes', [])
                    ) if mode == "impeccable" else None,
                    
                    # THE MANEUVER (extract from description)
                    the_maneuver=TheManeuver(
                        action=step_dict.get('title', ''),
                        instrument=step_dict.get('instruments', ['surgical instruments'])[0] if step_dict.get('instruments') else 'appropriate instrument',
                        technique="standard technique"
                    ) if mode == "impeccable" else None,
                    
                    # Instruments
                    instruments=[
                        InstrumentSpec(name=inst, type="surgical")
                        for inst in step_dict.get('instruments', [])[:3]
                    ] if mode == "impeccable" else [],
                    
                    # Tips
                    tips=step_dict.get('tips', [])
                )
                
                impeccable_step = ImpeccableStep(
                    number=str(step_dict.get('number', 0)),
                    title=step_dict.get('title', 'Untitled'),
                    substeps=[substep]
                )
                
                impeccable_steps.append(impeccable_step)
            
            phases.append(ImpeccablePhase(
                name=phase_name,
                steps=impeccable_steps
            ))
        
        # Create danger zones
        danger_zones = []
        # (Would be populated from procedure analysis)
        
        return ImpeccableProcedure(
            name=procedure_dict.get('name', 'Unknown Procedure'),
            indication=procedure_dict.get('indication', ''),
            surgical_approach=procedure_dict.get('surgical_approach', 'standard'),
            anatomical_region=procedure_dict.get('primary_anatomical_region', 'unknown'),
            phases=phases,
            danger_zones=danger_zones,
            contraindications=procedure_dict.get('contraindications', []),
            equipment_checklist=[
                inst for step in steps
                for inst in step.get('instruments', [])
            ][:20],
            references=procedure_dict.get('references', [])
        )
    
    def _create_stub_procedure(self, topic: str):
        """Create minimal stub procedure for testing."""
        from ..core.impeccable import (
            ImpeccableProcedure, ImpeccablePhase, ImpeccableStep,
            ImpeccableSubstep, VisualDescription, TheManeuver
        )
        
        substep = ImpeccableSubstep(
            number="1.1",
            title="Initial Step",
            visual=VisualDescription(
                expected_view="Surgical field exposed",
                landmarks=["anatomical landmark"],
                color_cues="Normal tissue coloration",
                warning_signs=["Unexpected bleeding"]
            ),
            the_maneuver=TheManeuver(
                action="Perform initial dissection",
                instrument="surgical instrument",
                technique="standard technique"
            )
        )
        
        step = ImpeccableStep(
            number="1",
            title="Step 1",
            substeps=[substep]
        )
        
        phase = ImpeccablePhase(
            name="Main Phase",
            steps=[step]
        )
        
        return ImpeccableProcedure(
            name=topic,
            indication="Standard indication",
            surgical_approach="standard",
            anatomical_region="unknown",
            phases=[phase],
            danger_zones=[]
        )
    
    async def close(self):
        """Clean up resources."""
        if self._library:
            await self._library.close()


# CLI entry point
async def main():
    """Command-line interface."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate illustrated surgical chapters"
    )
    parser.add_argument(
        "--topic", "-t",
        required=True,
        help="Procedure topic (e.g., 'ACDF C5-C6')"
    )
    parser.add_argument(
        "--mode", "-m",
        choices=["standard", "deep_research", "impeccable"],
        default="impeccable",
        help="Generation mode"
    )
    parser.add_argument(
        "--output", "-o",
        help="Output filename"
    )
    parser.add_argument(
        "--library", "-l",
        default="./image_library",
        help="Image library path"
    )
    parser.add_argument(
        "--skip-scraping",
        action="store_true",
        help="Skip on-demand scraping"
    )
    parser.add_argument(
        "--images-per-substep", "-i",
        type=int,
        default=3,
        help="Images per substep"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )
    
    # Generate chapter
    generator = ChapterGenerator(
        library_path=args.library
    )
    
    result = await generator.generate(
        topic=args.topic,
        mode=args.mode,
        output_filename=args.output,
        skip_scraping=args.skip_scraping,
        images_per_substep=args.images_per_substep
    )
    
    await generator.close()
    
    if result.success:
        print(f"\n✓ Document generated: {result.document_path}")
        return 0
    else:
        print(f"\n✗ Generation failed: {result.errors}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(asyncio.run(main()))

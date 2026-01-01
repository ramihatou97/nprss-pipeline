"""
Image Acquisition Orchestrator (Phase 2)

Main entry point for the image acquisition pipeline.
Coordinates:
- Query processing from Phase 1
- Multi-source image search
- Parallel downloading
- BiomedCLIP embedding generation
- Library organization and indexing

Usage:
    from src.research import ProcedureGenerator
    from src.scraper import ImageOrchestrator

    # Phase 1: Generate procedure
    generator = ProcedureGenerator()
    result = await generator.generate("ACDF C5-C6")

    # Phase 2: Acquire images
    orchestrator = ImageOrchestrator()
    acquisition = await orchestrator.acquire_images(
        result,
        images_per_query=5,
        on_progress=lambda msg: print(msg)
    )

    print(f"Acquired {acquisition.images_acquired} images")
"""

import asyncio
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional, List, Dict, Any, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime

from .metadata import SearchTask, ImageCandidate, ImageMetadata, AcquisitionResult
from .query_processor import QueryProcessor, process_phase1_result
from .sources.base import ImageSource, SourceManager
from .sources.pmc import PMCSource
from .sources.radiopaedia import RadiopaediaSource
from .sources.web_search import WebSearchSource
from .processor import ImageProcessor, ProcessorConfig, ProcessedImage, DuplicateDetector
from .library import NeurosurgicalLibrary, LibraryConfig
from .index import ImageIndex

from src.core.models import GenerationResult

logger = logging.getLogger(__name__)


# =============================================================================
# Caption-Based Figure Filtering (applies to ALL sources)
# =============================================================================

# Keywords that indicate non-medical figures (charts, flowcharts, tables, etc.)
CAPTION_REJECTION_KEYWORDS = {
    # Study design diagrams
    "prisma", "consort", "strobe", "moose", "stard",
    "flow chart", "flowchart", "flow diagram", "study flow",
    "study design", "trial design", "selection process",
    "inclusion criteria", "exclusion criteria",
    "enrollment", "randomization", "allocation",
    # Statistical visualizations
    "forest plot", "funnel plot", "kaplan-meier", "kaplan meier",
    "roc curve", "receiver operating", "survival curve", "survival analysis",
    "meta-analysis", "meta analysis", "pooled analysis",
    "odds ratio", "hazard ratio", "confidence interval",
    # Data tables and charts
    "bar chart", "bar graph", "pie chart", "histogram",
    "scatter plot", "box plot", "boxplot", "violin plot",
    "baseline characteristics", "demographics", "patient characteristics",
    "clinical characteristics", "statistical analysis",
    "case volume", "case acuity", "case types",
    # Table indicators
    "no. of cases", "number of cases", "no. of patients",
    "mean time", "mean age", "median age",
    "diagnosis and", "distribution of",
    "summary of patient", "summary of cases",
    "characteristics of patient", "characteristics of the study",
    "time taken for", "number of cases according",
    # COVID/pandemic specific (often off-topic)
    "covid-19 cases", "pandemic timeline", "lockdown",
    # Non-image figure types
    "algorithm", "decision tree", "graphical abstract",
    "timeline of", "schematic diagram",
    "biorender", "created with biorender",
    "outstanding questions", "key points", "highlights",
    "author contributions", "conflict of interest",
}


def should_reject_candidate(candidate: 'ImageCandidate') -> tuple:
    """
    Check if a candidate should be rejected based on caption/title content.

    Args:
        candidate: ImageCandidate to check

    Returns:
        Tuple of (should_reject: bool, reason: Optional[str])
    """
    # Combine title and caption for search
    search_text = ""
    if candidate.title:
        search_text += candidate.title.lower() + " "
    if candidate.caption:
        search_text += candidate.caption.lower()

    if not search_text.strip():
        return False, None  # No text to filter on

    # Check rejection keywords
    for keyword in CAPTION_REJECTION_KEYWORDS:
        if keyword in search_text:
            return True, f"caption keyword: {keyword}"

    return False, None


# =============================================================================
# Orchestrator Configuration
# =============================================================================

@dataclass
class OrchestratorConfig:
    """
    Configuration for the image acquisition orchestrator.

    Attributes:
        images_per_query: Target images per search query
        max_candidates_per_source: Max candidates from each source
        enable_pmc: Enable PubMed Central source
        enable_radiopaedia: Enable Radiopaedia source
        enable_web_search: Enable Google/Bing search
        compute_embeddings: Pre-compute BiomedCLIP embeddings
        deduplicate: Enable perceptual hash deduplication
        library_path: Path to neurosurgical library
        temp_dir: Temporary download directory
        concurrent_downloads: Number of parallel downloads
        download_timeout: Timeout per download in seconds
    """
    images_per_query: int = 5
    max_candidates_per_source: int = 10
    enable_pmc: bool = True
    enable_radiopaedia: bool = True
    enable_web_search: bool = True
    compute_embeddings: bool = True
    deduplicate: bool = True
    library_path: Optional[Path] = None
    temp_dir: Optional[Path] = None
    concurrent_downloads: int = 3
    download_timeout: float = 30.0


# =============================================================================
# Orchestrator
# =============================================================================

class ImageOrchestrator:
    """
    Main orchestrator for Phase 2 image acquisition.

    Workflow:
    1. Convert Phase 1 queries to SearchTasks
    2. Search multiple sources in parallel
    3. Download and process candidates
    4. Compute BiomedCLIP embeddings
    5. Store in neurosurgical library
    6. Index for Phase 3 matching

    Features:
    - Multi-source search (PMC, Radiopaedia, Web)
    - Perceptual hash deduplication
    - BiomedCLIP embedding pre-computation
    - Hierarchical library organization
    - SQLite metadata indexing
    - Progress callbacks
    """

    def __init__(self, config: Optional[OrchestratorConfig] = None):
        """
        Initialize orchestrator.

        Args:
            config: Orchestrator configuration
        """
        self.config = config or OrchestratorConfig()

        # Initialize components
        self.query_processor = QueryProcessor()

        # Library and index
        library_config = LibraryConfig(
            base_path=self.config.library_path or Path.home() / "neurosurg_library"
        )
        self.library = NeurosurgicalLibrary(library_config)
        self.index = ImageIndex(self.library.index_path)

        # Processor
        processor_config = ProcessorConfig(
            compute_embedding=self.config.compute_embeddings,
            embeddings_dir=self.library.embeddings_path
        )
        self.processor = ImageProcessor(processor_config)

        # Duplicate detector
        self.duplicate_detector = DuplicateDetector(threshold=8)

        # Sources (initialized on demand)
        self._sources: Optional[List[ImageSource]] = None

    async def acquire_images(
        self,
        phase1_result: GenerationResult,
        images_per_query: Optional[int] = None,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> AcquisitionResult:
        """
        Main entry point for image acquisition.

        Args:
            phase1_result: GenerationResult from Phase 1 procedure generation
            images_per_query: Override default images per query
            on_progress: Progress callback

        Returns:
            AcquisitionResult with counts and paths
        """
        start_time = time.monotonic()
        images_per_query = images_per_query or self.config.images_per_query

        # Initialize
        self.index.initialize()
        self._log_progress(on_progress, "Starting Phase 2 image acquisition...")

        # Step 1: Convert Phase 1 queries to SearchTasks
        self._log_progress(on_progress, "Processing search queries...")
        tasks = self.query_processor.process(phase1_result)
        self._log_progress(on_progress, f"Generated {len(tasks)} search tasks")

        if not tasks:
            logger.warning("No search tasks generated from Phase 1 result")
            return self._empty_result(start_time)

        # Step 2: Initialize sources
        await self._init_sources()

        try:
            # Step 3: Search all sources
            self._log_progress(on_progress, "Searching image sources...")
            all_candidates = await self._search_all_sources(tasks, on_progress)
            total_candidates = sum(len(c) for c in all_candidates.values())
            self._log_progress(on_progress, f"Found {total_candidates} candidates")

            if total_candidates == 0:
                logger.warning("No candidates found from any source")
                return self._empty_result(start_time)

            # Step 4: Download and process
            self._log_progress(on_progress, "Downloading and processing images...")
            processed_items = await self._download_and_process(
                all_candidates,
                tasks,
                images_per_query,
                on_progress
            )
            self._log_progress(on_progress, f"Processed {len(processed_items)} images")

            # Step 5: Store in library and index
            self._log_progress(on_progress, "Storing in library...")
            stored = await self._store_in_library(processed_items, on_progress)
            self._log_progress(on_progress, f"Stored {len(stored)} images")

            # Step 6: Record provenance
            procedure_topic = ""
            if phase1_result.procedure:
                procedure_topic = phase1_result.procedure.title

            embeddings_computed = sum(1 for m in stored if m.embedding_computed)

            self.index.record_acquisition_run(
                procedure_topic=procedure_topic,
                total_queries=len(tasks),
                images_acquired=len(stored),
                embeddings_computed=embeddings_computed,
                config=self._config_to_dict(),
                status="completed"
            )

            # Build result
            duration = time.monotonic() - start_time
            result = self._build_result(
                tasks=tasks,
                candidates_count=total_candidates,
                stored=stored,
                duration=duration
            )

            self._log_progress(on_progress, f"Phase 2 complete: {result.images_downloaded} images in {duration:.1f}s")

            return result

        finally:
            # Cleanup sources
            await self._cleanup_sources()

    async def _init_sources(self) -> None:
        """Initialize image sources."""
        self._sources = []

        if self.config.enable_pmc:
            self._sources.append(PMCSource())

        if self.config.enable_radiopaedia:
            self._sources.append(RadiopaediaSource())

        if self.config.enable_web_search:
            self._sources.append(WebSearchSource())

        for source in self._sources:
            await source.initialize()

        logger.info(f"Initialized {len(self._sources)} sources")

    async def _cleanup_sources(self) -> None:
        """Cleanup image sources."""
        if self._sources:
            for source in self._sources:
                try:
                    await source.cleanup()
                except Exception as e:
                    logger.error(f"Error cleaning up source: {e}")
            self._sources = None

    async def _search_all_sources(
        self,
        tasks: List[SearchTask],
        on_progress: Optional[Callable[[str], None]] = None
    ) -> Dict[str, List[ImageCandidate]]:
        """
        Search all enabled sources for all tasks.

        Args:
            tasks: List of SearchTask objects
            on_progress: Progress callback

        Returns:
            Dict mapping task.id to list of candidates
        """
        all_candidates: Dict[str, List[ImageCandidate]] = {t.id: [] for t in tasks}

        if not self._sources:
            return all_candidates

        for source in self._sources:
            source_type = source.get_source_type()
            self._log_progress(on_progress, f"Searching {source_type}...")

            for i, task in enumerate(tasks):
                # Check if this source is in the task's priority list
                if source_type not in task.source_priority[:3]:
                    continue

                try:
                    candidates = await source.search(task)

                    # Limit per source
                    candidates = candidates[:self.config.max_candidates_per_source]

                    # Add to results
                    all_candidates[task.id].extend(candidates)

                    # Update task stats
                    task.candidates_found += len(candidates)

                    if (i + 1) % 10 == 0:
                        self._log_progress(
                            on_progress,
                            f"[{source_type}] Searched {i+1}/{len(tasks)} tasks"
                        )

                except Exception as e:
                    logger.error(f"Error searching {source_type} for task {task.id}: {e}")

        return all_candidates

    async def _download_and_process(
        self,
        candidates: Dict[str, List[ImageCandidate]],
        tasks: List[SearchTask],
        images_per_query: int,
        on_progress: Optional[Callable[[str], None]] = None
    ) -> List[Tuple[Path, SearchTask, ImageCandidate, ProcessedImage]]:
        """
        Download and process image candidates.

        Args:
            candidates: Dict mapping task.id to candidates
            tasks: List of SearchTask objects
            images_per_query: Target images per query
            on_progress: Progress callback

        Returns:
            List of (image_path, task, candidate, processed) tuples
        """
        results = []
        task_map = {t.id: t for t in tasks}

        # Create temp directory
        temp_dir = self.config.temp_dir or Path(tempfile.mkdtemp(prefix="neurosurg_"))
        temp_dir.mkdir(parents=True, exist_ok=True)

        try:
            for task_id, task_candidates in candidates.items():
                task = task_map.get(task_id)
                if not task:
                    continue

                # Limit candidates per task
                task_candidates = task_candidates[:images_per_query * 2]  # Download extra for failures
                acquired_for_task = 0

                for i, candidate in enumerate(task_candidates):
                    if acquired_for_task >= images_per_query:
                        break

                    # Pre-download caption filter (reject charts, flowcharts, etc.)
                    should_reject, reject_reason = should_reject_candidate(candidate)
                    if should_reject:
                        logger.debug(f"Filtered candidate: {reject_reason}")
                        continue

                    try:
                        # Download
                        image_path = await self._download_image(
                            candidate.url,
                            temp_dir,
                            f"{task_id}_{i}"
                        )

                        if image_path is None:
                            continue

                        # Process
                        processed = await self.processor.process(
                            image_path,
                            source_type=candidate.source_type,
                            search_rank=candidate.search_rank,
                            has_caption=bool(candidate.caption)
                        )

                        if not processed.success:
                            logger.debug(f"Processing failed: {processed.error}")
                            continue

                        # Check for duplicates
                        if self.config.deduplicate and processed.phash:
                            if self.duplicate_detector.is_duplicate(processed.phash):
                                logger.debug(f"Duplicate detected: {candidate.url}")
                                continue
                            self.duplicate_detector.add(processed.phash, candidate.url)

                        results.append((image_path, task, candidate, processed))
                        acquired_for_task += 1
                        task.images_downloaded += 1

                    except Exception as e:
                        logger.debug(f"Failed to process candidate: {e}")

                if acquired_for_task > 0:
                    self._log_progress(
                        on_progress,
                        f"Task {task_id}: acquired {acquired_for_task} images"
                    )

        except Exception as e:
            logger.error(f"Download/process error: {e}")

        return results

    # Headers for downloading images (PMC and others block requests without User-Agent)
    DOWNLOAD_HEADERS = {
        'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.9',
    }

    async def _download_image(
        self,
        url: str,
        temp_dir: Path,
        name: str
    ) -> Optional[Path]:
        """
        Download a single image.

        Args:
            url: Image URL
            temp_dir: Temporary directory
            name: Base filename

        Returns:
            Path to downloaded file or None
        """
        import aiohttp

        try:
            timeout = aiohttp.ClientTimeout(total=self.config.download_timeout)
            async with aiohttp.ClientSession(timeout=timeout, headers=self.DOWNLOAD_HEADERS) as session:
                async with session.get(url, allow_redirects=True) as response:
                    if response.status != 200:
                        return None

                    content_type = response.headers.get("Content-Type", "")
                    if not content_type.startswith("image/"):
                        return None

                    # Determine extension
                    ext = ".jpg"
                    if "png" in content_type:
                        ext = ".png"
                    elif "webp" in content_type:
                        ext = ".webp"
                    elif "gif" in content_type:
                        ext = ".gif"

                    # Save file
                    filename = f"{name}{ext}"
                    filepath = temp_dir / filename

                    content = await response.read()
                    if len(content) < 1000:  # Too small
                        return None

                    with open(filepath, "wb") as f:
                        f.write(content)

                    # Check aspect ratio - reject very wide images (likely tables)
                    try:
                        from PIL import Image
                        with Image.open(filepath) as img:
                            width, height = img.size
                            aspect_ratio = width / height if height > 0 else 0

                            # Reject very wide images (aspect > 4:1) - likely tables
                            if aspect_ratio > 4.0:
                                logger.debug(f"Rejected wide image (aspect {aspect_ratio:.1f}): {url}")
                                filepath.unlink()
                                return None

                            # Reject very narrow/tall images (aspect < 0.25) - likely text columns
                            if aspect_ratio < 0.25:
                                logger.debug(f"Rejected tall image (aspect {aspect_ratio:.1f}): {url}")
                                filepath.unlink()
                                return None

                            # Reject tiny images (likely icons/thumbnails)
                            if width < 100 or height < 100:
                                logger.debug(f"Rejected tiny image ({width}x{height}): {url}")
                                filepath.unlink()
                                return None
                    except Exception as e:
                        logger.debug(f"Could not check image dimensions: {e}")

                    # CLIP-based image type classification
                    try:
                        from src.scraper.processor import classify_image_type
                        is_medical, confidence, reason = classify_image_type(filepath, threshold=-0.04)
                        if not is_medical:
                            logger.debug(f"Rejected by CLIP classifier: {reason}")
                            filepath.unlink()
                            return None
                    except Exception as e:
                        logger.debug(f"CLIP classification skipped: {e}")

                    return filepath

        except Exception as e:
            logger.debug(f"Download failed for {url}: {e}")
            return None

    async def _store_in_library(
        self,
        items: List[Tuple[Path, SearchTask, ImageCandidate, ProcessedImage]],
        on_progress: Optional[Callable[[str], None]] = None
    ) -> List[ImageMetadata]:
        """
        Store processed images in the library.

        Args:
            items: List of (path, task, candidate, processed) tuples
            on_progress: Progress callback

        Returns:
            List of ImageMetadata objects
        """
        stored = []

        for i, (image_path, task, candidate, processed) in enumerate(items):
            try:
                # Store in library
                metadata = await self.library.store(
                    image_path=image_path,
                    task=task,
                    candidate=candidate,
                    processed=processed
                )

                # Add to index
                self.index.add(metadata)

                stored.append(metadata)

                if (i + 1) % 20 == 0:
                    self._log_progress(on_progress, f"Stored {i+1}/{len(items)} images")

            except Exception as e:
                logger.error(f"Failed to store image: {e}")

        return stored

    def _build_result(
        self,
        tasks: List[SearchTask],
        candidates_count: int,
        stored: List[ImageMetadata],
        duration: float
    ) -> AcquisitionResult:
        """Build acquisition result."""
        # Count by source
        by_source = {}
        for m in stored:
            by_source[m.source_type] = by_source.get(m.source_type, 0) + 1

        # Count by category
        by_category = {}
        for m in stored:
            by_category[m.category] = by_category.get(m.category, 0) + 1

        # Count embeddings
        embeddings_computed = sum(1 for m in stored if m.embedding_computed)

        # Failed queries
        failed_queries = [t.id for t in tasks if t.images_downloaded == 0]

        return AcquisitionResult(
            total_queries=len(tasks),
            total_candidates=candidates_count,
            images_downloaded=len(stored),
            images_processed=len(stored),
            embeddings_computed=embeddings_computed,
            library_path=self.library.base_path,
            index_path=self.library.index_path,
            by_source=by_source,
            by_category=by_category,
            failed_queries=failed_queries,
            warnings=[],
            duration_seconds=duration
        )

    def _empty_result(self, start_time: float) -> AcquisitionResult:
        """Build empty result for failed acquisition."""
        return AcquisitionResult(
            total_queries=0,
            total_candidates=0,
            images_downloaded=0,
            images_processed=0,
            embeddings_computed=0,
            library_path=self.library.base_path,
            index_path=self.library.index_path,
            duration_seconds=time.monotonic() - start_time
        )

    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to dict for storage."""
        return {
            "images_per_query": self.config.images_per_query,
            "enable_pmc": self.config.enable_pmc,
            "enable_radiopaedia": self.config.enable_radiopaedia,
            "enable_web_search": self.config.enable_web_search,
            "compute_embeddings": self.config.compute_embeddings,
            "deduplicate": self.config.deduplicate
        }

    def _log_progress(
        self,
        callback: Optional[Callable[[str], None]],
        message: str
    ) -> None:
        """Log progress to callback and logger."""
        logger.info(message)
        if callback:
            callback(message)


# =============================================================================
# Convenience Functions
# =============================================================================

async def acquire_images(
    phase1_result: GenerationResult,
    images_per_query: int = 5,
    on_progress: Optional[Callable[[str], None]] = None
) -> AcquisitionResult:
    """
    Convenience function for image acquisition.

    Args:
        phase1_result: GenerationResult from Phase 1
        images_per_query: Images to acquire per query
        on_progress: Progress callback

    Returns:
        AcquisitionResult
    """
    orchestrator = ImageOrchestrator()
    return await orchestrator.acquire_images(
        phase1_result,
        images_per_query=images_per_query,
        on_progress=on_progress
    )


async def acquire_from_queries(
    image_queries: List[Dict],
    images_per_query: int = 5,
    on_progress: Optional[Callable[[str], None]] = None
) -> AcquisitionResult:
    """
    Acquire images from raw query list (without full GenerationResult).

    Args:
        image_queries: List of query dicts
        images_per_query: Images to acquire per query
        on_progress: Progress callback

    Returns:
        AcquisitionResult
    """
    # Create minimal GenerationResult
    result = GenerationResult(
        procedure=None,
        procedure_json={},
        image_queries=image_queries,
        metrics={}
    )

    return await acquire_images(result, images_per_query, on_progress)

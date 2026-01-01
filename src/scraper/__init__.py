"""
Phase 2: Stealth Image Acquisition + Neurosurgical Library

Multi-source image acquisition pipeline with:
- PMC (PubMed Central) API integration
- Radiopaedia scraping
- Stealth web search (Google/Bing)
- BiomedCLIP embedding pre-computation
- Neurosurgical taxonomy organization
- SQLite metadata indexing

Usage:
    from src.research import ProcedureGenerator
    from src.scraper import ImageOrchestrator, acquire_images

    # Phase 1: Generate procedure
    generator = ProcedureGenerator()
    result = await generator.generate("ACDF C5-C6")

    # Phase 2: Acquire images (simple)
    acquisition = await acquire_images(result, images_per_query=5)

    # Or with more control
    orchestrator = ImageOrchestrator()
    acquisition = await orchestrator.acquire_images(
        result,
        images_per_query=5,
        on_progress=lambda msg: print(msg)
    )

    print(acquisition.summary())
    print(f"Library: {acquisition.library_path}")
"""

# Legacy bridge (maintained for backward compatibility)
from .scraper_bridge import ScraperBridge, ScraperBridgeSync, ScrapedImage, ScrapeResult

# Main orchestrator
from .orchestrator import (
    ImageOrchestrator,
    OrchestratorConfig,
    acquire_images,
    acquire_from_queries,
)

# Metadata schemas
from .metadata import (
    SearchTask,
    ImageCandidate,
    ImageMetadata,
    AcquisitionResult,
    compute_quality_score,
)

# Query processing
from .query_processor import (
    QueryProcessor,
    process_phase1_result,
    process_image_queries,
    get_task_summary,
)

# Image processing
from .processor import (
    ImageProcessor,
    ProcessorConfig,
    ProcessedImage,
    DuplicateDetector,
    process_image,
    compute_embedding,
    compute_phash,
)

# Library management
from .library import (
    NeurosurgicalLibrary,
    LibraryConfig,
    NEUROSURG_TAXONOMY,
    get_default_library,
    categorize_structures,
)

# Index
from .index import (
    ImageIndex,
    get_default_index,
    search_library,
)

# Sources
from .sources import (
    ImageSource,
    RateLimit,
    SourceConfig,
    PMCSource,
    RadiopaediaSource,
    WebSearchSource,
)

__all__ = [
    # Legacy bridge
    "ScraperBridge",
    "ScraperBridgeSync",
    "ScrapedImage",
    "ScrapeResult",

    # Main orchestrator
    "ImageOrchestrator",
    "OrchestratorConfig",
    "acquire_images",
    "acquire_from_queries",

    # Metadata
    "SearchTask",
    "ImageCandidate",
    "ImageMetadata",
    "AcquisitionResult",
    "compute_quality_score",

    # Query processing
    "QueryProcessor",
    "process_phase1_result",
    "process_image_queries",
    "get_task_summary",

    # Image processing
    "ImageProcessor",
    "ProcessorConfig",
    "ProcessedImage",
    "DuplicateDetector",
    "process_image",
    "compute_embedding",
    "compute_phash",

    # Library
    "NeurosurgicalLibrary",
    "LibraryConfig",
    "NEUROSURG_TAXONOMY",
    "get_default_library",
    "categorize_structures",

    # Index
    "ImageIndex",
    "get_default_index",
    "search_library",

    # Sources
    "ImageSource",
    "RateLimit",
    "SourceConfig",
    "PMCSource",
    "RadiopaediaSource",
    "WebSearchSource",
]

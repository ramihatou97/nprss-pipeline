"""
Metadata Schema for Neurosurgical Image Library

Rich metadata for image tracking, categorization, and Phase 3 matching.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Tuple, Optional, Any
import json
import uuid


@dataclass
class SearchTask:
    """
    A search task generated from Phase 1 image queries.

    Represents a single image search request with context from
    the procedure step it relates to.
    """
    id: str                          # Unique task ID (e.g., "1_1.1_0")
    query_id: str                    # Original query ID from Phase 1
    step_id: Optional[str]           # Step ID (e.g., "1.1")
    step_name: str                   # Human-readable step name

    # Search parameters
    primary_query: str               # Rich description for BiomedCLIP
    fallback_query: str              # Concise query for web search
    view_type: str                   # "surgical field", "anatomy diagram", etc.
    structures: List[str]            # Anatomical structures to find

    # Source routing
    source_priority: List[str] = field(default_factory=lambda: ["pmc", "radiopaedia", "google"])

    # Results tracking
    candidates_found: int = 0
    images_downloaded: int = 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "query_id": self.query_id,
            "step_id": self.step_id,
            "step_name": self.step_name,
            "primary_query": self.primary_query,
            "fallback_query": self.fallback_query,
            "view_type": self.view_type,
            "structures": self.structures,
            "source_priority": self.source_priority,
            "candidates_found": self.candidates_found,
            "images_downloaded": self.images_downloaded
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SearchTask":
        return cls(
            id=data.get("id", ""),
            query_id=data.get("query_id", ""),
            step_id=data.get("step_id"),
            step_name=data.get("step_name", ""),
            primary_query=data.get("primary_query", ""),
            fallback_query=data.get("fallback_query", ""),
            view_type=data.get("view_type", "surgical field"),
            structures=data.get("structures", []),
            source_priority=data.get("source_priority", ["pmc", "radiopaedia", "google"]),
            candidates_found=data.get("candidates_found", 0),
            images_downloaded=data.get("images_downloaded", 0)
        )


@dataclass
class ImageCandidate:
    """
    A candidate image found by a source before download.
    """
    url: str                         # Image URL
    source_type: str                 # "pmc", "radiopaedia", "google", "bing"
    source_url: str                  # Page URL where image was found

    # Context
    task_id: str                     # Link to SearchTask
    search_rank: int                 # Position in search results

    # Optional metadata from source
    title: Optional[str] = None
    caption: Optional[str] = None
    alt_text: Optional[str] = None
    license: Optional[str] = None
    attribution: Optional[str] = None

    # Estimated quality (before download)
    estimated_width: Optional[int] = None
    estimated_height: Optional[int] = None

    def to_dict(self) -> dict:
        return {
            "url": self.url,
            "source_type": self.source_type,
            "source_url": self.source_url,
            "task_id": self.task_id,
            "search_rank": self.search_rank,
            "title": self.title,
            "caption": self.caption,
            "alt_text": self.alt_text,
            "license": self.license,
            "attribution": self.attribution,
            "estimated_width": self.estimated_width,
            "estimated_height": self.estimated_height
        }


@dataclass
class ImageMetadata:
    """
    Complete metadata for a downloaded and processed image.

    Stored in SQLite index and as JSON sidecar files.
    """
    # Identification
    id: str                          # UUID
    filename: str                    # Local filename
    local_path: str                  # Full path in library

    # Source tracking
    source_url: str                  # Original image URL
    source_page_url: str             # Page where found
    source_type: str                 # "pmc", "radiopaedia", "google", "bing"
    source_domain: str               # Domain for rate limiting

    # Content classification (from library taxonomy)
    category: str                    # "anatomy", "surgical", "imaging", "pathology"
    subcategory: str                 # "skull_base", "instruments", etc.
    structures: List[str]            # Anatomical structures visible
    procedure_relevance: List[str]   # Related procedure names

    # Quality metrics
    resolution: Tuple[int, int]      # Width x Height
    file_size: int                   # Bytes
    format: str                      # "jpeg", "png", "webp"
    quality_score: float             # 0-1, computed score

    # Perceptual hash for deduplication
    phash: Optional[str] = None      # Perceptual hash string

    # Legal/Attribution
    license: str = "unknown"         # "cc-by", "cc-by-sa", "fair-use", "unknown"
    attribution: str = ""            # Required citation text

    # Search/Matching
    query_id: str = ""               # Link to original Phase 1 query
    task_id: str = ""                # Link to SearchTask
    search_rank: int = 0             # Position in search results

    # BiomedCLIP embedding
    embedding_path: Optional[str] = None  # Path to .npy embedding file
    embedding_computed: bool = False

    # Timestamps
    downloaded_at: str = ""          # ISO format
    indexed_at: str = ""             # ISO format
    last_verified: str = ""          # ISO format

    def __post_init__(self):
        """Set defaults after initialization."""
        if not self.id:
            self.id = str(uuid.uuid4())
        if not self.downloaded_at:
            self.downloaded_at = datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "local_path": self.local_path,
            "source_url": self.source_url,
            "source_page_url": self.source_page_url,
            "source_type": self.source_type,
            "source_domain": self.source_domain,
            "category": self.category,
            "subcategory": self.subcategory,
            "structures": self.structures,
            "procedure_relevance": self.procedure_relevance,
            "resolution": list(self.resolution),
            "file_size": self.file_size,
            "format": self.format,
            "quality_score": self.quality_score,
            "phash": self.phash,
            "license": self.license,
            "attribution": self.attribution,
            "query_id": self.query_id,
            "task_id": self.task_id,
            "search_rank": self.search_rank,
            "embedding_path": self.embedding_path,
            "embedding_computed": self.embedding_computed,
            "downloaded_at": self.downloaded_at,
            "indexed_at": self.indexed_at,
            "last_verified": self.last_verified
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ImageMetadata":
        resolution = data.get("resolution", [0, 0])
        if isinstance(resolution, list):
            resolution = tuple(resolution)

        return cls(
            id=data.get("id", ""),
            filename=data.get("filename", ""),
            local_path=data.get("local_path", ""),
            source_url=data.get("source_url", ""),
            source_page_url=data.get("source_page_url", ""),
            source_type=data.get("source_type", ""),
            source_domain=data.get("source_domain", ""),
            category=data.get("category", ""),
            subcategory=data.get("subcategory", ""),
            structures=data.get("structures", []),
            procedure_relevance=data.get("procedure_relevance", []),
            resolution=resolution,
            file_size=data.get("file_size", 0),
            format=data.get("format", ""),
            quality_score=data.get("quality_score", 0.0),
            phash=data.get("phash"),
            license=data.get("license", "unknown"),
            attribution=data.get("attribution", ""),
            query_id=data.get("query_id", ""),
            task_id=data.get("task_id", ""),
            search_rank=data.get("search_rank", 0),
            embedding_path=data.get("embedding_path"),
            embedding_computed=data.get("embedding_computed", False),
            downloaded_at=data.get("downloaded_at", ""),
            indexed_at=data.get("indexed_at", ""),
            last_verified=data.get("last_verified", "")
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, json_str: str) -> "ImageMetadata":
        return cls.from_dict(json.loads(json_str))


@dataclass
class AcquisitionResult:
    """
    Result from Phase 2 image acquisition.
    """
    # Counts
    total_queries: int
    total_candidates: int
    images_downloaded: int
    images_processed: int
    embeddings_computed: int

    # Paths
    library_path: Path
    index_path: Path

    # Details
    by_source: dict = field(default_factory=dict)    # Counts per source
    by_category: dict = field(default_factory=dict)  # Counts per category
    failed_queries: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Timing
    duration_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_queries": self.total_queries,
            "total_candidates": self.total_candidates,
            "images_downloaded": self.images_downloaded,
            "images_processed": self.images_processed,
            "embeddings_computed": self.embeddings_computed,
            "library_path": str(self.library_path),
            "index_path": str(self.index_path),
            "by_source": self.by_source,
            "by_category": self.by_category,
            "failed_queries": self.failed_queries,
            "warnings": self.warnings,
            "duration_seconds": self.duration_seconds
        }

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [
            f"Phase 2 Acquisition Complete",
            f"  Queries processed: {self.total_queries}",
            f"  Candidates found: {self.total_candidates}",
            f"  Images downloaded: {self.images_downloaded}",
            f"  Embeddings computed: {self.embeddings_computed}",
            f"  Duration: {self.duration_seconds:.1f}s",
            f"",
            f"By Source:",
        ]
        for source, count in self.by_source.items():
            lines.append(f"  {source}: {count}")

        if self.warnings:
            lines.append(f"")
            lines.append(f"Warnings: {len(self.warnings)}")

        return "\n".join(lines)


# =============================================================================
# Quality Scoring
# =============================================================================

def compute_quality_score(
    resolution: Tuple[int, int],
    source_type: str,
    search_rank: int,
    has_caption: bool = False
) -> float:
    """
    Compute quality score for an image.

    Factors:
    - Resolution (higher is better, up to 1920x1080)
    - Source credibility (PMC > Radiopaedia > Web)
    - Search rank (lower is better)
    - Has caption (bonus)

    Returns:
        Score between 0 and 1
    """
    # Resolution score (0-0.4)
    width, height = resolution
    pixels = width * height
    max_pixels = 1920 * 1080
    resolution_score = min(pixels / max_pixels, 1.0) * 0.4

    # Source score (0-0.3)
    source_scores = {
        "pmc": 0.3,
        "radiopaedia": 0.25,
        "google": 0.15,
        "bing": 0.15,
        "other": 0.1
    }
    source_score = source_scores.get(source_type, 0.1)

    # Rank score (0-0.2)
    # Top 3 results get full score, decays after
    rank_score = max(0, 0.2 - (search_rank * 0.02))

    # Caption bonus (0-0.1)
    caption_score = 0.1 if has_caption else 0.0

    return min(resolution_score + source_score + rank_score + caption_score, 1.0)

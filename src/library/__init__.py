"""
Image Library Module

Components for pre-indexed image storage and retrieval:
- ImageLibrary: SQLite-based image index with metadata
- BiomedCLIPIndexer: Compute semantic embeddings
- ImageLibrarySearcher: Search indexed library by text
- IndexConfig: Configuration for standalone indexing
- QueryGenerator: Convert visual descriptions to search queries
"""

from .image_library import ImageLibrary, LibraryImage, QueryResult
from .biomedclip_indexer import (
    BiomedCLIPIndexer,
    ImageLibrarySearcher,
    IndexConfig,
    get_indexer,
)
from .query_generator import QueryGenerator, GeneratedQueries

__all__ = [
    "ImageLibrary",
    "LibraryImage",
    "QueryResult",
    "BiomedCLIPIndexer",
    "ImageLibrarySearcher",
    "IndexConfig",
    "get_indexer",
    "QueryGenerator",
    "GeneratedQueries",
]

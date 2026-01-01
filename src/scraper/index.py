"""
SQLite Index Manager for Neurosurgical Image Library

Provides fast querying of image metadata:
- Full-text search on structures and descriptions
- Category/subcategory filtering
- Quality score ranking
- Embedding lookup for Phase 3
"""

import sqlite3
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from .metadata import ImageMetadata

logger = logging.getLogger(__name__)


# =============================================================================
# Schema
# =============================================================================

SCHEMA = """
-- Main images table
CREATE TABLE IF NOT EXISTS images (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    local_path TEXT NOT NULL UNIQUE,

    -- Source tracking
    source_url TEXT,
    source_page_url TEXT,
    source_type TEXT,
    source_domain TEXT,

    -- Classification
    category TEXT,
    subcategory TEXT,
    structures TEXT,  -- JSON array
    procedure_relevance TEXT,  -- JSON array

    -- Quality
    width INTEGER,
    height INTEGER,
    file_size INTEGER,
    format TEXT,
    quality_score REAL,
    phash TEXT,

    -- Legal
    license TEXT,
    attribution TEXT,

    -- Matching
    query_id TEXT,
    task_id TEXT,
    search_rank INTEGER,
    embedding_path TEXT,
    embedding_computed INTEGER DEFAULT 0,

    -- Timestamps
    downloaded_at TEXT,
    indexed_at TEXT,
    last_verified TEXT,

    -- Full-text search content
    search_text TEXT
);

-- Indexes for common queries
CREATE INDEX IF NOT EXISTS idx_category ON images(category, subcategory);
CREATE INDEX IF NOT EXISTS idx_source_type ON images(source_type);
CREATE INDEX IF NOT EXISTS idx_quality ON images(quality_score DESC);
CREATE INDEX IF NOT EXISTS idx_phash ON images(phash);
CREATE INDEX IF NOT EXISTS idx_query_id ON images(query_id);
CREATE INDEX IF NOT EXISTS idx_task_id ON images(task_id);
CREATE INDEX IF NOT EXISTS idx_embedding ON images(embedding_computed, embedding_path);

-- Full-text search
CREATE VIRTUAL TABLE IF NOT EXISTS images_fts USING fts5(
    id,
    filename,
    structures,
    category,
    subcategory,
    search_text,
    content='images',
    content_rowid='rowid'
);

-- Triggers to keep FTS in sync
CREATE TRIGGER IF NOT EXISTS images_ai AFTER INSERT ON images BEGIN
    INSERT INTO images_fts(rowid, id, filename, structures, category, subcategory, search_text)
    VALUES (new.rowid, new.id, new.filename, new.structures, new.category, new.subcategory, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS images_ad AFTER DELETE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, id, filename, structures, category, subcategory, search_text)
    VALUES ('delete', old.rowid, old.id, old.filename, old.structures, old.category, old.subcategory, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS images_au AFTER UPDATE ON images BEGIN
    INSERT INTO images_fts(images_fts, rowid, id, filename, structures, category, subcategory, search_text)
    VALUES ('delete', old.rowid, old.id, old.filename, old.structures, old.category, old.subcategory, old.search_text);
    INSERT INTO images_fts(rowid, id, filename, structures, category, subcategory, search_text)
    VALUES (new.rowid, new.id, new.filename, new.structures, new.category, new.subcategory, new.search_text);
END;

-- Provenance table for tracking acquisition runs
CREATE TABLE IF NOT EXISTS acquisition_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT,
    completed_at TEXT,
    procedure_topic TEXT,
    total_queries INTEGER,
    images_acquired INTEGER,
    embeddings_computed INTEGER,
    status TEXT,
    config TEXT  -- JSON
);

-- Stats table for caching
CREATE TABLE IF NOT EXISTS stats_cache (
    key TEXT PRIMARY KEY,
    value TEXT,  -- JSON
    updated_at TEXT
);
"""


# =============================================================================
# Index Manager
# =============================================================================

class ImageIndex:
    """
    SQLite-based index for the neurosurgical image library.

    Features:
    - Fast full-text search on structures and descriptions
    - Category/subcategory filtering
    - Quality-based ranking
    - Duplicate detection via phash lookup
    - Acquisition run tracking

    Usage:
        index = ImageIndex(db_path)
        index.initialize()

        # Index an image
        index.add(metadata)

        # Search
        results = index.search("skull base dura")

        # Get by category
        images = index.get_by_category("anatomy", "cranial")
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize index.

        Args:
            db_path: Path to SQLite database. Defaults to ~/neurosurg_library/_index/metadata.sqlite
        """
        self.db_path = db_path or Path.home() / "neurosurg_library" / "_index" / "metadata.sqlite"
        self._connection: Optional[sqlite3.Connection] = None

    @contextmanager
    def _get_connection(self):
        """Get database connection with context management."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create database and tables if they don't exist."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        with self._get_connection() as conn:
            conn.executescript(SCHEMA)

        logger.info(f"Index initialized at {self.db_path}")

    def add(self, metadata: ImageMetadata) -> None:
        """
        Add or update an image in the index.

        Args:
            metadata: ImageMetadata object
        """
        # Build search text
        search_text = self._build_search_text(metadata)

        with self._get_connection() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO images (
                    id, filename, local_path,
                    source_url, source_page_url, source_type, source_domain,
                    category, subcategory, structures, procedure_relevance,
                    width, height, file_size, format, quality_score, phash,
                    license, attribution,
                    query_id, task_id, search_rank, embedding_path, embedding_computed,
                    downloaded_at, indexed_at, last_verified,
                    search_text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                metadata.id,
                metadata.filename,
                metadata.local_path,
                metadata.source_url,
                metadata.source_page_url,
                metadata.source_type,
                metadata.source_domain,
                metadata.category,
                metadata.subcategory,
                json.dumps(metadata.structures),
                json.dumps(metadata.procedure_relevance),
                metadata.resolution[0] if metadata.resolution else 0,
                metadata.resolution[1] if metadata.resolution else 0,
                metadata.file_size,
                metadata.format,
                metadata.quality_score,
                metadata.phash,
                metadata.license,
                metadata.attribution,
                metadata.query_id,
                metadata.task_id,
                metadata.search_rank,
                metadata.embedding_path,
                1 if metadata.embedding_computed else 0,
                metadata.downloaded_at,
                metadata.indexed_at,
                metadata.last_verified,
                search_text
            ))

    def add_batch(self, metadata_list: List[ImageMetadata]) -> int:
        """
        Add multiple images to index.

        Args:
            metadata_list: List of ImageMetadata objects

        Returns:
            Number of images added
        """
        count = 0
        for metadata in metadata_list:
            try:
                self.add(metadata)
                count += 1
            except Exception as e:
                logger.error(f"Failed to index {metadata.id}: {e}")

        return count

    def search(
        self,
        query: str,
        limit: int = 20,
        category: Optional[str] = None,
        min_quality: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Full-text search for images.

        Args:
            query: Search query
            limit: Maximum results
            category: Filter by category
            min_quality: Minimum quality score

        Returns:
            List of image dicts
        """
        with self._get_connection() as conn:
            if category:
                cursor = conn.execute("""
                    SELECT i.* FROM images i
                    JOIN images_fts fts ON i.id = fts.id
                    WHERE images_fts MATCH ?
                    AND i.category = ?
                    AND i.quality_score >= ?
                    ORDER BY i.quality_score DESC
                    LIMIT ?
                """, (query, category, min_quality, limit))
            else:
                cursor = conn.execute("""
                    SELECT i.* FROM images i
                    JOIN images_fts fts ON i.id = fts.id
                    WHERE images_fts MATCH ?
                    AND i.quality_score >= ?
                    ORDER BY i.quality_score DESC
                    LIMIT ?
                """, (query, min_quality, limit))

            return [dict(row) for row in cursor.fetchall()]

    def get_by_category(
        self,
        category: str,
        subcategory: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Get images by category.

        Args:
            category: Category name
            subcategory: Optional subcategory filter
            limit: Maximum results

        Returns:
            List of image dicts
        """
        with self._get_connection() as conn:
            if subcategory:
                cursor = conn.execute("""
                    SELECT * FROM images
                    WHERE category = ? AND subcategory = ?
                    ORDER BY quality_score DESC
                    LIMIT ?
                """, (category, subcategory, limit))
            else:
                cursor = conn.execute("""
                    SELECT * FROM images
                    WHERE category = ?
                    ORDER BY quality_score DESC
                    LIMIT ?
                """, (category, limit))

            return [dict(row) for row in cursor.fetchall()]

    def get_by_phash(self, phash: str) -> Optional[Dict[str, Any]]:
        """
        Get image by perceptual hash (exact match).

        Args:
            phash: Perceptual hash string

        Returns:
            Image dict or None
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM images WHERE phash = ?",
                (phash,)
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def find_similar_phash(
        self,
        phash: str,
        threshold: int = 8
    ) -> List[Dict[str, Any]]:
        """
        Find images with similar perceptual hash.

        Note: This is a simple implementation. For large libraries,
        consider using a specialized similarity search structure.

        Args:
            phash: Perceptual hash to compare
            threshold: Maximum hamming distance

        Returns:
            List of similar image dicts
        """
        similar = []

        with self._get_connection() as conn:
            cursor = conn.execute("SELECT * FROM images WHERE phash IS NOT NULL")

            for row in cursor:
                existing_hash = row["phash"]
                distance = self._hamming_distance(phash, existing_hash)
                if distance <= threshold:
                    result = dict(row)
                    result["hamming_distance"] = distance
                    similar.append(result)

        return sorted(similar, key=lambda x: x["hamming_distance"])

    def get_by_query_id(self, query_id: str) -> List[Dict[str, Any]]:
        """
        Get all images for a Phase 1 query.

        Args:
            query_id: Query ID from Phase 1

        Returns:
            List of image dicts
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "SELECT * FROM images WHERE query_id = ? ORDER BY search_rank",
                (query_id,)
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_with_embeddings(self, limit: int = 1000) -> List[Dict[str, Any]]:
        """
        Get images that have computed embeddings.

        Args:
            limit: Maximum results

        Returns:
            List of image dicts with embedding paths
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM images
                WHERE embedding_computed = 1 AND embedding_path IS NOT NULL
                ORDER BY quality_score DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_all(self, limit: int = 10000) -> List[Dict[str, Any]]:
        """
        Get all images regardless of embedding status.

        Args:
            limit: Maximum results

        Returns:
            List of all image dicts
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM images
                ORDER BY quality_score DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_stats(self) -> Dict[str, Any]:
        """
        Get index statistics.

        Returns:
            Stats dict
        """
        with self._get_connection() as conn:
            # Total count
            total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]

            # By category
            by_category = {}
            cursor = conn.execute("""
                SELECT category, COUNT(*) as count
                FROM images
                GROUP BY category
            """)
            for row in cursor:
                by_category[row["category"]] = row["count"]

            # By source
            by_source = {}
            cursor = conn.execute("""
                SELECT source_type, COUNT(*) as count
                FROM images
                GROUP BY source_type
            """)
            for row in cursor:
                by_source[row["source_type"]] = row["count"]

            # Embeddings
            with_embeddings = conn.execute(
                "SELECT COUNT(*) FROM images WHERE embedding_computed = 1"
            ).fetchone()[0]

            # Average quality
            avg_quality = conn.execute(
                "SELECT AVG(quality_score) FROM images"
            ).fetchone()[0] or 0.0

            return {
                "total_images": total,
                "by_category": by_category,
                "by_source": by_source,
                "with_embeddings": with_embeddings,
                "average_quality": round(avg_quality, 3)
            }

    def record_acquisition_run(
        self,
        procedure_topic: str,
        total_queries: int,
        images_acquired: int,
        embeddings_computed: int,
        config: Dict[str, Any],
        status: str = "completed"
    ) -> int:
        """
        Record an acquisition run for provenance.

        Args:
            procedure_topic: Topic of procedure
            total_queries: Number of queries processed
            images_acquired: Number of images acquired
            embeddings_computed: Number of embeddings computed
            config: Run configuration
            status: Run status

        Returns:
            Run ID
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                INSERT INTO acquisition_runs
                (started_at, completed_at, procedure_topic, total_queries,
                 images_acquired, embeddings_computed, status, config)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                datetime.now().isoformat(),
                datetime.now().isoformat(),
                procedure_topic,
                total_queries,
                images_acquired,
                embeddings_computed,
                status,
                json.dumps(config)
            ))
            return cursor.lastrowid

    def get_acquisition_runs(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get recent acquisition runs.

        Args:
            limit: Maximum results

        Returns:
            List of run dicts
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT * FROM acquisition_runs
                ORDER BY id DESC
                LIMIT ?
            """, (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def delete(self, image_id: str) -> bool:
        """
        Delete an image from the index.

        Args:
            image_id: Image ID

        Returns:
            True if deleted
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM images WHERE id = ?",
                (image_id,)
            )
            return cursor.rowcount > 0

    def _build_search_text(self, metadata: ImageMetadata) -> str:
        """Build searchable text from metadata."""
        parts = [
            metadata.category or "",
            metadata.subcategory or "",
            " ".join(metadata.structures) if metadata.structures else "",
            " ".join(metadata.procedure_relevance) if metadata.procedure_relevance else "",
            metadata.attribution or ""
        ]
        return " ".join(filter(None, parts))

    def _hamming_distance(self, hash1: str, hash2: str) -> int:
        """Compute hamming distance between hex hash strings."""
        try:
            int1 = int(hash1, 16)
            int2 = int(hash2, 16)
            xor = int1 ^ int2
            return bin(xor).count("1")
        except (ValueError, TypeError):
            return 64


# =============================================================================
# Convenience Functions
# =============================================================================

def get_default_index() -> ImageIndex:
    """Get index with default path."""
    return ImageIndex()


def search_library(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Quick search of the library.

    Args:
        query: Search query
        limit: Maximum results

    Returns:
        List of image dicts
    """
    index = get_default_index()
    index.initialize()
    return index.search(query, limit=limit)

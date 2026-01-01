"""
Image Library System

Pre-indexed image library with:
- SQLite metadata storage
- BiomedCLIP vector embeddings for semantic search
- Fast retrieval by region, source, and semantic similarity

Usage:
    library = ImageLibrary("./image_library")
    await library.load()
    
    images = library.query_by_visual_description(
        visual=substep.visual,
        anatomical_region="skull_base"
    )
"""

import json
import sqlite3
import asyncio
import logging
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field, asdict
from datetime import datetime

import numpy as np
import aiosqlite

logger = logging.getLogger(__name__)


# =============================================================================
# Phase Mapping for Procedural Step Relevance
# =============================================================================

# Map section name keywords to standard procedural phases
# NOTE: More specific keywords must come BEFORE general ones (e.g., "dural_closure" before "dura")
SECTION_TO_PHASE_MAP = {
    # Closure phase (check first - more specific keywords)
    "dural_closure": "Closure",
    "wound_closure": "Closure",
    "bone_replacement": "Closure",
    "closure": "Closure",
    "hemostasis": "Closure",
    "reconstruction": "Closure",
    # Core Procedure phase
    "dissection": "Core Procedure",
    "resection": "Core Procedure",
    "clipping": "Core Procedure",
    "tumor": "Core Procedure",
    "aneurysm": "Core Procedure",
    "microsurgical": "Core Procedure",
    "vascular": "Core Procedure",
    "decompression": "Core Procedure",
    "biopsy": "Core Procedure",
    # Exposure phase
    "dural_opening": "Exposure",
    "skull_base": "Exposure",
    "exposure": "Exposure",
    "craniotomy": "Exposure",
    "bone_flap": "Exposure",
    "burr_hole": "Exposure",
    "dura": "Exposure",
    "fissure": "Exposure",
    "sylvian": "Exposure",
    # Approach phase
    "skin_incision": "Approach",
    "skin_flap": "Approach",
    "approach": "Approach",
    "positioning": "Approach",
    "incision": "Approach",
    "preparation": "Approach",
}

# Standard phase order for adjacency calculations
PHASE_ORDER = ["Approach", "Exposure", "Core Procedure", "Closure"]


def infer_phase_from_section(section: str) -> Optional[str]:
    """
    Infer the procedural phase from a section name.

    Args:
        section: Section name from scraper (e.g., "pterional_craniotomy", "skull_base_exposure")

    Returns:
        Inferred phase name ("Approach", "Exposure", "Core Procedure", "Closure")
        or None if cannot be determined
    """
    if not section:
        return None

    # Normalize section name
    section_lower = section.lower().replace("-", "_")

    # Check each keyword in the mapping
    for keyword, phase in SECTION_TO_PHASE_MAP.items():
        if keyword in section_lower:
            return phase

    return None


@dataclass
class LibraryImage:
    """Image stored in the library with metadata and embedding."""
    id: str
    filename: str
    filepath: str
    source: str  # atlas, rhoton, sketchfab, pmc, web
    source_url: str
    
    # Content metadata
    description: str
    section: str
    anatomical_region: str
    
    # Quality metrics
    width: int = 0
    height: int = 0
    file_size: int = 0
    quality_score: float = 0.5
    credibility_score: float = 0.5
    
    # Embedding (stored separately in .npy)
    embedding_index: int = -1
    
    # Matching metadata (populated during query)
    similarity_score: float = 0.0
    landmark_matches: List[str] = field(default_factory=list)
    is_3d_model: bool = False
    viewing_angle: Optional[str] = None
    
    # Timestamps
    scraped_at: str = ""
    indexed_at: str = ""


@dataclass
class QueryResult:
    """Result of a library query."""
    images: List[LibraryImage]
    query_time_ms: float
    total_candidates: int
    filters_applied: Dict[str, Any]


class ImageLibrary:
    """
    Pre-indexed image library for fast semantic retrieval.
    
    Storage:
    - index.sqlite: Metadata and relationships
    - embeddings.npy: BiomedCLIP vectors (N x 512)
    - images/: Actual image files organized by source
    """
    
    # Source credibility scores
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
    
    def __init__(self, library_path: str = "./image_library"):
        self.library_path = Path(library_path)
        self.db_path = self.library_path / "index.sqlite"
        self.embeddings_path = self.library_path / "embeddings.npy"
        self.images_path = self.library_path / "images"
        
        self.db: Optional[aiosqlite.Connection] = None
        self.embeddings: Optional[np.ndarray] = None
        self._loaded = False
    
    async def load(self) -> bool:
        """Load library index and embeddings."""
        if self._loaded:
            return True
        
        # Ensure directory exists
        self.library_path.mkdir(parents=True, exist_ok=True)
        self.images_path.mkdir(parents=True, exist_ok=True)
        
        # Connect to database
        self.db = await aiosqlite.connect(str(self.db_path))
        await self._init_schema()
        
        # Load embeddings if available
        if self.embeddings_path.exists():
            self.embeddings = np.load(str(self.embeddings_path))
            logger.info(f"Loaded {len(self.embeddings)} embeddings")
        else:
            self.embeddings = np.zeros((0, 512), dtype=np.float32)
            logger.info("No embeddings found, starting fresh")
        
        self._loaded = True
        return True
    
    async def _init_schema(self):
        """Initialize database schema."""
        await self.db.executescript("""
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                source TEXT NOT NULL,
                source_url TEXT,
                description TEXT,
                section TEXT,
                anatomical_region TEXT,
                width INTEGER DEFAULT 0,
                height INTEGER DEFAULT 0,
                file_size INTEGER DEFAULT 0,
                quality_score REAL DEFAULT 0.5,
                credibility_score REAL DEFAULT 0.5,
                embedding_index INTEGER DEFAULT -1,
                is_3d_model INTEGER DEFAULT 0,
                viewing_angle TEXT,
                scraped_at TEXT,
                indexed_at TEXT
            );
            
            CREATE INDEX IF NOT EXISTS idx_source ON images(source);
            CREATE INDEX IF NOT EXISTS idx_region ON images(anatomical_region);
            CREATE INDEX IF NOT EXISTS idx_section ON images(section);
            CREATE INDEX IF NOT EXISTS idx_embedding ON images(embedding_index);
            
            CREATE TABLE IF NOT EXISTS landmarks (
                image_id TEXT,
                landmark TEXT,
                FOREIGN KEY (image_id) REFERENCES images(id)
            );
            
            CREATE INDEX IF NOT EXISTS idx_landmark ON landmarks(landmark);
            
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT
            );
        """)
        await self.db.commit()
    
    async def add_image(
        self,
        filepath: str,
        source: str,
        description: str = "",
        section: str = "",
        anatomical_region: str = "",
        source_url: str = "",
        landmarks: List[str] = None,
        embedding: Optional[np.ndarray] = None,
        is_3d_model: bool = False,
        viewing_angle: Optional[str] = None
    ) -> str:
        """Add an image to the library."""
        
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Image not found: {filepath}")
        
        # Generate unique ID
        content_hash = hashlib.md5(filepath.read_bytes()).hexdigest()[:12]
        image_id = f"{source}_{content_hash}"
        
        # Get file stats
        stat = filepath.stat()
        
        # Get image dimensions
        width, height = 0, 0
        try:
            from PIL import Image
            with Image.open(filepath) as img:
                width, height = img.size
        except:
            pass
        
        # Determine credibility
        credibility = self.SOURCE_CREDIBILITY.get(source, 0.5)
        
        # Store embedding
        embedding_index = -1
        if embedding is not None:
            embedding_index = len(self.embeddings)
            self.embeddings = np.vstack([self.embeddings, embedding.reshape(1, -1)])
        
        # Copy image to library
        dest_dir = self.images_path / source
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filepath.name
        
        if not dest_path.exists():
            import shutil
            shutil.copy2(filepath, dest_path)
        
        # Insert into database
        await self.db.execute("""
            INSERT OR REPLACE INTO images 
            (id, filename, filepath, source, source_url, description, section,
             anatomical_region, width, height, file_size, quality_score,
             credibility_score, embedding_index, is_3d_model, viewing_angle,
             scraped_at, indexed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            image_id, filepath.name, str(dest_path), source, source_url,
            description, section, anatomical_region, width, height,
            stat.st_size, 0.5, credibility, embedding_index,
            1 if is_3d_model else 0, viewing_angle,
            datetime.now().isoformat(), datetime.now().isoformat()
        ))
        
        # Add landmarks
        if landmarks:
            for landmark in landmarks:
                await self.db.execute(
                    "INSERT INTO landmarks (image_id, landmark) VALUES (?, ?)",
                    (image_id, landmark.lower())
                )
        
        await self.db.commit()
        return image_id
    
    async def query_by_visual_description(
        self,
        visual_expected_view: str,
        visual_landmarks: List[str] = None,
        anatomical_region: Optional[str] = None,
        sources: Optional[List[str]] = None,
        min_quality: float = 0.0,
        top_k: int = 10,
        query_embedding: Optional[np.ndarray] = None
    ) -> QueryResult:
        """
        Query images matching an Impeccable visual description.
        
        Args:
            visual_expected_view: Expected visual appearance
            visual_landmarks: List of anatomical landmarks
            anatomical_region: Filter by region
            sources: Filter by source types
            min_quality: Minimum quality score
            top_k: Number of results to return
            query_embedding: Pre-computed BiomedCLIP embedding
            
        Returns:
            QueryResult with ranked images
        """
        import time
        start_time = time.time()
        
        visual_landmarks = visual_landmarks or []
        filters = {
            "anatomical_region": anatomical_region,
            "sources": sources,
            "min_quality": min_quality,
            "landmarks": visual_landmarks
        }
        
        # Build SQL query
        conditions = []
        params = []
        
        if anatomical_region:
            conditions.append("anatomical_region = ?")
            params.append(anatomical_region)
        
        if sources:
            placeholders = ",".join("?" * len(sources))
            conditions.append(f"source IN ({placeholders})")
            params.extend(sources)
        
        if min_quality > 0:
            conditions.append("quality_score >= ?")
            params.append(min_quality)
        
        where_clause = " AND ".join(conditions) if conditions else "1=1"
        
        # Get candidate images
        query = f"""
            SELECT id, filename, filepath, source, source_url, description,
                   section, anatomical_region, width, height, file_size,
                   quality_score, credibility_score, embedding_index,
                   is_3d_model, viewing_angle, scraped_at, indexed_at
            FROM images
            WHERE {where_clause}
        """
        
        cursor = await self.db.execute(query, params)
        rows = await cursor.fetchall()
        
        # Convert to LibraryImage objects
        candidates = []
        for row in rows:
            img = LibraryImage(
                id=row[0], filename=row[1], filepath=row[2], source=row[3],
                source_url=row[4] or "", description=row[5] or "",
                section=row[6] or "", anatomical_region=row[7] or "",
                width=row[8], height=row[9], file_size=row[10],
                quality_score=row[11], credibility_score=row[12],
                embedding_index=row[13], is_3d_model=bool(row[14]),
                viewing_angle=row[15], scraped_at=row[16] or "",
                indexed_at=row[17] or ""
            )
            candidates.append(img)
        
        total_candidates = len(candidates)
        
        # Score and rank candidates
        if query_embedding is not None and self.embeddings is not None and len(self.embeddings) > 0:
            # Semantic similarity scoring
            scored_candidates = []
            
            for img in candidates:
                score = 0.0
                
                # 1. Semantic similarity (if embedding available)
                if img.embedding_index >= 0 and img.embedding_index < len(self.embeddings):
                    img_embedding = self.embeddings[img.embedding_index]
                    similarity = np.dot(query_embedding, img_embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(img_embedding) + 1e-8
                    )
                    score += similarity * 0.35
                    img.similarity_score = float(similarity)
                
                # 2. Landmark overlap
                if visual_landmarks:
                    img_landmarks = await self._get_landmarks(img.id)
                    matches = set(l.lower() for l in visual_landmarks) & set(img_landmarks)
                    landmark_score = len(matches) / len(visual_landmarks) if visual_landmarks else 0
                    score += landmark_score * 0.25
                    img.landmark_matches = list(matches)
                
                # 3. Source credibility
                score += img.credibility_score * 0.20
                
                # 4. Quality score
                score += img.quality_score * 0.10
                
                # 5. 3D model bonus
                if img.is_3d_model:
                    score += 0.05
                
                # 6. Description match (basic keyword)
                if visual_expected_view:
                    keywords = visual_expected_view.lower().split()
                    desc_lower = (img.description or "").lower()
                    keyword_matches = sum(1 for k in keywords if k in desc_lower)
                    score += (keyword_matches / len(keywords)) * 0.05 if keywords else 0
                
                scored_candidates.append((score, img))
            
            # Sort by score
            scored_candidates.sort(key=lambda x: x[0], reverse=True)
            candidates = [img for _, img in scored_candidates[:top_k]]
        else:
            # No embedding, just use metadata-based ranking
            candidates.sort(key=lambda x: x.credibility_score, reverse=True)
            candidates = candidates[:top_k]
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return QueryResult(
            images=candidates,
            query_time_ms=elapsed_ms,
            total_candidates=total_candidates,
            filters_applied=filters
        )
    
    async def _get_landmarks(self, image_id: str) -> List[str]:
        """Get landmarks for an image."""
        cursor = await self.db.execute(
            "SELECT landmark FROM landmarks WHERE image_id = ?",
            (image_id,)
        )
        rows = await cursor.fetchall()
        return [row[0] for row in rows]
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get library statistics."""
        stats = {}
        
        # Total images
        cursor = await self.db.execute("SELECT COUNT(*) FROM images")
        stats["total_images"] = (await cursor.fetchone())[0]
        
        # By source
        cursor = await self.db.execute(
            "SELECT source, COUNT(*) FROM images GROUP BY source"
        )
        stats["by_source"] = dict(await cursor.fetchall())
        
        # By region
        cursor = await self.db.execute(
            "SELECT anatomical_region, COUNT(*) FROM images WHERE anatomical_region != '' GROUP BY anatomical_region"
        )
        stats["by_region"] = dict(await cursor.fetchall())
        
        # Embeddings
        stats["embeddings_count"] = len(self.embeddings) if self.embeddings is not None else 0
        
        return stats
    
    async def save_embeddings(self):
        """Save embeddings to disk."""
        if self.embeddings is not None:
            np.save(str(self.embeddings_path), self.embeddings)
            logger.info(f"Saved {len(self.embeddings)} embeddings")
    
    async def close(self):
        """Close database connection and save state."""
        if self.db:
            await self.save_embeddings()
            await self.db.close()
            self._loaded = False


class ImageLibrarySync:
    """Synchronous wrapper for ImageLibrary."""
    
    def __init__(self, library_path: str = "./image_library"):
        self._library = ImageLibrary(library_path)
    
    def load(self) -> bool:
        return asyncio.run(self._library.load())
    
    def add_image(self, *args, **kwargs) -> str:
        return asyncio.run(self._library.add_image(*args, **kwargs))
    
    def query_by_visual_description(self, *args, **kwargs) -> QueryResult:
        return asyncio.run(self._library.query_by_visual_description(*args, **kwargs))
    
    def get_stats(self) -> Dict[str, Any]:
        return asyncio.run(self._library.get_stats())
    
    def close(self):
        asyncio.run(self._library.close())

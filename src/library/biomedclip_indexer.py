"""
BiomedCLIP Indexer

Computes image and text embeddings using BiomedCLIP
(microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)

Usage:
    # Standalone indexing (for scripts)
    indexer = BiomedCLIPIndexer(IndexConfig(library_dir="./image_library"))
    indexer.build_index()

    # Or with ImageLibrary (async)
    await indexer.index_library(library)

    # Search
    searcher = ImageLibrarySearcher("./image_library")
    results = searcher.search_by_text("anterior clinoid process")
"""

import os
import json
import sqlite3
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass
import asyncio

import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class IndexConfig:
    """Configuration for standalone indexing."""
    library_dir: str = "./image_library"
    batch_size: int = 32
    device: str = "auto"  # auto, cuda, mps, cpu
    model_name: str = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


# =============================================================================
# Model Loading (Lazy)
# =============================================================================

# Lazy imports to avoid loading heavy models at module import
_model = None
_preprocess = None
_tokenizer = None
_device = None


def _load_model():
    """Lazy-load BiomedCLIP model."""
    global _model, _preprocess, _tokenizer, _device
    
    if _model is not None:
        return _model, _preprocess, _tokenizer, _device
    
    import torch
    from open_clip import create_model_from_pretrained, get_tokenizer
    
    logger.info("Loading BiomedCLIP model...")
    
    # Determine device
    if torch.cuda.is_available():
        _device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        _device = torch.device("mps")
    else:
        _device = torch.device("cpu")
    
    logger.info(f"Using device: {_device}")
    
    # Load model
    _model, _preprocess = create_model_from_pretrained(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    _model = _model.to(_device)
    _model.eval()
    
    # Load tokenizer
    _tokenizer = get_tokenizer(
        "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    )
    
    logger.info("BiomedCLIP model loaded")
    
    return _model, _preprocess, _tokenizer, _device


class BiomedCLIPIndexer:
    """
    Compute embeddings using BiomedCLIP for semantic image matching.

    BiomedCLIP is trained on biomedical images and text, making it
    ideal for matching surgical procedure descriptions to anatomical images.

    Two usage modes:
    1. Standalone: BiomedCLIPIndexer(IndexConfig(...)).build_index()
    2. With ImageLibrary: await indexer.index_library(library)
    """

    EMBEDDING_DIM = 512

    def __init__(self, config: Optional[IndexConfig] = None, batch_size: int = 32):
        """
        Initialize indexer.

        Args:
            config: Optional IndexConfig for standalone mode
            batch_size: Batch size for embedding computation (used if no config)
        """
        self.config = config
        self.batch_size = config.batch_size if config else batch_size
        self.library_dir = Path(config.library_dir) if config else None
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None
    
    def _ensure_model(self):
        """Ensure model is loaded."""
        if self._model is None:
            self._model, self._preprocess, self._tokenizer, self._device = _load_model()
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Encode text into embedding vector(s).
        
        Args:
            text: Single string or list of strings
            
        Returns:
            numpy array of shape (512,) for single text or (N, 512) for list
        """
        import torch
        
        self._ensure_model()
        
        single = isinstance(text, str)
        if single:
            text = [text]
        
        # Tokenize
        tokens = self._tokenizer(text)
        tokens = tokens.to(self._device)
        
        # Encode
        with torch.no_grad():
            text_features = self._model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        embeddings = text_features.cpu().numpy()
        
        return embeddings[0] if single else embeddings
    
    def encode_image(self, image_path: Union[str, Path, List]) -> np.ndarray:
        """
        Encode image(s) into embedding vector(s).
        
        Args:
            image_path: Single path or list of paths
            
        Returns:
            numpy array of shape (512,) for single image or (N, 512) for list
        """
        import torch
        from PIL import Image
        
        self._ensure_model()
        
        single = isinstance(image_path, (str, Path))
        if single:
            image_path = [image_path]
        
        embeddings = []
        
        # Process in batches
        for i in range(0, len(image_path), self.batch_size):
            batch_paths = image_path[i:i + self.batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert("RGB")
                    img_tensor = self._preprocess(img)
                    batch_images.append(img_tensor)
                except Exception as e:
                    logger.warning(f"Could not load image {path}: {e}")
                    # Use zero vector for failed images
                    batch_images.append(torch.zeros(3, 224, 224))
            
            # Stack batch
            batch_tensor = torch.stack(batch_images).to(self._device)
            
            # Encode
            with torch.no_grad():
                image_features = self._model.encode_image(batch_tensor)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            
            embeddings.append(image_features.cpu().numpy())
        
        all_embeddings = np.vstack(embeddings)
        
        return all_embeddings[0] if single else all_embeddings
    
    def compute_similarity(
        self,
        text: str,
        image_embeddings: np.ndarray
    ) -> np.ndarray:
        """
        Compute cosine similarity between text and images.
        
        Args:
            text: Query text
            image_embeddings: Array of image embeddings (N, 512)
            
        Returns:
            Array of similarity scores (N,)
        """
        text_embedding = self.encode_text(text)
        
        # Cosine similarity
        similarities = np.dot(image_embeddings, text_embedding)
        
        return similarities
    
    async def index_library(
        self,
        library,  # ImageLibrary instance
        progress_callback=None
    ) -> int:
        """
        Compute embeddings for all images in library.
        
        Args:
            library: ImageLibrary instance
            progress_callback: Optional callback(current, total)
            
        Returns:
            Number of images indexed
        """
        from .image_library import LibraryImage
        
        # Get all images without embeddings
        cursor = await library.db.execute(
            "SELECT id, filepath FROM images WHERE embedding_index = -1"
        )
        rows = await cursor.fetchall()
        
        total = len(rows)
        logger.info(f"Indexing {total} images with BiomedCLIP...")
        
        indexed = 0
        embeddings_list = []
        
        # Process in batches
        for i in range(0, total, self.batch_size):
            batch = rows[i:i + self.batch_size]
            paths = [row[1] for row in batch]
            ids = [row[0] for row in batch]
            
            # Encode batch
            batch_embeddings = self.encode_image(paths)
            
            # Update database
            for j, (image_id, embedding) in enumerate(zip(ids, batch_embeddings)):
                embedding_index = len(library.embeddings) + len(embeddings_list)
                embeddings_list.append(embedding)
                
                await library.db.execute(
                    "UPDATE images SET embedding_index = ? WHERE id = ?",
                    (embedding_index, image_id)
                )
            
            indexed += len(batch)
            
            if progress_callback:
                progress_callback(indexed, total)
            
            logger.info(f"Indexed {indexed}/{total} images")
        
        # Append new embeddings
        if embeddings_list:
            new_embeddings = np.array(embeddings_list, dtype=np.float32)
            if library.embeddings is None or len(library.embeddings) == 0:
                library.embeddings = new_embeddings
            else:
                library.embeddings = np.vstack([library.embeddings, new_embeddings])
        
        await library.db.commit()
        await library.save_embeddings()
        
        logger.info(f"Indexing complete: {indexed} images")
        return indexed
    
    def create_query_embedding(
        self,
        expected_view: str,
        landmarks: List[str] = None,
        anatomical_region: str = None
    ) -> np.ndarray:
        """
        Create combined query embedding from visual description.
        
        Combines expected view, landmarks, and region into
        a single query for optimal matching.
        
        Args:
            expected_view: Visual description of expected view
            landmarks: List of anatomical landmarks
            anatomical_region: Region name
            
        Returns:
            Query embedding (512,)
        """
        # Build query text
        query_parts = [expected_view]
        
        if landmarks:
            query_parts.append(f"showing {', '.join(landmarks)}")
        
        if anatomical_region:
            query_parts.append(f"in {anatomical_region}")
        
        query_text = " ".join(query_parts)
        
        return self.encode_text(query_text)

    # =========================================================================
    # Standalone Indexing Mode (for scripts)
    # =========================================================================

    def discover_images(self) -> List[Dict[str, Any]]:
        """
        Discover all images in library directory from metadata files.

        Supports three metadata formats:
        1. Per-directory _metadata.json (from 01_build_library.js)
        2. Root-level _master_metadata.json
        3. Per-image {filename}.json files (from neurosurg_library acquisition)

        Returns:
            List of image metadata dicts
        """
        if not self.library_dir:
            raise ValueError("library_dir not set. Use IndexConfig.")

        images = []
        seen_paths = set()  # Avoid duplicates
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}

        # Format 1: Per-directory _metadata.json
        for root, _, files in os.walk(self.library_dir):
            if '_metadata.json' in files:
                try:
                    with open(Path(root) / '_metadata.json', 'r') as f:
                        data = json.load(f)
                    for img in data.get('images', []):
                        if isinstance(img, dict):
                            fp = Path(root) / img.get('filename', '')
                            if fp.exists() and fp.suffix.lower() in valid_extensions:
                                if str(fp) not in seen_paths:
                                    seen_paths.add(str(fp))
                                    images.append({
                                        'filepath': str(fp),
                                        'filename': img.get('filename', ''),
                                        'source': data.get('source', 'unknown'),
                                        'section': data.get('section', Path(root).name),
                                        'caption': img.get('description', '') or img.get('caption', ''),
                                        'url': img.get('url', ''),
                                    })
                except Exception as e:
                    logger.warning(f"Could not read metadata {root}: {e}")

        # Format 2: Root-level _master_metadata.json
        master_path = self.library_dir / '_master_metadata.json'
        if master_path.exists():
            try:
                with open(master_path, 'r') as f:
                    data = json.load(f)
                for img in data.get('images', []):
                    if isinstance(img, dict):
                        fp = Path(img.get('filepath', ''))
                        if not fp.is_absolute():
                            fp = self.library_dir / fp
                        if fp.exists() and fp.suffix.lower() in valid_extensions:
                            if str(fp) not in seen_paths:
                                seen_paths.add(str(fp))
                                images.append({
                                    'filepath': str(fp),
                                    'filename': img.get('filename', fp.name),
                                    'source': img.get('source', 'unknown'),
                                    'section': img.get('section', ''),
                                    'caption': img.get('description', '') or img.get('caption', ''),
                                    'url': img.get('url', ''),
                                })
            except Exception as e:
                logger.warning(f"Could not read master metadata: {e}")

        # Format 3: Per-image {filename}.json files (neurosurg_library format)
        for root, _, files in os.walk(self.library_dir):
            # Skip special directories
            if Path(root).name.startswith('_'):
                continue
            for f in files:
                # Check for per-image JSON: e.g., "image.png.json"
                if f.endswith('.json') and not f.startswith('_'):
                    # Extract image filename from JSON name
                    json_path = Path(root) / f
                    # The image filename is the JSON name minus ".json"
                    potential_image = f[:-5]  # Remove ".json"
                    if any(potential_image.lower().endswith(ext) for ext in valid_extensions):
                        image_path = Path(root) / potential_image
                        if image_path.exists() and str(image_path) not in seen_paths:
                            try:
                                with open(json_path, 'r') as jf:
                                    meta = json.load(jf)
                                seen_paths.add(str(image_path))
                                images.append({
                                    'filepath': str(image_path),
                                    'filename': meta.get('filename', potential_image),
                                    'source': meta.get('source_type', 'unknown'),
                                    'section': f"{meta.get('category', '')}/{meta.get('subcategory', '')}".strip('/'),
                                    'caption': ', '.join(meta.get('structures', [])) or ', '.join(meta.get('procedure_relevance', [])),
                                    'url': meta.get('source_url', ''),
                                    'quality_score': meta.get('quality_score', 0.5),
                                    'embedding_path': meta.get('embedding_path', ''),
                                })
                            except Exception as e:
                                logger.debug(f"Could not read per-image metadata {json_path}: {e}")

        logger.info(f"Discovered {len(images)} images")
        return images

    def build_index(self, rebuild: bool = False) -> int:
        """
        Build SQLite index and compute embeddings for all images.

        This is the standalone indexing mode used by scripts.
        Supports pre-computed embeddings from per-image .npy files.

        Args:
            rebuild: Force rebuild even if index exists

        Returns:
            Number of images indexed
        """
        from PIL import Image
        import torch
        from tqdm import tqdm

        if not self.library_dir:
            raise ValueError("library_dir not set. Use IndexConfig.")

        index_db_path = self.library_dir / "index.sqlite"
        embeddings_path = self.library_dir / "embeddings.npy"

        if not rebuild and embeddings_path.exists() and index_db_path.exists():
            logger.info("Index exists. Use rebuild=True to recreate.")
            return 0

        self.library_dir.mkdir(parents=True, exist_ok=True)

        images = self.discover_images()
        if not images:
            logger.warning("No images found to index")
            return 0

        embeddings = []
        valid_indices = []
        precomputed_count = 0
        computed_count = 0

        # Only load model if we need to compute embeddings
        model_loaded = False

        for idx, img in enumerate(tqdm(images, desc="Processing embeddings")):
            try:
                embedding = None

                # Check for pre-computed embedding
                embedding_path = img.get('embedding_path', '')
                if embedding_path and Path(embedding_path).exists():
                    try:
                        embedding = np.load(embedding_path)
                        # Normalize if not already
                        norm = np.linalg.norm(embedding)
                        if norm > 0:
                            embedding = embedding / norm
                        precomputed_count += 1
                    except Exception as e:
                        logger.debug(f"Could not load pre-computed embedding {embedding_path}: {e}")

                # Compute embedding if not pre-computed
                if embedding is None:
                    if not model_loaded:
                        self._ensure_model()
                        model_loaded = True
                    pil_img = Image.open(img['filepath']).convert('RGB')
                    tensor = self._preprocess(pil_img).unsqueeze(0).to(self._device)
                    with torch.no_grad():
                        emb = self._model.encode_image(tensor)
                        emb = emb / emb.norm(dim=-1, keepdim=True)
                    embedding = emb.cpu().numpy()
                    computed_count += 1

                embeddings.append(embedding.reshape(1, -1) if embedding.ndim == 1 else embedding)
                valid_indices.append(idx)
            except Exception as e:
                logger.debug(f"Skip {img['filepath']}: {e}")

        if not embeddings:
            logger.error("No embeddings computed")
            return 0

        # Save embeddings
        embeddings_array = np.vstack(embeddings)
        np.save(str(embeddings_path), embeddings_array)
        logger.info(f"Saved {len(embeddings_array)} embeddings to {embeddings_path}")
        if precomputed_count > 0:
            logger.info(f"  ({precomputed_count} pre-computed, {computed_count} newly computed)")

        # Build SQLite index
        if index_db_path.exists():
            os.remove(index_db_path)

        conn = sqlite3.connect(str(index_db_path))
        c = conn.cursor()
        c.execute('''CREATE TABLE images (
            id TEXT PRIMARY KEY,
            filepath TEXT,
            filename TEXT,
            source TEXT,
            section TEXT,
            caption TEXT,
            url TEXT,
            embedding_id INTEGER,
            credibility_score REAL
        )''')
        c.execute('CREATE INDEX idx_source ON images(source)')
        c.execute('CREATE INDEX idx_embedding ON images(embedding_id)')
        c.execute('CREATE INDEX idx_section ON images(section)')

        # Credibility scores by source
        cred_map = {
            'neurosurgicalatlas': 1.0,
            'rhoton_collection': 0.95,
            'rhoton': 0.95,
            'sketchfab': 0.90,
            'pmc': 0.85,
            'pubmed': 0.85,
            'radiopaedia': 0.85,
            'cureus': 0.80,
            'google': 0.60,
            'bing': 0.55,
            'web': 0.50,
            'unknown': 0.50,
        }

        for emb_idx, img_idx in enumerate(valid_indices):
            img = images[img_idx]
            source = img.get('source', 'unknown').lower()
            # Use per-image quality_score if available, otherwise use credibility map
            quality = img.get('quality_score')
            if quality is None:
                quality = cred_map.get(source, 0.5)
            c.execute(
                'INSERT INTO images VALUES (?,?,?,?,?,?,?,?,?)',
                (
                    str(uuid.uuid4()),
                    img['filepath'],
                    img['filename'],
                    source,
                    img['section'],
                    img['caption'],
                    img['url'],
                    emb_idx,
                    quality
                )
            )

        conn.commit()
        conn.close()

        logger.info(f"Index complete: {len(valid_indices)} images in {index_db_path}")
        return len(valid_indices)


# =============================================================================
# Image Library Searcher (for querying indexed library)
# =============================================================================

class ImageLibrarySearcher:
    """
    Search pre-indexed image library using BiomedCLIP embeddings.

    Usage:
        searcher = ImageLibrarySearcher("./image_library")
        searcher.load()
        results = searcher.search_by_text("sylvian fissure dissection")
    """

    def __init__(self, library_dir: str = "./image_library"):
        self.library_dir = Path(library_dir)
        self.index_db_path = self.library_dir / "index.sqlite"
        self.embeddings_path = self.library_dir / "embeddings.npy"
        self.embeddings: Optional[np.ndarray] = None
        self._indexer: Optional[BiomedCLIPIndexer] = None

    def load(self):
        """Load embeddings from disk."""
        if not self.embeddings_path.exists():
            raise FileNotFoundError(f"Embeddings not found: {self.embeddings_path}")
        if not self.index_db_path.exists():
            raise FileNotFoundError(f"Index not found: {self.index_db_path}")

        self.embeddings = np.load(str(self.embeddings_path))
        logger.info(f"Loaded {len(self.embeddings)} embeddings from {self.embeddings_path}")

    def search_by_text(
        self,
        query: str,
        top_k: int = 10,
        source_filter: Optional[List[str]] = None,
        min_credibility: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Search for images matching text query.

        Args:
            query: Natural language query
            top_k: Maximum results to return
            source_filter: Only include these sources (e.g., ["pmc", "rhoton"])
            min_credibility: Minimum credibility score

        Returns:
            List of matching images with similarity scores
        """
        if self.embeddings is None:
            self.load()

        # Lazy-load indexer for text encoding
        if self._indexer is None:
            self._indexer = BiomedCLIPIndexer(IndexConfig(library_dir=str(self.library_dir)))

        # Encode query
        query_emb = self._indexer.encode_text(query)

        # Compute similarities
        sims = np.dot(self.embeddings, query_emb)
        top_indices = np.argsort(sims)[::-1][:top_k * 3]  # Get extra for filtering

        # Query database
        conn = sqlite3.connect(str(self.index_db_path))
        conn.row_factory = sqlite3.Row
        results = []

        for idx in top_indices:
            if len(results) >= top_k:
                break

            row = conn.execute(
                'SELECT * FROM images WHERE embedding_id = ?',
                (int(idx),)
            ).fetchone()

            if row:
                if source_filter and row['source'] not in source_filter:
                    continue
                if row['credibility_score'] < min_credibility:
                    continue

                results.append({
                    **dict(row),
                    'similarity': float(sims[idx])
                })

        conn.close()
        return results


# Global singleton for efficiency
_indexer_instance = None


def get_indexer() -> BiomedCLIPIndexer:
    """Get global indexer instance."""
    global _indexer_instance
    if _indexer_instance is None:
        _indexer_instance = BiomedCLIPIndexer()
    return _indexer_instance

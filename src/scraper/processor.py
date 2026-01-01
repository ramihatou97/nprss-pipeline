"""
Image Processor for Phase 2

Post-download processing including:
- Perceptual hash computation for deduplication
- BiomedCLIP embedding generation for Phase 3 matching
- Quality scoring
- Image validation and normalization
"""

import asyncio
import logging
import hashlib
import io
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# Lazy Imports (heavy dependencies)
# =============================================================================

_pil_image = None
_imagehash = None
_torch = None
_open_clip = None
_biomedclip_model = None
_biomedclip_preprocess = None


def _get_pil():
    """Lazy import PIL."""
    global _pil_image
    if _pil_image is None:
        from PIL import Image
        _pil_image = Image
    return _pil_image


def _get_imagehash():
    """Lazy import imagehash."""
    global _imagehash
    if _imagehash is None:
        try:
            import imagehash
            _imagehash = imagehash
        except ImportError:
            logger.warning("imagehash not installed, perceptual hashing disabled")
            _imagehash = False
    return _imagehash


def _get_torch():
    """Lazy import torch."""
    global _torch
    if _torch is None:
        try:
            import torch
            _torch = torch
        except ImportError:
            logger.warning("torch not installed, embeddings disabled")
            _torch = False
    return _torch


def _load_biomedclip():
    """
    Load BiomedCLIP model (cached).

    Returns:
        Tuple of (model, preprocess, tokenizer) or (None, None, None)
    """
    global _biomedclip_model, _biomedclip_preprocess

    if _biomedclip_model is not None:
        return _biomedclip_model, _biomedclip_preprocess

    torch = _get_torch()
    if torch is False:
        return None, None

    try:
        import open_clip

        # BiomedCLIP model from Microsoft
        model, _, preprocess = open_clip.create_model_and_transforms(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
        )

        # Move to GPU if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()

        _biomedclip_model = model
        _biomedclip_preprocess = preprocess

        logger.info(f"BiomedCLIP loaded on {device}")
        return model, preprocess

    except Exception as e:
        logger.error(f"Failed to load BiomedCLIP: {e}")
        return None, None


# =============================================================================
# CLIP-based Image Type Classification
# =============================================================================

# Labels for classifying image types
_MEDICAL_PHOTO_LABELS = [
    "real photograph of open surgery with blood and tissue",
    "intraoperative surgical field with retractors and instruments",
    "CT scan or MRI showing brain anatomy in grayscale",
    "anatomical cadaver dissection photograph",
    "surgical photograph showing exposed bone and dura",
    "medical imaging scan with patient anatomy visible",
    "neurosurgery craniotomy with brain visible",
    "endoscopic or microscopic surgical view",
    "photograph of surgical instruments on blue sterile drape",
    "real metal surgical tools craniotomy equipment photo",
]

_JUNK_IMAGE_LABELS = [
    "text document page with paragraphs of words",
    "data table spreadsheet with rows and columns of numbers",
    "flowchart diagram with boxes arrows and connecting lines",
    "bar graph or pie chart showing statistics data",
    "person headshot portrait photograph of face",
    "colorful cartoon illustration graphical abstract",
    "scientific infographic with icons and text labels",
    "schematic drawing diagram not a photograph",
    "vector graphics illustration with flat colors",
    "author photo or profile picture",
    "medical infographic with brain illustration and icons in circles",
    "cartoon drawing of surgical equipment and brain anatomy",
    "clean white background with medical icons arranged in circle",
]

_cached_label_embeddings = None


def classify_image_type(image_path: Path, threshold: float = -0.04) -> Tuple[bool, float, str]:
    """
    Classify whether an image is a medical photograph or junk (text/diagram/chart).

    Uses BiomedCLIP to compare image against medical vs junk labels.

    Args:
        image_path: Path to image file
        threshold: Minimum difference to consider as medical (default 0.1)

    Returns:
        Tuple of (is_medical: bool, confidence: float, reason: str)
    """
    global _cached_label_embeddings

    model, preprocess = _load_biomedclip()
    if model is None:
        return True, 0.0, "CLIP unavailable"

    torch = _get_torch()
    if torch is False:
        return True, 0.0, "torch unavailable"

    try:
        import open_clip

        device = next(model.parameters()).device
        Image = _get_pil()

        # Load and preprocess image
        img = Image.open(image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device)

        # Compute label embeddings (cached)
        if _cached_label_embeddings is None:
            tokenizer = open_clip.get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')

            all_labels = _MEDICAL_PHOTO_LABELS + _JUNK_IMAGE_LABELS
            text_tokens = tokenizer(all_labels).to(device)

            with torch.no_grad():
                text_features = model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            _cached_label_embeddings = text_features

        # Compute image embedding
        with torch.no_grad():
            img_features = model.encode_image(img_tensor)
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)

        # Compute similarities
        similarities = (img_features @ _cached_label_embeddings.T).squeeze(0).cpu().numpy()

        # Average scores for medical vs junk
        n_medical = len(_MEDICAL_PHOTO_LABELS)
        medical_score = float(similarities[:n_medical].mean())
        junk_score = float(similarities[n_medical:].mean())

        # Decision
        diff = medical_score - junk_score
        is_medical = diff > -threshold  # Allow slight negative (junk slightly higher)

        if is_medical:
            reason = f"medical={medical_score:.2f} > junk={junk_score:.2f}"
        else:
            # Find which junk label scored highest
            junk_idx = int(similarities[n_medical:].argmax())
            reason = f"junk={junk_score:.2f} > medical={medical_score:.2f} ({_JUNK_IMAGE_LABELS[junk_idx]})"

        return is_medical, diff, reason

    except Exception as e:
        logger.debug(f"Image classification failed: {e}")
        return True, 0.0, f"error: {e}"


# =============================================================================
# Processing Result
# =============================================================================

@dataclass
class ProcessedImage:
    """
    Result of processing a downloaded image.

    Attributes:
        success: Whether processing succeeded
        image_path: Path to processed image
        original_size: Original dimensions (width, height)
        processed_size: Final dimensions after processing
        file_size: Size in bytes
        format: Image format (jpeg, png, etc.)
        phash: Perceptual hash string (16 chars)
        embedding: BiomedCLIP embedding (512-dim numpy array)
        embedding_path: Path to saved embedding file
        quality_score: Computed quality score (0-1)
        error: Error message if processing failed
    """
    success: bool
    image_path: Optional[Path] = None
    original_size: Optional[Tuple[int, int]] = None
    processed_size: Optional[Tuple[int, int]] = None
    file_size: int = 0
    format: str = ""
    phash: Optional[str] = None
    embedding: Optional[np.ndarray] = None
    embedding_path: Optional[Path] = None
    quality_score: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "image_path": str(self.image_path) if self.image_path else None,
            "original_size": self.original_size,
            "processed_size": self.processed_size,
            "file_size": self.file_size,
            "format": self.format,
            "phash": self.phash,
            "embedding_path": str(self.embedding_path) if self.embedding_path else None,
            "quality_score": self.quality_score,
            "error": self.error
        }


# =============================================================================
# Image Processor
# =============================================================================

@dataclass
class ProcessorConfig:
    """
    Configuration for image processor.

    Attributes:
        compute_phash: Whether to compute perceptual hash
        compute_embedding: Whether to compute BiomedCLIP embedding
        min_width: Minimum acceptable width
        min_height: Minimum acceptable height
        max_width: Maximum width (resize if larger)
        max_height: Maximum height (resize if larger)
        jpeg_quality: JPEG compression quality for resized images
        embedding_dim: Expected embedding dimension
        embeddings_dir: Directory to store embeddings
    """
    compute_phash: bool = True
    compute_embedding: bool = True
    min_width: int = 400
    min_height: int = 300
    max_width: int = 2048
    max_height: int = 2048
    jpeg_quality: int = 90
    embedding_dim: int = 512
    embeddings_dir: Optional[Path] = None


class ImageProcessor:
    """
    Process downloaded images for the neurosurgical library.

    Features:
    - Image validation and size filtering
    - Perceptual hash computation for deduplication
    - BiomedCLIP embedding generation for Phase 3 matching
    - Quality score computation
    - Optional resizing for storage efficiency

    Usage:
        processor = ImageProcessor()
        result = await processor.process(image_path)

        if result.success:
            print(f"pHash: {result.phash}")
            print(f"Quality: {result.quality_score}")
            # Embedding available at result.embedding_path
    """

    def __init__(self, config: Optional[ProcessorConfig] = None):
        """
        Initialize processor.

        Args:
            config: Processing configuration
        """
        self.config = config or ProcessorConfig()
        self._model_loaded = False
        self._device = "cpu"

    async def process(
        self,
        image_path: Path,
        source_type: str = "unknown",
        search_rank: int = 0,
        has_caption: bool = False
    ) -> ProcessedImage:
        """
        Process a single image.

        Args:
            image_path: Path to image file
            source_type: Source type for quality scoring
            search_rank: Search result rank for quality scoring
            has_caption: Whether image has caption

        Returns:
            ProcessedImage with results
        """
        try:
            Image = _get_pil()

            # Load image
            img = Image.open(image_path)

            # Get original size
            original_size = img.size

            # Validate size
            if original_size[0] < self.config.min_width or original_size[1] < self.config.min_height:
                return ProcessedImage(
                    success=False,
                    error=f"Image too small: {original_size}"
                )

            # Convert to RGB if needed
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")

            # Resize if too large
            processed_size = original_size
            if original_size[0] > self.config.max_width or original_size[1] > self.config.max_height:
                img.thumbnail(
                    (self.config.max_width, self.config.max_height),
                    Image.Resampling.LANCZOS
                )
                processed_size = img.size

                # Save resized version
                img.save(image_path, quality=self.config.jpeg_quality, optimize=True)

            # Get file info
            file_size = image_path.stat().st_size
            img_format = image_path.suffix.lower().strip(".")

            # Compute perceptual hash
            phash = None
            if self.config.compute_phash:
                phash = await self._compute_phash(img)

            # Compute embedding
            embedding = None
            embedding_path = None
            if self.config.compute_embedding:
                embedding = await self._compute_embedding(img)

                if embedding is not None and self.config.embeddings_dir:
                    embedding_path = await self._save_embedding(
                        embedding,
                        image_path.stem
                    )

            # Compute quality score
            quality_score = self._compute_quality_score(
                resolution=processed_size,
                source_type=source_type,
                search_rank=search_rank,
                has_caption=has_caption
            )

            return ProcessedImage(
                success=True,
                image_path=image_path,
                original_size=original_size,
                processed_size=processed_size,
                file_size=file_size,
                format=img_format,
                phash=phash,
                embedding=embedding,
                embedding_path=embedding_path,
                quality_score=quality_score
            )

        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return ProcessedImage(
                success=False,
                error=str(e)
            )

    async def process_batch(
        self,
        image_paths: List[Path],
        source_type: str = "unknown",
        on_progress: Optional[callable] = None
    ) -> List[ProcessedImage]:
        """
        Process multiple images.

        Args:
            image_paths: List of image paths
            source_type: Source type for all images
            on_progress: Progress callback

        Returns:
            List of ProcessedImage results
        """
        results = []

        for i, path in enumerate(image_paths):
            if on_progress:
                on_progress(f"Processing {i+1}/{len(image_paths)}: {path.name}")

            result = await self.process(
                path,
                source_type=source_type,
                search_rank=i
            )
            results.append(result)

        return results

    async def _compute_phash(self, img) -> Optional[str]:
        """
        Compute perceptual hash for deduplication.

        Args:
            img: PIL Image

        Returns:
            16-character hex hash string or None
        """
        imagehash = _get_imagehash()
        if imagehash is False:
            return None

        try:
            # Use difference hash (dHash) - good for near-duplicate detection
            hash_value = imagehash.dhash(img, hash_size=8)
            return str(hash_value)
        except Exception as e:
            logger.debug(f"pHash computation failed: {e}")
            return None

    async def _compute_embedding(self, img) -> Optional[np.ndarray]:
        """
        Compute BiomedCLIP embedding for image.

        Args:
            img: PIL Image

        Returns:
            512-dimensional numpy array or None
        """
        torch = _get_torch()
        if torch is False:
            return None

        model, preprocess = _load_biomedclip()
        if model is None:
            return None

        try:
            # Determine device
            device = next(model.parameters()).device

            # Preprocess image
            image_input = preprocess(img).unsqueeze(0).to(device)

            # Compute embedding
            with torch.no_grad():
                image_features = model.encode_image(image_input)

                # Normalize
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

            # Convert to numpy
            embedding = image_features.cpu().numpy().flatten()

            return embedding

        except Exception as e:
            logger.error(f"Embedding computation failed: {e}")
            return None

    async def _save_embedding(
        self,
        embedding: np.ndarray,
        name: str
    ) -> Optional[Path]:
        """
        Save embedding to file.

        Args:
            embedding: Numpy array
            name: Base name for file

        Returns:
            Path to saved file or None
        """
        if self.config.embeddings_dir is None:
            return None

        try:
            self.config.embeddings_dir.mkdir(parents=True, exist_ok=True)
            embedding_path = self.config.embeddings_dir / f"{name}.npy"
            np.save(embedding_path, embedding)
            return embedding_path

        except Exception as e:
            logger.error(f"Failed to save embedding: {e}")
            return None

    def _compute_quality_score(
        self,
        resolution: Tuple[int, int],
        source_type: str,
        search_rank: int,
        has_caption: bool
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
            "unknown": 0.1
        }
        source_score = source_scores.get(source_type, 0.1)

        # Rank score (0-0.2)
        # Top 3 results get full score, decays after
        rank_score = max(0, 0.2 - (search_rank * 0.02))

        # Caption bonus (0-0.1)
        caption_score = 0.1 if has_caption else 0.0

        return min(resolution_score + source_score + rank_score + caption_score, 1.0)


# =============================================================================
# Deduplication
# =============================================================================

class DuplicateDetector:
    """
    Detect near-duplicate images using perceptual hashing.

    Uses hamming distance between hashes to find similar images.

    Usage:
        detector = DuplicateDetector(threshold=8)

        for image in images:
            if detector.is_duplicate(image.phash):
                print("Duplicate found!")
            else:
                detector.add(image.phash, image.id)
    """

    def __init__(self, threshold: int = 8):
        """
        Initialize detector.

        Args:
            threshold: Maximum hamming distance for duplicates (0-64)
        """
        self.threshold = threshold
        self._hashes: Dict[str, str] = {}  # phash -> image_id

    def add(self, phash: str, image_id: str) -> None:
        """
        Add a hash to the index.

        Args:
            phash: Perceptual hash string
            image_id: Image identifier
        """
        if phash:
            self._hashes[phash] = image_id

    def is_duplicate(self, phash: str) -> bool:
        """
        Check if hash matches any existing hash.

        Args:
            phash: Hash to check

        Returns:
            True if near-duplicate found
        """
        if not phash:
            return False

        for existing_hash in self._hashes:
            distance = self._hamming_distance(phash, existing_hash)
            if distance <= self.threshold:
                return True

        return False

    def find_duplicates(self, phash: str) -> List[str]:
        """
        Find all duplicate image IDs.

        Args:
            phash: Hash to check

        Returns:
            List of matching image IDs
        """
        if not phash:
            return []

        duplicates = []
        for existing_hash, image_id in self._hashes.items():
            distance = self._hamming_distance(phash, existing_hash)
            if distance <= self.threshold:
                duplicates.append(image_id)

        return duplicates

    def _hamming_distance(self, hash1: str, hash2: str) -> int:
        """
        Compute hamming distance between two hex hash strings.

        Args:
            hash1: First hash
            hash2: Second hash

        Returns:
            Number of differing bits
        """
        try:
            int1 = int(hash1, 16)
            int2 = int(hash2, 16)
            xor = int1 ^ int2
            return bin(xor).count("1")
        except ValueError:
            return 64  # Max distance if invalid


# =============================================================================
# Convenience Functions
# =============================================================================

async def process_image(
    image_path: Path,
    source_type: str = "unknown",
    compute_embedding: bool = True
) -> ProcessedImage:
    """
    Convenience function to process a single image.

    Args:
        image_path: Path to image
        source_type: Source type for quality scoring
        compute_embedding: Whether to compute BiomedCLIP embedding

    Returns:
        ProcessedImage result
    """
    config = ProcessorConfig(compute_embedding=compute_embedding)
    processor = ImageProcessor(config)
    return await processor.process(image_path, source_type=source_type)


async def compute_embedding(image_path: Path) -> Optional[np.ndarray]:
    """
    Convenience function to compute embedding only.

    Args:
        image_path: Path to image

    Returns:
        512-dim numpy array or None
    """
    config = ProcessorConfig(
        compute_phash=False,
        compute_embedding=True
    )
    processor = ImageProcessor(config)
    result = await processor.process(image_path)
    return result.embedding if result.success else None


def compute_phash(image_path: Path) -> Optional[str]:
    """
    Convenience function to compute perceptual hash.

    Args:
        image_path: Path to image

    Returns:
        Hash string or None
    """
    imagehash = _get_imagehash()
    if imagehash is False:
        return None

    Image = _get_pil()

    try:
        img = Image.open(image_path)
        return str(imagehash.dhash(img, hash_size=8))
    except Exception as e:
        logger.error(f"Failed to compute phash: {e}")
        return None

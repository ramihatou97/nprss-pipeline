"""
Neurosurgical Image Library Manager

Manages the organized storage of medical images with:
- Hierarchical anatomical categorization
- Metadata tracking
- Embedding storage
- SQLite index integration
"""

import logging
import shutil
import json
import uuid
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlparse

from .metadata import ImageMetadata, SearchTask, ImageCandidate
from .processor import ProcessedImage

logger = logging.getLogger(__name__)


# =============================================================================
# Neurosurgical Taxonomy
# =============================================================================

NEUROSURG_TAXONOMY = {
    "anatomy": {
        "cranial": [
            "skull_base",
            "cerebrovascular",
            "cranial_nerves",
            "ventricular",
            "meninges",
            "brainstem",
            "cerebellum",
            "pituitary",
            "pineal",
            "temporal",
            "frontal",
            "parietal",
            "occipital"
        ],
        "spine": [
            "cervical",
            "thoracic",
            "lumbar",
            "sacral",
            "disc",
            "vertebral",
            "spinal_cord",
            "nerve_roots",
            "ligaments"
        ],
        "peripheral_nerve": [
            "brachial_plexus",
            "lumbosacral_plexus",
            "median_nerve",
            "ulnar_nerve",
            "radial_nerve",
            "sciatic_nerve",
            "facial_nerve"
        ]
    },
    "pathology": {
        "neoplastic": [
            "glioma",
            "meningioma",
            "schwannoma",
            "metastasis",
            "pituitary_adenoma",
            "craniopharyngioma",
            "ependymoma",
            "medulloblastoma"
        ],
        "vascular": [
            "aneurysm",
            "avm",
            "cavernoma",
            "stroke",
            "hemorrhage",
            "dural_fistula"
        ],
        "degenerative": [
            "disc_herniation",
            "stenosis",
            "spondylolisthesis",
            "spondylosis"
        ],
        "traumatic": [
            "fracture",
            "contusion",
            "epidural_hematoma",
            "subdural_hematoma",
            "diffuse_axonal"
        ],
        "infectious": [
            "abscess",
            "empyema",
            "discitis",
            "osteomyelitis"
        ],
        "congenital": [
            "chiari",
            "syringomyelia",
            "tethered_cord",
            "encephalocele"
        ]
    },
    "surgical": {
        "approaches": [
            "pterional",
            "subfrontal",
            "subtemporal",
            "retrosigmoid",
            "transpetrosal",
            "transsphenoidal",
            "posterior_fossa",
            "anterior_cervical",
            "posterior_cervical",
            "lateral_lumbar",
            "posterior_lumbar"
        ],
        "exposures": [
            "craniotomy",
            "craniectomy",
            "laminectomy",
            "laminoplasty",
            "corpectomy",
            "discectomy"
        ],
        "instruments": [
            "microscope",
            "endoscope",
            "retractors",
            "drills",
            "rongeurs",
            "curettes",
            "dissectors",
            "clips",
            "implants",
            "navigation"
        ],
        "intraoperative": [
            "positioning",
            "draping",
            "incision",
            "dissection",
            "hemostasis",
            "closure",
            "monitoring"
        ]
    },
    "imaging": {
        "ct": [
            "non_contrast",
            "contrast",
            "angiography",
            "perfusion",
            "bone_window"
        ],
        "mri": [
            "t1",
            "t2",
            "flair",
            "diffusion",
            "perfusion",
            "spectroscopy",
            "tractography"
        ],
        "angiography": [
            "dsa",
            "cta",
            "mra",
            "venography"
        ],
        "other": [
            "xray",
            "ultrasound",
            "pet",
            "fluoroscopy"
        ]
    }
}


# =============================================================================
# Library Configuration
# =============================================================================

@dataclass
class LibraryConfig:
    """
    Configuration for neurosurgical library.

    Attributes:
        base_path: Root directory for library
        create_sidecars: Create JSON metadata sidecars
        store_embeddings: Store embeddings in _embeddings/
        organize_by_source: Add source type to path
        max_filename_length: Maximum filename length
    """
    base_path: Path = field(default_factory=lambda: Path.home() / "neurosurg_library")
    create_sidecars: bool = True
    store_embeddings: bool = True
    organize_by_source: bool = False
    max_filename_length: int = 100


# =============================================================================
# Library Manager
# =============================================================================

class NeurosurgicalLibrary:
    """
    Manages the neurosurgical image library.

    Directory Structure:
        ~/neurosurg_library/
        ├── anatomy/
        │   ├── cranial/
        │   │   ├── skull_base/
        │   │   ├── cerebrovascular/
        │   │   └── ...
        │   ├── spine/
        │   │   ├── cervical/
        │   │   └── ...
        │   └── peripheral_nerve/
        ├── pathology/
        │   ├── neoplastic/
        │   ├── vascular/
        │   └── ...
        ├── surgical/
        │   ├── approaches/
        │   ├── instruments/
        │   └── ...
        ├── imaging/
        │   ├── ct/
        │   ├── mri/
        │   └── ...
        ├── _uncategorized/
        ├── _index/
        │   └── metadata.sqlite
        └── _embeddings/
            └── {hash}.npy

    Usage:
        library = NeurosurgicalLibrary()
        metadata = await library.store(
            image_path=downloaded_path,
            task=search_task,
            candidate=image_candidate,
            processed=processed_result
        )
    """

    def __init__(self, config: Optional[LibraryConfig] = None):
        """
        Initialize library manager.

        Args:
            config: Library configuration
        """
        self.config = config or LibraryConfig()
        self._ensure_structure()

    @property
    def base_path(self) -> Path:
        return self.config.base_path

    @property
    def index_path(self) -> Path:
        return self.config.base_path / "_index" / "metadata.sqlite"

    @property
    def embeddings_path(self) -> Path:
        return self.config.base_path / "_embeddings"

    def _ensure_structure(self) -> None:
        """Create library directory structure."""
        # Create base directories
        self.config.base_path.mkdir(parents=True, exist_ok=True)
        (self.config.base_path / "_uncategorized").mkdir(exist_ok=True)
        (self.config.base_path / "_index").mkdir(exist_ok=True)
        (self.config.base_path / "_embeddings").mkdir(exist_ok=True)

        # Create taxonomy directories
        for category, subcategories in NEUROSURG_TAXONOMY.items():
            category_path = self.config.base_path / category
            category_path.mkdir(exist_ok=True)

            for subcat, items in subcategories.items():
                subcat_path = category_path / subcat
                subcat_path.mkdir(exist_ok=True)

                for item in items:
                    (subcat_path / item).mkdir(exist_ok=True)

        logger.info(f"Library structure ready at {self.config.base_path}")

    async def store(
        self,
        image_path: Path,
        task: SearchTask,
        candidate: ImageCandidate,
        processed: ProcessedImage
    ) -> ImageMetadata:
        """
        Store an image in the library with full metadata.

        Args:
            image_path: Path to downloaded image
            task: Original search task
            candidate: Image candidate info
            processed: Processing result with phash/embedding

        Returns:
            ImageMetadata object with library location
        """
        # Determine category path
        category_path = self._categorize(task, candidate)

        # Generate unique filename
        filename = self._generate_filename(
            task=task,
            candidate=candidate,
            original_path=image_path
        )

        # Final destination
        dest_path = category_path / filename

        # Copy image to library
        shutil.copy2(image_path, dest_path)

        # Store embedding if available
        embedding_path = None
        if processed.embedding is not None and self.config.store_embeddings:
            embedding_path = await self._store_embedding(
                embedding=processed.embedding,
                image_id=dest_path.stem
            )

        # Extract domain from URL
        source_domain = ""
        try:
            parsed = urlparse(candidate.source_url)
            source_domain = parsed.netloc
        except Exception:
            pass

        # Create metadata
        metadata = ImageMetadata(
            id=str(uuid.uuid4()),
            filename=filename,
            local_path=str(dest_path),
            source_url=candidate.url,
            source_page_url=candidate.source_url,
            source_type=candidate.source_type,
            source_domain=source_domain,
            category=category_path.parent.name,
            subcategory=category_path.name,
            structures=task.structures,
            procedure_relevance=[task.step_name] if task.step_name else [],
            resolution=processed.processed_size or (0, 0),
            file_size=processed.file_size,
            format=processed.format,
            quality_score=processed.quality_score,
            phash=processed.phash,
            license=candidate.license or "unknown",
            attribution=candidate.attribution or "",
            query_id=task.query_id,
            task_id=task.id,
            search_rank=candidate.search_rank,
            embedding_path=str(embedding_path) if embedding_path else None,
            embedding_computed=processed.embedding is not None,
            downloaded_at=datetime.now().isoformat(),
            indexed_at=datetime.now().isoformat()
        )

        # Create sidecar JSON
        if self.config.create_sidecars:
            sidecar_path = dest_path.with_suffix(dest_path.suffix + ".json")
            with open(sidecar_path, "w") as f:
                json.dump(metadata.to_dict(), f, indent=2)

        logger.debug(f"Stored: {filename} -> {category_path.relative_to(self.config.base_path)}")

        return metadata

    async def store_batch(
        self,
        items: List[Tuple[Path, SearchTask, ImageCandidate, ProcessedImage]],
        on_progress: Optional[callable] = None
    ) -> List[ImageMetadata]:
        """
        Store multiple images.

        Args:
            items: List of (image_path, task, candidate, processed) tuples
            on_progress: Progress callback

        Returns:
            List of ImageMetadata objects
        """
        results = []

        for i, (image_path, task, candidate, processed) in enumerate(items):
            if on_progress:
                on_progress(f"Storing {i+1}/{len(items)}")

            try:
                metadata = await self.store(image_path, task, candidate, processed)
                results.append(metadata)
            except Exception as e:
                logger.error(f"Failed to store {image_path}: {e}")

        return results

    def _categorize(
        self,
        task: SearchTask,
        candidate: ImageCandidate
    ) -> Path:
        """
        Determine appropriate category path for an image.

        Args:
            task: Search task with structures and view type
            candidate: Image candidate

        Returns:
            Path to category directory
        """
        # Default to uncategorized
        category = "_uncategorized"
        subcategory = ""
        specific = ""

        # Analyze structures and view type
        structures_text = " ".join(task.structures).lower()
        view_type = task.view_type.lower()
        step_name = task.step_name.lower() if task.step_name else ""

        # Try to categorize based on content
        for cat, subcats in NEUROSURG_TAXONOMY.items():
            for subcat, items in subcats.items():
                for item in items:
                    # Check if any item matches structures or step name
                    item_lower = item.lower().replace("_", " ")
                    if item_lower in structures_text or item_lower in step_name:
                        category = cat
                        subcategory = subcat
                        specific = item
                        break
                if specific:
                    break
            if specific:
                break

        # Fallback categorization based on view type
        if not specific:
            if "instrument" in view_type or "instrument" in step_name:
                category = "surgical"
                subcategory = "instruments"
            elif "anatomy" in view_type or "diagram" in view_type:
                category = "anatomy"
                subcategory = "cranial"  # Default
            elif "surgical" in view_type or "intraop" in view_type:
                category = "surgical"
                subcategory = "intraoperative"
            elif any(img_type in step_name for img_type in ["ct", "mri", "xray"]):
                category = "imaging"
                if "ct" in step_name:
                    subcategory = "ct"
                elif "mri" in step_name:
                    subcategory = "mri"
                else:
                    subcategory = "other"

        # Build path
        if category == "_uncategorized":
            return self.config.base_path / "_uncategorized"
        elif specific:
            return self.config.base_path / category / subcategory / specific
        elif subcategory:
            return self.config.base_path / category / subcategory
        else:
            return self.config.base_path / category

    def _generate_filename(
        self,
        task: SearchTask,
        candidate: ImageCandidate,
        original_path: Path
    ) -> str:
        """
        Generate unique, descriptive filename.

        Format: {step_id}_{source}_{hash}_{rank}.{ext}

        Args:
            task: Search task
            candidate: Image candidate
            original_path: Original file path

        Returns:
            Filename string
        """
        # Get extension
        ext = original_path.suffix.lower()
        if not ext or ext not in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
            ext = ".jpg"

        # Build name parts
        parts = []

        # Step ID
        if task.step_id:
            parts.append(task.step_id.replace(".", "_"))

        # Source
        parts.append(candidate.source_type[:3])

        # Short hash of URL for uniqueness
        url_hash = str(hash(candidate.url))[-6:]
        parts.append(url_hash)

        # Rank
        parts.append(f"r{candidate.search_rank}")

        # Combine
        filename = "_".join(parts) + ext

        # Truncate if too long
        if len(filename) > self.config.max_filename_length:
            filename = filename[:self.config.max_filename_length - len(ext)] + ext

        return filename

    async def _store_embedding(
        self,
        embedding,
        image_id: str
    ) -> Optional[Path]:
        """
        Store embedding to _embeddings directory.

        Args:
            embedding: Numpy array
            image_id: Image identifier for filename

        Returns:
            Path to saved embedding
        """
        try:
            import numpy as np

            embedding_path = self.embeddings_path / f"{image_id}.npy"
            np.save(embedding_path, embedding)
            return embedding_path

        except Exception as e:
            logger.error(f"Failed to store embedding: {e}")
            return None

    def get_stats(self) -> Dict[str, Any]:
        """
        Get library statistics.

        Returns:
            Dict with counts per category
        """
        stats = {
            "total_images": 0,
            "by_category": {},
            "by_format": {},
            "embeddings_count": 0,
            "library_size_mb": 0.0
        }

        # Count images by category
        for category_path in self.config.base_path.iterdir():
            if category_path.name.startswith("_"):
                continue

            if not category_path.is_dir():
                continue

            category_count = 0
            for img_file in category_path.rglob("*"):
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp", ".gif"]:
                    category_count += 1
                    stats["total_images"] += 1

                    # Count by format
                    fmt = img_file.suffix.lower().strip(".")
                    stats["by_format"][fmt] = stats["by_format"].get(fmt, 0) + 1

            stats["by_category"][category_path.name] = category_count

        # Count uncategorized
        uncategorized = self.config.base_path / "_uncategorized"
        if uncategorized.exists():
            count = len(list(uncategorized.glob("*.*")))
            stats["by_category"]["_uncategorized"] = count

        # Count embeddings
        if self.embeddings_path.exists():
            stats["embeddings_count"] = len(list(self.embeddings_path.glob("*.npy")))

        # Calculate size
        total_size = sum(
            f.stat().st_size
            for f in self.config.base_path.rglob("*")
            if f.is_file()
        )
        stats["library_size_mb"] = round(total_size / (1024 * 1024), 2)

        return stats

    def find_by_structures(
        self,
        structures: List[str],
        limit: int = 10
    ) -> List[Path]:
        """
        Find images matching given structures.

        Simple filename/path-based search.
        For advanced search, use the SQLite index.

        Args:
            structures: Anatomical structures to find
            limit: Maximum results

        Returns:
            List of image paths
        """
        results = []
        structures_lower = [s.lower().replace(" ", "_") for s in structures]

        for img_path in self.config.base_path.rglob("*"):
            if not img_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
                continue

            path_str = str(img_path).lower()
            if any(s in path_str for s in structures_lower):
                results.append(img_path)
                if len(results) >= limit:
                    break

        return results


# =============================================================================
# Convenience Functions
# =============================================================================

def get_default_library() -> NeurosurgicalLibrary:
    """Get library instance with default configuration."""
    return NeurosurgicalLibrary()


def categorize_structures(structures: List[str]) -> Tuple[str, str]:
    """
    Determine category and subcategory for given structures.

    Args:
        structures: List of anatomical structures

    Returns:
        Tuple of (category, subcategory)
    """
    structures_text = " ".join(structures).lower()

    for cat, subcats in NEUROSURG_TAXONOMY.items():
        for subcat, items in subcats.items():
            for item in items:
                if item.replace("_", " ") in structures_text:
                    return cat, subcat

    return "_uncategorized", ""

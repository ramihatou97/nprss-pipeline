"""
OpenStax Anatomy Source

Scrapes diagrams from OpenStax Anatomy & Physiology textbooks.
Uses keyword mapping to target specific chapters.

OpenStax content is CC-BY 4.0 licensed (free to use with attribution).
"""

import aiohttp
import logging
from typing import List, Dict, Set
from bs4 import BeautifulSoup

from .base import ImageSource, SourceConfig
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


class OpenStaxSource(ImageSource):
    """
    Image source for OpenStax Anatomy & Physiology textbook.

    Excellent for:
    - High-quality anatomical diagrams
    - System-level anatomy illustrations
    - Educational medical imagery
    - CC-BY 4.0 licensed content

    Uses keyword-to-chapter mapping for efficient targeting.
    """

    BASE_URL = "https://openstax.org"
    BOOK_SLUG = "anatomy-and-physiology-2e"

    # Map keywords to relevant chapter numbers
    KEYWORD_CHAPTERS: Dict[str, List[int]] = {
        # Nervous system
        "nervous": [12, 13, 14, 15, 16],
        "brain": [12, 13, 16],
        "cerebr": [13],
        "neural": [12, 13],
        "neuron": [12],

        # Spine/vertebral
        "spine": [7, 13],
        "spinal": [7, 13, 14],
        "vertebr": [7],

        # Skeletal
        "bone": [6, 7, 8],
        "skeletal": [6, 7, 8, 9],
        "skull": [7],
        "cranial": [7],
        "craniotomy": [7],  # Relevant chapter for skull anatomy
        "joint": [9],

        # Muscular
        "muscle": [10, 11],
        "muscular": [10, 11],

        # Cardiovascular
        "heart": [19],
        "cardiac": [19],
        "blood": [18, 20],
        "vascular": [20],
        "artery": [20],
        "vein": [20],
        "circulat": [20],

        # Respiratory
        "respiratory": [22],
        "lung": [22],
        "pulmonary": [22],

        # Digestive
        "digestive": [23],
        "gastrointestinal": [23],

        # Urinary
        "kidney": [25],
        "urinary": [25],
        "renal": [25],

        # Other systems
        "endocrine": [17],
        "immune": [21],
        "lymph": [21],
        "skin": [5],
        "integument": [5],

        # Cellular/tissue
        "cell": [3],
        "tissue": [4],
    }

    # Map chapter numbers to section URL slugs (OpenStax pages are at section level)
    # Each chapter entry is a list of section URLs
    CHAPTERS: Dict[int, List[str]] = {
        3: ["3-1-the-cell-membrane", "3-2-the-cytoplasm-and-cellular-organelles"],
        4: ["4-1-types-of-tissues", "4-2-epithelial-tissue"],
        5: ["5-1-layers-of-the-skin", "5-2-accessory-structures-of-the-skin"],
        6: ["6-1-the-functions-of-the-skeletal-system", "6-3-bone-structure"],
        7: ["7-1-divisions-of-the-skeletal-system", "7-2-the-skull", "7-3-the-vertebral-column"],
        8: ["8-1-the-pectoral-girdle", "8-2-bones-of-the-upper-limb"],
        9: ["9-1-classification-of-joints", "9-4-synovial-joints"],
        10: ["10-2-skeletal-muscle", "10-3-muscle-fiber-contraction-and-relaxation"],
        11: ["11-1-interactions-of-skeletal-muscles-their-fascicle-arrangement-and-their-lever-systems"],
        12: ["12-1-basic-structure-and-function-of-the-nervous-system", "12-2-nervous-tissue"],
        13: ["13-1-the-embryologic-perspective", "13-2-the-central-nervous-system", "13-3-circulation-and-the-central-nervous-system"],
        14: ["14-1-sensory-perception", "14-2-central-processing"],
        15: ["15-1-divisions-of-the-autonomic-nervous-system"],
        16: ["16-1-overview-of-the-neurological-exam", "16-2-the-mental-status-exam"],
        17: ["17-1-an-overview-of-the-endocrine-system", "17-3-the-pituitary-gland-and-hypothalamus"],
        18: ["18-1-an-overview-of-blood", "18-2-production-of-the-formed-elements"],
        19: ["19-1-heart-anatomy", "19-2-cardiac-muscle-and-electrical-activity"],
        20: ["20-1-structure-and-function-of-blood-vessels", "20-2-blood-flow-blood-pressure-and-resistance"],
        21: ["21-1-anatomy-of-the-lymphatic-and-immune-systems"],
        22: ["22-1-organs-and-structures-of-the-respiratory-system", "22-2-the-lungs"],
        23: ["23-1-overview-of-the-digestive-system", "23-3-the-mouth-pharynx-and-esophagus"],
        25: ["25-1-physical-characteristics-of-urine", "25-3-gross-anatomy-of-the-kidney"],
    }

    def __init__(self, config: SourceConfig = None):
        """
        Initialize OpenStax source.

        Args:
            config: Source configuration (uses defaults if None)
        """
        super().__init__(config)
        self.session: aiohttp.ClientSession = None

    def get_source_type(self) -> str:
        return "openstax"

    async def initialize(self) -> None:
        """Initialize HTTP session."""
        if self.session is None:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(timeout=timeout, headers=headers)
        self._initialized = True
        logger.info("OpenStax source initialized")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("OpenStax source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search OpenStax for images matching the task.

        Strategy:
        1. Map query keywords to relevant chapters
        2. Fetch chapter pages
        3. Extract figures with captions

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects
        """
        if not self._initialized:
            await self.initialize()

        candidates = []
        target_chapters: Set[int] = set()
        query_lower = task.primary_query.lower()

        # Find relevant chapters based on keywords
        for keyword, chapters in self.KEYWORD_CHAPTERS.items():
            if keyword in query_lower:
                target_chapters.update(chapters)

        if not target_chapters:
            logger.debug(f"No OpenStax chapters matched query: {task.primary_query}")
            return []

        logger.debug(f"OpenStax targeting chapters: {sorted(target_chapters)}")

        try:
            for chap_num in target_chapters:
                if chap_num not in self.CHAPTERS:
                    continue

                # Each chapter has multiple section URLs
                section_slugs = self.CHAPTERS[chap_num]
                for slug in section_slugs:
                    url = f"{self.BASE_URL}/books/{self.BOOK_SLUG}/pages/{slug}"

                    await self._handle_rate_limit()

                    async with self.session.get(url) as resp:
                        if resp.status != 200:
                            logger.debug(f"OpenStax {slug} returned {resp.status}")
                            continue
                        html = await resp.text()

                    soup = BeautifulSoup(html, 'html.parser')

                    # Find all images in content (OpenStax uses CDN with /apps/image-cdn/ paths)
                    for img in soup.find_all("img"):
                        src = img.get("src")
                        if not src:
                            continue

                        # Skip logos, icons, and data URIs
                        if any(skip in src.lower() for skip in ["logo", "icon", "data:image"]):
                            continue

                        # Handle OpenStax CDN URLs (format: /apps/image-cdn/v1/...)
                        if src.startswith("/apps/"):
                            src = f"{self.BASE_URL}{src}"
                        elif src.startswith("/"):
                            src = f"{self.BASE_URL}{src}"
                        elif not src.startswith("http"):
                            continue  # Skip non-HTTP URLs

                        # Get caption from alt text or parent figcaption
                        caption = img.get("alt", "")
                        parent_fig = img.find_parent("figure")
                        if parent_fig:
                            figcaption = parent_fig.find("figcaption")
                            if figcaption:
                                caption = figcaption.get_text().strip()

                        candidate = self._create_candidate(
                            url=src,
                            source_url=url,
                            task=task,
                            rank=len(candidates),
                            title=f"OpenStax Anatomy Fig (Ch {chap_num})",
                            caption=caption[:500] if caption else None,
                            attribution="OpenStax Anatomy & Physiology 2e",
                            license_info="CC-BY 4.0"
                        )

                        # Apply text-based filtering
                        if not self._should_filter_candidate(candidate):
                            candidates.append(candidate)

                        if len(candidates) >= self.config.max_results_per_query:
                            break

                    if len(candidates) >= self.config.max_results_per_query:
                        break

                if len(candidates) >= self.config.max_results_per_query:
                    break

            self._record_success(len(candidates), 0)
            logger.info(f"OpenStax found {len(candidates)} candidates")
            return candidates

        except Exception as e:
            logger.error(f"OpenStax search error: {e}")
            self._record_error(0)
            return []

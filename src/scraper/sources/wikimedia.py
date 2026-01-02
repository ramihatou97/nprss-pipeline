"""
Wikimedia Commons Source

Fetches public domain/CC medical images, particularly useful for
anatomical diagrams (Gray's Anatomy) and surgical schematics.

Uses MediaWiki API for searching Wikimedia Commons.
"""

import aiohttp
import logging
import re
from typing import List
from urllib.parse import quote

from .base import ImageSource, SourceConfig
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


class WikimediaSource(ImageSource):
    """
    Image source for Wikimedia Commons.

    Excellent for:
    - Gray's Anatomy plates
    - Anatomical diagrams
    - Historical medical illustrations
    - CC-licensed medical imagery

    All images are public domain or CC-licensed.
    """

    API_URL = "https://commons.wikimedia.org/w/api.php"
    BASE_URL = "https://commons.wikimedia.org"

    def __init__(self, config: SourceConfig = None):
        """
        Initialize Wikimedia source.

        Args:
            config: Source configuration (uses defaults if None)
        """
        super().__init__(config)
        self.session: aiohttp.ClientSession = None

    def get_source_type(self) -> str:
        return "wikimedia"

    async def initialize(self) -> None:
        """Initialize HTTP session."""
        if self.session is None:
            # Wikimedia requires descriptive User-Agent per API etiquette
            headers = {
                'User-Agent': 'MedicalImageLibrary/1.0 (educational medical research)'
            }
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(timeout=timeout, headers=headers)
        self._initialized = True
        logger.info("Wikimedia source initialized")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("Wikimedia source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search Wikimedia Commons for images matching the task.

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects
        """
        if not self._initialized:
            await self.initialize()

        query = self._build_query(task)
        logger.debug(f"Wikimedia search: {query}")

        candidates = []
        try:
            await self._handle_rate_limit()

            params = {
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": "6",  # File namespace
                "gsrlimit": str(self.config.max_results_per_query),
                "prop": "imageinfo|categories",
                "iiprop": "url|size|extmetadata|mime",
                "iiurlwidth": "1200",
            }

            async with self.session.get(self.API_URL, params=params) as response:
                if response.status != 200:
                    logger.warning(f"Wikimedia API returned {response.status}")
                    return []
                data = await response.json()

            pages = data.get("query", {}).get("pages", [])

            for page in pages:
                if page.get("missing"):
                    continue

                imageinfo = page.get("imageinfo", [])
                if not imageinfo:
                    continue

                img = imageinfo[0]
                meta = img.get("extmetadata", {})

                # Extract description and clean HTML
                desc = meta.get("ImageDescription", {}).get("value", "")
                desc = re.sub(r'<[^>]+>', ' ', desc).strip()

                # Get title without File: prefix
                title = page.get("title", "").replace("File:", "")

                # Build source URL
                source_url = f"{self.BASE_URL}/wiki/File:{quote(title.replace(' ', '_'))}"

                candidate = self._create_candidate(
                    url=img.get("url"),
                    source_url=source_url,
                    task=task,
                    rank=len(candidates),
                    title=title,
                    caption=desc[:500] if desc else None,
                    license_info=meta.get("LicenseShortName", {}).get("value", "Public Domain"),
                    attribution=meta.get("Artist", {}).get("value", "Wikimedia Commons"),
                    width=img.get("width"),
                    height=img.get("height")
                )

                # Apply text-based filtering
                if not self._should_filter_candidate(candidate):
                    candidates.append(candidate)

            self._record_success(len(candidates), 0)
            logger.info(f"Wikimedia found {len(candidates)} candidates")
            return candidates

        except Exception as e:
            logger.error(f"Wikimedia search failed: {e}")
            self._record_error(0)
            return []

    def _build_query(self, task: SearchTask) -> str:
        """
        Build search query optimized for Wikimedia Commons.

        Wikimedia Commons has limited medical content, so use simple queries.

        Args:
            task: SearchTask with query information

        Returns:
            Optimized query string
        """
        # Use only first 1-2 words for Wikimedia (very limited content)
        words = task.primary_query.split()[:2]

        # Try to find the key medical term (often noun after adjective)
        # e.g., "bifrontal craniotomy" -> "craniotomy" is more useful
        if len(words) >= 2:
            # Use second word if it's likely the main procedure/anatomy term
            q = words[1]  # e.g., "craniotomy" from "bifrontal craniotomy"
        else:
            q = words[0]

        # Add anatomy for diagram-type views
        if "anatomy" not in q.lower() and task.view_type == "anatomy diagram":
            q += " anatomy"

        return q

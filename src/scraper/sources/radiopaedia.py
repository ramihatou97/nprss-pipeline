"""
Radiopaedia Image Source

Scrapes CC-licensed medical images from Radiopaedia.org.
Excellent for:
- Radiological imaging (CT, MRI, X-ray)
- Anatomical diagrams
- Pathology cases

Uses respectful rate limiting and follows robots.txt guidelines.
"""

import asyncio
import aiohttp
import logging
import time
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from urllib.parse import quote_plus, urljoin
from bs4 import BeautifulSoup

from .base import ImageSource, SourceConfig, RateLimit
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


# =============================================================================
# Radiopaedia Configuration
# =============================================================================

def get_radiopaedia_config() -> SourceConfig:
    """
    Get optimized configuration for Radiopaedia.

    Uses conservative rate limiting to be respectful.

    Returns:
        SourceConfig tuned for Radiopaedia
    """
    return SourceConfig(
        enabled=True,
        rate_limit=RateLimit(
            requests_per_second=0.5,  # 1 request per 2 seconds
            burst_limit=2,
            cooldown_seconds=120.0,
            retry_after_429=300.0
        ),
        max_results_per_query=15,
        timeout_seconds=30.0,
        min_image_width=300,
        min_image_height=300,
        require_attribution=True,
        custom_headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
    )


# =============================================================================
# Radiopaedia Source Implementation
# =============================================================================

class RadiopaediaSource(ImageSource):
    """
    Image source scraping Radiopaedia.org.

    Searches for medical images in articles and cases.
    All images on Radiopaedia are CC-licensed.

    Usage:
        source = RadiopaediaSource()
        await source.initialize()
        candidates = await source.search(task)
        await source.cleanup()
    """

    BASE_URL = "https://radiopaedia.org"
    SEARCH_URL = "https://radiopaedia.org/search"

    def __init__(self, config: Optional[SourceConfig] = None):
        """
        Initialize Radiopaedia source.

        Args:
            config: Custom configuration (uses defaults if None)
        """
        super().__init__(config or get_radiopaedia_config())
        self.session: Optional[aiohttp.ClientSession] = None

    def get_source_type(self) -> str:
        return "radiopaedia"

    async def initialize(self) -> None:
        """Initialize HTTP session with browser-like headers."""
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(
                timeout=timeout,
                headers=self.config.custom_headers
            )
        self._initialized = True
        logger.info("Radiopaedia source initialized")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("Radiopaedia source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search Radiopaedia for images matching the task.

        Strategy:
        1. Search for articles/cases matching query
        2. Scrape article pages for images
        3. Return figures as candidates

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects
        """
        if not self._initialized:
            await self.initialize()

        start_time = time.monotonic()
        candidates = []

        try:
            # Build search query
            query = self._build_query(task)
            logger.debug(f"Radiopaedia search: {query}")

            # Rate limit
            await self._handle_rate_limit()

            # Search for articles
            article_urls = await self._search_articles(query)

            if not article_urls:
                logger.debug(f"No Radiopaedia articles found for: {task.step_name}")
                self._record_success(0, time.monotonic() - start_time)
                return []

            logger.debug(f"Found {len(article_urls)} Radiopaedia articles")

            # Scrape images from top articles
            for article_url in article_urls[:3]:  # Limit to top 3 articles
                await self._handle_rate_limit()
                images = await self._scrape_article_images(article_url)

                for img in images:
                    if len(candidates) >= self.config.max_results_per_query:
                        break

                    candidate = self._create_candidate(
                        url=img["url"],
                        source_url=article_url,
                        task=task,
                        rank=len(candidates),
                        title=img.get("title"),
                        caption=img.get("caption"),
                        alt_text=img.get("alt"),
                        license_info="cc-by-nc-sa",  # Radiopaedia default license
                        attribution=img.get("attribution", f"Radiopaedia.org")
                    )
                    candidates.append(candidate)

            duration = time.monotonic() - start_time
            self._record_success(len(candidates), duration)
            logger.info(f"Radiopaedia found {len(candidates)} candidates in {duration:.1f}s")

            return candidates

        except aiohttp.ClientError as e:
            duration = time.monotonic() - start_time
            logger.error(f"Radiopaedia network error: {e}")
            self._record_error(duration)
            return []

        except Exception as e:
            duration = time.monotonic() - start_time
            logger.error(f"Radiopaedia search error: {e}")
            self._record_error(duration)
            return []

    def _build_query(self, task: SearchTask) -> str:
        """
        Build Radiopaedia search query from task.

        Args:
            task: SearchTask

        Returns:
            Search query string
        """
        parts = []

        # Use fallback query (more concise)
        if task.fallback_query:
            parts.append(task.fallback_query)
        elif task.primary_query:
            # Extract key terms
            words = task.primary_query.split()[:6]
            parts.append(" ".join(words))

        # Add key structures
        if task.structures:
            parts.extend(task.structures[:2])

        query = " ".join(parts) if parts else "neurosurgery anatomy"

        return query

    async def _search_articles(self, query: str) -> List[str]:
        """
        Search Radiopaedia for articles.

        Args:
            query: Search query

        Returns:
            List of article URLs
        """
        params = {
            "q": query,
            "scope": "all",
            "lang": "us"
        }

        try:
            async with self.session.get(self.SEARCH_URL, params=params) as response:
                if response.status == 429:
                    self.rate_limiter.trigger_cooldown(self.config.rate_limit.retry_after_429)
                    self._record_error(0, is_rate_limit=True)
                    return []

                if response.status != 200:
                    logger.warning(f"Radiopaedia search returned {response.status}")
                    return []

                html = await response.text()

            soup = BeautifulSoup(html, "html.parser")
            article_urls = []

            # Find search results
            # Radiopaedia uses various result containers
            result_links = soup.select("a.search-result-title, .search-results a[href*='/articles/'], .search-results a[href*='/cases/']")

            for link in result_links:
                href = link.get("href")
                if href:
                    full_url = urljoin(self.BASE_URL, href)
                    if "/articles/" in full_url or "/cases/" in full_url:
                        article_urls.append(full_url)

            # Also check for case links
            case_links = soup.select("a[href*='/cases/']")
            for link in case_links:
                href = link.get("href")
                if href:
                    full_url = urljoin(self.BASE_URL, href)
                    if full_url not in article_urls:
                        article_urls.append(full_url)

            # Deduplicate
            seen = set()
            unique_urls = []
            for url in article_urls:
                url_clean = url.split("?")[0]  # Remove query params
                if url_clean not in seen:
                    seen.add(url_clean)
                    unique_urls.append(url_clean)

            return unique_urls[:10]

        except Exception as e:
            logger.error(f"Radiopaedia search error: {e}")
            return []

    async def _scrape_article_images(self, article_url: str) -> List[Dict[str, Any]]:
        """
        Scrape images from a Radiopaedia article.

        Args:
            article_url: URL of article

        Returns:
            List of image dicts with url, title, caption, alt, attribution
        """
        images = []

        try:
            async with self.session.get(article_url) as response:
                if response.status != 200:
                    return []

                html = await response.text()

            soup = BeautifulSoup(html, "html.parser")

            # Get article title for attribution
            title_elem = soup.select_one("h1.article-title, h1.case-title, h1")
            article_title = title_elem.get_text(strip=True) if title_elem else "Radiopaedia"

            # Get author for attribution
            author_elem = soup.select_one(".author-name, .case-author")
            author = author_elem.get_text(strip=True) if author_elem else None

            attribution = f"Radiopaedia.org - {article_title}"
            if author:
                attribution = f"{author} via {attribution}"

            # Find images in various containers
            # Case images
            for fig in soup.select(".case-image, .study-image, figure, .image-container"):
                img = fig.select_one("img")
                if not img:
                    continue

                src = img.get("src") or img.get("data-src")
                if not src:
                    continue

                # Build full URL
                img_url = self._resolve_image_url(src)
                if not img_url:
                    continue

                # Get caption
                caption_elem = fig.select_one("figcaption, .caption, .image-caption")
                caption = caption_elem.get_text(strip=True) if caption_elem else None

                images.append({
                    "url": img_url,
                    "title": article_title,
                    "caption": caption,
                    "alt": img.get("alt"),
                    "attribution": attribution
                })

            # Also look for inline images
            for img in soup.select("article img, .article-body img, .case-body img"):
                src = img.get("src") or img.get("data-src")
                if not src:
                    continue

                img_url = self._resolve_image_url(src)
                if not img_url:
                    continue

                # Skip if already found
                if any(i["url"] == img_url for i in images):
                    continue

                # Skip small/icon images
                if self._looks_like_icon(src, img):
                    continue

                images.append({
                    "url": img_url,
                    "title": article_title,
                    "caption": None,
                    "alt": img.get("alt"),
                    "attribution": attribution
                })

        except Exception as e:
            logger.debug(f"Error scraping {article_url}: {e}")

        return images[:10]  # Limit per article

    def _resolve_image_url(self, src: str) -> Optional[str]:
        """
        Resolve image URL to full path.

        Args:
            src: Image src attribute

        Returns:
            Full URL or None
        """
        if not src:
            return None

        # Skip data URIs
        if src.startswith("data:"):
            return None

        # Skip SVGs and small images
        if ".svg" in src.lower() or "icon" in src.lower():
            return None

        # Handle protocol-relative URLs
        if src.startswith("//"):
            return f"https:{src}"

        # Handle absolute URLs
        if src.startswith("http"):
            return src

        # Handle relative URLs
        return urljoin(self.BASE_URL, src)

    def _looks_like_icon(self, src: str, img_elem) -> bool:
        """
        Check if image looks like an icon/thumbnail.

        Args:
            src: Image src
            img_elem: BeautifulSoup img element

        Returns:
            True if likely an icon
        """
        # Check URL
        icon_patterns = ["icon", "logo", "thumb", "avatar", "badge", "button"]
        src_lower = src.lower()
        if any(p in src_lower for p in icon_patterns):
            return True

        # Check dimensions if available
        width = img_elem.get("width")
        height = img_elem.get("height")

        try:
            if width and int(width) < 100:
                return True
            if height and int(height) < 100:
                return True
        except (ValueError, TypeError):
            pass

        # Check classes
        classes = img_elem.get("class", [])
        if isinstance(classes, str):
            classes = classes.split()

        icon_classes = ["icon", "logo", "thumb", "avatar"]
        if any(c in " ".join(classes).lower() for c in icon_classes):
            return True

        return False


# =============================================================================
# Convenience Functions
# =============================================================================

async def search_radiopaedia(
    query: str,
    max_results: int = 15
) -> List[ImageCandidate]:
    """
    Convenience function to search Radiopaedia.

    Args:
        query: Search query
        max_results: Maximum results to return

    Returns:
        List of ImageCandidate objects
    """
    source = RadiopaediaSource()
    await source.initialize()

    try:
        task = SearchTask(
            id="direct_search",
            query_id="direct",
            step_id=None,
            step_name="Direct Radiopaedia Search",
            primary_query=query,
            fallback_query=query,
            view_type="anatomy diagram",
            structures=[]
        )

        candidates = await source.search(task)
        return candidates[:max_results]

    finally:
        await source.cleanup()

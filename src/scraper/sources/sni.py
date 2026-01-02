"""
Surgical Neurology International (SNI) Scraper

Targeted scraper for SNI journal, excellent for intraoperative photographs
from peer-reviewed neurosurgery publications.

SNI is an open-access journal focused on neurosurgical techniques.
"""

import aiohttp
import logging
import re
from typing import List
from bs4 import BeautifulSoup

from .base import ImageSource, SourceConfig
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


class SNISource(ImageSource):
    """
    Image source for Surgical Neurology International.

    Excellent for:
    - Intraoperative neurosurgery photographs
    - Surgical technique illustrations
    - Case report images
    - Pre/post-operative imaging

    All content is open-access under CC license.
    """

    SEARCH_URL = "https://surgicalneurologyint.com/"

    def __init__(self, config: SourceConfig = None):
        """
        Initialize SNI source.

        Args:
            config: Source configuration (uses defaults if None)
        """
        super().__init__(config)
        self.session: aiohttp.ClientSession = None

    def get_source_type(self) -> str:
        return "sni"

    async def initialize(self) -> None:
        """Initialize HTTP session."""
        if self.session is None:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(timeout=timeout, headers=headers)
        self._initialized = True
        logger.info("SNI source initialized")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("SNI source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search SNI for images matching the task.

        Strategy:
        1. Search for articles matching query
        2. Scrape top articles for figure images
        3. Extract captions from figcaption elements

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects
        """
        if not self._initialized:
            await self.initialize()

        # Use first 2 words of query for WordPress search (broader results)
        query = " ".join(task.primary_query.split()[:2])
        logger.debug(f"SNI search: {query}")

        candidates = []

        try:
            await self._handle_rate_limit()

            # Search for articles
            search_params = {"s": query}
            async with self.session.get(self.SEARCH_URL, params=search_params) as resp:
                if resp.status != 200:
                    logger.warning(f"SNI search returned {resp.status}")
                    return []
                html = await resp.text()

            soup = BeautifulSoup(html, 'html.parser')
            articles = []

            # SNI uses "surgicalint-articles" path for article URLs
            # Look for all links and filter by path pattern
            for link in soup.find_all('a', href=True):
                href = link.get('href')
                if href and 'surgicalint-articles/' in href:
                    # Avoid duplicates and pagination
                    if href not in articles and '/page/' not in href:
                        articles.append(href)

            logger.debug(f"SNI found {len(articles)} articles")

            # Scrape top 3 articles for figures
            for article_url in articles[:5]:
                await self._handle_rate_limit()
                article_figures = await self._scrape_article(article_url, task)
                candidates.extend(article_figures)

                if len(candidates) >= self.config.max_results_per_query:
                    break

            self._record_success(len(candidates), 0)
            logger.info(f"SNI found {len(candidates)} candidates")
            return candidates[:self.config.max_results_per_query]

        except Exception as e:
            logger.error(f"SNI search failed: {e}")
            self._record_error(0)
            return []

    async def _scrape_article(self, url: str, task: SearchTask) -> List[ImageCandidate]:
        """
        Scrape figures from a single SNI article.

        Args:
            url: Article URL
            task: SearchTask for metadata

        Returns:
            List of ImageCandidate objects
        """
        figures = []

        try:
            async with self.session.get(url) as resp:
                if resp.status != 200:
                    return []
                text = await resp.text()

            soup = BeautifulSoup(text, 'html.parser')

            # Find article content - SNI uses id="content" or class="site-content"
            content = (
                soup.find("div", id="content") or
                soup.find("div", class_="site-content") or
                soup.find("div", class_="entry-content") or
                soup.find("article") or
                soup.body  # Fallback to entire body
            )
            if not content:
                return []

            # Find all images in content
            for img in content.find_all("img"):
                src = img.get("src") or img.get("data-src")
                if not src:
                    continue

                # Skip logos, icons, thumbnails, and non-content images
                skip_patterns = ["logo", "icon", "avatar", "thumb", "sslogo", "graptack", "pubmed", "close-icon", "captcha"]
                if any(skip in src.lower() for skip in skip_patterns):
                    continue

                # Prioritize wp-content/uploads images (actual article figures)
                if "wp-content/uploads" not in src and "surgicalneurologyint.com" not in src:
                    continue

                # Get caption from various sources
                caption = img.get("alt", "")

                # Check for figcaption
                parent_fig = img.find_parent("figure")
                if parent_fig:
                    figcaption = parent_fig.find("figcaption")
                    if figcaption:
                        caption = figcaption.get_text().strip()

                # Check for WordPress caption
                wp_caption = img.find_parent(class_=re.compile(r"wp-caption"))
                if wp_caption:
                    txt = wp_caption.find(class_=re.compile(r"caption-text"))
                    if txt:
                        caption = txt.get_text().strip()

                # Create candidate
                candidate = self._create_candidate(
                    url=src,
                    source_url=url,
                    task=task,
                    rank=len(figures),
                    title="SNI Figure",
                    caption=caption[:500] if caption else None,
                    attribution="Surgical Neurology International",
                    license_info="CC-BY-NC-SA"
                )

                # Apply text-based filtering
                if not self._should_filter_candidate(candidate):
                    figures.append(candidate)

        except Exception as e:
            logger.debug(f"Error scraping SNI article {url}: {e}")

        return figures

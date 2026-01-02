"""
Web Search Image Source (Google + Bing)

Stealth web scraping for Google Images and Bing Images.
Features:
- User agent rotation
- Human-like delays
- Anti-detection measures
- Automatic fallback between engines
- Usage rights filtering

Use responsibly and respect robots.txt.
"""

import asyncio
import aiohttp
import logging
import time
import random
import re
import json
from typing import List, Optional, Dict, Any, Tuple
from urllib.parse import quote_plus, urljoin, urlparse, parse_qs
from bs4 import BeautifulSoup
from dataclasses import dataclass, field

from .base import ImageSource, SourceConfig, RateLimit
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


# =============================================================================
# User Agent Rotation
# =============================================================================

USER_AGENTS = [
    # Chrome on macOS
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",

    # Chrome on Windows
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",

    # Firefox
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:121.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",

    # Safari
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",

    # Edge
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 Edg/120.0.0.0",
]


def get_random_user_agent() -> str:
    """Get a random user agent string."""
    return random.choice(USER_AGENTS)


# =============================================================================
# Web Search Configuration
# =============================================================================

def get_web_search_config() -> SourceConfig:
    """
    Get optimized configuration for web search.

    Uses slow rate limiting to avoid detection.

    Returns:
        SourceConfig tuned for stealth web search
    """
    return SourceConfig(
        enabled=True,
        rate_limit=RateLimit(
            requests_per_second=0.2,  # 1 request per 5 seconds
            burst_limit=1,
            cooldown_seconds=300.0,  # 5 minute cooldown
            retry_after_429=600.0    # 10 minute wait after block
        ),
        max_results_per_query=50,
        timeout_seconds=30.0,
        min_image_width=400,
        min_image_height=300,
        require_attribution=False
    )


# =============================================================================
# Search Engine Types
# =============================================================================

class SearchEngine:
    """Search engine configuration."""
    GOOGLE = "google"
    BING = "bing"


@dataclass
class WebSearchConfig:
    """
    Extended configuration for web search.

    Attributes:
        primary_engine: Primary search engine
        fallback_engine: Fallback if primary fails
        add_usage_rights: Add license filter to query
        add_medical_context: Add medical terms to query
        randomize_delays: Add random delays between requests
    """
    primary_engine: str = SearchEngine.GOOGLE
    fallback_engine: str = SearchEngine.BING
    add_usage_rights: bool = True
    add_medical_context: bool = True
    randomize_delays: bool = True
    min_delay: float = 2.0
    max_delay: float = 5.0


# =============================================================================
# Web Search Source Implementation
# =============================================================================

class WebSearchSource(ImageSource):
    """
    Image source using Google/Bing image search with stealth measures.

    Features:
    - User agent rotation
    - Human-like random delays
    - Automatic fallback between search engines
    - Usage rights filtering for CC images
    - Anti-detection measures

    Best for:
    - Surgical photographs
    - Instrument images
    - Intraoperative photos
    - General medical imagery

    Usage:
        source = WebSearchSource()
        await source.initialize()
        candidates = await source.search(task)
        await source.cleanup()
    """

    # Google Images URL
    GOOGLE_URL = "https://www.google.com/search"

    # Bing Images URL
    BING_URL = "https://www.bing.com/images/search"

    def __init__(
        self,
        config: Optional[SourceConfig] = None,
        web_config: Optional[WebSearchConfig] = None
    ):
        """
        Initialize web search source.

        Args:
            config: Base source configuration
            web_config: Web search specific configuration
        """
        super().__init__(config or get_web_search_config())
        self.web_config = web_config or WebSearchConfig()
        self.session: Optional[aiohttp.ClientSession] = None
        self._current_engine = self.web_config.primary_engine
        self._engine_failures = {SearchEngine.GOOGLE: 0, SearchEngine.BING: 0}

    def get_source_type(self) -> str:
        return self._current_engine

    async def initialize(self) -> None:
        """Initialize HTTP session with stealth headers."""
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)

            # Create connector with keep-alive disabled for stealth
            connector = aiohttp.TCPConnector(
                limit=1,
                force_close=True
            )

            self.session = aiohttp.ClientSession(
                timeout=timeout,
                connector=connector
            )

        self._initialized = True
        logger.info(f"Web search source initialized (engine: {self._current_engine})")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("Web search source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search for images using web search engine.

        Strategy:
        1. Try primary engine first
        2. Fall back to secondary if blocked
        3. Parse results for image URLs

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects
        """
        if not self._initialized:
            await self.initialize()

        start_time = time.monotonic()
        candidates = []

        # Add random delay for stealth
        if self.web_config.randomize_delays:
            delay = random.uniform(
                self.web_config.min_delay,
                self.web_config.max_delay
            )
            logger.debug(f"Stealth delay: {delay:.1f}s")
            await asyncio.sleep(delay)

        try:
            # Build search query
            query = self._build_query(task)
            logger.debug(f"Web search ({self._current_engine}): {query}")

            # Rate limit
            await self._handle_rate_limit()

            # Try primary engine
            candidates = await self._search_engine(
                self._current_engine,
                query,
                task
            )

            # If blocked, try fallback
            if not candidates and self._engine_failures[self._current_engine] >= 2:
                fallback = self._get_fallback_engine()
                logger.info(f"Switching to fallback engine: {fallback}")

                await asyncio.sleep(random.uniform(3, 6))  # Extra delay before fallback
                candidates = await self._search_engine(fallback, query, task)

                if candidates:
                    self._current_engine = fallback

            duration = time.monotonic() - start_time
            self._record_success(len(candidates), duration)

            if candidates:
                logger.info(f"Web search found {len(candidates)} candidates in {duration:.1f}s")
            else:
                logger.debug(f"Web search found no results for: {task.step_name}")

            return candidates

        except Exception as e:
            duration = time.monotonic() - start_time
            logger.error(f"Web search error: {e}")
            self._record_error(duration)
            return []

    async def _search_engine(
        self,
        engine: str,
        query: str,
        task: SearchTask
    ) -> List[ImageCandidate]:
        """
        Search specific engine for images.

        Args:
            engine: "google" or "bing"
            query: Search query
            task: SearchTask

        Returns:
            List of candidates
        """
        if engine == SearchEngine.GOOGLE:
            return await self._search_google(query, task)
        else:
            return await self._search_bing(query, task)

    async def _search_google(
        self,
        query: str,
        task: SearchTask
    ) -> List[ImageCandidate]:
        """
        Search Google Images.

        Args:
            query: Search query
            task: SearchTask

        Returns:
            List of candidates
        """
        candidates = []

        # Google Images parameters
        params = {
            "q": query,
            "tbm": "isch",       # Image search
            "hl": "en",
            "safe": "off",
        }

        # Add usage rights filter
        if self.web_config.add_usage_rights:
            params["tbs"] = "il:cl"  # Creative Commons

        headers = self._get_headers()

        try:
            async with self.session.get(
                self.GOOGLE_URL,
                params=params,
                headers=headers,
                allow_redirects=True
            ) as response:

                if response.status == 429 or response.status == 503:
                    logger.warning(f"Google rate limit hit (status {response.status})")
                    self._engine_failures[SearchEngine.GOOGLE] += 1
                    self.rate_limiter.trigger_cooldown(self.config.rate_limit.retry_after_429)
                    return []

                if response.status != 200:
                    logger.warning(f"Google returned {response.status}")
                    return []

                html = await response.text()

            # Check for CAPTCHA/block
            if self._is_blocked(html, "google"):
                logger.warning("Google CAPTCHA detected")
                self._engine_failures[SearchEngine.GOOGLE] += 1
                return []

            # Reset failure count on success
            self._engine_failures[SearchEngine.GOOGLE] = 0

            # Parse results
            candidates = self._parse_google_results(html, task)

        except aiohttp.ClientError as e:
            logger.error(f"Google request error: {e}")
            self._engine_failures[SearchEngine.GOOGLE] += 1

        return candidates

    async def _search_bing(
        self,
        query: str,
        task: SearchTask
    ) -> List[ImageCandidate]:
        """
        Search Bing Images.

        Args:
            query: Search query
            task: SearchTask

        Returns:
            List of candidates
        """
        candidates = []

        # Bing Images parameters
        params = {
            "q": query,
            "form": "HDRSC2",
            "first": "1",
        }

        # Add license filter
        if self.web_config.add_usage_rights:
            params["qft"] = "+filterui:license-L2_L3_L4"  # Free to share and use

        headers = self._get_headers()

        try:
            async with self.session.get(
                self.BING_URL,
                params=params,
                headers=headers,
                allow_redirects=True
            ) as response:

                if response.status == 429 or response.status == 503:
                    logger.warning(f"Bing rate limit hit (status {response.status})")
                    self._engine_failures[SearchEngine.BING] += 1
                    self.rate_limiter.trigger_cooldown(self.config.rate_limit.retry_after_429)
                    return []

                if response.status != 200:
                    logger.warning(f"Bing returned {response.status}")
                    return []

                html = await response.text()

            # Check for block
            if self._is_blocked(html, "bing"):
                logger.warning("Bing block detected")
                self._engine_failures[SearchEngine.BING] += 1
                return []

            # Reset failure count
            self._engine_failures[SearchEngine.BING] = 0

            # Parse results
            candidates = self._parse_bing_results(html, task)

        except aiohttp.ClientError as e:
            logger.error(f"Bing request error: {e}")
            self._engine_failures[SearchEngine.BING] += 1

        return candidates

    def _build_query(self, task: SearchTask) -> str:
        """
        Build search query optimized for web search.

        Args:
            task: SearchTask

        Returns:
            Search query string
        """
        # Use fallback query (more concise for web search)
        base_query = task.fallback_query or task.primary_query

        if not base_query:
            # Build from structures
            base_query = " ".join(task.structures[:3]) if task.structures else "neurosurgery"

        # Add medical context if enabled
        if self.web_config.add_medical_context:
            medical_terms = ["medical", "surgical", "anatomy", "neuro", "brain", "spine"]
            has_medical = any(term in base_query.lower() for term in medical_terms)

            if not has_medical:
                # Add context based on view type
                view_context = {
                    "surgical field": "surgical anatomy",
                    "instrument closeup": "surgical instrument",
                    "anatomy diagram": "medical anatomy",
                    "intraoperative photo": "surgery",
                    "cadaver dissection": "anatomy dissection",
                    "orientation overview": "surgical approach"
                }
                context = view_context.get(task.view_type, "medical")
                base_query = f"{base_query} {context}"

        return base_query

    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with rotating user agent."""
        return {
            "User-Agent": get_random_user_agent(),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate",  # Removed brotli (br) to avoid dependency
            "DNT": "1",
            "Connection": "keep-alive",
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
            "Cache-Control": "max-age=0",
        }

    def _is_blocked(self, html: str, engine: str) -> bool:
        """
        Check if response indicates a block/CAPTCHA.

        Args:
            html: Response HTML
            engine: Search engine

        Returns:
            True if blocked
        """
        block_indicators = [
            "captcha",
            "unusual traffic",
            "automated requests",
            "prove you're not a robot",
            "verify you are a human",
            "blocked",
            "access denied",
        ]

        html_lower = html.lower()
        return any(indicator in html_lower for indicator in block_indicators)

    def _parse_google_results(
        self,
        html: str,
        task: SearchTask
    ) -> List[ImageCandidate]:
        """
        Parse Google Images results.

        Args:
            html: Response HTML
            task: SearchTask

        Returns:
            List of candidates
        """
        candidates = []
        soup = BeautifulSoup(html, "html.parser")

        # Google embeds image data in script tags as JSON
        scripts = soup.find_all("script")

        for script in scripts:
            script_text = script.string or ""

            # Look for image data patterns
            # Google uses various formats, try multiple patterns
            image_urls = self._extract_google_image_urls(script_text)

            for i, (img_url, page_url, title) in enumerate(image_urls):
                if len(candidates) >= self.config.max_results_per_query:
                    break

                if not self._is_valid_image_url(img_url):
                    continue

                candidate = self._create_candidate(
                    url=img_url,
                    source_url=page_url or "https://www.google.com",
                    task=task,
                    rank=len(candidates),
                    title=title
                )
                candidates.append(candidate)

        # Also try parsing img tags as fallback
        if not candidates:
            for img in soup.select("img[data-src], img[src]"):
                src = img.get("data-src") or img.get("src")
                if src and self._is_valid_image_url(src) and "google" not in src:
                    if len(candidates) >= self.config.max_results_per_query:
                        break

                    candidate = self._create_candidate(
                        url=src,
                        source_url="https://www.google.com",
                        task=task,
                        rank=len(candidates),
                        title=img.get("alt")
                    )
                    candidates.append(candidate)

        return candidates

    def _extract_google_image_urls(
        self,
        script_text: str
    ) -> List[Tuple[str, Optional[str], Optional[str]]]:
        """
        Extract image URLs from Google's JavaScript.

        Args:
            script_text: Script content

        Returns:
            List of (image_url, page_url, title) tuples
        """
        results = []

        # Pattern 1: Direct URL extraction
        # Google often encodes URLs, look for patterns
        url_pattern = r'https?://[^\s\"\'\]\[<>]+\.(?:jpg|jpeg|png|webp|gif)'
        urls = re.findall(url_pattern, script_text, re.IGNORECASE)

        for url in urls:
            # Skip Google's own images
            if "google" in url.lower() or "gstatic" in url.lower():
                continue
            # Clean URL
            url = url.replace("\\u003d", "=").replace("\\u0026", "&")
            results.append((url, None, None))

        # Pattern 2: JSON-like structures
        # Try to find structured data
        json_pattern = r'\["(https?://[^"]+\.(?:jpg|jpeg|png|webp))",[0-9]+,[0-9]+\]'
        matches = re.findall(json_pattern, script_text, re.IGNORECASE)

        for url in matches:
            url = url.replace("\\u003d", "=").replace("\\u0026", "&")
            if "google" not in url.lower():
                results.append((url, None, None))

        # Deduplicate
        seen = set()
        unique = []
        for item in results:
            if item[0] not in seen:
                seen.add(item[0])
                unique.append(item)

        return unique[:100]  # Increased limit for more results

    def _parse_bing_results(
        self,
        html: str,
        task: SearchTask
    ) -> List[ImageCandidate]:
        """
        Parse Bing Images results.

        Args:
            html: Response HTML
            task: SearchTask

        Returns:
            List of candidates
        """
        candidates = []
        soup = BeautifulSoup(html, "html.parser")

        # Bing uses data attributes with JSON
        for item in soup.select(".iusc, .imgpt, a.iusc"):
            if len(candidates) >= self.config.max_results_per_query:
                break

            # Try to get metadata from data-m attribute
            metadata = item.get("m") or item.get("data-m")
            if metadata:
                try:
                    data = json.loads(metadata)
                    img_url = data.get("murl") or data.get("imgurl")
                    page_url = data.get("purl") or data.get("pageurl")
                    title = data.get("t") or data.get("title")

                    if img_url and self._is_valid_image_url(img_url):
                        candidate = self._create_candidate(
                            url=img_url,
                            source_url=page_url or "https://www.bing.com",
                            task=task,
                            rank=len(candidates),
                            title=title
                        )
                        candidates.append(candidate)
                        continue
                except json.JSONDecodeError:
                    pass

            # Fallback: look for img tags
            img = item.select_one("img")
            if img:
                src = img.get("src") or img.get("data-src")
                if src and self._is_valid_image_url(src):
                    candidate = self._create_candidate(
                        url=src,
                        source_url="https://www.bing.com",
                        task=task,
                        rank=len(candidates),
                        title=img.get("alt")
                    )
                    candidates.append(candidate)

        # Also try image links
        for link in soup.select("a[href*='mediaurl=']"):
            if len(candidates) >= self.config.max_results_per_query:
                break

            href = link.get("href", "")
            parsed = urlparse(href)
            params = parse_qs(parsed.query)

            img_url = params.get("mediaurl", [None])[0]
            if img_url and self._is_valid_image_url(img_url):
                candidate = self._create_candidate(
                    url=img_url,
                    source_url="https://www.bing.com",
                    task=task,
                    rank=len(candidates),
                    title=None
                )
                candidates.append(candidate)

        return candidates

    def _get_fallback_engine(self) -> str:
        """Get the fallback search engine."""
        if self._current_engine == SearchEngine.GOOGLE:
            return SearchEngine.BING
        return SearchEngine.GOOGLE


# =============================================================================
# Convenience Functions
# =============================================================================

async def search_web(
    query: str,
    max_results: int = 20,
    engine: str = SearchEngine.GOOGLE
) -> List[ImageCandidate]:
    """
    Convenience function to search web for images.

    Args:
        query: Search query
        max_results: Maximum results to return
        engine: Search engine to use

    Returns:
        List of ImageCandidate objects
    """
    web_config = WebSearchConfig(primary_engine=engine)
    source = WebSearchSource(web_config=web_config)
    await source.initialize()

    try:
        task = SearchTask(
            id="direct_search",
            query_id="direct",
            step_id=None,
            step_name="Direct Web Search",
            primary_query=query,
            fallback_query=query,
            view_type="surgical field",
            structures=[]
        )

        candidates = await source.search(task)
        return candidates[:max_results]

    finally:
        await source.cleanup()

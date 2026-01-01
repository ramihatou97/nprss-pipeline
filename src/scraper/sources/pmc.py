"""
PubMed Central (PMC) Image Source

Uses NCBI E-utilities API to search for open-access medical figures.
- Free, no authentication required
- Rate limit: 3 requests/second (10/sec with API key)
- Returns CC-licensed figures from scientific articles

API Documentation: https://www.ncbi.nlm.nih.gov/books/NBK25500/
"""

import asyncio
import aiohttp
import logging
import time
import re
from typing import List, Optional, Dict, Any, Set, Tuple
from xml.etree import ElementTree as ET
from dataclasses import dataclass, field
from urllib.parse import quote_plus

from .base import ImageSource, SourceConfig, RateLimit
from ..metadata import SearchTask, ImageCandidate

logger = logging.getLogger(__name__)


# =============================================================================
# PMC Figure Filtering
# =============================================================================

@dataclass
class PMCFilterConfig:
    """
    Configuration for PMC figure filtering.

    Filters non-medical figures (PRISMA diagrams, flowcharts, tables, charts)
    based on caption and label content analysis.
    """
    enabled: bool = True
    rejection_keywords: Set[str] = field(default_factory=lambda: {
        # Study design diagrams
        "prisma", "consort", "strobe", "moose", "stard",
        "flow chart", "flowchart", "flow diagram", "study flow",
        "study design", "trial design", "selection process",
        "inclusion criteria", "exclusion criteria",
        "enrollment", "randomization", "allocation",
        # Statistical visualizations
        "forest plot", "funnel plot", "kaplan-meier", "kaplan meier",
        "roc curve", "receiver operating", "survival curve",
        "meta-analysis", "meta analysis", "pooled analysis",
        "odds ratio", "hazard ratio",
        # Data tables and charts
        "bar chart", "bar graph", "pie chart", "histogram",
        "scatter plot", "box plot", "boxplot", "violin plot",
        "baseline characteristics", "demographics",
        "patient characteristics", "clinical characteristics",
        "statistical analysis",
        # Table indicators
        "no. of cases", "number of cases", "no. of patients",
        "mean time", "mean age", "median age",
        "diagnosis and", "distribution of",
        "summary of patient", "summary of cases",
        "characteristics of patient", "characteristics of the study",
        # Non-image figure types
        "algorithm", "decision tree", "graphical abstract",
        "biorender", "created with biorender",
        "outstanding questions", "key points", "highlights",
        "author contributions", "conflict of interest",
    })
    rejection_label_patterns: List[str] = field(default_factory=lambda: [
        r"^table\s*\d*",           # Table 1, Table 2
        r"^supplementary",          # Supplementary Figure
        r"^additional\s*file",      # Additional File 1
        r"^appendix",               # Appendix A
        r"^s\d+\s*(fig|table)",     # S1 Fig, S2 Table
    ])
    log_rejections: bool = True


# =============================================================================
# PMC Configuration
# =============================================================================

def get_pmc_config(api_key: Optional[str] = None) -> SourceConfig:
    """
    Get optimized configuration for PMC.

    Args:
        api_key: Optional NCBI API key for higher rate limits

    Returns:
        SourceConfig tuned for PMC API
    """
    # With API key: 10 req/sec, without: 3 req/sec
    rate = 10.0 if api_key else 3.0

    return SourceConfig(
        enabled=True,
        rate_limit=RateLimit(
            requests_per_second=rate,
            burst_limit=5,
            cooldown_seconds=60.0,
            retry_after_429=120.0
        ),
        max_results_per_query=20,
        timeout_seconds=30.0,
        min_image_width=400,
        min_image_height=300,
        require_attribution=True
    )


# =============================================================================
# PMC Source Implementation
# =============================================================================

class PMCSource(ImageSource):
    """
    Image source using PubMed Central E-utilities API.

    Searches for open-access figures in medical literature.
    Excellent for:
    - Anatomical diagrams
    - Surgical technique illustrations
    - Medical imaging examples
    - Pathology images

    Usage:
        source = PMCSource()
        await source.initialize()
        candidates = await source.search(task)
        await source.cleanup()
    """

    # API endpoints
    ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    # PMC figure URL patterns
    PMC_IMAGE_BASE = "https://www.ncbi.nlm.nih.gov/pmc/articles"

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[SourceConfig] = None,
        filter_config: Optional[PMCFilterConfig] = None
    ):
        """
        Initialize PMC source.

        Args:
            api_key: Optional NCBI API key for higher rate limits
            config: Custom configuration (uses defaults if None)
            filter_config: Figure filtering configuration (uses defaults if None)
        """
        super().__init__(config or get_pmc_config(api_key))
        self.api_key = api_key
        self.filter_config = filter_config or PMCFilterConfig()
        self.session: Optional[aiohttp.ClientSession] = None

        # Pre-compile rejection patterns for efficiency
        self._rejection_patterns = [
            re.compile(pattern, re.IGNORECASE)
            for pattern in self.filter_config.rejection_label_patterns
        ]

        # Stats tracking for filtered figures
        self._filter_stats = {"rejected": 0, "accepted": 0, "rejection_reasons": {}}

    def get_source_type(self) -> str:
        return "pmc"

    async def initialize(self) -> None:
        """Initialize HTTP session."""
        if self.session is None:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self.session = aiohttp.ClientSession(timeout=timeout)
        self._initialized = True
        logger.info("PMC source initialized")

    async def cleanup(self) -> None:
        """Close HTTP session."""
        if self.session:
            await self.session.close()
            self.session = None
        self._initialized = False
        logger.info("PMC source cleaned up")

    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search PMC for figures matching the task.

        Strategy:
        1. Use ESearch to find articles matching query
        2. Fetch article metadata to extract figure URLs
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
            logger.debug(f"PMC search: {query}")

            # Rate limit
            await self._handle_rate_limit()

            # Search for articles
            article_ids = await self._search_articles(query)

            if not article_ids:
                logger.debug(f"No PMC articles found for: {task.step_name}")
                self._record_success(0, time.monotonic() - start_time)
                return []

            logger.debug(f"Found {len(article_ids)} PMC articles")

            # Fetch figures from top articles
            for pmcid in article_ids[:5]:  # Limit to top 5 articles
                await self._handle_rate_limit()
                figures = await self._fetch_article_figures(pmcid)

                for i, fig in enumerate(figures):
                    if len(candidates) >= self.config.max_results_per_query:
                        break

                    candidate = self._create_candidate(
                        url=fig["url"],
                        source_url=fig["article_url"],
                        task=task,
                        rank=len(candidates),
                        title=fig.get("label"),
                        caption=fig.get("caption"),
                        license_info="open-access",
                        attribution=fig.get("citation")
                    )
                    candidates.append(candidate)

            duration = time.monotonic() - start_time
            self._record_success(len(candidates), duration)
            logger.info(f"PMC found {len(candidates)} candidates in {duration:.1f}s")

            return candidates

        except aiohttp.ClientError as e:
            duration = time.monotonic() - start_time
            logger.error(f"PMC network error: {e}")
            self._record_error(duration)
            return []

        except Exception as e:
            duration = time.monotonic() - start_time
            logger.error(f"PMC search error: {e}")
            self._record_error(duration)
            return []

    def _build_query(self, task: SearchTask) -> str:
        """
        Build PMC search query from task.

        Combines:
        - Fallback query (more concise)
        - Structures for anatomical specificity
        - Open access filter

        Args:
            task: SearchTask

        Returns:
            PMC query string
        """
        parts = []

        # Use fallback query (more concise for API search)
        if task.fallback_query:
            parts.append(task.fallback_query)
        elif task.primary_query:
            # Extract key terms from primary query
            words = task.primary_query.split()[:8]
            parts.append(" ".join(words))

        # Add key structures
        if task.structures:
            structures_str = " OR ".join(task.structures[:3])
            parts.append(f"({structures_str})")

        # Add view type context
        view_mappings = {
            "surgical field": "surgery",
            "anatomy diagram": "anatomy",
            "instrument closeup": "surgical instruments",
            "intraoperative photo": "intraoperative",
            "cadaver dissection": "cadaver anatomy",
            "orientation overview": "surgical approach"
        }
        if task.view_type in view_mappings:
            parts.append(view_mappings[task.view_type])

        # Combine with open access filter
        query = " AND ".join(parts) if parts else "neurosurgery"
        query += " AND open access[filter]"

        return query

    async def _search_articles(self, query: str) -> List[str]:
        """
        Search for PMC articles using ESearch.

        Args:
            query: Search query

        Returns:
            List of PMC IDs
        """
        params = {
            "db": "pmc",
            "term": query,
            "retmax": 10,
            "retmode": "json",
            "sort": "relevance"
        }

        if self.api_key:
            params["api_key"] = self.api_key

        async with self.session.get(self.ESEARCH_URL, params=params) as response:
            if response.status == 429:
                self.rate_limiter.trigger_cooldown(self.config.rate_limit.retry_after_429)
                self._record_error(0, is_rate_limit=True)
                return []

            if response.status != 200:
                logger.warning(f"PMC ESearch returned {response.status}")
                return []

            data = await response.json()

        result = data.get("esearchresult", {})
        ids = result.get("idlist", [])

        return [f"PMC{id}" for id in ids]

    async def _fetch_article_figures(self, pmcid: str) -> List[Dict[str, Any]]:
        """
        Fetch figure information from a PMC article.

        Uses HTML scraping to get actual CDN image URLs (PMC changed their
        image hosting to use unpredictable hash paths). Falls back to XML
        for caption/label data when available.

        Args:
            pmcid: PMC article ID (e.g., "PMC1234567")

        Returns:
            List of figure dicts with url, caption, label, citation
        """
        figures = []
        article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"

        try:
            # Fetch article HTML to get actual CDN image URLs
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Accept': 'text/html,application/xhtml+xml',
            }

            async with self.session.get(article_url, headers=headers) as response:
                if response.status != 200:
                    logger.debug(f"Failed to fetch article HTML for {pmcid}: {response.status}")
                    return []

                html = await response.text()

            # Extract figure data from HTML
            # Look for figure elements with images and captions
            figure_pattern = re.compile(
                r'<figure[^>]*class="[^"]*fig[^"]*"[^>]*>.*?'
                r'<img[^>]*src=["\']([^"\']+)["\'][^>]*>.*?'
                r'(?:<figcaption[^>]*>(.*?)</figcaption>)?.*?</figure>',
                re.DOTALL | re.IGNORECASE
            )

            # Also find standalone CDN image URLs
            cdn_pattern = re.compile(r'https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^"\'>\s]+\.(?:jpg|jpeg|png|gif|webp)', re.IGNORECASE)

            # Extract caption patterns separately
            caption_pattern = re.compile(
                r'<div[^>]*class="[^"]*caption[^"]*"[^>]*>.*?<p[^>]*>(.*?)</p>',
                re.DOTALL | re.IGNORECASE
            )

            # Get all CDN URLs
            cdn_urls = cdn_pattern.findall(html)
            captions = caption_pattern.findall(html)

            # Clean up captions (remove HTML tags)
            tag_re = re.compile(r'<[^>]+>')
            captions = [tag_re.sub('', c).strip()[:500] for c in captions]

            seen_urls = set()
            for i, url in enumerate(cdn_urls):
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                # Get caption if available
                caption = captions[i] if i < len(captions) else None
                label = f"Figure {i + 1}"

                # Apply caption/label filter
                should_reject, reason = self._should_reject_figure(label, caption)
                self._log_filter_decision(label, should_reject, reason)

                if not should_reject:
                    figures.append({
                        "url": url,
                        "article_url": article_url,
                        "label": label,
                        "caption": caption,
                        "citation": f"PMCID: {pmcid}"
                    })

            logger.debug(f"Found {len(figures)} figures from {pmcid} (after filtering)")

        except Exception as e:
            logger.debug(f"Error fetching figures from {pmcid}: {e}")

        return figures[:10]  # Limit per article

    def _parse_figure(
        self,
        fig_elem: ET.Element,
        pmcid: str,
        citation: str
    ) -> Optional[Dict[str, Any]]:
        """
        Parse a figure element from PMC XML.

        Args:
            fig_elem: XML figure element
            pmcid: PMC article ID
            citation: Article citation for attribution

        Returns:
            Dict with figure info or None
        """
        # Get graphic href
        graphic = fig_elem.find(".//graphic")
        if graphic is None:
            return None

        href = graphic.get("{http://www.w3.org/1999/xlink}href")
        if not href:
            return None

        # Build URL
        fig_url = self._build_figure_url(pmcid, href)
        if not fig_url:
            return None

        # Get label and caption
        label_elem = fig_elem.find("label")
        label = label_elem.text if label_elem is not None else None

        caption_elem = fig_elem.find(".//caption")
        caption = None
        if caption_elem is not None:
            caption_parts = []
            for p in caption_elem.findall(".//p"):
                if p.text:
                    caption_parts.append(p.text)
            caption = " ".join(caption_parts)[:500] if caption_parts else None

        return {
            "url": fig_url,
            "article_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/",
            "label": label,
            "caption": caption,
            "citation": citation
        }

    def _should_reject_figure(
        self,
        label: Optional[str],
        caption: Optional[str]
    ) -> Tuple[bool, Optional[str]]:
        """
        Determine if a figure should be rejected based on caption/label filtering.

        Filters out non-medical figures like PRISMA diagrams, flowcharts,
        data tables, and statistical charts.

        Args:
            label: Figure label (e.g., "Figure 1", "PRISMA Flow Diagram")
            caption: Figure caption text

        Returns:
            Tuple of (should_reject: bool, reason: Optional[str])
        """
        if not self.filter_config.enabled:
            return False, None

        # Combine label and caption for keyword search
        search_text = ""
        if label:
            search_text += label.lower() + " "
        if caption:
            search_text += caption.lower()

        # Check rejection keywords
        for keyword in self.filter_config.rejection_keywords:
            if keyword in search_text:
                return True, f"keyword: {keyword}"

        # Check label patterns (e.g., "Table 1", "Supplementary Figure")
        if label:
            label_lower = label.lower().strip()
            for pattern in self._rejection_patterns:
                if pattern.match(label_lower):
                    return True, f"pattern: {pattern.pattern}"

        return False, None

    def _log_filter_decision(
        self,
        label: Optional[str],
        rejected: bool,
        reason: Optional[str]
    ) -> None:
        """Log and track filtering decision."""
        if rejected:
            self._filter_stats["rejected"] += 1
            if reason:
                self._filter_stats["rejection_reasons"][reason] = \
                    self._filter_stats["rejection_reasons"].get(reason, 0) + 1

            if self.filter_config.log_rejections:
                display_label = (label[:50] + "...") if label and len(label) > 50 else (label or "No label")
                logger.debug(f"PMC: Rejected figure '{display_label}' - {reason}")
        else:
            self._filter_stats["accepted"] += 1

    def get_filter_stats(self) -> Dict[str, Any]:
        """Return filtering statistics."""
        return {
            "filter_enabled": self.filter_config.enabled,
            "figures_rejected": self._filter_stats["rejected"],
            "figures_accepted": self._filter_stats["accepted"],
            "rejection_reasons": dict(self._filter_stats["rejection_reasons"])
        }

    def _build_figure_url(self, pmcid: str, href: str) -> Optional[str]:
        """
        Build full URL for a PMC figure.

        Args:
            pmcid: PMC article ID
            href: Relative figure path from XML

        Returns:
            Full URL or None
        """
        if not href:
            return None

        # Clean href
        href = href.strip()

        # Already a full URL
        if href.startswith("http"):
            return href

        # Common PMC figure URL pattern
        # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1234567/bin/figure-1.jpg
        pmcid_clean = pmcid.replace("PMC", "")

        # Try different URL patterns
        if "." in href:
            # Has extension
            return f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid_clean}/bin/{href}"
        else:
            # Try with common extensions
            return f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmcid_clean}/bin/{href}.jpg"

    async def _fetch_figures_from_html(self, pmcid: str) -> List[Dict[str, Any]]:
        """
        Fetch figure URLs by scraping the article HTML page.

        PMC now serves images from CDN with unpredictable hash paths.
        This method scrapes the actual HTML to get working image URLs.

        Args:
            pmcid: PMC article ID (e.g., "PMC1234567")

        Returns:
            List of figure dicts with url, caption, label
        """
        figures = []
        article_url = f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"

        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36',
                'Accept': 'text/html,application/xhtml+xml',
            }

            async with self.session.get(article_url, headers=headers) as response:
                if response.status != 200:
                    logger.debug(f"Failed to fetch article HTML: {response.status}")
                    return []

                html = await response.text()

            # Parse HTML to find figure images
            # Look for CDN image URLs (cdn.ncbi.nlm.nih.gov pattern)
            import re

            # Pattern for CDN image URLs
            cdn_pattern = r'https://cdn\.ncbi\.nlm\.nih\.gov/pmc/blobs/[^"\'>\s]+'
            cdn_urls = re.findall(cdn_pattern, html)

            # Also try to extract figure captions
            # Pattern: <figure>...<figcaption>CAPTION</figcaption>...</figure>
            figure_pattern = r'<figure[^>]*>.*?<img[^>]*src=["\']([^"\']+)["\'][^>]*>.*?(?:<figcaption[^>]*>(.*?)</figcaption>)?.*?</figure>'

            seen_urls = set()
            for url in cdn_urls:
                # Filter for actual image files
                if any(ext in url.lower() for ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp']):
                    if url not in seen_urls:
                        seen_urls.add(url)
                        figures.append({
                            "url": url,
                            "article_url": article_url,
                            "label": f"Figure {len(figures) + 1}",
                            "caption": None,  # Could parse from HTML if needed
                            "citation": f"PMCID: {pmcid}"
                        })

            logger.debug(f"Found {len(figures)} figures from HTML for {pmcid}")

        except Exception as e:
            logger.debug(f"Error fetching figures from HTML: {e}")

        return figures[:10]  # Limit per article

    def _extract_citation(self, root: ET.Element, pmcid: str) -> str:
        """
        Extract article citation for attribution.

        Args:
            root: XML root element
            pmcid: PMC ID

        Returns:
            Citation string
        """
        try:
            # Get article metadata
            article_meta = root.find(".//article-meta")
            if article_meta is None:
                return f"PMCID: {pmcid}"

            # Get title
            title_elem = article_meta.find(".//article-title")
            title = title_elem.text if title_elem is not None else "Unknown"

            # Get authors
            authors = []
            for contrib in article_meta.findall(".//contrib[@contrib-type='author']"):
                name = contrib.find(".//name")
                if name is not None:
                    surname = name.find("surname")
                    given = name.find("given-names")
                    if surname is not None:
                        author = surname.text
                        if given is not None:
                            author = f"{given.text} {author}"
                        authors.append(author)

            author_str = ", ".join(authors[:3])
            if len(authors) > 3:
                author_str += " et al."

            # Get journal
            journal_elem = root.find(".//journal-title")
            journal = journal_elem.text if journal_elem is not None else ""

            # Get year
            year_elem = article_meta.find(".//pub-date/year")
            year = year_elem.text if year_elem is not None else ""

            return f"{author_str}. {title}. {journal} {year}. {pmcid}"

        except Exception:
            return f"PMCID: {pmcid}"


# =============================================================================
# Convenience Functions
# =============================================================================

async def search_pmc(
    query: str,
    max_results: int = 20,
    api_key: Optional[str] = None
) -> List[ImageCandidate]:
    """
    Convenience function to search PMC.

    Args:
        query: Search query
        max_results: Maximum results to return
        api_key: Optional NCBI API key

    Returns:
        List of ImageCandidate objects
    """
    source = PMCSource(api_key=api_key)
    await source.initialize()

    try:
        task = SearchTask(
            id="direct_search",
            query_id="direct",
            step_id=None,
            step_name="Direct PMC Search",
            primary_query=query,
            fallback_query=query,
            view_type="anatomy diagram",
            structures=[]
        )

        candidates = await source.search(task)
        return candidates[:max_results]

    finally:
        await source.cleanup()

"""
Abstract Base Class for Image Sources

Defines the interface for all image acquisition sources:
- PMC (PubMed Central)
- Radiopaedia
- Web Search (Google/Bing)
"""

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Callable
from enum import Enum
from pathlib import Path

from ..metadata import SearchTask, ImageCandidate
from ..filters import should_reject_text, check_aspect_ratio, classify_image_type

logger = logging.getLogger(__name__)


# =============================================================================
# Rate Limiting
# =============================================================================

@dataclass
class RateLimit:
    """
    Rate limit configuration for a source.

    Attributes:
        requests_per_second: Max requests per second
        burst_limit: Max requests in burst
        cooldown_seconds: Cooldown after hitting limit
        retry_after_429: Seconds to wait after 429 response
    """
    requests_per_second: float = 1.0
    burst_limit: int = 3
    cooldown_seconds: float = 60.0
    retry_after_429: float = 120.0

    def delay_between_requests(self) -> float:
        """Calculate delay between requests in seconds."""
        return 1.0 / self.requests_per_second


class RateLimiter:
    """
    Async rate limiter for source requests.

    Uses token bucket algorithm with burst support.
    """

    def __init__(self, config: RateLimit):
        self.config = config
        self.tokens = config.burst_limit
        self.last_update = time.monotonic()
        self._lock = asyncio.Lock()
        self._cooldown_until = 0.0

    async def acquire(self) -> None:
        """
        Acquire permission to make a request.

        Blocks until a token is available.
        """
        async with self._lock:
            now = time.monotonic()

            # Check cooldown
            if now < self._cooldown_until:
                wait_time = self._cooldown_until - now
                logger.debug(f"Rate limit cooldown: waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                now = time.monotonic()

            # Replenish tokens
            elapsed = now - self.last_update
            self.tokens = min(
                self.config.burst_limit,
                self.tokens + elapsed * self.config.requests_per_second
            )
            self.last_update = now

            # Wait for token
            if self.tokens < 1:
                wait_time = (1 - self.tokens) / self.config.requests_per_second
                logger.debug(f"Rate limited: waiting {wait_time:.2f}s")
                await asyncio.sleep(wait_time)
                self.tokens = 1
                self.last_update = time.monotonic()

            self.tokens -= 1

    def trigger_cooldown(self, seconds: Optional[float] = None) -> None:
        """
        Trigger a cooldown period (e.g., after 429 response).

        Args:
            seconds: Custom cooldown duration. Uses config default if None.
        """
        cooldown = seconds or self.config.cooldown_seconds
        self._cooldown_until = time.monotonic() + cooldown
        logger.warning(f"Rate limit cooldown triggered: {cooldown}s")


# =============================================================================
# Source Configuration
# =============================================================================

class SourceType(str, Enum):
    """Types of image sources."""
    PMC = "pmc"
    RADIOPAEDIA = "radiopaedia"
    GOOGLE = "google"
    BING = "bing"
    WIKIMEDIA = "wikimedia"
    SNI = "sni"
    OPENSTAX = "openstax"


@dataclass
class SourceConfig:
    """
    Configuration for an image source.

    Attributes:
        enabled: Whether source is enabled
        rate_limit: Rate limiting configuration
        max_results_per_query: Max results to return per search
        timeout_seconds: Request timeout
        min_image_width: Minimum image width to accept
        min_image_height: Minimum image height to accept
        allowed_formats: Accepted image formats
        require_attribution: Whether attribution is required
        custom_headers: Custom HTTP headers
        proxy: Proxy URL (for stealth sources)
    """
    enabled: bool = True
    rate_limit: RateLimit = field(default_factory=RateLimit)
    max_results_per_query: int = 50
    timeout_seconds: float = 30.0
    min_image_width: int = 400
    min_image_height: int = 300
    allowed_formats: List[str] = field(default_factory=lambda: ["jpg", "jpeg", "png", "webp"])
    require_attribution: bool = False
    custom_headers: Dict[str, str] = field(default_factory=dict)
    proxy: Optional[str] = None


# =============================================================================
# Source Statistics
# =============================================================================

@dataclass
class SourceStats:
    """
    Runtime statistics for a source.

    Tracks success/failure rates for monitoring.
    """
    queries_attempted: int = 0
    queries_successful: int = 0
    candidates_found: int = 0
    errors: int = 0
    rate_limit_hits: int = 0
    total_time_seconds: float = 0.0

    @property
    def success_rate(self) -> float:
        if self.queries_attempted == 0:
            return 0.0
        return self.queries_successful / self.queries_attempted

    @property
    def avg_candidates_per_query(self) -> float:
        if self.queries_successful == 0:
            return 0.0
        return self.candidates_found / self.queries_successful

    def to_dict(self) -> Dict[str, Any]:
        return {
            "queries_attempted": self.queries_attempted,
            "queries_successful": self.queries_successful,
            "candidates_found": self.candidates_found,
            "errors": self.errors,
            "rate_limit_hits": self.rate_limit_hits,
            "success_rate": round(self.success_rate, 2),
            "avg_candidates_per_query": round(self.avg_candidates_per_query, 1),
            "total_time_seconds": round(self.total_time_seconds, 2)
        }


# =============================================================================
# Abstract Base Class
# =============================================================================

class ImageSource(ABC):
    """
    Abstract base class for image sources.

    All sources must implement:
    - search(): Find image candidates for a query
    - get_source_type(): Return source type identifier

    Sources should handle their own rate limiting and error recovery.
    """

    def __init__(self, config: Optional[SourceConfig] = None):
        """
        Initialize source.

        Args:
            config: Source configuration. Uses defaults if None.
        """
        self.config = config or SourceConfig()
        self.rate_limiter = RateLimiter(self.config.rate_limit)
        self.stats = SourceStats()
        self._initialized = False
        self.filters_enabled = True  # Master switch for filtering

    @abstractmethod
    async def search(self, task: SearchTask) -> List[ImageCandidate]:
        """
        Search for images matching the task.

        Args:
            task: SearchTask with query and metadata

        Returns:
            List of ImageCandidate objects (may be empty)

        Raises:
            Should not raise - return empty list on error
        """
        pass

    @abstractmethod
    def get_source_type(self) -> str:
        """
        Return source type identifier.

        Returns:
            One of: "pmc", "radiopaedia", "google", "bing"
        """
        pass

    async def initialize(self) -> None:
        """
        Initialize source resources (e.g., browser, session).

        Called once before first search. Override if needed.
        """
        self._initialized = True

    async def cleanup(self) -> None:
        """
        Clean up source resources.

        Called when source is no longer needed. Override if needed.
        """
        self._initialized = False

    # -------------------------------------------------------------------------
    # Filtering Hooks
    # -------------------------------------------------------------------------

    def _should_filter_candidate(self, candidate: ImageCandidate) -> bool:
        """
        Apply text-based filtering (Level 1). Returns True if should discard.

        Checks caption and title for rejection keywords.

        Args:
            candidate: ImageCandidate to check

        Returns:
            True if candidate should be filtered out
        """
        if not self.filters_enabled:
            return False

        reject, reason = should_reject_text(
            text=f"{candidate.title or ''} {candidate.caption or ''}",
            label=candidate.title
        )
        if reject:
            logger.debug(f"[{self.get_source_type()}] Filtered text: {reason}")
            return True

        return False

    async def _validate_downloaded_image(self, filepath: Path) -> bool:
        """
        Apply visual/geometric filtering (Levels 2 & 3). Returns True if valid.

        Checks aspect ratio and runs CLIP classification.

        Args:
            filepath: Path to downloaded image

        Returns:
            True if image passes validation
        """
        if not self.filters_enabled:
            return True

        try:
            from PIL import Image
            with Image.open(filepath) as img:
                width, height = img.size

            # Level 2: Aspect ratio check
            valid_ratio, reason = check_aspect_ratio(width, height)
            if not valid_ratio:
                logger.debug(f"[{self.get_source_type()}] Filtered geometry: {reason}")
                return False

            # Level 3: CLIP classification
            is_medical, conf, reason = classify_image_type(filepath)
            if not is_medical:
                logger.debug(f"[{self.get_source_type()}] Filtered visual: {reason}")
                return False

            return True

        except Exception as e:
            logger.warning(f"Validation failed for {filepath}: {e}")
            return True  # Fail-open: accept on error

    async def search_batch(
        self,
        tasks: List[SearchTask],
        on_progress: Optional[Callable[[str], None]] = None
    ) -> Dict[str, List[ImageCandidate]]:
        """
        Search for multiple tasks with progress reporting.

        Args:
            tasks: List of SearchTask objects
            on_progress: Optional callback for progress updates

        Returns:
            Dict mapping task.id to list of candidates
        """
        results = {}

        for i, task in enumerate(tasks):
            if on_progress:
                on_progress(f"[{self.get_source_type()}] {i+1}/{len(tasks)}: {task.step_name[:50]}")

            candidates = await self.search(task)
            results[task.id] = candidates

        return results

    def get_stats(self) -> SourceStats:
        """Return current statistics."""
        return self.stats

    def reset_stats(self) -> None:
        """Reset statistics."""
        self.stats = SourceStats()

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------

    def _create_candidate(
        self,
        url: str,
        source_url: str,
        task: SearchTask,
        rank: int,
        title: Optional[str] = None,
        caption: Optional[str] = None,
        alt_text: Optional[str] = None,
        license_info: Optional[str] = None,
        attribution: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None
    ) -> ImageCandidate:
        """
        Create ImageCandidate with common fields populated.

        Args:
            url: Image URL
            source_url: Page URL where image was found
            task: The SearchTask this candidate is for
            rank: Position in search results
            title: Optional title
            caption: Optional caption
            alt_text: Optional alt text
            license_info: Optional license type
            attribution: Optional attribution text
            width: Optional estimated width
            height: Optional estimated height

        Returns:
            ImageCandidate object
        """
        return ImageCandidate(
            url=url,
            source_type=self.get_source_type(),
            source_url=source_url,
            task_id=task.id,
            search_rank=rank,
            title=title,
            caption=caption,
            alt_text=alt_text,
            license=license_info,
            attribution=attribution,
            estimated_width=width,
            estimated_height=height
        )

    def _is_valid_image_url(self, url: str) -> bool:
        """
        Check if URL appears to be a valid image.

        Args:
            url: URL to check

        Returns:
            True if URL looks like an image
        """
        if not url:
            return False

        url_lower = url.lower()

        # Check extension
        valid_extensions = [".jpg", ".jpeg", ".png", ".webp", ".gif"]
        has_valid_ext = any(url_lower.endswith(ext) or f"{ext}?" in url_lower for ext in valid_extensions)

        # Check for common image URL patterns
        image_patterns = ["image", "img", "photo", "figure", "pic", "media"]
        has_image_pattern = any(pattern in url_lower for pattern in image_patterns)

        return has_valid_ext or has_image_pattern

    def _meets_size_requirements(
        self,
        width: Optional[int],
        height: Optional[int]
    ) -> bool:
        """
        Check if image meets minimum size requirements.

        Args:
            width: Image width (or None if unknown)
            height: Image height (or None if unknown)

        Returns:
            True if size is acceptable (or unknown)
        """
        if width is None or height is None:
            return True  # Accept unknown sizes, filter later

        return (
            width >= self.config.min_image_width and
            height >= self.config.min_image_height
        )

    async def _handle_rate_limit(self) -> None:
        """Wait for rate limiter before making request."""
        await self.rate_limiter.acquire()

    def _record_success(self, candidates_found: int, duration: float) -> None:
        """Record successful query."""
        self.stats.queries_attempted += 1
        self.stats.queries_successful += 1
        self.stats.candidates_found += candidates_found
        self.stats.total_time_seconds += duration

    def _record_error(self, duration: float, is_rate_limit: bool = False) -> None:
        """Record failed query."""
        self.stats.queries_attempted += 1
        self.stats.errors += 1
        self.stats.total_time_seconds += duration
        if is_rate_limit:
            self.stats.rate_limit_hits += 1


# =============================================================================
# Context Manager Support
# =============================================================================

class SourceManager:
    """
    Manages multiple image sources with automatic lifecycle handling.

    Usage:
        async with SourceManager([PMCSource(), GoogleSource()]) as sources:
            for source in sources:
                results = await source.search(task)
    """

    def __init__(self, sources: List[ImageSource]):
        self.sources = sources

    async def __aenter__(self) -> List[ImageSource]:
        for source in self.sources:
            await source.initialize()
        return self.sources

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        for source in self.sources:
            try:
                await source.cleanup()
            except Exception as e:
                logger.error(f"Error cleaning up {source.get_source_type()}: {e}")

    def get_enabled(self) -> List[ImageSource]:
        """Return only enabled sources."""
        return [s for s in self.sources if s.config.enabled]

    def get_stats(self) -> Dict[str, Dict]:
        """Return stats for all sources."""
        return {
            source.get_source_type(): source.get_stats().to_dict()
            for source in self.sources
        }

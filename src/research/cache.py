"""
File-based caching layer for Procedure Generation

Caches generated procedures to avoid redundant LLM calls.
Default TTL: 24 hours
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class ProcedureCache:
    """
    File-based cache for procedure generation results.

    Stores results as JSON files with metadata for TTL management.

    Usage:
        cache = ProcedureCache()

        # Check cache
        result = cache.get(topic, config_hash)
        if result:
            return result

        # Generate and cache
        result = await generator.generate(topic)
        cache.set(topic, config_hash, result)
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        ttl_hours: int = 24
    ):
        """
        Initialize the cache.

        Args:
            cache_dir: Directory to store cache files. Defaults to ./cache/procedures
            ttl_hours: Time-to-live in hours. Default 24 hours.
        """
        self.cache_dir = cache_dir or Path("./cache/procedures")
        self.ttl_seconds = ttl_hours * 3600
        self._ensure_cache_dir()

    def _ensure_cache_dir(self):
        """Create cache directory if it doesn't exist"""
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, cache_key: str) -> Path:
        """Get path for a cache entry"""
        return self.cache_dir / f"{cache_key}.json"

    def get(self, topic: str, config_hash: str) -> Optional[dict]:
        """
        Get cached result if valid.

        Args:
            topic: Procedure topic
            config_hash: Hash of generator config

        Returns:
            Cached result dict or None if not found/expired
        """
        from .utils import generate_cache_key

        cache_key = generate_cache_key(topic, {"_hash": config_hash})
        cache_path = self._get_cache_path(cache_key)

        if not cache_path.exists():
            logger.debug(f"Cache miss: {topic} (not found)")
            return None

        try:
            with open(cache_path, 'r') as f:
                cached = json.load(f)

            # Check TTL
            cached_at = cached.get("_cached_at", 0)
            age_seconds = time.time() - cached_at

            if age_seconds > self.ttl_seconds:
                logger.debug(f"Cache miss: {topic} (expired, age={age_seconds/3600:.1f}h)")
                self._delete(cache_path)
                return None

            logger.info(f"Cache hit: {topic} (age={age_seconds/3600:.1f}h)")

            # Remove metadata before returning
            result = cached.copy()
            result.pop("_cached_at", None)
            result.pop("_topic", None)
            result.pop("_config_hash", None)

            return result

        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Cache read error: {e}")
            self._delete(cache_path)
            return None

    def set(
        self,
        topic: str,
        config_hash: str,
        result: dict,
        extra_metadata: Optional[dict] = None
    ):
        """
        Cache a result.

        Args:
            topic: Procedure topic
            config_hash: Hash of generator config
            result: Result dict to cache
            extra_metadata: Optional additional metadata to store
        """
        from .utils import generate_cache_key

        cache_key = generate_cache_key(topic, {"_hash": config_hash})
        cache_path = self._get_cache_path(cache_key)

        # Add cache metadata
        cached = result.copy()
        cached["_cached_at"] = time.time()
        cached["_topic"] = topic
        cached["_config_hash"] = config_hash
        cached["_cached_at_iso"] = datetime.now().isoformat()

        if extra_metadata:
            cached["_extra"] = extra_metadata

        try:
            with open(cache_path, 'w') as f:
                json.dump(cached, f, indent=2)
            logger.info(f"Cached: {topic} -> {cache_path.name}")
        except IOError as e:
            logger.warning(f"Cache write error: {e}")

    def _delete(self, cache_path: Path):
        """Delete a cache entry"""
        try:
            cache_path.unlink(missing_ok=True)
        except IOError:
            pass

    def clear(self):
        """Clear all cached entries"""
        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
                count += 1
            except IOError:
                pass
        logger.info(f"Cleared {count} cache entries")

    def cleanup_expired(self) -> int:
        """
        Remove all expired cache entries.

        Returns:
            Number of entries removed
        """
        count = 0
        now = time.time()

        for cache_file in self.cache_dir.glob("*.json"):
            try:
                with open(cache_file, 'r') as f:
                    cached = json.load(f)

                cached_at = cached.get("_cached_at", 0)
                if now - cached_at > self.ttl_seconds:
                    cache_file.unlink()
                    count += 1
            except (json.JSONDecodeError, IOError):
                # Remove corrupted files
                cache_file.unlink(missing_ok=True)
                count += 1

        if count > 0:
            logger.info(f"Cleaned up {count} expired cache entries")

        return count

    def stats(self) -> dict:
        """
        Get cache statistics.

        Returns:
            Dict with cache stats
        """
        total = 0
        valid = 0
        expired = 0
        total_size = 0
        now = time.time()

        for cache_file in self.cache_dir.glob("*.json"):
            total += 1
            total_size += cache_file.stat().st_size

            try:
                with open(cache_file, 'r') as f:
                    cached = json.load(f)

                cached_at = cached.get("_cached_at", 0)
                if now - cached_at <= self.ttl_seconds:
                    valid += 1
                else:
                    expired += 1
            except (json.JSONDecodeError, IOError):
                expired += 1

        return {
            "total_entries": total,
            "valid_entries": valid,
            "expired_entries": expired,
            "total_size_mb": round(total_size / (1024 * 1024), 2),
            "cache_dir": str(self.cache_dir),
            "ttl_hours": self.ttl_seconds / 3600
        }

    def list_entries(self) -> list[dict]:
        """
        List all cache entries with metadata.

        Returns:
            List of entry info dicts
        """
        entries = []
        now = time.time()

        for cache_file in self.cache_dir.glob("*.json"):
            try:
                with open(cache_file, 'r') as f:
                    cached = json.load(f)

                cached_at = cached.get("_cached_at", 0)
                age_hours = (now - cached_at) / 3600
                is_valid = age_hours <= (self.ttl_seconds / 3600)

                entries.append({
                    "topic": cached.get("_topic", "unknown"),
                    "cached_at": cached.get("_cached_at_iso", "unknown"),
                    "age_hours": round(age_hours, 1),
                    "valid": is_valid,
                    "file": cache_file.name,
                    "size_kb": round(cache_file.stat().st_size / 1024, 1)
                })
            except (json.JSONDecodeError, IOError):
                entries.append({
                    "topic": "corrupted",
                    "file": cache_file.name,
                    "valid": False
                })

        return sorted(entries, key=lambda x: x.get("age_hours", 999))


# =============================================================================
# Convenience Functions
# =============================================================================

_default_cache: Optional[ProcedureCache] = None


def get_default_cache(ttl_hours: int = 24) -> ProcedureCache:
    """
    Get or create the default cache instance.

    Args:
        ttl_hours: TTL for new cache (ignored if already exists)

    Returns:
        ProcedureCache instance
    """
    global _default_cache
    if _default_cache is None:
        _default_cache = ProcedureCache(ttl_hours=ttl_hours)
    return _default_cache


def cache_result(topic: str, config_hash: str, result: dict):
    """
    Cache a result using the default cache.

    Args:
        topic: Procedure topic
        config_hash: Config hash
        result: Result to cache
    """
    get_default_cache().set(topic, config_hash, result)


def get_cached(topic: str, config_hash: str) -> Optional[dict]:
    """
    Get a cached result using the default cache.

    Args:
        topic: Procedure topic
        config_hash: Config hash

    Returns:
        Cached result or None
    """
    return get_default_cache().get(topic, config_hash)

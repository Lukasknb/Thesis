"""
OCR Cache Manager for caching OCR results to improve development workflow.

This module provides a content-based caching system for OCR results to avoid
re-processing identical images during development and testing phases.
"""

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from datetime import datetime, timedelta

from config_manager import get_logger


logger = get_logger(__name__)


class OCRCacheManager:
    """
    Manages caching of OCR results using content-based hashing.

    Features:
    - Content-based cache keys using SHA-256 hashing
    - Configurable cache directory and TTL
    - Cache hit/miss statistics tracking
    - Automatic cache invalidation based on TTL
    - Metadata storage with timestamps and OCR parameters
    """

    def __init__(self, cache_dir: str = "../cache/ocr", cache_ttl_hours: int = 168):
        """
        Initialize OCR cache manager.

        Args:
            cache_dir: Directory to store cache files
            cache_ttl_hours: Time-to-live in hours (default: 168 = 1 week)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_ttl_hours = cache_ttl_hours
        self.cache_ttl = timedelta(hours=cache_ttl_hours)

        # Create cache directory if it doesn't exist
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Statistics tracking
        self.stats = {
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_stores": 0,
            "cache_invalidations": 0,
        }

        logger.debug(
            "OCR Cache Manager initialized - Cache dir: %s, TTL: %d hours",
            self.cache_dir,
            cache_ttl_hours,
        )

    def _generate_cache_key(self, image_path: str, ocr_config: Dict[str, Any]) -> str:
        """
        Generate a content-based cache key using SHA-256 hashing.

        Args:
            image_path: Path to the image file
            ocr_config: OCR configuration parameters

        Returns:
            Hex string cache key
        """
        # Read image file content
        try:
            with open(image_path, "rb") as f:
                image_content = f.read()
        except Exception as e:
            logger.error("Failed to read image for cache key generation: %s", e)
            raise

        # Create hash from image content and OCR config
        hasher = hashlib.sha256()
        hasher.update(image_content)

        # Include OCR configuration in hash to handle different OCR settings
        config_str = json.dumps(ocr_config, sort_keys=True, separators=(",", ":"))
        hasher.update(config_str.encode("utf-8"))

        return hasher.hexdigest()

    def _get_cache_file_path(self, cache_key: str) -> Path:
        """Get the file path for a cache entry."""
        return self.cache_dir / f"{cache_key}.json"

    def _is_cache_valid(self, cache_metadata: Dict[str, Any]) -> bool:
        """
        Check if a cache entry is still valid based on TTL.

        Args:
            cache_metadata: Cache metadata dictionary

        Returns:
            True if cache entry is valid, False otherwise
        """
        try:
            cached_time = datetime.fromisoformat(cache_metadata["cached_at"])
            return datetime.now() - cached_time < self.cache_ttl
        except (KeyError, ValueError) as e:
            logger.debug("Invalid cache metadata: %s", e)
            return False

    def get_cached_ocr_result(
        self, image_path: str, ocr_config: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve cached OCR result if available and valid.

        Args:
            image_path: Path to the image file
            ocr_config: OCR configuration parameters

        Returns:
            Cached OCR result dictionary or None if not found/invalid
        """
        try:
            cache_key = self._generate_cache_key(image_path, ocr_config)
            cache_file = self._get_cache_file_path(cache_key)

            if not cache_file.exists():
                self.stats["cache_misses"] += 1
                logger.debug("Cache miss - no file: %s", Path(image_path).name)
                return None

            # Load cache entry
            with open(cache_file, "r", encoding="utf-8") as f:
                cache_entry = json.load(f)

            # Validate cache entry structure
            if not all(key in cache_entry for key in ["metadata", "ocr_result"]):
                logger.debug("Invalid cache entry structure: %s", cache_file.name)
                self._remove_cache_entry(cache_file)
                self.stats["cache_invalidations"] += 1
                self.stats["cache_misses"] += 1
                return None

            # Check if cache is still valid
            if not self._is_cache_valid(cache_entry["metadata"]):
                logger.debug("Cache expired: %s", Path(image_path).name)
                self._remove_cache_entry(cache_file)
                self.stats["cache_invalidations"] += 1
                self.stats["cache_misses"] += 1
                return None

            # Cache hit!
            self.stats["cache_hits"] += 1
            logger.debug(
                "Cache hit: %s (saved %.1fs)",
                Path(image_path).name,
                cache_entry["metadata"].get("ocr_time_ms", 0) / 1000,
            )

            return cache_entry["ocr_result"]

        except Exception as e:
            logger.error("Error retrieving cached OCR result: %s", e)
            self.stats["cache_misses"] += 1
            return None

    def store_ocr_result(
        self,
        image_path: str,
        ocr_config: Dict[str, Any],
        ocr_result: Dict[str, Any],
        ocr_time_ms: float,
    ) -> bool:
        """
        Store OCR result in cache.

        Args:
            image_path: Path to the image file
            ocr_config: OCR configuration parameters
            ocr_result: OCR result to cache
            ocr_time_ms: Time taken for OCR processing in milliseconds

        Returns:
            True if successfully stored, False otherwise
        """
        try:
            cache_key = self._generate_cache_key(image_path, ocr_config)
            cache_file = self._get_cache_file_path(cache_key)

            # Prepare cache entry
            cache_entry = {
                "metadata": {
                    "image_path": str(image_path),
                    "image_name": Path(image_path).name,
                    "cached_at": datetime.now().isoformat(),
                    "cache_key": cache_key,
                    "ocr_config": ocr_config,
                    "ocr_time_ms": ocr_time_ms,
                    "ttl_hours": self.cache_ttl_hours,
                },
                "ocr_result": ocr_result,
            }

            # Write cache entry
            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump(cache_entry, f, indent=2, ensure_ascii=False, default=str)

            self.stats["cache_stores"] += 1
            logger.debug(
                "OCR result cached: %s (%.1fs)",
                Path(image_path).name,
                ocr_time_ms / 1000,
            )

            return True

        except Exception as e:
            logger.error("Error storing OCR result in cache: %s", e)
            return False

    def _remove_cache_entry(self, cache_file: Path) -> bool:
        """
        Remove a cache entry file.

        Args:
            cache_file: Path to cache file to remove

        Returns:
            True if successfully removed, False otherwise
        """
        try:
            cache_file.unlink()
            return True
        except Exception as e:
            logger.error("Error removing cache entry %s: %s", cache_file.name, e)
            return False

    def clear_cache(self) -> int:
        """
        Clear all cache entries.

        Returns:
            Number of cache entries removed
        """
        removed_count = 0
        try:
            for cache_file in self.cache_dir.glob("*.json"):
                if self._remove_cache_entry(cache_file):
                    removed_count += 1

            logger.info("Cleared %d cache entries", removed_count)

            # Reset statistics
            self.stats = {
                "cache_hits": 0,
                "cache_misses": 0,
                "cache_stores": 0,
                "cache_invalidations": removed_count,
            }

        except Exception as e:
            logger.error("Error clearing cache: %s", e)

        return removed_count

    def cleanup_expired_entries(self) -> int:
        """
        Remove expired cache entries.

        Returns:
            Number of expired entries removed
        """
        removed_count = 0
        try:
            for cache_file in self.cache_dir.glob("*.json"):
                try:
                    with open(cache_file, "r", encoding="utf-8") as f:
                        cache_entry = json.load(f)

                    if "metadata" in cache_entry and not self._is_cache_valid(
                        cache_entry["metadata"]
                    ):
                        if self._remove_cache_entry(cache_file):
                            removed_count += 1
                            self.stats["cache_invalidations"] += 1

                except Exception as e:
                    logger.debug(
                        "Error checking cache entry %s: %s", cache_file.name, e
                    )
                    # Remove corrupted cache entries
                    if self._remove_cache_entry(cache_file):
                        removed_count += 1
                        self.stats["cache_invalidations"] += 1

            if removed_count > 0:
                logger.info("Cleaned up %d expired cache entries", removed_count)

        except Exception as e:
            logger.error("Error during cache cleanup: %s", e)

        return removed_count

    def get_cache_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        total_requests = self.stats["cache_hits"] + self.stats["cache_misses"]
        hit_rate = (
            (self.stats["cache_hits"] / total_requests * 100)
            if total_requests > 0
            else 0
        )

        # Count current cache entries
        cache_entries = len(list(self.cache_dir.glob("*.json")))

        # Calculate cache directory size
        cache_size_bytes = sum(f.stat().st_size for f in self.cache_dir.glob("*.json"))
        cache_size_mb = cache_size_bytes / (1024 * 1024)

        return {
            "cache_hits": self.stats["cache_hits"],
            "cache_misses": self.stats["cache_misses"],
            "cache_stores": self.stats["cache_stores"],
            "cache_invalidations": self.stats["cache_invalidations"],
            "total_requests": total_requests,
            "hit_rate_percent": round(hit_rate, 1),
            "cache_entries": cache_entries,
            "cache_size_mb": round(cache_size_mb, 2),
            "cache_dir": str(self.cache_dir),
            "ttl_hours": self.cache_ttl_hours,
        }

    def print_cache_stats(self) -> None: ...

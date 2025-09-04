"""
Cached OCR Mixin for adding OCR caching functionality to processors.

This module provides a mixin class that can be inherited by OCR processors
to add transparent OCR result caching capabilities.
"""

import logging
import time
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

from .ocr_cache_manager import OCRCacheManager

from config_manager import get_logger


logger = get_logger(__name__)


class CachedOCRMixin:
    """
    Mixin class that adds OCR caching functionality to processors.

    This mixin provides transparent caching for OCR operations, automatically
    handling cache hits/misses and timing separation between OCR and LLM processing.

    Usage:
        class MyProcessor(CachedOCRMixin, BaseProcessor):
            def __init__(self, config):
                super().__init__(config)
                self._init_ocr_cache()  # Initialize caching

            def _perform_ocr_extraction(self, image_path, ocr_config):
                # Implementation of actual OCR extraction
                return ocr_result_dict
    """

    def _init_ocr_cache(
        self,
        cache_dir: str = "../cache/ocr",
        cache_ttl_hours: int = 168,
        enable_caching: bool = True,
    ) -> None:
        """
        Initialize OCR caching for this processor.

        Args:
            cache_dir: Directory to store cache files
            cache_ttl_hours: Time-to-live in hours (default: 168 = 1 week)
            enable_caching: Whether to enable caching (default: True)
        """
        self.enable_ocr_caching = enable_caching

        if self.enable_ocr_caching:
            try:
                self.ocr_cache_manager = OCRCacheManager(cache_dir, cache_ttl_hours)
                logger.debug("OCR caching enabled for %s", self.__class__.__name__)
            except Exception as e:
                logger.warning(
                    "Failed to initialize OCR cache, disabling caching: %s", e
                )
                self.enable_ocr_caching = False
                self.ocr_cache_manager = None
        else:
            self.ocr_cache_manager = None
            logger.debug("OCR caching disabled for %s", self.__class__.__name__)

    def _get_ocr_config_for_caching(self) -> Dict[str, Any]:
        """
        Get OCR configuration parameters for cache key generation.

        This method should be overridden by subclasses to include
        OCR-specific configuration parameters that affect the OCR output.
        Processor-specific information is excluded to enable cache sharing.

        Returns:
            Dictionary of OCR configuration parameters
        """
        # Only include OCR parameters that affect the actual OCR output
        # Exclude processor-specific info to enable cache sharing between processors
        base_config = {}

        # Include common OCR parameters if available
        if hasattr(self, "ocr_lang"):
            base_config["ocr_lang"] = self.ocr_lang
        if hasattr(self, "use_angle_cls"):
            base_config["use_angle_cls"] = self.use_angle_cls
        if hasattr(self, "use_textline_orientation"):
            base_config["use_textline_orientation"] = self.use_textline_orientation
        if hasattr(self, "det_db_thresh"):
            base_config["det_db_thresh"] = self.det_db_thresh
        if hasattr(self, "det_db_unclip_ratio"):
            base_config["det_db_unclip_ratio"] = self.det_db_unclip_ratio

        return base_config

    def _perform_ocr_extraction(self, image_path: str) -> Dict[str, Any]:
        """
        Abstract method for performing OCR extraction.

        This method must be implemented by subclasses to perform the actual
        OCR processing. The result will be automatically cached.

        Args:
            image_path: Path to the image file

        Returns:
            Dictionary containing OCR extraction results

        Raises:
            NotImplementedError: If not implemented by subclass
        """
        raise NotImplementedError(
            "Subclasses must implement _perform_ocr_extraction method"
        )

    def extract_text_with_caching(
        self, image_path: str
    ) -> Tuple[Dict[str, Any], float]:
        """
        Extract text from image with automatic caching.

        This method handles the caching logic transparently, returning cached
        results when available or performing OCR and caching the results.

        Args:
            image_path: Path to the image file

        Returns:
            Tuple of (ocr_result_dict, ocr_time_ms)

        Note:
            When cache hit occurs, ocr_time_ms will be 0 to avoid inflating
            timing measurements. The actual OCR time is logged separately.
        """
        ocr_start_time = time.time()

        if not self.enable_ocr_caching or not self.ocr_cache_manager:
            # Caching disabled - perform OCR directly
            ocr_result = self._perform_ocr_extraction(image_path)
            ocr_time_ms = (time.time() - ocr_start_time) * 1000
            return ocr_result, ocr_time_ms

        # Get OCR configuration for cache key
        ocr_config = self._get_ocr_config_for_caching()

        # Try to get cached result first
        cached_result = self.ocr_cache_manager.get_cached_ocr_result(
            image_path, ocr_config
        )

        if cached_result is not None:
            # Cache hit - return cached result with 0 OCR time
            logger.info(
                "🔄 Cache hit - Using cached OCR result for %s", Path(image_path).name
            )
            return cached_result, 0.0

        # Cache miss - perform OCR
        logger.info("⚡ Cache miss - Performing OCR for %s", Path(image_path).name)
        ocr_result = self._perform_ocr_extraction(image_path)
        ocr_time_ms = (time.time() - ocr_start_time) * 1000

        # Store result in cache
        self.ocr_cache_manager.store_ocr_result(
            image_path, ocr_config, ocr_result, ocr_time_ms
        )
        logger.info(
            "💾 Cached OCR result for %s (OCR time: %.1fms)",
            Path(image_path).name,
            ocr_time_ms,
        )

        return ocr_result, ocr_time_ms

    def get_ocr_cache_stats(self) -> Optional[Dict[str, Any]]:
        """
        Get OCR cache statistics.

        Returns:
            Dictionary with cache statistics or None if caching disabled
        """
        if self.enable_ocr_caching and self.ocr_cache_manager:
            return self.ocr_cache_manager.get_cache_stats()
        return None

    def print_ocr_cache_stats(self) -> None:
        """Print OCR cache statistics in a readable format."""
        if self.enable_ocr_caching and self.ocr_cache_manager:
            print(f"\nOCR Cache Statistics for {self.__class__.__name__}:")
            self.ocr_cache_manager.print_cache_stats()
        else:
            print(f"\nOCR caching is disabled for {self.__class__.__name__}")

    def clear_ocr_cache(self) -> int:
        """
        Clear OCR cache for this processor.

        Returns:
            Number of cache entries removed, or 0 if caching disabled
        """
        if self.enable_ocr_caching and self.ocr_cache_manager:
            return self.ocr_cache_manager.clear_cache()
        return 0

    def cleanup_expired_ocr_cache(self) -> int:
        """
        Clean up expired OCR cache entries.

        Returns:
            Number of expired entries removed, or 0 if caching disabled
        """
        if self.enable_ocr_caching and self.ocr_cache_manager:
            return self.ocr_cache_manager.cleanup_expired_entries()
        return 0


class CachedPaddleOCRMixin(CachedOCRMixin):
    """
    Specialized mixin for PaddleOCR-based processors.

    This mixin extends CachedOCRMixin with PaddleOCR-specific configuration
    parameters for more accurate cache key generation.
    """

    def _get_ocr_config_for_caching(self) -> Dict[str, Any]:
        """
        Get PaddleOCR-specific configuration for cache key generation.

        Returns:
            Dictionary with PaddleOCR configuration parameters
        """
        config = super()._get_ocr_config_for_caching()

        # Add PaddleOCR-specific parameters that affect OCR output
        paddle_config = {
            "ocr_type": "paddleocr",
        }

        # Include PaddleOCR configuration if available (avoid duplicating from parent)
        if hasattr(self, "use_gpu") and "use_gpu" not in config:
            paddle_config["use_gpu"] = getattr(self, "use_gpu", False)

        # Only add parameters not already included by parent class
        # (parent already includes ocr_lang, use_angle_cls, det_db_thresh, etc.)

        config.update(paddle_config)
        return config

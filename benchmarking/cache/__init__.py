"""
OCR Caching Module for the benchmarking framework.

This module provides caching functionality for OCR operations to improve
development workflow and reduce redundant processing costs.
"""

from .ocr_cache_manager import OCRCacheManager
from .cached_ocr_mixin import CachedOCRMixin, CachedPaddleOCRMixin

__all__ = [
    'OCRCacheManager',
    'CachedOCRMixin',
    'CachedPaddleOCRMixin'
]
"""
OpenAI Enhanced Processor for OCR Benchmarking Framework

This module implements an enhanced OpenAI approach based on the 30_12_24.py implementation.
It features German-optimized prompts with detailed field descriptions for improved accuracy
on German receipts and European formats. Includes OCR result caching for improved
development workflow and reduced processing costs.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

# Optional imports with graceful fallback
try:
    import cv2
    from paddleocr import PaddleOCR

    PADDLE_AVAILABLE = True
except ImportError as e:
    logging.warning("PaddleOCR dependencies not available: %s", e)
    PADDLE_AVAILABLE = False
    cv2 = None
    PaddleOCR = None

from openai import OpenAI

from base_framework import (
    OCRApproach,
    ProcessingResult,
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
)
from .standardized_schema import (
    get_standardized_schema,
    convert_standardized_to_framework_format,
    get_extraction_prompt,
)
from cache import CachedPaddleOCRMixin

from config_manager import get_logger


logger = get_logger(__name__)


def _requires_max_completion_tokens(model: str) -> bool:
    """
    Determine if the model requires max_completion_tokens instead of max_tokens.

    Args:
        model: The model name

    Returns:
        bool: True if the model requires max_completion_tokens
    """
    model_lower = model.lower()

    # Models that require max_completion_tokens
    completion_token_models = [
        "gpt-5",  # but not gpt-5-chat-latest
        "gpt-5-mini",
        "gpt-5-nano",
        "o1-mini",
        "o3-mini",
        "o4-mini",
    ]

    # Check exact matches and prefixes
    for pattern in completion_token_models:
        if model_lower == pattern or (
            pattern == "gpt-5"
            and model_lower.startswith("gpt-5")
            and "chat-latest" not in model_lower
        ):
            return True

    return False


def _is_reasoning_model(model: str) -> bool:
    """
    Determine if the model is a reasoning model that supports reasoning parameter.

    Args:
        model: The model name to check

    Returns:
        bool: True if the model is a reasoning model
    """
    model_lower = model.lower()

    # All GPT-5 models are reasoning models
    if model_lower.startswith("gpt-5"):
        return True

    # Other reasoning models
    other_reasoning_models = ["o1-mini", "o1-preview", "o3-mini"]
    return any(m in model_lower for m in other_reasoning_models)


def _supports_system_messages(model: str) -> bool:
    """
    Determine if the model supports system messages.

    Args:
        model: The model name

    Returns:
        bool: True if the model supports system messages
    """
    model_lower = model.lower()

    # Models that do NOT support system messages
    no_system_models = ["o1-mini", "o1-preview", "o3-mini"]

    # Check if model doesn't support system messages
    for pattern in no_system_models:
        if model_lower == pattern or model_lower.startswith(pattern):
            return False

    return True


def _supports_function_calling(model: str) -> bool:
    """
    Determine if the model supports function calling.

    Args:
        model: The model name

    Returns:
        bool: True if the model supports function calling
    """
    model_lower = model.lower()

    # Models that do NOT support function calling
    no_function_models = ["o1-mini", "o1-preview", "o3-mini"]

    # Check if model doesn't support function calling
    for pattern in no_function_models:
        if model_lower == pattern or model_lower.startswith(pattern):
            return False

    return True


class OpenAIEnhancedApproach(CachedPaddleOCRMixin, OCRApproach):
    """
    Enhanced OpenAI implementation with German-optimized prompts.

    This approach:
    1. Uses German language prompts for better understanding
    2. Has detailed field descriptions for complex extraction rules
    3. Separates street names from numbers for better address parsing
    4. Optimized for European receipt formats
    5. Enhanced error handling and field validation
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Get the configured name or fall back to class default
        name = config.get("name", "OpenAI Enhanced") if config else "OpenAI Enhanced"
        super().__init__(name, config)

        # Configuration
        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-4o-mini")
        self.results_file = self.config.get("results_file")

        # Language and region settings
        self.language = self.config.get("language", "german")
        self.currency_default = self.config.get("currency_default", "EUR")

        # OCR configuration
        self.ocr_lang = self.config.get("ocr_lang", "german")
        self.use_textline_orientation = self.config.get(
            "use_textline_orientation", True
        )
        self.text_extraction_method = self.config.get(
            "text_extraction_method", "paddleocr"
        )

        # Image preprocessing configuration
        self.enable_image_downscaling = self.config.get(
            "enable_image_downscaling", True
        )
        self.max_image_dimension = self.config.get("max_image_dimension", 1600)
        self.downscaling_quality = self.config.get(
            "downscaling_quality", 85
        )  # JPEG quality 1-100

        # Initialize OCR caching
        cache_config = self.config.get("caching", {})
        self._init_ocr_cache(
            cache_dir=cache_config.get("cache_dir", "../cache/ocr"),
            cache_ttl_hours=cache_config.get("ttl_hours", 168),
            enable_caching=cache_config.get("enabled", True),
        )

        # Components
        self.client: Optional[OpenAI] = None
        self.ocr: Optional[PaddleOCR] = None

        # Results storage
        self.results_list = []

        # Cost tracking (per 1M tokens)
        self.input_cost_per_1m = 0.15
        self.output_cost_per_1m = 0.60

    def setup(self) -> bool:
        """Initialize OpenAI client and PaddleOCR."""
        try:
            if not self.api_key:
                logger.error("OpenAI API key not provided")
                return False

            # Initialize OpenAI client
            self.client = OpenAI(api_key=self.api_key)

            # Initialize PaddleOCR if available and method is paddleocr
            if self.text_extraction_method == "paddleocr":
                if not PADDLE_AVAILABLE:
                    logger.error(
                        "PaddleOCR not available but required for text extraction"
                    )
                    logger.error(
                        "Install with: pip install paddlepaddle paddleocr opencv-python"
                    )
                    logger.error(
                        "See: https://github.com/PaddlePaddle/PaddleOCR#installation"
                    )
                    return False

                logger.info(
                    "Initializing PaddleOCR for %s (caching: %s)",
                    self.name,
                    "enabled" if self.enable_ocr_caching else "disabled",
                )
                self.ocr = PaddleOCR(
                    use_textline_orientation=self.use_textline_orientation,
                    lang=self.ocr_lang,
                    use_doc_orientation_classify=False,
                    use_doc_unwarping=False,
                )
                logger.info("PaddleOCR initialized successfully")

            # Test API access with appropriate parameter
            # Test API access with appropriate method
            if _is_reasoning_model(self.model):
                # Test with responses API for reasoning models
                test_response = self.client.responses.create(
                    model=self.model, input="test", max_output_tokens=32
                )
                # Handle GPT-5 setup: accept "completed" status even with empty output
                if test_response.status == "completed":
                    success = True  # Consider successful even with empty output
                    if not test_response.output_text:
                        logger.info(
                            "Test response completed with empty output - API connection successful"
                        )
                elif test_response.status == "incomplete":
                    success = True
                    logger.info(
                        "Test response incomplete but API connection successful"
                    )
                else:
                    success = bool(test_response.output_text)
            else:
                # Test with chat completions API for non-reasoning models
                test_params = {
                    "model": self.model,
                    "messages": [{"role": "user", "content": "test"}],
                }

                if _requires_max_completion_tokens(self.model):
                    test_params["max_completion_tokens"] = 32
                else:
                    test_params["max_tokens"] = 32

                test_response = self.client.chat.completions.create(**test_params)
                success = bool(test_response.choices)

            if success:
                logger.info(
                    "OpenAI Enhanced setup successful with model: %s", self.model
                )
                logger.info(
                    "Language: %s, Default currency: %s",
                    self.language,
                    self.currency_default,
                )
                if self.text_extraction_method == "paddleocr":
                    logger.info("Using PaddleOCR for text extraction")
                self._setup_complete = True
                return True

            return False

        except Exception as e:
            logger.error("Failed to setup OpenAI Enhanced: %s", e)
            return False

    def _perform_ocr_extraction(self, image_path: str) -> Dict[str, Any]:
        """Perform OCR extraction - used by caching mixin."""
        try:
            if not PADDLE_AVAILABLE:
                raise RuntimeError("PaddleOCR dependencies not available")

            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image file: {image_path}")

            # Apply image downscaling if enabled
            if self.enable_image_downscaling:
                image = self._downscale_image(image, image_path)

            # Perform OCR using existing logic
            return self._perform_ocr_internal(image, image_path)

        except Exception as e:
            logger.error("OCR extraction failed for %s: %s", image_path, e)
            return {"success": False, "error": str(e), "ocr_result": None}

    def _extract_ocr_with_caching(
        self, image, image_path: str
    ) -> Tuple[Dict[str, Any], float]:
        """Extract OCR with caching, handling preprocessed images."""
        if self.enable_ocr_caching:
            # Use cached extraction
            ocr_result, ocr_time = self.extract_text_with_caching(image_path)
            return ocr_result, ocr_time
        else:
            # Direct extraction without caching
            start_time = time.time()
            ocr_result = self._perform_ocr_internal(image, image_path)
            ocr_time = (time.time() - start_time) * 1000
            return ocr_result, ocr_time

    def _perform_ocr_internal(self, image, image_path: str) -> Dict[str, Any]:
        """Internal OCR processing method."""
        try:
            # Perform OCR using the modern PaddleOCR 3.0+ API
            ocr_results = self.ocr.predict(input=image)
            logger.debug(
                "OCR results structure for %s: %s", image_path, type(ocr_results)
            )

            if not ocr_results or len(ocr_results) == 0:
                raise ValueError(f"OCR produced no results for image: {image_path}")

            # Extract the first result (for single image processing)
            result = ocr_results[0]

            # Check if we have recognized texts
            if "rec_texts" not in result or not result["rec_texts"]:
                raise ValueError(
                    f"OCR produced no text results for image: {image_path}"
                )

            logger.debug("OCR found %d text regions", len(result["rec_texts"]))

            return {"success": True, "ocr_result": result, "method": "predict"}

        except Exception as e:
            # Fallback to deprecated method if needed
            logger.warning(
                "Modern predict() failed, trying deprecated ocr() method: %s", e
            )
            try:
                ocr_results = self.ocr.ocr(image)

                if not ocr_results or not ocr_results[0]:
                    raise ValueError(f"OCR produced no results for image: {image_path}")

                # Convert old format to new format for consistency
                result = {
                    "rec_texts": [
                        line[1][0] for line in ocr_results[0] if line and len(line) >= 2
                    ],
                    "rec_scores": [
                        line[1][1] for line in ocr_results[0] if line and len(line) >= 2
                    ],
                    "det_boxes": [
                        line[0] for line in ocr_results[0] if line and len(line) >= 2
                    ],
                }

                return {"success": True, "ocr_result": result, "method": "ocr_fallback"}

            except Exception as fallback_e:
                logger.error(
                    "Both OCR methods failed for %s: %s", image_path, fallback_e
                )
                return {"success": False, "error": str(fallback_e), "ocr_result": None}

    def process_receipt(self, image_path: str) -> ProcessingResult:
        """Process receipt using enhanced OpenAI approach."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("OpenAI Enhanced not properly initialized")

            # Extract text from image (placeholder implementation)
            text_content = self._extract_text_from_image(image_path)
            if not text_content:
                raise ValueError("Could not extract text from image")

            # Extract structured data using enhanced German prompts
            structured_data = self._extract_structured_data_enhanced(text_content)

            # Convert to standardized format
            standardized_receipt = convert_standardized_to_framework_format(
                structured_data
            )

            # Calculate processing time and cost
            processing_time_ms = (time.time() - start_time) * 1000

            # Calculate text tokens
            # Note: This processor only sends text to OpenAI (after OCR), not images
            text_input_tokens = len(text_content) // 4
            text_output_tokens = len(json.dumps(structured_data)) // 4

            # Calculate cost based on text tokens only
            cost = (text_input_tokens / 1_000_000) * self.input_cost_per_1m + (
                text_output_tokens / 1_000_000
            ) * self.output_cost_per_1m

            logger.debug(
                "Cost breakdown for %s: %d text input + %d output tokens = $%.6f",
                image_path,
                text_input_tokens,
                text_output_tokens,
                cost,
            )

            self.update_cost(cost)

            result = ProcessingResult(
                receipt_data=standardized_receipt,
                processing_time_ms=processing_time_ms,
                confidence_scores={
                    "overall": 0.90
                },  # Higher due to enhanced descriptions
                raw_output=structured_data,
                approach_name=self.name,
            )

            self._save_result(image_path, result)
            return result

        except Exception as e:
            processing_time_ms = (time.time() - start_time) * 1000
            logger.error(f"Error processing {image_path}: {e}")

            result = ProcessingResult(
                receipt_data=ExtractedReceipt(),
                processing_time_ms=processing_time_ms,
                confidence_scores={},
                error=str(e),
                approach_name=self.name,
            )

            self._save_result(image_path, result)
            return result

    def cleanup(self):
        """Clean up resources and save results."""
        if self.results_file and self.results_list:
            try:
                Path(self.results_file).parent.mkdir(parents=True, exist_ok=True)
                with open(self.results_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "approach": self.name,
                            "model": self.model,
                            "language": self.language,
                            "currency_default": self.currency_default,
                            "total_processed": len(self.results_list),
                            "total_cost": self.total_cost,
                            "results": self.results_list,
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )
                logger.info(f"Results saved to {self.results_file}")
            except Exception as e:
                logger.error(f"Failed to save results: {e}")

        # Print cache statistics before cleanup
        if self.enable_ocr_caching:
            cache_stats = self.get_ocr_cache_stats()
            if cache_stats and cache_stats["total_requests"] > 0:
                logger.info(
                    "OCR Cache Stats for %s: %d hits, %d misses, %.1f%% hit rate",
                    self.name,
                    cache_stats["cache_hits"],
                    cache_stats["cache_misses"],
                    cache_stats["hit_rate_percent"],
                )

        self.client = None
        self.ocr = None
        logger.info("OpenAI Enhanced cleanup completed")

    def _extract_text_from_image(self, image_path: str) -> Optional[str]:
        """
        Extract text from image using PaddleOCR.

        Args:
            image_path: Path to the receipt image

        Returns:
            Extracted text string or None if extraction fails

        Raises:
            ValueError: If OCR extraction fails or produces no results
        """
        if self.text_extraction_method != "paddleocr":
            raise ValueError(
                f"Unsupported text extraction method: {self.text_extraction_method}"
            )

        if not self.ocr:
            raise RuntimeError("PaddleOCR not initialized")

        try:
            # Read image
            if not PADDLE_AVAILABLE:
                raise RuntimeError("PaddleOCR dependencies not available")

            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image file: {image_path}")

            # Apply image downscaling if enabled
            original_size = (image.shape[1], image.shape[0])  # (width, height)
            if self.enable_image_downscaling:
                image = self._downscale_image(image, image_path)
                downscaled_size = (image.shape[1], image.shape[0])
                logger.debug(
                    "Image downscaled from %s to %s", original_size, downscaled_size
                )

            # Perform OCR using caching
            try:
                # Use cached OCR extraction
                ocr_cache_result, ocr_time_ms = self._extract_ocr_with_caching(
                    image, image_path
                )

                if ocr_cache_result.get("success", False):
                    result = ocr_cache_result["ocr_result"]
                    logger.debug(
                        "Using OCR result (cached: %s, time: %.0fms) for %s",
                        ocr_time_ms == 0,
                        ocr_time_ms,
                        image_path,
                    )
                else:
                    raise ValueError(
                        f"Cached OCR failed: {ocr_cache_result.get('error', 'Unknown error')}"
                    )

                # Result validation is handled in the caching method
                logger.debug("OCR found %d text regions", len(result["rec_texts"]))

            except Exception as e:
                # If caching fails, raise the error (fallback is handled in the caching method)
                logger.error("OCR processing failed for %s: %s", image_path, e)
                raise

            # Format OCR results into text layout
            formatted_text = self._format_ocr_results_v3(result)

            if not formatted_text or not formatted_text.strip():
                raise ValueError(
                    f"OCR extraction resulted in empty text for: {image_path}"
                )

            logger.debug(
                "Successfully extracted text from %s (%d characters)",
                image_path,
                len(formatted_text),
            )
            return formatted_text

        except Exception as e:
            logger.error("OCR text extraction failed for %s: %s", image_path, e)
            logger.error("PaddleOCR available: %s", PADDLE_AVAILABLE)
            if not PADDLE_AVAILABLE:
                logger.error(
                    "Missing dependencies: Install with 'pip install paddlepaddle paddleocr opencv-python'"
                )
            raise ValueError(f"Text extraction failed: {e}") from e

    def _format_ocr_results(self, ocr_results) -> str:
        """
        Format PaddleOCR results into readable text layout.

        Args:
            ocr_results: Raw PaddleOCR results

        Returns:
            Formatted text string preserving layout
        """
        if not ocr_results or not ocr_results[0]:
            return ""

        # Sort results by vertical position (y-coordinate)
        # Filter out invalid results first
        valid_results = []
        for result in ocr_results[0]:
            if result and len(result) >= 2 and result[0] and len(result[0]) >= 4:
                valid_results.append(result)

        if not valid_results:
            return ""

        sorted_results = sorted(
            valid_results,
            key=lambda x: (
                (x[0][0][1] + x[0][2][1]) / 2
                if len(x[0]) >= 4 and len(x[0][0]) >= 2 and len(x[0][2]) >= 2
                else 0
            ),  # Average y-coordinate
        )

        formatted_lines = []
        current_y = None
        line_threshold = 15  # Pixels threshold for grouping into lines

        for result in sorted_results:
            # Validate result structure
            if not result or len(result) < 2:
                continue

            box = result[0]
            text_info = result[1]

            # Validate text_info structure
            if (
                not text_info
                or not isinstance(text_info, (list, tuple))
                or len(text_info) < 2
            ):
                continue

            text = text_info[0]
            confidence = text_info[1]

            # Skip low confidence results
            if confidence < 0.3:
                continue

            y_center = (box[0][1] + box[2][1]) / 2

            # Start new line if y-coordinate differs significantly
            if current_y is not None and abs(y_center - current_y) > line_threshold:
                formatted_lines.append("")

            formatted_lines.append(text.strip())
            current_y = y_center

        # Join lines and clean up
        formatted_text = "\n".join(formatted_lines)

        # Remove excessive blank lines
        while "\n\n\n" in formatted_text:
            formatted_text = formatted_text.replace("\n\n\n", "\n\n")

        return formatted_text.strip()

    def _downscale_image(self, image, image_path: str):
        """
        Downscale image to reduce processing time and token costs.

        Args:
            image: OpenCV image array
            image_path: Path to the image (for logging)

        Returns:
            Downscaled image array
        """
        height, width = image.shape[:2]
        max_dimension = max(width, height)

        # Skip if image is already smaller than target
        if max_dimension <= self.max_image_dimension:
            logger.debug(
                "Image %s already smaller than max dimension %d, skipping downscale",
                image_path,
                self.max_image_dimension,
            )
            return image

        # Calculate new dimensions while maintaining aspect ratio
        if width > height:
            new_width = self.max_image_dimension
            new_height = int((height * self.max_image_dimension) / width)
        else:
            new_height = self.max_image_dimension
            new_width = int((width * self.max_image_dimension) / height)

        # Resize image
        try:
            downscaled_image = cv2.resize(
                image, (new_width, new_height), interpolation=cv2.INTER_LANCZOS4
            )

            # Calculate size reduction
            original_pixels = width * height
            new_pixels = new_width * new_height
            reduction_ratio = new_pixels / original_pixels

            logger.info(
                "Downscaled image %s from %dx%d to %dx%d (%.1f%% of original size)",
                image_path,
                width,
                height,
                new_width,
                new_height,
                reduction_ratio * 100,
            )

            return downscaled_image

        except Exception as e:
            logger.warning(
                "Failed to downscale image %s: %s, using original", image_path, e
            )
            return image

    def _calculate_image_tokens(self, image_path: str, downscaled_image=None) -> int:
        """
        Calculate the number of tokens required for image processing in GPT-4o-mini.

        Based on OpenAI's documentation:
        - Images are resized to fit within a 2048x2048 square while maintaining aspect ratio
        - The image is divided into 512x512 tiles
        - Each tile costs 170 tokens
        - There's a base cost of 85 tokens for the whole image

        Args:
            image_path: Path to the original image
            downscaled_image: Optional downscaled image array (if downscaling was applied)

        Returns:
            Number of image tokens
        """
        try:
            # Use downscaled image dimensions if available, otherwise read original
            if downscaled_image is not None:
                height, width = downscaled_image.shape[:2]
            else:
                image = cv2.imread(image_path)
                if image is None:
                    logger.warning(
                        "Could not read image for token calculation: %s", image_path
                    )
                    return 500  # Fallback estimate
                height, width = image.shape[:2]

            # OpenAI resizes images to fit within 2048x2048 while maintaining aspect ratio
            max_dimension = max(width, height)
            if max_dimension > 2048:
                scale_factor = 2048 / max_dimension
                width = int(width * scale_factor)
                height = int(height * scale_factor)

            # Calculate number of 512x512 tiles needed
            tiles_wide = (width + 511) // 512  # Ceiling division
            tiles_high = (height + 511) // 512
            total_tiles = tiles_wide * tiles_high

            # Each tile costs 170 tokens + 85 base tokens
            total_tokens = (total_tiles * 170) + 85

            logger.debug(
                "Image token calculation for %s: %dx%d -> %d tiles -> %d tokens",
                image_path,
                width,
                height,
                total_tiles,
                total_tokens,
            )

            return total_tokens

        except Exception as e:
            logger.warning("Error calculating image tokens for %s: %s", image_path, e)
            return 500  # Fallback estimate

    def _format_ocr_results_v3(self, ocr_result) -> str:
        """
        Format PaddleOCR 3.0+ results into readable text layout.

        Args:
            ocr_result: PaddleOCR 3.0+ result dictionary with rec_texts, rec_scores, rec_boxes

        Returns:
            Formatted text string preserving layout
        """
        if not ocr_result or "rec_texts" not in ocr_result:
            return ""

        rec_texts = ocr_result["rec_texts"]
        rec_scores = ocr_result.get("rec_scores", [])
        rec_boxes = ocr_result.get("rec_boxes", [])

        if not rec_texts:
            return ""

        # Create list of (text, score, box) tuples for processing
        text_items = []
        for i, text in enumerate(rec_texts):
            score = rec_scores[i] if i < len(rec_scores) else 1.0
            box = rec_boxes[i] if i < len(rec_boxes) else None

            # Skip low confidence results
            if score < 0.3:
                continue

            text_items.append((text, score, box))

        if not text_items:
            return ""

        # Sort by vertical position if we have box coordinates
        if text_items[0][2] is not None:
            try:
                # Sort by y-coordinate (top to bottom)
                text_items.sort(key=lambda x: x[2][1] if len(x[2]) > 1 else 0)
            except (IndexError, TypeError):
                # If sorting fails, just use original order
                pass

        # Format text
        formatted_lines = []
        current_y = None
        line_threshold = 15  # Pixels threshold for grouping into lines

        for text, score, box in text_items:
            if box is not None and len(box) > 1:
                y_center = box[1]  # Use y-coordinate from box

                # Start new line if y-coordinate differs significantly
                if current_y is not None and abs(y_center - current_y) > line_threshold:
                    formatted_lines.append("")

                current_y = y_center

            formatted_lines.append(text.strip())

        # Join lines and clean up
        formatted_text = "\n".join(formatted_lines)

        # Remove excessive blank lines
        while "\n\n\n" in formatted_text:
            formatted_text = formatted_text.replace("\n\n\n", "\n\n")

        return formatted_text.strip()

    def _extract_structured_data_enhanced(self, text: str) -> Dict[str, Any]:
        """Extract structured data using standardized schema with enhanced German prompts."""
        function_schema = get_standardized_schema()

        # Enhanced German prompt for better extraction
        prompt = get_extraction_prompt() + text

        # Check if model supports function calling
        if _supports_function_calling(self.model):
            return self._extract_with_function_calling_enhanced(
                text, function_schema, prompt
            )
        else:
            return self._extract_with_json_mode_enhanced(text, prompt)

    def _extract_with_function_calling_enhanced(
        self, text: str, function_schema: Dict, prompt: str
    ) -> Dict[str, Any]:
        """Extract data using function calling for supported models with enhanced prompts."""
        try:
            # Check if model supports system messages
            if _supports_system_messages(self.model):
                messages = [
                    {
                        "role": "system",
                        "content": "Du bist ein Experte für die Extraktion von Kassenbelegdaten aus deutschen Kassenbons. Achte besonders auf deutsche Sonderzeichen, europäische Zahlenformate und korrigiere grundlegende OCR-Fehler. Extrahiere alle verfügbaren Informationen genau und verwende immer den Funktionsaufruf.",
                    },
                    {"role": "user", "content": prompt},
                ]
            else:
                # For models that don't support system messages
                combined_prompt = (
                    "Du bist ein Experte für die Extraktion von Kassenbelegdaten aus deutschen Kassenbons. Achte besonders auf deutsche Sonderzeichen, europäische Zahlenformate und korrigiere grundlegende OCR-Fehler. Extrahiere alle verfügbaren Informationen genau und verwende immer den Funktionsaufruf.\n\n"
                    + prompt
                )
                messages = [{"role": "user", "content": combined_prompt}]

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                functions=[function_schema],
                function_call={"name": "extract_receipt_data"},
            )

            # Check if response has function call
            if (
                not hasattr(response.choices[0].message, "function_call")
                or not response.choices[0].message.function_call
            ):
                logger.error("Model %s did not return a function call", self.model)
                raise ValueError(
                    f"Model {self.model} did not respond with the expected function call format."
                )

            function_args = response.choices[0].message.function_call.arguments
            if not function_args or function_args.strip() == "":
                logger.error("Model %s returned empty function arguments", self.model)
                raise ValueError(
                    f"Model {self.model} returned empty function arguments."
                )

            try:
                return json.loads(function_args)
            except json.JSONDecodeError as json_error:
                logger.error(
                    "Failed to parse function arguments from model %s: %s",
                    self.model,
                    function_args[:200],
                )
                logger.error("JSON parsing error: %s", json_error)
                raise ValueError(
                    f"Model {self.model} returned invalid JSON in function arguments."
                )

        except Exception as e:
            logger.error(f"Error in OpenAI API call: {e}")
            # Check if it's a model availability issue
            if "model" in str(e).lower() and any(
                model_name in str(e).lower() for model_name in ["gpt-5", "gpt5"]
            ):
                logger.warning(
                    "GPT-5 model may not be available yet. This is likely a placeholder model name."
                )
                raise ValueError(
                    f"Model {self.model} appears to be unavailable. GPT-5 models may be placeholder names."
                )
            raise

    def _extract_with_json_mode_enhanced(
        self, text: str, prompt: str
    ) -> Dict[str, Any]:
        """Extract data using JSON mode for models that don't support function calling, with enhanced German prompts."""
        # Create comprehensive JSON instruction prompt with enhanced German specifics
        json_instruction = """Du bist ein Experte für die Extraktion von Kassenbelegdaten aus deutschen Kassenbons. Achte besonders auf deutsche Sonderzeichen, europäische Zahlenformate (Komma als Dezimaltrenner) und korrigiere grundlegende OCR-Fehler.

Antworte NUR mit einem gültigen JSON-Objekt mit folgender Struktur:

{
  "store_name": "Name des Geschäfts",
  "store_street": "Straße und Hausnummer", 
  "store_city": "Stadt",
  "store_postal_code": "PLZ",
  "receipt_date": "Datum im Format DD.MM.YYYY",
  "receipt_time": "Uhrzeit im Format HH:MM",
  "receipt_total": "Gesamtsumme als Zahl (verwende Punkt als Dezimaltrenner)",
  "currency": "Währung (meist EUR)",
  "line_items": [
    {
      "item_name": "Produktname (korrigiere OCR-Fehler)",
      "item_price": "Preis als Zahl (verwende Punkt als Dezimaltrenner)",
      "item_quantity": "Anzahl als Zahl"
    }
  ]
}

Wichtige Hinweise:
- Korrigiere offensichtliche OCR-Fehler (z.B. "8" statt "B", "0" statt "O")
- Konvertiere europäische Zahlenformate (1,50 → 1.50)
- Extrahiere alle sichtbaren Artikel mit Preisen
- Falls unsicher, gib beste Schätzung an

Antworte NUR mit dem JSON-Objekt, ohne zusätzlichen Text.

"""

        # Combine instructions with OCR text
        if _supports_system_messages(self.model):
            messages = [
                {"role": "system", "content": json_instruction},
                {"role": "user", "content": prompt},
            ]
        else:
            combined_prompt = json_instruction + "\n\n" + prompt
            messages = [{"role": "user", "content": combined_prompt}]

        try:
            # Determine the right parameter for max tokens
            chat_params = {
                "model": self.model,
                "messages": messages,
                "response_format": {"type": "json_object"},
            }

            if _is_reasoning_model(self.model):
                # Use responses API for reasoning models
                # Convert messages to simple text input
                combined_text = "\n".join(
                    [
                        msg.get("content", "")
                        for msg in messages
                        if isinstance(msg.get("content"), str)
                    ]
                )

                response_params = {
                    "model": self.model,
                    "input": combined_text,
                    "max_output_tokens": 10000,
                    "reasoning": {"effort": "low"},
                    "text": {"verbosity": "medium"},
                }
                response = self.client.responses.create(**response_params)
                result_text = response.output_text

                # Handle incomplete responses
                if hasattr(response, "status") and response.status == "incomplete":
                    logger.warning(
                        "GPT-5 response incomplete: %s",
                        getattr(response.incomplete_details, "reason", "unknown"),
                    )
                    if not result_text:
                        raise ValueError(
                            f"Model {self.model} response incomplete during reasoning"
                        )
            else:
                # Use chat completions API for non-reasoning models
                if _requires_max_completion_tokens(self.model):
                    chat_params["max_completion_tokens"] = 10000
                else:
                    chat_params["max_tokens"] = 10000

                response = self.client.chat.completions.create(**chat_params)
                result_text = response.choices[0].message.content

            # Check for empty response
            if not result_text or result_text.strip() == "":
                logger.error("Received empty response from model %s", self.model)
                raise ValueError(f"Model {self.model} returned an empty response.")

            try:
                return json.loads(result_text)
            except json.JSONDecodeError as json_error:
                logger.error(
                    "Failed to parse JSON response from model %s: %s",
                    self.model,
                    result_text[:200],
                )
                logger.error("JSON parsing error: %s", json_error)
                raise ValueError(f"Model {self.model} returned invalid JSON.")

        except Exception as e:
            logger.error(f"Error in OpenAI API call: {e}")
            raise

    def _convert_to_standard_format(self, data: Dict[str, Any]) -> ExtractedReceipt:
        """Convert extracted data to standardized format with enhanced processing."""
        # Extract line items with enhanced processing
        line_items = []
        for item in data.get("items", []):
            line_item = ReceiptLineItem(
                name=self._clean_text(item.get("item_name")),
                quantity=self._parse_quantity_enhanced(item.get("item_quantity")),
                unit_price=self._clean_price(item.get("price_per_unit")),
                total_price=self._clean_price(item.get("price_subtotal")),
            )

            # Add enhanced additional info
            additional_info = []
            if item.get("item_id"):
                additional_info.append(f"ID: {item['item_id']}")
            if item.get("item_category"):
                additional_info.append(f"Kategorie: {item['item_category']}")
            if item.get("item_pack_size"):
                additional_info.append(f"Packung: {item['item_pack_size']}")
            if item.get("discount"):
                additional_info.append(f"Rabatt: {item['discount']}")

            line_item.additional_info = additional_info
            line_items.append(line_item)

        # Build enhanced store address
        store_address = self._build_store_address_enhanced(data)

        # Create receipt with enhanced tax handling
        receipt = ExtractedReceipt(
            store_name=self._extract_store_name_from_data(data),
            store_address=store_address,
            transaction_date=self._parse_date(data.get("receipt_date")),
            transaction_time=self._parse_time(data.get("receipt_time")),
            total_amount=self._clean_price(data.get("total_amount")),
            currency=data.get("currency", self.currency_default),
            payment_method=self._clean_text(data.get("payment_method")),
            line_items=line_items,
        )

        # Enhanced tax calculation for German receipts
        self._calculate_enhanced_tax_info(receipt, data)

        return receipt

    def _build_store_address_enhanced(self, data: Dict[str, Any]) -> Optional[str]:
        """Build enhanced store address with German formatting."""
        components = []

        # Street and number (German format)
        street = data.get("store_street")
        street_nr = data.get("store_street_nr")
        if street:
            if street_nr:
                components.append(f"{street} {street_nr}")
            else:
                components.append(street)

        # Zip and city (German format: PLZ Stadt)
        city = data.get("store_city")
        zip_code = data.get("store_zip_code")
        if zip_code and city:
            components.append(f"{zip_code} {city}")
        elif city:
            components.append(city)

        return ", ".join(components) if components else None

    def _extract_store_name_from_data(self, data: Dict[str, Any]) -> Optional[str]:
        """Extract store name from the data or infer from context."""
        # In the enhanced version, we could look for store name in the data
        # or use heuristics to extract it from the first line
        store_name = data.get("store_name")
        if not store_name:
            # Could infer from address or other context
            # For now, return None to use base framework's logic
            pass
        return self._clean_text(store_name)

    def _calculate_enhanced_tax_info(
        self, receipt: ExtractedReceipt, data: Dict[str, Any]
    ):
        """Calculate enhanced tax information for German receipts."""
        # Calculate subtotal if not provided
        if not receipt.subtotal and receipt.line_items:
            receipt.subtotal = sum(item.total_price or 0 for item in receipt.line_items)

        # Enhanced tax calculation using German tax rates
        tax_7 = self._clean_price(data.get("tax_amount_7"))
        tax_19 = self._clean_price(data.get("tax_amount_19"))

        if tax_7 or tax_19:
            receipt.tax_amount = (tax_7 or 0) + (tax_19 or 0)
        elif receipt.total_amount and receipt.subtotal:
            receipt.tax_amount = receipt.total_amount - receipt.subtotal

    def _parse_quantity_enhanced(self, qty_str: Optional[str]) -> Optional[float]:
        """Enhanced quantity parsing for German formats."""
        if not qty_str:
            return None

        try:
            import re

            # Handle German number formats and units
            qty_str = str(qty_str).lower()

            # Extract numeric part, handling German decimal separator
            numeric_match = re.search(r"(\d+[,.]?\d*)", qty_str)
            if numeric_match:
                numeric_str = numeric_match.group(1)
                # Convert German decimal separator
                if "," in numeric_str and "." not in numeric_str:
                    numeric_str = numeric_str.replace(",", ".")

                quantity = float(numeric_str)

                # Handle unit multipliers (kg -> * 1, g -> / 1000, etc.)
                if "kg" in qty_str:
                    return quantity  # Already in kg
                elif "g" in qty_str and "kg" not in qty_str:
                    return quantity / 1000  # Convert g to kg
                elif "l" in qty_str or "liter" in qty_str:
                    return quantity  # Volume in liters
                elif "ml" in qty_str:
                    return quantity / 1000  # Convert ml to liters
                else:
                    return quantity  # Assume pieces

        except Exception as e:
            logger.warning(f"Failed to parse enhanced quantity: {qty_str} - {e}")

        return None

    def _save_result(self, image_path: str, result: ProcessingResult):
        """Save result to internal list with enhanced metadata."""
        self.results_list.append(
            {
                "timestamp": time.time(),
                "image_path": image_path,
                "success": result.error is None,
                "language": self.language,
                "currency_default": self.currency_default,
                **result.to_dict(),
            }
        )


def create_openai_enhanced_config(
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    language: str = "german",
    currency_default: str = "EUR",
) -> Dict[str, Any]:
    """Create configuration for OpenAI Enhanced approach."""
    return {
        "api_key": api_key,
        "model": model,
        "language": language,
        "currency_default": currency_default,
        "text_extraction_method": "placeholder",
        "results_file": "../results/openai_enhanced_results.json",
    }

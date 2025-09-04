"""
OpenAI Simple Processor for OCR Benchmarking Framework

This module implements a simple OpenAI approach based on the 17_12_24.py implementation.
It uses PaddleOCR for text extraction followed by a single OpenAI API call with
comprehensive function schema for all receipt fields. Includes OCR result caching
for improved development workflow and reduced processing costs.
"""

import os
import json
import time
import logging
from typing import Dict, Optional, Any, Tuple
from pathlib import Path

# Optional imports with graceful fallback
try:
    import cv2
    from paddleocr import PaddleOCR

    OPTIONAL_DEPS_AVAILABLE = True
except ImportError as e:
    logging.warning("Optional dependencies not available: %s", e)
    OPTIONAL_DEPS_AVAILABLE = False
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


class OpenAISimpleApproach(CachedPaddleOCRMixin, OCRApproach):
    """
    Simple OpenAI implementation using PaddleOCR + single API call.

    This approach:
    1. Uses PaddleOCR to extract text from the image
    2. Formats text layout preserving vertical ordering
    3. Makes a single OpenAI API call with comprehensive function schema
    4. Converts the result to standardized format
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        # Get the configured name or fall back to class default
        name = config.get("name", "OpenAI Simple") if config else "OpenAI Simple"
        super().__init__(name, config)

        # Configuration
        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-4o-mini")
        self.results_file = self.config.get("results_file")

        # OCR configuration
        self.ocr_lang = self.config.get("ocr_lang", "german")
        self.use_textline_orientation = self.config.get(
            "use_textline_orientation", True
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

            # Check if PaddleOCR dependencies are available
            if not OPTIONAL_DEPS_AVAILABLE:
                logger.error("PaddleOCR dependencies not available")
                logger.error(
                    "Install with: pip install paddlepaddle paddleocr opencv-python"
                )
                logger.error(
                    "See: https://github.com/PaddlePaddle/PaddleOCR#installation"
                )
                return False

            # Initialize OpenAI client
            self.client = OpenAI(api_key=self.api_key)

            # Initialize PaddleOCR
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
            logger.info(
                "Testing API access for model: %s (reasoning: %s)",
                self.model,
                _is_reasoning_model(self.model),
            )
            if _is_reasoning_model(self.model):
                # Test with responses API for reasoning models
                logger.info("Using responses API for GPT-5 model test")
                test_response = self.client.responses.create(
                    model=self.model, input="test", max_output_tokens=32
                )

                # Debug the response object
                logger.info("GPT-5 test response type: %s", type(test_response))
                logger.info(
                    "Response attributes: %s",
                    [attr for attr in dir(test_response) if not attr.startswith("_")],
                )

                if hasattr(test_response, "output_text"):
                    logger.info("output_text value: '%s'", test_response.output_text)
                    logger.info("output_text type: %s", type(test_response.output_text))

                if hasattr(test_response, "status"):
                    logger.info("Response status: %s", test_response.status)
                    if hasattr(test_response, "incomplete_details"):
                        logger.info(
                            "Incomplete details: %s", test_response.incomplete_details
                        )

                # Handle different response statuses
                success = False
                if hasattr(test_response, "status"):
                    if test_response.status == "completed":
                        # Consider successful even with empty output - API connection works
                        success = True
                        if not test_response.output_text:
                            logger.info(
                                "Test response completed with empty output - API connection successful"
                            )
                    elif test_response.status == "incomplete":
                        # Still consider it a success if we got a response object
                        success = True
                        logger.info(
                            "Test response incomplete but API connection successful"
                        )
                else:
                    # Fallback - consider successful if we got a response object without errors
                    success = test_response is not None

                logger.info("GPT-5 test response success: %s", success)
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
                logger.info("OpenAI Simple setup successful with model: %s", self.model)
                logger.info("Using PaddleOCR for text extraction")
                self._setup_complete = True
                return True

            return False

        except Exception as e:
            logger.error("Failed to setup OpenAI Simple: %s", e)
            return False

    def _perform_ocr_extraction(self, image_path: str) -> Dict[str, Any]:
        """Perform OCR extraction - used by caching mixin."""
        try:
            # Read and process image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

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
            # OCR processing using PaddleOCR 3.0+ API
            ocr_results = self.ocr.predict(input=image)

            if not ocr_results or len(ocr_results) == 0:
                raise ValueError(f"OCR produced no results for image: {image_path}")

            # Extract the first result (for single image processing)
            result = ocr_results[0]

            # Check if we have recognized texts
            if "rec_texts" not in result or not result["rec_texts"]:
                raise ValueError(
                    f"OCR produced no text results for image: {image_path}"
                )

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
        """Process receipt using PaddleOCR and OpenAI."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("OpenAI Simple not properly initialized")

            # Read and process image with OCR
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            # Apply image downscaling if enabled
            original_size = (image.shape[1], image.shape[0])  # (width, height)
            if self.enable_image_downscaling:
                image = self._downscale_image(image, image_path)
                downscaled_size = (image.shape[1], image.shape[0])
                logger.debug(
                    "Image downscaled from %s to %s", original_size, downscaled_size
                )

            # OCR processing using PaddleOCR 3.0+ API with caching
            try:
                # Use cached OCR extraction
                ocr_cache_result, ocr_time_ms = self._extract_ocr_with_caching(
                    image, image_path
                )

                if ocr_cache_result.get("success", False):
                    result = ocr_cache_result["ocr_result"]
                    logger.debug(
                        "Using OCR result (cached: %s, time: %.0fms)",
                        ocr_time_ms == 0,
                        ocr_time_ms,
                    )
                else:
                    raise ValueError(
                        f"Cached OCR failed: {ocr_cache_result.get('error', 'Unknown error')}"
                    )

                # Result validation is handled in the caching method

            except Exception as e:
                # If caching fails, raise the error (fallback is handled in the caching method)
                logger.error("OCR processing failed for %s: %s", image_path, e)
                raise

            # Format text without rotation
            formatted_text = self._format_ocr_results_v3(result)

            # Extract structured data using OpenAI
            structured_data = self._extract_structured_data(formatted_text)

            # Convert to standardized format
            receipt_data = convert_standardized_to_framework_format(structured_data)

            # Calculate processing time and cost
            processing_time_ms = (time.time() - start_time) * 1000

            # Calculate text tokens (rough approximation)
            # Note: These processors only send text to OpenAI (after OCR), not images
            text_input_tokens = len(formatted_text) // 4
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
                receipt_data=receipt_data,
                processing_time_ms=processing_time_ms,
                confidence_scores={"overall": 0.85},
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
        logger.info("OpenAI Simple cleanup completed")

    def _format_ocr_results(self, ocr_results) -> str:
        """Format PaddleOCR results into readable text layout."""
        if not ocr_results or not ocr_results[0]:
            return ""

        # Filter out invalid results first
        valid_results = []
        for result in ocr_results[0]:
            if result and len(result) >= 2 and result[0] and len(result[0]) >= 4:
                valid_results.append(result)

        if not valid_results:
            return ""

        # Sort results by vertical position (y-coordinate)
        sorted_results = sorted(
            valid_results,
            key=lambda x: (
                (x[0][0][1] + x[0][2][1]) / 2
                if len(x[0]) >= 4 and len(x[0][0]) >= 2 and len(x[0][2]) >= 2
                else 0
            ),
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

            # Calculate y_center with safety checks
            try:
                if len(box) >= 4 and len(box[0]) >= 2 and len(box[2]) >= 2:
                    y_center = (box[0][1] + box[2][1]) / 2
                else:
                    continue
            except (IndexError, TypeError):
                continue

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

    def _extract_structured_data(self, text: str) -> Dict[str, Any]:
        """Extract structured data using OpenAI API with fallback for unsupported features."""
        function_schema = get_standardized_schema()
        prompt = get_extraction_prompt() + text

        # Check if model supports function calling
        if _supports_function_calling(self.model):
            return self._extract_with_function_calling(text, function_schema, prompt)
        else:
            return self._extract_with_json_mode(text, prompt)

    def _extract_with_function_calling(
        self, text: str, function_schema: Dict, prompt: str
    ) -> Dict[str, Any]:
        """Extract data using function calling for supported models."""
        # Check if model supports system messages
        if _supports_system_messages(self.model):
            messages = [
                {
                    "role": "system",
                    "content": "Du bist ein Experte für die Extraktion von Kassenbelegdaten. Antworte immer mit dem Funktionsaufruf und extrahiere alle verfügbaren Informationen genau.",
                },
                {"role": "user", "content": prompt},
            ]
        else:
            # For models that don't support system messages
            combined_prompt = (
                "Du bist ein Experte für die Extraktion von Kassenbelegdaten. Antworte immer mit dem Funktionsaufruf und extrahiere alle verfügbaren Informationen genau.\n\n"
                + prompt
            )
            messages = [{"role": "user", "content": combined_prompt}]

        try:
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

    def _extract_with_json_mode(self, text: str, prompt: str) -> Dict[str, Any]:
        """Extract data using JSON mode for models that don't support function calling."""
        # Create comprehensive JSON instruction prompt
        json_instruction = """Du bist ein Experte für die Extraktion von Kassenbelegdaten. Antworte NUR mit einem gültigen JSON-Objekt mit folgender Struktur:

{
  "store_name": "Name des Geschäfts",
  "store_street": "Straße und Hausnummer",
  "store_city": "Stadt",
  "store_postal_code": "PLZ",
  "receipt_date": "Datum im Format DD.MM.YYYY",
  "receipt_time": "Uhrzeit im Format HH:MM",
  "receipt_total": "Gesamtsumme als Zahl",
  "currency": "Währung (meist EUR)",
  "line_items": [
    {
      "item_name": "Produktname",
      "item_price": "Preis als Zahl",
      "item_quantity": "Anzahl als Zahl"
    }
  ]
}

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
                chat_params = {
                    "model": self.model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                }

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

    def _parse_quantity(self, qty_str: Optional[str]) -> Optional[float]:
        """Parse quantity string to float."""
        if not qty_str:
            return None

        try:
            # Remove non-numeric except decimal separators
            import re

            cleaned = re.sub(r"[^\d.,]", "", str(qty_str))
            if not cleaned:
                return None

            # Handle European decimal separator
            if "," in cleaned and "." not in cleaned:
                cleaned = cleaned.replace(",", ".")

            return float(cleaned)
        except:
            return None

    def _save_result(self, image_path: str, result: ProcessingResult):
        """Save result to internal list."""
        self.results_list.append(
            {
                "timestamp": time.time(),
                "image_path": image_path,
                "success": result.error is None,
                **result.to_dict(),
            }
        )


def create_openai_simple_config(
    api_key: Optional[str] = None, model: str = "gpt-4o-mini", ocr_lang: str = "german"
) -> Dict[str, Any]:
    """Create configuration for OpenAI Simple approach."""
    return {
        "api_key": api_key,
        "model": model,
        "ocr_lang": ocr_lang,
        "use_angle_cls": True,
        "results_file": "../results/openai_simple_results.json",
    }

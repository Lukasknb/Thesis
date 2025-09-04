"""
OpenAI Vision Processor for OCR Benchmarking Framework

This module implements an OpenAI Vision approach that sends images directly to GPT-4o-mini
using the vision capabilities with structured output. This allows for true end-to-end
comparison with OCR-based approaches.
"""

import os
import json
import time
import logging
import base64
from typing import Dict, Optional, Any
from pathlib import Path

# Optional imports with graceful fallback
try:
    import cv2

    OPENCV_AVAILABLE = True
except ImportError as e:
    logging.warning("OpenCV not available: %s", e)
    OPENCV_AVAILABLE = False
    cv2 = None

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


def _supports_structured_output(model: str) -> bool:
    """
    Determine if the model supports structured output (json_schema response format).

    Args:
        model: The model name

    Returns:
        bool: True if the model supports json_schema
    """
    model_lower = model.lower()

    # Models that support json_schema structured output
    supported_models = ["gpt-4o-mini", "gpt-4o-2024-08-06", "gpt-4o-2024", "gpt-4o"]

    # Check if model supports structured output
    for pattern in supported_models:
        if pattern in model_lower:
            return True

    # GPT-5 models may not support it yet
    return False


def _supports_response_format(model: str) -> bool:
    """
    Determine if the model supports response_format parameter.

    Args:
        model: The model name

    Returns:
        bool: True if the model supports response_format parameter
    """
    model_lower = model.lower()

    # GPT-5 models might not support response_format parameter
    unsupported_models = ["gpt-5", "gpt-5-mini", "gpt-5-nano"]

    # Check if model doesn't support response_format
    for pattern in unsupported_models:
        if pattern in model_lower:
            return False

    return True


class OpenAIVisionApproach(OCRApproach):
    """
    OpenAI Vision implementation using GPT-4o-mini's vision capabilities.

    This approach:
    1. Sends images directly to GPT-4o-mini using vision API
    2. Uses structured output for consistent data extraction
    3. Applies configurable image downscaling for cost optimization
    4. Provides accurate cost calculation including image tokens
    """

    def __init__(
        self, config: Optional[Dict[str, Any]] = None, name: Optional[str] = None
    ):
        # Use provided name or try to get it from config, fallback to default
        processor_name = name or (config or {}).get("name", "OpenAI Vision")
        super().__init__(processor_name, config)

        # Configuration
        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-4o-mini")
        self.results_file = self.config.get("results_file")

        # Language and region settings
        self.language = self.config.get("language", "german")
        self.currency_default = self.config.get("currency_default", "EUR")

        # Image preprocessing configuration
        self.enable_image_downscaling = self.config.get(
            "enable_image_downscaling", True
        )
        self.max_image_dimension = self.config.get("max_image_dimension", 1600)
        self.downscaling_quality = self.config.get(
            "downscaling_quality", 85
        )  # JPEG quality 1-100

        # Components
        self.client: Optional[OpenAI] = None

        # Results storage
        self.results_list = []

        # Cost tracking (per 1M tokens)
        self.input_cost_per_1m = 0.15
        self.output_cost_per_1m = 0.60

    def setup(self) -> bool:
        """Initialize OpenAI client."""
        try:
            if not self.api_key:
                logger.error("OpenAI API key not provided")
                return False

            # Initialize OpenAI client
            self.client = OpenAI(api_key=self.api_key)

            # Test API access with appropriate method and parameters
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
                logger.info("OpenAI Vision setup successful with model: %s", self.model)
                logger.info(
                    "Language: %s, Default currency: %s",
                    self.language,
                    self.currency_default,
                )
                logger.info(
                    "Image downscaling: %s (max: %dpx, quality: %d%%)",
                    "enabled" if self.enable_image_downscaling else "disabled",
                    self.max_image_dimension,
                    self.downscaling_quality,
                )
                self._setup_complete = True
                return True

            return False

        except Exception as e:
            print(f"SETUP ERROR for {self.model}: {e}")
            print(f"SETUP ERROR TYPE: {type(e).__name__}")
            logger.error("Failed to setup OpenAI Vision: %s", e)
            logger.error("Exception type: %s", type(e).__name__)
            logger.error("Full exception details: %s", str(e))
            return False

    def process_receipt(self, image_path: str) -> ProcessingResult:
        """Process receipt using OpenAI Vision API."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("OpenAI Vision not properly initialized")

            # Prepare image for API
            image_data, image_dimensions = self._prepare_image(image_path)
            if not image_data:
                raise ValueError("Could not prepare image for processing")

            # Extract structured data using OpenAI Vision with structured output
            structured_data = self._extract_structured_data_vision(image_data)

            # Convert to framework format using the standardized schema conversion
            receipt_data = convert_standardized_to_framework_format(structured_data)

            # Calculate processing time and cost
            processing_time_ms = (time.time() - start_time) * 1000

            # Calculate cost including image tokens
            cost = self._calculate_cost(image_dimensions, structured_data)
            self.update_cost(cost)

            result = ProcessingResult(
                receipt_data=receipt_data,
                processing_time_ms=processing_time_ms,
                confidence_scores={
                    "overall": 0.95
                },  # Higher confidence for direct vision processing
                raw_output=structured_data,
                approach_name=self.name,
            )

            self._save_result(image_path, result)
            return result

        except Exception as e:
            processing_time_ms = (time.time() - start_time) * 1000
            logger.error("Error processing %s: %s", image_path, e)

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
                            "image_downscaling": self.enable_image_downscaling,
                            "max_image_dimension": self.max_image_dimension,
                            "total_processed": len(self.results_list),
                            "total_cost": self.total_cost,
                            "results": self.results_list,
                        },
                        f,
                        indent=2,
                        ensure_ascii=False,
                    )
                logger.info("Results saved to: %s", self.results_file)
            except Exception as e:
                logger.error("Failed to save results: %s", e)

        self.client = None
        logger.info("OpenAI Vision cleanup completed")

    def _prepare_image(
        self, image_path: str
    ) -> tuple[Optional[str], Optional[tuple[int, int]]]:
        """
        Prepare image for OpenAI Vision API.

        Args:
            image_path: Path to the image file

        Returns:
            Tuple of (base64_encoded_image, (width, height)) or (None, None) if failed
        """
        try:
            if not OPENCV_AVAILABLE:
                logger.error("OpenCV not available for image processing")
                return None, None

            # Read image
            image = cv2.imread(image_path)
            if image is None:
                logger.error("Could not read image: %s", image_path)
                return None, None

            original_size = (image.shape[1], image.shape[0])  # (width, height)

            # Apply image downscaling if enabled
            if self.enable_image_downscaling:
                image = self._downscale_image(image, image_path)
                final_size = (image.shape[1], image.shape[0])
                logger.debug("Image prepared: %s -> %s", original_size, final_size)
            else:
                final_size = original_size
                logger.debug("Image prepared (no downscaling): %s", final_size)

            # Encode image to base64
            _, buffer = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.downscaling_quality]
            )
            image_base64 = base64.b64encode(buffer).decode("utf-8")

            return image_base64, final_size

        except Exception as e:
            logger.error("Error preparing image %s: %s", image_path, e)
            return None, None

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

    def _calculate_image_tokens(self, image_dimensions: tuple[int, int]) -> int:
        """
        Calculate the number of tokens required for image processing in GPT-4o-mini.

        Based on OpenAI's documentation:
        - Images are resized to fit within a 2048x2048 square while maintaining aspect ratio
        - The image is divided into 512x512 tiles
        - Each tile costs 170 tokens
        - There's a base cost of 85 tokens for the whole image

        Args:
            image_dimensions: (width, height) tuple

        Returns:
            Number of image tokens
        """
        try:
            width, height = image_dimensions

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
                "Image token calculation: %dx%d -> %d tiles -> %d tokens",
                width,
                height,
                total_tiles,
                total_tokens,
            )

            return total_tokens

        except Exception as e:
            logger.warning("Error calculating image tokens: %s", e)
            return 500  # Fallback estimate

    def _calculate_cost(
        self, image_dimensions: tuple[int, int], structured_data: Dict[str, Any]
    ) -> float:
        """Calculate the total cost including image and text tokens."""
        try:
            # Calculate image tokens
            image_tokens = self._calculate_image_tokens(image_dimensions)

            # Calculate text output tokens (rough approximation)
            text_output_tokens = len(json.dumps(structured_data)) // 4

            # Calculate cost (image tokens are priced same as text input tokens for GPT-4o-mini)
            cost = (image_tokens / 1_000_000) * self.input_cost_per_1m + (
                text_output_tokens / 1_000_000
            ) * self.output_cost_per_1m

            logger.debug(
                "Cost breakdown: %d image + %d output tokens = $%.6f",
                image_tokens,
                text_output_tokens,
                cost,
            )

            return cost

        except Exception as e:
            logger.warning("Error calculating cost: %s", e)
            return 0.001  # Fallback estimate

    def _extract_structured_data_vision(self, image_base64: str) -> Dict[str, Any]:
        """Extract structured data using OpenAI Vision API with three-tier fallback for unsupported features."""
        # Tier 1: Try structured output (json_schema) for supported models
        if _supports_structured_output(self.model):
            return self._extract_with_structured_output(image_base64)
        # Tier 2: Try JSON mode for models that support response_format but not structured output
        elif _supports_response_format(self.model):
            return self._extract_with_json_mode_vision(image_base64)
        # Tier 3: Use plain text for models that don't support response_format (GPT-5)
        else:
            return self._extract_with_plain_text_vision(image_base64)

    def _extract_with_structured_output(self, image_base64: str) -> Dict[str, Any]:
        """Extract data using json_schema structured output for supported models."""
        try:
            # Use standardized schema for structured output
            standardized_schema = get_standardized_schema()
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": standardized_schema["name"],
                    "description": standardized_schema["description"],
                    "schema": standardized_schema["parameters"],
                },
            }

            # Use standardized extraction prompt
            system_prompt = get_extraction_prompt().strip()

            # Check if model supports system messages
            if _supports_system_messages(self.model):
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract the structured data from this receipt image:",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ]
            else:
                # For models that don't support system messages
                combined_text = (
                    system_prompt
                    + "\n\nExtract the structured data from this receipt image:"
                )
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": combined_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ]

            # Make API call with vision using appropriate method
            if _is_reasoning_model(self.model):
                # Reasoning models don't support structured output, fallback to plain text
                return self._extract_with_plain_text_vision(image_base64)
            else:
                # Use chat completions API for non-reasoning models
                vision_params = {
                    "model": self.model,
                    "messages": messages,
                    "response_format": response_format,
                }

                if _requires_max_completion_tokens(self.model):
                    vision_params["max_completion_tokens"] = 10000
                else:
                    vision_params["max_tokens"] = 10000

                response = self.client.chat.completions.create(**vision_params)
                result_text = response.choices[0].message.content

            # Check for empty or None response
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
                raise ValueError(
                    f"Model {self.model} returned invalid JSON in structured output mode."
                )

        except Exception as e:
            logger.error(
                "Error in OpenAI Vision API call with structured output: %s", e
            )
            raise

    def _extract_with_json_mode_vision(self, image_base64: str) -> Dict[str, Any]:
        """Extract data using JSON mode for models that don't support structured output."""
        try:
            # Create comprehensive JSON instruction for vision processing
            json_instruction = """Du bist ein Experte für die Extraktion von Kassenbelegdaten aus Bildern. Analysiere das Kassenbelegbild und extrahiere alle verfügbaren Informationen.

Antworte NUR mit einem gültigen JSON-Objekt mit folgender Struktur:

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

Wichtige Hinweise:
- Analysiere das Bild sorgfältig und extrahiere alle sichtbaren Daten
- Verwende Punkt als Dezimaltrenner für Zahlen
- Falls ein Wert nicht erkennbar ist, verwende null
- Antworte NUR mit dem JSON-Objekt, ohne zusätzlichen Text

Extrahiere die strukturierten Daten aus diesem Kassenbelegbild:"""

            # Check if model supports system messages
            if _supports_system_messages(self.model):
                messages = [
                    {
                        "role": "system",
                        "content": "Du bist ein Experte für die Extraktion von Kassenbelegdaten aus Bildern. Antworte immer mit gültigem JSON.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json_instruction},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ]
            else:
                # For models that don't support system messages
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json_instruction},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ]

            # Make API call with vision using appropriate method
            if _is_reasoning_model(self.model):
                # Reasoning models don't support JSON mode, fallback to plain text
                return self._extract_with_plain_text_vision(image_base64)
            else:
                # Use chat completions API for non-reasoning models
                vision_params = {
                    "model": self.model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                }

                if _requires_max_completion_tokens(self.model):
                    vision_params["max_completion_tokens"] = 10000
                else:
                    vision_params["max_tokens"] = 10000

                response = self.client.chat.completions.create(**vision_params)
                result_text = response.choices[0].message.content

            # Check for empty or None response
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
                raise ValueError(
                    f"Model {self.model} returned invalid JSON in JSON mode."
                )

        except Exception as e:
            logger.error("Error in OpenAI Vision API call with JSON mode: %s", e)
            raise

    def _extract_with_plain_text_vision(self, image_base64: str) -> Dict[str, Any]:
        """Extract data using plain text for models that don't support response_format parameter."""
        try:
            # Create comprehensive JSON instruction for vision processing without response_format
            json_instruction = """Du bist ein Experte für die Extraktion von Kassenbelegdaten aus Bildern. Analysiere das Kassenbelegbild und extrahiere alle verfügbaren Informationen.

Antworte NUR mit einem gültigen JSON-Objekt mit folgender exakter Struktur (keine zusätzlichen Erklärungen oder Text):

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

WICHTIG: 
- Beginne deine Antwort sofort mit { und ende mit }
- Verwende Punkt als Dezimaltrenner für Zahlen
- Falls ein Wert nicht erkennbar ist, verwende null
- Gib NUR das JSON-Objekt zurück, KEINE anderen Texte

Extrahiere die strukturierten Daten aus diesem Kassenbelegbild:"""

            # Check if model supports system messages
            if _supports_system_messages(self.model):
                messages = [
                    {
                        "role": "system",
                        "content": "Du bist ein Experte für die Extraktion von Kassenbelegdaten aus Bildern. Antworte immer mit einem reinen JSON-Objekt ohne zusätzlichen Text.",
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json_instruction},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    },
                ]
            else:
                # For models that don't support system messages
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": json_instruction},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ]

            # Make API call with vision WITHOUT response_format
            if _is_reasoning_model(self.model):
                # Use responses API for reasoning models with correct vision format
                input_content = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": json_instruction},
                            {
                                "type": "input_image",
                                "image_url": f"data:image/jpeg;base64,{image_base64}",
                                "detail": "high",
                            },
                        ],
                    }
                ]

                response_params = {
                    "model": self.model,
                    "input": input_content,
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
                vision_params = {"model": self.model, "messages": messages}

                if _requires_max_completion_tokens(self.model):
                    vision_params["max_completion_tokens"] = 10000
                else:
                    vision_params["max_tokens"] = 10000

                response = self.client.chat.completions.create(**vision_params)
                result_text = response.choices[0].message.content

            # Check for empty or None response
            if not result_text or result_text.strip() == "":
                logger.error("Received empty response from model %s", self.model)
                raise ValueError(f"Model {self.model} returned an empty response.")

            # Clean the response to extract JSON
            result_text = result_text.strip()
            logger.debug(
                "Raw response from model %s: %s", self.model, result_text[:200]
            )

            # Find JSON object in response (handle cases where model adds explanation)
            start_idx = result_text.find("{")
            end_idx = result_text.rfind("}")

            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                json_text = result_text[start_idx : end_idx + 1]
            else:
                # If no brackets found, try the whole response
                json_text = result_text

            logger.debug("Extracted JSON text: %s", json_text[:200])

            try:
                parsed_json = json.loads(json_text)

                # Validate that we have essential fields
                if not isinstance(parsed_json, dict):
                    raise ValueError(f"Model {self.model} returned non-object JSON")

                # Check for completely empty or minimal responses
                meaningful_fields = [
                    "store_name",
                    "receipt_total",
                    "line_items",
                    "store_logo",
                    "currency",
                ]
                has_meaningful_data = any(
                    field in parsed_json
                    and parsed_json[field] is not None
                    and parsed_json[field] != ""
                    for field in meaningful_fields
                )

                if not has_meaningful_data:
                    logger.warning(
                        "Model %s returned JSON with no meaningful data: %s",
                        self.model,
                        parsed_json,
                    )
                    raise ValueError(
                        f"Model {self.model} returned empty or meaningless data"
                    )

                return parsed_json

            except json.JSONDecodeError as json_error:
                logger.error(
                    "Failed to parse JSON response from model %s: %s",
                    self.model,
                    result_text[:200],
                )
                logger.error("JSON parsing error: %s", json_error)

                # Try to fix common JSON issues
                try:
                    # Replace common issues and try again
                    fixed_json = (
                        json_text.replace("\\n", "").replace("\n", "").replace("\t", "")
                    )
                    # Remove trailing commas
                    import re

                    fixed_json = re.sub(r",\s*}", "}", fixed_json)
                    fixed_json = re.sub(r",\s*]", "]", fixed_json)

                    parsed_json = json.loads(fixed_json)
                    logger.info(
                        "Successfully recovered JSON after fixing common issues"
                    )
                    return parsed_json

                except json.JSONDecodeError:
                    raise ValueError(
                        f"Model {self.model} returned invalid JSON in plain text mode: {result_text[:100]}"
                    )

        except Exception as e:
            logger.error("Error in OpenAI Vision API call with plain text mode: %s", e)
            raise

    def _clean_text(self, text):
        """Clean and normalize text data."""
        if not text:
            return ""
        return str(text).strip()

    def _parse_date(self, date_str):
        """Parse date string to standard format."""
        if not date_str:
            return None
        return str(date_str).strip()

    def _parse_time(self, time_str):
        """Parse time string to standard format."""
        if not time_str:
            return None
        return str(time_str).strip()

    def _save_result(self, image_path: str, result: ProcessingResult):
        """Save result to internal list."""
        self.results_list.append(
            {
                "timestamp": time.time(),
                "image_path": image_path,
                "success": result.error is None,
                "language": self.language,
                "currency_default": self.currency_default,
                "image_downscaling": self.enable_image_downscaling,
                **result.to_dict(),
            }
        )


def create_openai_vision_config(
    api_key: Optional[str] = None,
    model: str = "gpt-4o-mini",
    language: str = "german",
    currency_default: str = "EUR",
    enable_image_downscaling: bool = True,
    max_image_dimension: int = 1600,
) -> Dict[str, Any]:
    """Create configuration for OpenAI Vision approach."""
    return {
        "api_key": api_key,
        "model": model,
        "language": language,
        "currency_default": currency_default,
        "enable_image_downscaling": enable_image_downscaling,
        "max_image_dimension": max_image_dimension,
        "results_file": "../results/openai_vision_results.json",
    }

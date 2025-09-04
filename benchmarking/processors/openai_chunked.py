"""
OpenAI Chunked Processor for OCR Benchmarking Framework

This module implements a chunked OpenAI approach based on the 08_01_25.py implementation.
It splits receipt processing into header, items (in chunks), and footer sections with
separate function calls for better accuracy on long receipts. Includes OCR result caching
for improved development workflow and reduced processing costs.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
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


class OpenAIChunkedApproach(CachedPaddleOCRMixin, OCRApproach):
    """
    Chunked OpenAI implementation that processes receipts in sections.

    This approach:
    1. Takes pre-extracted text (assumes OCR is done externally)
    2. Splits receipt into header, items, and footer sections
    3. Processes items in configurable chunks
    4. Uses separate function schemas for different sections
    5. Combines results into standardized format
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("OpenAI Chunked", config)

        # Configuration
        self.api_key = self.config.get("api_key") or os.environ.get("OPENAI_API_KEY")
        self.model = self.config.get("model", "gpt-4o-mini")
        self.chunk_size = self.config.get("chunk_size", 5)
        self.results_file = self.config.get("results_file")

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

            # Test API access
            test_response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5,
            )

            if test_response.choices:
                logger.info(
                    "OpenAI Chunked setup successful with model: %s", self.model
                )
                if self.text_extraction_method == "paddleocr":
                    logger.info("Using PaddleOCR for text extraction")
                self._setup_complete = True
                return True

            return False

        except Exception as e:
            logger.error("Failed to setup OpenAI Chunked: %s", e)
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
        """Process receipt using chunked OpenAI approach."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("OpenAI Chunked not properly initialized")

            # Extract text from image (placeholder implementation)
            text_content = self._extract_text_from_image(image_path)
            if not text_content:
                raise ValueError("Could not extract text from image")

            # Extract receipt data using chunked approach
            receipt_data = self._extract_receipt_data(text_content)

            # Convert to standardized format
            standardized_receipt = convert_standardized_to_framework_format(
                receipt_data
            )

            # Calculate processing time and cost
            processing_time_ms = (time.time() - start_time) * 1000

            # Calculate text tokens
            # Note: This processor only sends text to OpenAI (after OCR), not images
            text_input_tokens = len(text_content) // 4
            text_output_tokens = len(json.dumps(receipt_data)) // 4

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
                    "overall": 0.88
                },  # Slightly higher due to chunked processing
                raw_output=receipt_data,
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
                            "chunk_size": self.chunk_size,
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
        logger.info("OpenAI Chunked cleanup completed")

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
        total_results = len(ocr_results[0]) if ocr_results[0] else 0
        logger.debug("Processing %d OCR results", total_results)

        for i, result in enumerate(ocr_results[0]):
            if result and len(result) >= 2 and result[0] and len(result[0]) >= 4:
                valid_results.append(result)
                logger.debug(
                    "Result %d: valid - %s",
                    i,
                    (
                        result[1][0]
                        if len(result) > 1 and len(result[1]) > 0
                        else "no text"
                    ),
                )
            else:
                logger.debug("Result %d: invalid - structure: %s", i, type(result))

        logger.debug("Valid results: %d/%d", len(valid_results), total_results)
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

    def _extract_receipt_data(self, text: str) -> Dict[str, Any]:
        """Extract receipt data using chunked processing approach."""
        lines = text.split("\n")
        header_lines, item_lines, footer_lines = self._split_receipt_sections(lines)

        # Process items in chunks
        all_items = []
        item_chunks = [
            item_lines[i : i + self.chunk_size]
            for i in range(0, len(item_lines), self.chunk_size)
        ]

        for chunk in item_chunks:
            chunk_text = "\n".join(chunk)
            items = self._process_items_chunk(chunk_text)
            all_items.extend(items)

        # Extract header info
        header_data = self._extract_header_info("\n".join(header_lines))

        # Extract footer info
        footer_data = self._extract_footer_info("\n".join(footer_lines))

        # Combine all data in standardized format
        combined_data = {
            "currency": "EUR",  # Default for German receipts
            "line_item": all_items,
            "receipt_total": footer_data.get("total_amount", 0),
            "store_logo": header_data.get("store_identifier", ""),
            "store_location": {
                "store_street": header_data.get("store_street", ""),
                "store_city": header_data.get("store_city", ""),
                "store_zip_code": header_data.get("store_zip_code", ""),
            },
            "receipt_date": header_data.get("receipt_date"),
            "receipt_time": header_data.get("receipt_time"),
            "payment_method": footer_data.get("payment_method"),
        }

        return combined_data

    def _split_receipt_sections(self, lines: List[str]) -> tuple:
        """
        Split receipt lines into header, items, and footer sections.

        Simple heuristic implementation - in practice you might use more
        sophisticated methods like machine learning classification.
        """
        # Filter out empty lines
        non_empty_lines = [line.strip() for line in lines if line.strip()]

        if len(non_empty_lines) <= 3:
            # Very short receipt, treat as single section
            return non_empty_lines[:1], non_empty_lines[1:-1], non_empty_lines[-1:]

        # Simple heuristic: first 3 lines = header, last 3 lines = footer
        header_size = min(3, len(non_empty_lines) // 3)
        footer_size = min(3, len(non_empty_lines) // 3)

        header_lines = non_empty_lines[:header_size]
        footer_lines = non_empty_lines[-footer_size:]
        item_lines = (
            non_empty_lines[header_size:-footer_size]
            if len(non_empty_lines) > header_size + footer_size
            else []
        )

        return header_lines, item_lines, footer_lines

    def _process_items_chunk(self, chunk_text: str) -> List[Dict[str, Any]]:
        """Process a chunk of item lines using OpenAI function calling."""
        try:
            prompt = f"""Extract item information from these receipt lines. Make sure to separate quantity from item names if they're embedded:
            {chunk_text}"""

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that extracts structured data from receipts and corrects basic OCR mistakes.",
                    },
                    {"role": "user", "content": prompt},
                ],
                functions=[self._create_items_function()],
                function_call={"name": "extract_items"},
            )

            return json.loads(response.choices[0].message.function_call.arguments)[
                "items"
            ]

        except Exception as e:
            logger.error(f"Error processing items chunk: {e}")
            return []

    def _extract_header_info(self, header_text: str) -> Dict[str, Any]:
        """Extract header information using OpenAI function calling."""
        try:
            prompt = (
                f"Extract header information from these receipt lines:\n{header_text}"
            )

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that extracts structured data from receipts and corrects basic OCR mistakes.",
                    },
                    {"role": "user", "content": prompt},
                ],
                functions=[self._create_header_function()],
                function_call={"name": "extract_header"},
            )

            return json.loads(response.choices[0].message.function_call.arguments)

        except Exception as e:
            logger.error(f"Error extracting header info: {e}")
            return {}

    def _extract_footer_info(self, footer_text: str) -> Dict[str, Any]:
        """Extract footer information using OpenAI function calling."""
        try:
            prompt = (
                f"Extract footer information from these receipt lines:\n{footer_text}"
            )

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that extracts structured data from receipts and corrects basic OCR mistakes.",
                    },
                    {"role": "user", "content": prompt},
                ],
                functions=[self._create_footer_function()],
                function_call={"name": "extract_footer"},
            )

            return json.loads(response.choices[0].message.function_call.arguments)

        except Exception as e:
            logger.error(f"Error extracting footer info: {e}")
            return {}

    def _create_items_function(self) -> Dict[str, Any]:
        """Create function definition for item extraction."""
        return {
            "name": "extract_items",
            "description": "Extracts item information from receipt lines",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "item_name": {
                                    "type": "string",
                                    "description": "The name or description of the purchased item.",
                                },
                                "item_quantity": {
                                    "type": "string",
                                    "description": "The quantity of the item purchased (e.g. '2', '500g'). Extract only the numeric value if embedded in text.",
                                },
                                "price_per_unit": {
                                    "type": "string",
                                    "description": "The price for a single unit of the item, without discounts.",
                                },
                                "price_subtotal": {
                                    "type": "string",
                                    "description": "The total price for the item before any discounts.",
                                },
                            },
                            "required": ["item_name", "price_subtotal"],
                        },
                    }
                },
                "required": ["items"],
            },
        }

    def _create_header_function(self) -> Dict[str, Any]:
        """Create function definition for header extraction."""
        return {
            "name": "extract_header",
            "description": "Extracts header information from receipt",
            "parameters": {
                "type": "object",
                "properties": {
                    "store_street": {
                        "type": "string",
                        "description": "Street name without number",
                    },
                    "store_street_nr": {
                        "type": "string",
                        "description": "Street number",
                    },
                    "store_city": {"type": "string", "description": "City name"},
                    "store_zip_code": {"type": "string", "description": "ZIP code"},
                },
                "required": ["store_street", "store_city"],
            },
        }

    def _create_footer_function(self) -> Dict[str, Any]:
        """Create function definition for footer extraction."""
        return {
            "name": "extract_footer",
            "description": "Extracts footer information from receipt",
            "parameters": {
                "type": "object",
                "properties": {
                    "total_amount": {
                        "type": "string",
                        "description": "Final total amount including all items and taxes",
                    },
                    "receipt_date": {
                        "type": "string",
                        "description": "Receipt date in YYYY-MM-DD or DD.MM.YY format",
                    },
                    "receipt_time": {
                        "type": "string",
                        "description": "Receipt time in HH:MM or HH:MM:SS format",
                    },
                    "payment_method": {
                        "type": "string",
                        "description": "Payment method used",
                    },
                },
                "required": ["total_amount", "receipt_date"],
            },
        }

    def _convert_to_standard_format(self, data: Dict[str, Any]) -> ExtractedReceipt:
        """Convert extracted data to standardized format."""
        # Extract line items
        line_items = []
        for item in data.get("items", []):
            line_item = ReceiptLineItem(
                name=self._clean_text(item.get("item_name")),
                quantity=self._parse_quantity(item.get("item_quantity")),
                unit_price=self._clean_price(item.get("price_per_unit")),
                total_price=self._clean_price(item.get("price_subtotal")),
            )
            line_items.append(line_item)

        # Build store address from components
        store_address = self._build_store_address(data)

        # Create receipt
        receipt = ExtractedReceipt(
            store_name=self._clean_text(data.get("store_name")),
            store_address=store_address,
            transaction_date=self._parse_date(data.get("receipt_date")),
            transaction_time=self._parse_time(data.get("receipt_time")),
            total_amount=self._clean_price(data.get("total_amount")),
            currency=data.get("currency", "EUR"),
            payment_method=self._clean_text(data.get("payment_method")),
            line_items=line_items,
        )

        # Calculate subtotal and tax if not provided
        if line_items and not receipt.subtotal:
            receipt.subtotal = sum(item.total_price or 0 for item in line_items)

        if receipt.total_amount and receipt.subtotal:
            receipt.tax_amount = receipt.total_amount - receipt.subtotal

        return receipt

    def _build_store_address(self, data: Dict[str, Any]) -> Optional[str]:
        """Build complete store address from header components."""
        components = []

        # Street and number
        street = data.get("store_street")
        street_nr = data.get("store_street_nr")
        if street:
            if street_nr:
                components.append(f"{street} {street_nr}")
            else:
                components.append(street)

        # City and zip
        city = data.get("store_city")
        zip_code = data.get("store_zip_code")
        if zip_code and city:
            components.append(f"{zip_code} {city}")
        elif city:
            components.append(city)

        return ", ".join(components) if components else None

    def _parse_quantity(self, qty_str: Optional[str]) -> Optional[float]:
        """Parse quantity string to float."""
        if not qty_str:
            return None

        try:
            import re

            # Remove non-numeric except decimal separators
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


def create_openai_chunked_config(
    api_key: Optional[str] = None, model: str = "gpt-4o-mini", chunk_size: int = 5
) -> Dict[str, Any]:
    """Create configuration for OpenAI Chunked approach."""
    return {
        "api_key": api_key,
        "model": model,
        "chunk_size": chunk_size,
        "text_extraction_method": "placeholder",  # or "paddleocr", "tesseract", etc.
        "results_file": "../results/openai_chunked_results.json",
    }

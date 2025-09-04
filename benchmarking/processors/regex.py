"""
Regex-based Receipt Processing for OCR Benchmarking Framework

This module implements a pure regex-based approach for receipt data extraction.
It uses PaddleOCR for text extraction followed by deterministic pattern matching
to identify receipt elements. Includes OCR result caching for improved development
workflow and reduced processing costs.

The approach serves as a baseline to measure what can be achieved without ML models,
using only pattern matching and text processing techniques.
"""

import re
import cv2
import time
import json
import logging
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path

# Optional imports with graceful fallback
try:
    from paddleocr import PaddleOCR

    PADDLEOCR_AVAILABLE = True
except ImportError as e:
    logging.warning("PaddleOCR not available: %s", e)
    PADDLEOCR_AVAILABLE = False
    PaddleOCR = None

from base_framework import (
    OCRApproach,
    ProcessingResult,
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
)
from cache import CachedPaddleOCRMixin

from config_manager import get_logger


logger = get_logger(__name__)


class RegexApproach(CachedPaddleOCRMixin, OCRApproach):
    """
    Regex-based receipt processing approach.

    This approach:
    1. Uses PaddleOCR to extract text from the image
    2. Applies document rotation correction if needed
    3. Uses regex patterns to identify receipt sections and line items
    4. Provides extensive logging for iterative improvement
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Regex-based Extraction", config)

        # Configuration
        self.ocr_lang = self.config.get("ocr_lang", "german")
        self.use_angle_cls = self.config.get("use_angle_cls", True)
        self.results_file = self.config.get("results_file")
        self.log_level = self.config.get("log_level", "DEBUG")
        self.save_unparsed_lines = self.config.get("save_unparsed_lines", True)

        # Configure logger to show debug messages
        if self.log_level == "DEBUG":
            logger.setLevel(logging.DEBUG)
            # Also ensure the handler shows debug messages
            for handler in get_logger().handlers:
                handler.setLevel(logging.DEBUG)

        # Initialize OCR caching
        cache_config = self.config.get("caching", {})
        self._init_ocr_cache(
            cache_dir=cache_config.get("cache_dir", "../cache/ocr"),
            cache_ttl_hours=cache_config.get("ttl_hours", 168),
            enable_caching=cache_config.get("enabled", True),
        )

        # Components
        self.ocr: Optional[PaddleOCR] = None

        # Results storage
        self.results_list = []
        self.unparsed_lines = []  # Store lines that couldn't be parsed for analysis

        # Regex patterns for different receipt elements
        self._init_patterns()

    def _init_patterns(self):
        """Initialize regex patterns for different receipt elements."""

        # Store name patterns (common German supermarkets)
        self.store_patterns = [
            r"\b(REWE|EDEKA|ALDI|LIDL|NETTO|PENNY|KAUFLAND|REAL)\b",
            r"^\s*([A-ZÄÖÜ][A-ZÄÖÜßa-z\s&-]{3,20})\s*$",  # Generic store name pattern
        ]

        # Date patterns (various German formats)
        self.date_patterns = [
            r"(\d{1,2})\.(\d{1,2})\.(\d{4})",  # DD.MM.YYYY
            r"(\d{1,2})\.(\d{1,2})\.(\d{2})",  # DD.MM.YY
            r"(\d{1,2})/(\d{1,2})/(\d{4})",  # DD/MM/YYYY
            r"(\d{1,2})-(\d{1,2})-(\d{4})",  # DD-MM-YYYY
        ]

        # Time patterns (specific patterns first to avoid date conflicts)
        self.time_patterns = [
            r"(\d{1,2}):(\d{2}):(\d{2})\s+Uhr",  # HH:MM:SS Uhr (with space)
            r"(\d{1,2}):(\d{2})\s+Uhr",  # HH:MM Uhr (with space)
            r"(?:^|\s)(\d{1,2}):(\d{2}):(\d{2})(?:\s|$)",  # HH:MM:SS (word boundaries)
            r"(?:^|\s)(\d{1,2}):(\d{2})(?:\s|$)",  # HH:MM (word boundaries)
        ]

        # Line item patterns (priority order: most specific to general)
        self.line_item_patterns = [
            # Pattern 1: "2 STK x 1,49 EUR    2,98" or "2x 1,49    2,98"
            {
                "name": "quantity_unit_price_total",
                "pattern": r"^(.+?)\s+(\d+)\s*(?:STK|x)\s*(?:x\s*)?(\d+[.,]\d{2})\s*(?:EUR)?\s+(\d+[.,]\d{2})\s*([AB])?\s*\*?\s*$",
                "groups": [
                    "item_name",
                    "quantity",
                    "unit_price",
                    "total_price",
                    "tax_class",
                ],
            },
            # Pattern 2: "PRODUCT NAME    2,99 B"
            {
                "name": "simple_name_price",
                "pattern": r"^(.+?)\s+(\d+[.,]\d{2})\s*([AB])?\s*\*?\s*$",
                "groups": ["item_name", "total_price", "tax_class"],
            },
            # Pattern 3: "2 x PRODUCT @ 1.99    3.98"
            {
                "name": "quantity_at_price",
                "pattern": r"^(\d+)\s*x\s*(.+?)\s*@\s*(\d+[.,]\d{2})\s+(\d+[.,]\d{2})\s*([AB])?\s*\*?\s*$",
                "groups": [
                    "quantity",
                    "item_name",
                    "unit_price",
                    "total_price",
                    "tax_class",
                ],
            },
            # Pattern 4: Complex German format with EUR
            {
                "name": "german_complex",
                "pattern": r"^(.+?)\s+(\d+)\s+(?:STK\s+)?(?:x\s+)?(\d+[.,]\d{2})\s+EUR\s+(\d+[.,]\d{2})\s*([AB])?\s*\*?\s*$",
                "groups": [
                    "item_name",
                    "quantity",
                    "unit_price",
                    "total_price",
                    "tax_class",
                ],
            },
        ]

        # Total/payment patterns
        self.total_patterns = [
            r"(?:SUMME|GESAMT|TOTAL|SUM)\s*:?\s*(\d+[.,]\d{2})",
            r"(?:ZU\s+ZAHLEN|ZAHLEN)\s*:?\s*(\d+[.,]\d{2})",
            r"(?:ENDSUMME|GESAMT)\s*:?\s*(\d+[.,]\d{2})",
        ]

        # Payment method patterns
        self.payment_patterns = [
            r"(?:GEG\.|GEGEBEN|BAR)\s*:?\s*(\d+[.,]\d{2})",
            r"(?:KARTE|VISA|MASTERCARD|EC)\s*:?\s*(\d+[.,]\d{2})",
            r"(?:RÜCKGELD|WECHSELGELD)\s*:?\s*(\d+[.,]\d{2})",
        ]

        # Lines to ignore (system/administrative entries)
        self.ignore_patterns = [
            r"^\s*TSE[-\s]",  # TSE system entries
            r"^\s*(?:Markt|MARKT)\s*:",  # Market info
            r"^\s*(?:Bon|BON)[-\s]?(?:Nr|NR)",  # Receipt number
            r"^\s*(?:Kasse|KASSE)\s*:",  # Cash register info
            r"^\s*(?:Datum|DATUM)\s*:",  # Date label
            r"^\s*(?:Zeit|ZEIT)\s*:",  # Time label
            r"^\s*(?:PLU|EAN)\s*:",  # Product codes
            r"^\s*\*+\s*$",  # Lines with only asterisks
            r"^\s*-+\s*$",  # Lines with only dashes
            r"^\s*=+\s*$",  # Lines with only equals
        ]

    def setup(self) -> bool:
        """Initialize PaddleOCR and validate dependencies."""
        try:
            if not PADDLEOCR_AVAILABLE:
                logger.error("PaddleOCR not available for regex processor")
                logger.error(
                    "Install with: pip install paddlepaddle paddleocr opencv-python"
                )
                return False

            # Initialize PaddleOCR (using same parameters as openai_simple.py)
            logger.info(
                "Initializing PaddleOCR for regex processor (caching: %s)",
                "enabled" if self.enable_ocr_caching else "disabled",
            )
            logger.debug(
                f"PaddleOCR config: lang={self.ocr_lang}, use_angle_cls={self.use_angle_cls}"
            )
            self.ocr = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.ocr_lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
            )

            logger.info("PaddleOCR initialized successfully for regex processor")
            logger.info(
                f"Using patterns for: {len(self.line_item_patterns)} line item types"
            )
            logger.debug(f"Store patterns: {len(self.store_patterns)}")
            logger.debug(f"Date patterns: {len(self.date_patterns)}")
            logger.debug(f"Time patterns: {len(self.time_patterns)}")

            self._setup_complete = True

            # Log cache initialization status
            if self.enable_ocr_caching:
                logger.debug("OCR caching enabled for regex processor")

            return True

        except Exception as e:
            logger.error(f"Failed to setup regex processor: {e}")
            return False

    def process_receipt(self, image_path: str) -> ProcessingResult:
        """Process receipt using PaddleOCR and regex patterns."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("Regex processor not properly initialized")

            # Read and validate image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not read image: {image_path}")

            logger.info(f"Processing receipt: {image_path}")

            # Extract text using PaddleOCR with caching
            ocr_results, ocr_time_ms = self._extract_text_with_caching_wrapper(
                image, image_path
            )

            # Update timing to exclude OCR time when using cache
            if ocr_time_ms == 0:  # Cache hit
                logger.debug("Used cached OCR result - excluding from processing time")

            # Process OCR results into structured data
            receipt_data = self._parse_receipt_text(ocr_results, image_path)

            # Calculate processing time
            processing_time_ms = (time.time() - start_time) * 1000

            # Log summary
            self._log_parsing_summary(receipt_data, image_path)

            result = ProcessingResult(
                receipt_data=receipt_data,
                processing_time_ms=processing_time_ms,
                confidence_scores={"overall": 0.75},  # Static for regex approach
                raw_output={
                    "ocr_text": ocr_results,
                    "unparsed_lines": self.unparsed_lines,
                },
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

    def _perform_ocr_extraction(self, image_path: str) -> Dict[str, Any]:
        """Perform OCR extraction - used by caching mixin."""
        try:
            # Load and process image (same as original method)
            import cv2

            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")

            # Process image (rotation correction etc.) - simple preprocessing for now
            processed_image = image

            # Perform OCR using the existing logic
            text_lines = self._extract_text_with_ocr_internal(
                processed_image, image_path
            )

            return {
                "text_lines": text_lines,
                "success": True,
                "line_count": len(text_lines),
            }
        except Exception as e:
            logger.error("OCR extraction failed for %s: %s", image_path, e)
            return {
                "text_lines": [],
                "success": False,
                "error": str(e),
                "line_count": 0,
            }

    def _extract_text_with_caching_wrapper(
        self, image, image_path: str
    ) -> Tuple[List[str], float]:
        """Wrapper for cached OCR extraction that works with preprocessed images."""
        if self.enable_ocr_caching:
            # Use cached extraction
            ocr_result, ocr_time = self.extract_text_with_caching(image_path)
            if ocr_result.get("success", False):
                return ocr_result.get("text_lines", []), ocr_time
            else:
                logger.warning("Cached OCR failed, falling back to direct extraction")

        # Fallback to direct extraction
        start_time = time.time()
        text_lines = self._extract_text_with_ocr_internal(image, image_path)
        ocr_time = (time.time() - start_time) * 1000
        return text_lines, ocr_time

    def _extract_text_with_ocr_internal(self, image, image_path: str) -> List[str]:
        """Internal OCR extraction method (without caching)."""
        try:
            logger.debug(f"Running OCR on {image_path}")

            # OCR processing using PaddleOCR 3.0+ API (same approach as openai_simple.py)
            try:
                # Use the processed image instead of file path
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

                # Extract text lines from new format
                text_lines = []
                rec_texts = result["rec_texts"]
                rec_scores = result.get("rec_scores", [])

                for i, text in enumerate(rec_texts):
                    confidence = rec_scores[i] if i < len(rec_scores) else 1.0

                    # Filter low confidence results
                    if confidence >= 0.3:
                        text_lines.append(text.strip())
                        logger.debug(
                            f"OCR line: '{text.strip()}' (confidence: {confidence:.2f})"
                        )
                    else:
                        logger.debug(
                            f"Skipped low confidence: '{text.strip()}' (confidence: {confidence:.2f})"
                        )

            except Exception as e:
                # Fallback to deprecated method if needed
                logger.warning(
                    f"Modern predict() failed, trying deprecated ocr() method: {e}"
                )
                results = self.ocr.ocr(image)

                if not results or not results[0]:
                    logger.warning(f"OCR produced no results for {image_path}")
                    return []

                # Extract text lines from old format
                text_lines = []
                for line in results[0]:
                    if line and len(line) >= 2:
                        text = (
                            line[1][0]
                            if isinstance(line[1], (list, tuple))
                            else str(line[1])
                        )
                        confidence = (
                            line[1][1]
                            if isinstance(line[1], (list, tuple)) and len(line[1]) > 1
                            else 1.0
                        )

                        # Filter low confidence results
                        if confidence >= 0.3:
                            text_lines.append(text.strip())
                            logger.debug(
                                f"OCR line: '{text.strip()}' (confidence: {confidence:.2f})"
                            )
                        else:
                            logger.debug(
                                f"Skipped low confidence: '{text.strip()}' (confidence: {confidence:.2f})"
                            )

            logger.debug(f"OCR extracted {len(text_lines)} text lines")
            return text_lines

        except Exception as e:
            logger.error("OCR extraction failed for %s: %s", image_path, e)
            return []

    def _parse_receipt_text(
        self, text_lines: List[str], image_path: str
    ) -> ExtractedReceipt:
        """Parse OCR text into structured receipt data."""
        logger.debug(f"Starting receipt parsing for {len(text_lines)} lines")

        # Initialize result
        receipt = ExtractedReceipt(currency="EUR")

        # Reset unparsed lines for this receipt
        self.unparsed_lines = []

        # Parse different sections
        store_name = self._extract_store_name(text_lines)
        if store_name:
            receipt.store_logo = store_name
            logger.info(f"Extracted store: {store_name}")

        receipt_date = self._extract_date(text_lines)
        if receipt_date:
            receipt.receipt_date = receipt_date
            logger.info(f"Extracted date: {receipt_date}")

        receipt_time = self._extract_time(text_lines)
        if receipt_time:
            receipt.receipt_time = receipt_time
            logger.info(f"Extracted time: {receipt_time}")

        # Extract line items
        line_items = self._extract_line_items(text_lines)
        receipt.line_item = line_items
        logger.info(f"Extracted {len(line_items)} line items")

        # Extract total
        total = self._extract_total(text_lines)
        if total:
            receipt.receipt_total = total
            logger.info(f"Extracted total: {total}")

        # Extract payment method
        payment_method = self._extract_payment_method(text_lines)
        if payment_method:
            receipt.payment_method = payment_method
            logger.info(f"Extracted payment method: {payment_method}")

        return receipt

    def _extract_store_name(self, text_lines: List[str]) -> Optional[str]:
        """Extract store name from header lines."""
        # Check first few lines for store name
        for i, line in enumerate(text_lines[:5]):
            if not line.strip():
                continue

            for pattern in self.store_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    store_name = match.group(1) if match.groups() else match.group(0)
                    logger.debug(
                        f"Store pattern matched on line {i}: '{line}' -> '{store_name}'"
                    )
                    return store_name.strip()

        logger.debug("No store name patterns matched")
        return None

    def _extract_date(self, text_lines: List[str]) -> Optional[str]:
        """Extract receipt date."""
        for i, line in enumerate(text_lines):
            for pattern in self.date_patterns:
                match = re.search(pattern, line)
                if match:
                    day, month, year = match.groups()
                    # Handle 2-digit years
                    if len(year) == 2:
                        year = "20" + year if int(year) < 50 else "19" + year

                    date_str = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                    logger.debug(
                        f"Date pattern matched on line {i}: '{line}' -> '{date_str}'"
                    )
                    return date_str

        logger.debug("No date patterns matched")
        return None

    def _extract_time(self, text_lines: List[str]) -> Optional[str]:
        """Extract receipt time."""
        for i, line in enumerate(text_lines):
            for pattern in self.time_patterns:
                match = re.search(pattern, line)
                if match:
                    groups = match.groups()
                    if len(groups) == 3:
                        hour, minute, second = groups
                        time_str = (
                            f"{hour.zfill(2)}:{minute.zfill(2)}:{second.zfill(2)}"
                        )
                    else:
                        hour, minute = groups
                        time_str = f"{hour.zfill(2)}:{minute.zfill(2)}:00"

                    logger.debug(
                        f"Time pattern matched on line {i}: '{line}' -> '{time_str}'"
                    )
                    return time_str

        logger.debug("No time patterns matched")
        return None

    def _extract_line_items(self, text_lines: List[str]) -> List[ReceiptLineItem]:
        """Extract line items using section-aware two-pass parsing strategy."""
        line_items = []
        parsed_lines = set()  # Track which lines were successfully parsed

        # Identify receipt sections
        sections = self._identify_sections(text_lines)

        # Pass 1: Try standard single-line patterns (only in products section)
        for i in range(sections["products_start"], sections["products_end"]):
            if i >= len(text_lines):
                break

            line = text_lines[i]
            if not line.strip() or self._should_ignore_line(line):
                continue

            item = self._parse_line_item(line, i)
            if item:
                line_items.append(item)
                parsed_lines.add(i)
                logger.info(
                    f"Parsed item from line {i}: {item.item_name} - {item.item_subtotal}"
                )

        # Pass 2: Try multi-line patterns for unparsed lines (only in products section)
        multi_line_items = self._extract_multi_line_items_in_section(
            text_lines,
            parsed_lines,
            sections["products_start"],
            sections["products_end"],
        )
        line_items.extend(multi_line_items)

        # Store remaining unparsed lines for analysis (all sections)
        for i, line in enumerate(text_lines):
            if not line.strip() or self._should_ignore_line(line) or i in parsed_lines:
                continue

            if self.save_unparsed_lines:
                self.unparsed_lines.append({"line_number": i, "text": line})

        return line_items

    def _identify_sections(self, text_lines: List[str]) -> Dict[str, int]:
        """Dynamically identify receipt sections based on content patterns."""
        sections = {
            "header_end": len(text_lines)
            // 4,  # Dynamic fallback: roughly first quarter
            "products_start": 0,  # Will be set dynamically
            "products_end": len(text_lines),  # Dynamic fallback: end of receipt
            "footer_start": len(text_lines),  # Dynamic fallback: end of receipt
        }

        products_start_found = False

        for i, line in enumerate(text_lines):
            line_lower = line.lower().strip()

            # Products section start markers (in order of preference)
            # 1. Explicit price/item headers
            if re.search(
                r"\b(preis|price|artikel|item)\b.*\b(eur|euro|€)\b", line_lower
            ):
                sections["products_start"] = i + 1
                sections["header_end"] = i
                products_start_found = True
                logger.debug(
                    f"Products section starts after price header line {i}: '{line}'"
                )

            # 2. Standalone currency symbols (usually precede items)
            elif not products_start_found and re.search(
                r"^\s*(eur|euro|€)\s*$", line_lower
            ):
                sections["products_start"] = i + 1
                sections["header_end"] = i
                products_start_found = True
                logger.debug(
                    f"Products section starts after currency line {i}: '{line}'"
                )

            # 3. Common receipt headers ending (store info, VAT, phone, etc.)
            elif not products_start_found and re.search(
                r"(tel\.|phone|mwst|vat|ust|de\d+)", line_lower
            ):
                # Products likely start soon after store info
                sections["products_start"] = i + 1
                sections["header_end"] = i
                logger.debug(
                    f"Products section starts after store info line {i}: '{line}'"
                )

            # Products section end markers (totals/summary start)
            elif re.search(
                r"^\s*(summe|gesamt|total|sum|subtotal|zwischensumme)\s*$", line_lower
            ):
                sections["products_end"] = i
                logger.debug(f"Products section ends at line {i}: '{line}'")

            # Footer section start (payment/transaction details)
            elif re.search(
                r"\b(kartenzahlung|zahlung|payment|terminal|emv|pan|visa|mastercard|ec-karte)\b",
                line_lower,
            ):
                if sections["footer_start"] > i:
                    sections["footer_start"] = i
                    logger.debug(f"Footer section starts at line {i}: '{line}'")

        # Dynamic fallbacks if no explicit markers found
        if not products_start_found:
            # Look for first line that could be a product (has letters and reasonable length)
            for i, line in enumerate(text_lines):
                if (
                    len(line.strip()) > 5
                    and any(c.isalpha() for c in line)
                    and not re.search(
                        r"^[A-Z\s]+$", line.strip()
                    )  # Not all caps header
                    and not re.search(r"^\d+$", line.strip())
                ):  # Not just numbers
                    sections["products_start"] = i
                    sections["header_end"] = max(0, i - 1)
                    logger.debug(
                        f"Products section starts at line {i} (dynamic): '{line}'"
                    )
                    break

        # Ensure logical ordering with dynamic bounds
        if sections["products_start"] >= sections["products_end"]:
            # If no explicit end found, assume products take middle portion of receipt
            max_products_length = max(10, len(text_lines) // 2)
            sections["products_end"] = min(
                sections["products_start"] + max_products_length, len(text_lines)
            )

        logger.debug(f"Section boundaries: {sections}")
        return sections

    def _extract_multi_line_items_in_section(
        self,
        text_lines: List[str],
        parsed_lines: set,
        section_start: int,
        section_end: int,
    ) -> List[ReceiptLineItem]:
        """Extract items that span multiple lines within a specific section."""
        multi_line_items = []
        used_lines = set(parsed_lines)

        for i in range(section_start, section_end):
            if i >= len(text_lines) or i in used_lines or not text_lines[i].strip():
                continue

            line = text_lines[i]
            if self._should_ignore_line(line):
                continue

            # Check if this looks like a product name (no price pattern)
            if self._looks_like_product_name(line):
                # Look for price in next few lines (but stay within section)
                for j in range(i + 1, min(i + 4, section_end, len(text_lines))):
                    if j in used_lines or not text_lines[j].strip():
                        continue

                    price_match = self._looks_like_standalone_price(text_lines[j])
                    if price_match:
                        # Create combined item
                        item = self._build_multi_line_item(
                            line.strip(), text_lines[j].strip(), i, j
                        )
                        if item:
                            multi_line_items.append(item)
                            used_lines.add(i)
                            used_lines.add(j)
                            logger.info(
                                f"Parsed multi-line item from lines {i}-{j}: {item.item_name} - {item.item_subtotal}"
                            )
                            break

        return multi_line_items

    def _looks_like_product_name(self, line: str) -> bool:
        """Check if line looks like a standalone product name (section-aware)."""
        line = line.strip()

        # Must have letters and reasonable length
        if len(line) <= 3 or not any(c.isalpha() for c in line):
            return False

        # Must not contain price patterns
        if re.search(r"\d+[.,]\d{2}", line) or re.search(r"^\s*\d+\s*$", line):
            return False

        # Exclude common non-product patterns (now that we're in products section)
        exclude_patterns = [
            r"^\s*[A-Z]{2,}\d+\s*$",  # VAT IDs like "DE145803832"
            r"\b(preis|price|gesamt|summe|total|netto|brutto|steuer|tax)\b",  # Headers/totals
            r"\b(kartenzahlung|zahlung|rückgeld|terminal|emv|pan)\b",  # Payment terms
            r"^\s*[A-Z\s]+\d*\s*$",  # All caps abbreviations
            r"%\s*$",  # Tax percentages
        ]

        line_lower = line.lower()
        for pattern in exclude_patterns:
            if re.search(pattern, line_lower):
                return False

        # Positive indicators for product names
        # Should look like actual product names with mixed content
        if (
            any(c.islower() for c in line)  # Has lowercase letters
            or re.search(
                r"\b\d+g\b|\b\d+ml\b|\b\d+kg\b", line_lower
            )  # Has quantities/weights
            or len(line.split()) >= 2
        ):  # Multi-word (more likely to be product)
            return True

        return False

    def _looks_like_standalone_price(self, line: str) -> Optional[dict]:
        """Check if line looks like a standalone price with tax indicator."""
        # Pattern: price + optional tax class (e.g., "2,49 B")
        match = re.match(r"^\s*(\d+[.,]\d{2})\s*([ABÀ])?\s*\*?\s*$", line.strip())
        if match:
            price, tax_class = match.groups()
            # Handle OCR artifact: À -> A
            if tax_class == "À":
                tax_class = "A"
            return {"price": price, "tax_class": tax_class}
        return None

    def _build_multi_line_item(
        self, product_line: str, price_line: str, line1: int, line2: int
    ) -> Optional[ReceiptLineItem]:
        """Build a line item from separate product name and price lines."""
        try:
            price_info = self._looks_like_standalone_price(price_line)
            if not price_info:
                return None

            # Clean product name
            item_name = self._clean_item_name(product_line)
            if not item_name:
                return None

            # Parse price
            total_price = self._parse_price(price_info["price"])
            if total_price is None:
                logger.debug(f"Failed to parse price: '{price_info['price']}'")
                return None

            # Build item
            item = ReceiptLineItem(
                item_name=item_name,
                item_subtotal=total_price,
                item_amount="1",  # Default quantity as string
                item_price_per_unit=str(total_price),
                item_taxclass=price_info.get("tax_class", ""),
            )

            logger.debug(
                f"Built multi-line item: {item_name} - {total_price} (lines {line1}-{line2})"
            )
            return item

        except Exception as e:
            logger.warning(
                f"Failed to build multi-line item from lines {line1}-{line2}: {e}"
            )
            return None

    def _should_ignore_line(self, line: str) -> bool:
        """Check if line should be ignored based on ignore patterns."""
        for pattern in self.ignore_patterns:
            if re.match(pattern, line, re.IGNORECASE):
                return True
        return False

    def _parse_line_item(
        self, line: str, line_number: int
    ) -> Optional[ReceiptLineItem]:
        """Try to parse a line as a receipt line item."""

        for pattern_info in self.line_item_patterns:
            pattern_name = pattern_info["name"]
            pattern = pattern_info["pattern"]
            groups = pattern_info["groups"]

            logger.debug(
                f"Trying pattern '{pattern_name}' on line {line_number}: '{line}'"
            )

            match = re.match(pattern, line.strip(), re.IGNORECASE)
            if match:
                logger.debug(
                    f"Pattern '{pattern_name}' matched with groups: {match.groups()}"
                )

                try:
                    # Extract matched groups
                    values = match.groups()
                    parsed_data = {}

                    for i, group_name in enumerate(groups):
                        if i < len(values) and values[i]:
                            parsed_data[group_name] = values[i]

                    # Build line item
                    item = self._build_line_item(parsed_data, pattern_name, line_number)
                    if item:
                        logger.debug(f"Successfully built item: {item.item_name}")
                        return item

                except Exception as e:
                    logger.warning(
                        f"Failed to build item from pattern '{pattern_name}': {e}"
                    )
                    continue

        return None

    def _build_line_item(
        self, parsed_data: Dict[str, str], pattern_name: str, line_number: int
    ) -> Optional[ReceiptLineItem]:
        """Build a ReceiptLineItem from parsed data."""
        try:
            # Extract item name
            item_name = parsed_data.get("item_name", "").strip()
            if not item_name:
                logger.debug(f"No item name found in parsed data: {parsed_data}")
                return None

            # Clean item name
            item_name = self._clean_item_name(item_name)

            # Extract and convert prices
            total_price = None
            unit_price = None

            if "total_price" in parsed_data:
                total_price = self._parse_price(parsed_data["total_price"])

            if "unit_price" in parsed_data:
                unit_price = self._parse_price(parsed_data["unit_price"])

            # If no total price but have unit price and quantity
            if (
                total_price is None
                and unit_price is not None
                and "quantity" in parsed_data
            ):
                try:
                    quantity = float(parsed_data["quantity"])
                    total_price = unit_price * quantity
                    logger.debug(
                        f"Calculated total: {unit_price} * {quantity} = {total_price}"
                    )
                except ValueError:
                    logger.debug(
                        f"Could not parse quantity/price for calculation: {parsed_data}"
                    )

            if total_price is None:
                logger.debug(f"No valid price found for item: {item_name}")
                return None

            # Extract optional fields
            quantity = parsed_data.get("quantity")
            tax_class = parsed_data.get("tax_class")

            item = ReceiptLineItem(
                item_name=item_name,
                item_subtotal=total_price,
                item_amount=quantity,
                item_taxclass=tax_class,
            )

            logger.debug(
                f"Built line item: {item.item_name} - {item.item_subtotal} (pattern: {pattern_name})"
            )
            return item

        except Exception as e:
            logger.error(f"Error building line item from line {line_number}: {e}")
            return None

    def _clean_item_name(self, name: str) -> str:
        """Clean item name by removing common artifacts."""
        # Remove leading/trailing whitespace
        name = name.strip()

        # Remove common prefixes/suffixes
        name = re.sub(r"^\d+\s*[*x]\s*", "", name)  # Remove "2x " prefix
        name = re.sub(r"\s+@\s*$", "", name)  # Remove " @" suffix

        # Clean up multiple spaces
        name = re.sub(r"\s+", " ", name)

        return name.strip()

    def _parse_price(self, price_str: str) -> Optional[float]:
        """Parse German price format to float."""
        if not price_str:
            return None

        try:
            # Remove currency symbols and extra characters
            cleaned = re.sub(r"[^\d.,]", "", price_str.strip())

            # Handle German decimal format (comma as decimal separator)
            if "," in cleaned and "." not in cleaned:
                cleaned = cleaned.replace(",", ".")
            elif "," in cleaned and "." in cleaned:
                # European format: 1.234,56 -> 1234.56
                parts = cleaned.split(",")
                if len(parts) == 2 and len(parts[1]) <= 2:
                    # Last comma is decimal separator
                    cleaned = parts[0].replace(".", "") + "." + parts[1]

            price = float(cleaned)
            logger.debug(f"Parsed price: '{price_str}' -> {price}")
            return round(price, 2)

        except (ValueError, TypeError) as e:
            logger.debug(f"Failed to parse price '{price_str}': {e}")
            return None

    def _extract_total(self, text_lines: List[str]) -> Optional[float]:
        """Extract receipt total with look-ahead for multi-line totals."""
        # First try standard patterns (total on same line)
        for i, line in enumerate(text_lines):
            for pattern in self.total_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    total = self._parse_price(match.group(1))
                    if total:
                        logger.debug(
                            f"Total pattern matched on line {i}: '{line}' -> {total}"
                        )
                        return total

        # Try multi-line total detection (keyword + price on next lines)
        for i, line in enumerate(text_lines):
            # Look for total keywords
            if re.search(r"\b(SUMME|GESAMT|TOTAL|SUM)\b", line, re.IGNORECASE):
                # Look for price in next few lines
                for j in range(i + 1, min(i + 5, len(text_lines))):
                    next_line = text_lines[j].strip()
                    if not next_line:
                        continue

                    # Check if this line contains just a price
                    price_match = re.match(r"^(\d+[.,]\d{2})$", next_line)
                    if price_match:
                        total = self._parse_price(price_match.group(1))
                        if total:
                            return total

                    # Also check for numbers that might be split (7, 47 -> 7.47)
                    if re.match(r"^\d+$", next_line) and j + 1 < len(text_lines):
                        next_next_line = text_lines[j + 1].strip()
                        if re.match(r"^\d{2}$", next_next_line):
                            combined_price = f"{next_line}.{next_next_line}"
                            total = self._parse_price(combined_price)
                            if total:
                                logger.debug(
                                    f"Found split total: lines {i}-{j+1} -> {total}"
                                )
                                return total

        logger.debug("No total patterns matched")
        return None

    def _extract_payment_method(self, text_lines: List[str]) -> Optional[str]:
        """Extract payment method with multi-line detection."""
        # First try standard patterns with amounts
        for i, line in enumerate(text_lines):
            for pattern in self.payment_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    # Extract the payment type from the pattern
                    if "BAR" in line.upper():
                        payment = "Bar"
                    elif any(
                        card in line.upper()
                        for card in ["KARTE", "VISA", "MASTERCARD", "EC"]
                    ):
                        payment = "Karte"
                    else:
                        payment = "Unbekannt"

                    logger.debug(
                        f"Payment method matched on line {i}: '{line}' -> '{payment}'"
                    )
                    return payment

        # Try keyword-based detection (payment method without amount on same line)
        for i, line in enumerate(text_lines):
            if re.search(
                r"\b(KARTENZAHLUNG|KARTE|GIROCARD|VISA|MASTERCARD|EC-KARTE)\b",
                line,
                re.IGNORECASE,
            ):
                payment = "Karte"
                logger.debug(
                    f"Card payment keyword found on line {i}: '{line}' -> '{payment}'"
                )
                return payment
            elif re.search(r"\b(BAR|BARGELD|CASH)\b", line, re.IGNORECASE):
                payment = "Bar"
                logger.debug(
                    f"Cash payment keyword found on line {i}: '{line}' -> '{payment}'"
                )
                return payment

        logger.debug("No payment method patterns matched")
        return None

    def _log_parsing_summary(self, receipt: ExtractedReceipt, image_path: str):
        """Log summary of parsing results."""
        logger.info(f"=== Parsing Summary for {image_path} ===")
        logger.info(f"Store: {receipt.store_logo or 'Not found'}")
        logger.info(f"Date: {receipt.receipt_date or 'Not found'}")
        logger.info(f"Time: {receipt.receipt_time or 'Not found'}")
        logger.info(f"Line items: {len(receipt.line_item)}")
        logger.info(f"Total: {receipt.receipt_total or 'Not found'}")
        logger.info(f"Payment: {receipt.payment_method or 'Not found'}")
        logger.info(f"Unparsed lines: {len(self.unparsed_lines)}")

        if self.unparsed_lines:
            logger.debug("Found %d unparsed lines", len(self.unparsed_lines))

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

    def cleanup(self):
        """Clean up resources and save results."""
        if self.results_file and self.results_list:
            try:
                Path(self.results_file).parent.mkdir(parents=True, exist_ok=True)
                with open(self.results_file, "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "approach": self.name,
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

        self.ocr = None
        logger.info("Regex processor cleanup completed")


def create_regex_config() -> Dict[str, Any]:
    """Create configuration for Regex approach."""
    return {
        "ocr_lang": "german",
        "use_angle_cls": True,
        "det_db_thresh": 0.2,
        "det_db_unclip_ratio": 1.6,
        "log_level": "DEBUG",
        "save_unparsed_lines": True,
        "results_file": "../results/regex_results.json",
    }

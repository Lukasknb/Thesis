"""
Donut Processor for OCR Benchmarking Framework

This module implements the Donut model approach for OCR-free document understanding.
It uses the pretrained Donut model fine-tuned on CORD-v2 dataset for receipt extraction.
The implementation is compatible with CPU inference using the transformers library.
"""

import os
import json
import time
import re
import logging
from typing import Dict, Optional, Any, List
from pathlib import Path
from datetime import datetime

# Optional imports with graceful fallback
try:
    import torch
    from PIL import Image
    from transformers import DonutProcessor, VisionEncoderDecoderModel
    import numpy as np

    DONUT_DEPS_AVAILABLE = True
except ImportError as e:
    logging.warning("Donut dependencies not available: %s", e)
    DONUT_DEPS_AVAILABLE = False
    torch = None
    Image = None
    DonutProcessor = None
    VisionEncoderDecoderModel = None

from base_framework import (
    OCRApproach,
    ProcessingResult,
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
)

try:
    from .standardized_schema import convert_standardized_to_framework_format
except ImportError:
    # Fallback for direct imports
    from processors.standardized_schema import convert_standardized_to_framework_format

from config_manager import get_logger


logger = get_logger(__name__)


class DonutApproach(OCRApproach):
    """
    Donut OCR-free implementation for German receipt processing.

    This approach:
    1. Uses pretrained Donut base model (naver-clova-ix/donut-base)
    2. Processes images directly without OCR preprocessing
    3. Generates output directly in custom schema format
    4. Handles German receipt specifics (price formats, tax classes, stores)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__("Donut (OCR-free)", config)

        # Configuration
        self.model_name = self.config.get("model_name", "naver-clova-ix/donut-base")
        self.device = self.config.get("device", "cpu")
        self.max_length = self.config.get("max_length", 768)
        self.image_size = self.config.get("image_size", [1280, 960])
        self.results_file = self.config.get("results_file")

        # Components
        self.model: Optional[VisionEncoderDecoderModel] = None
        self.processor: Optional[DonutProcessor] = None
        self.task_prompt = self._build_schema_prompt()  # Use schema-guided prompt

        # Results storage
        self.results_list = []

        # Cost tracking (self-hosted model)
        self.setup_cost = 1000  # GPU setup costs
        self.monthly_operational_cost = 200  # GPU server costs
        self.developer_hours = 80  # Complex setup
        self.hourly_rate = 75

    def setup(self) -> bool:
        """Initialize Donut model using transformers library."""
        try:
            if not DONUT_DEPS_AVAILABLE:
                logger.error("Donut dependencies not available")
                logger.error("Install with: pip install transformers torch pillow")
                return False

            logger.info("Loading Donut model: %s", self.model_name)
            logger.info("Using device: %s", self.device)

            # Load pretrained processor and model using transformers
            logger.info("Using transformers library for CPU inference")
            self.processor = DonutProcessor.from_pretrained(
                self.model_name, use_fast=True
            )
            self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name)

            # Configure device
            device = torch.device(self.device)
            if self.device == "cuda" and torch.cuda.is_available():
                self.model.to(device)
                logger.info("Model loaded on GPU")
            elif self.device == "mps" and torch.backends.mps.is_available():
                self.model.to(device)
                logger.info("Model loaded on MPS (Apple Silicon)")
            else:
                # CPU inference
                self.model.to("cpu")
                logger.info("Model loaded on CPU")

            self.model.eval()

            # Skip model test to speed up initialization
            logger.info("Donut model setup successful (skipped test for speed)")
            self._setup_complete = True
            return True

        except Exception as e:
            logger.error("Failed to setup Donut model: %s", e)
            return False

    def process_receipt(self, image_path: str) -> ProcessingResult:
        """Process receipt using Donut model."""
        start_time = time.time()

        try:
            if not self._setup_complete:
                raise RuntimeError("Donut model not properly initialized")

            # Load and process image
            image = Image.open(image_path).convert("RGB")
            logger.debug(
                "Image loaded: %s (%dx%d)", image_path, image.width, image.height
            )

            # Run Donut inference using original interface
            inference_start = time.time()
            result = self.inference(image, self.task_prompt)
            inference_time = (time.time() - inference_start) * 1000

            if not result or "predictions" not in result or not result["predictions"]:
                raise ValueError("Donut model produced no results")

            raw_output = result["predictions"][0]
            logger.debug(
                "Raw output from inference: %s (type: %s)", raw_output, type(raw_output)
            )

            # Empty dict is valid output (minimal but processable)
            if not raw_output:
                logger.warning(
                    "Donut model produced minimal output, processing with empty structure"
                )
            logger.debug("Donut raw output: %s", raw_output)

            # Map to standardized schema
            structured_data = self._map_to_target_schema(raw_output)

            # Convert to framework format
            receipt_data = convert_standardized_to_framework_format(structured_data)

            # Calculate confidence scores
            confidence_scores = self._calculate_confidence_scores(
                raw_output, structured_data
            )

            processing_time = (time.time() - start_time) * 1000

            # Update cost tracking (for self-hosted model, cost is operational)
            cost = self.monthly_operational_cost / (30 * 24 * 60)  # Cost per minute
            self.update_cost(cost)

            return ProcessingResult(
                receipt_data=receipt_data,
                processing_time_ms=processing_time,
                confidence_scores=confidence_scores,
                raw_output=raw_output,
                approach_name=self.name,
            )

        except Exception as e:
            processing_time = (time.time() - start_time) * 1000
            logger.error("Error processing receipt with Donut: %s", e)

            return ProcessingResult(
                receipt_data=ExtractedReceipt(),
                processing_time_ms=processing_time,
                confidence_scores={"overall": 0.0},
                error=str(e),
                approach_name=self.name,
            )

    def cleanup(self):
        """Clean up Donut model resources."""
        if self.model:
            del self.model
            self.model = None

        if self.processor:
            del self.processor
            self.processor = None

        # Clear GPU cache if using CUDA
        if torch and torch.cuda.is_available():
            torch.cuda.empty_cache()

        logger.info("Donut model resources cleaned up")

    def _build_schema_prompt(self) -> str:
        """Build prompt with target schema to guide model output toward JSON format."""
        # Create a minimal schema example to guide the model
        schema_example = {
            "currency": "EUR",
            "line_item": [{"item_name": "product name", "item_subtotal": 0.0}],
            "receipt_total": 0.0,
            "store_logo": "store name",
        }

        # Try to guide model toward JSON format while keeping receipt context
        json_example = json.dumps(schema_example, ensure_ascii=False)
        return f"<s_receipt>{json_example}</s_receipt>"

    def inference(self, image: Image.Image, prompt: str) -> Dict[str, Any]:
        """Mimic the original DonutModel.inference() interface for compatibility."""
        result = self._run_inference(image, prompt)
        if result is not None:
            return {"predictions": [result]}
        else:
            return {"predictions": []}

    def _run_inference(self, image: Image.Image, prompt: str) -> Any:
        """Run inference using transformers Donut model."""
        try:
            # Prepare inputs
            pixel_values = self.processor(image, return_tensors="pt").pixel_values

            # Move to device and ensure consistent dtype
            device = next(self.model.parameters()).device
            pixel_values = pixel_values.to(device)

            # Prepare decoder input
            task_prompt = prompt
            decoder_input_ids = self.processor.tokenizer(
                task_prompt, add_special_tokens=False, return_tensors="pt"
            ).input_ids
            decoder_input_ids = decoder_input_ids.to(device)

            # Generate
            outputs = self.model.generate(
                pixel_values,
                decoder_input_ids=decoder_input_ids,
                max_length=self.max_length,  # Use 768 instead of max_position_embeddings
                pad_token_id=self.processor.tokenizer.pad_token_id,
                eos_token_id=self.processor.tokenizer.eos_token_id,
                use_cache=True,
                num_beams=4,  # Increase from 1 for better quality
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                return_dict_in_generate=True,
                do_sample=False,  # Deterministic generation
                temperature=1.0,
            )

            # Decode output
            sequence = outputs.sequences[0]
            sequence = sequence[decoder_input_ids.shape[-1] :]  # Remove prompt
            decoded_text = self.processor.tokenizer.decode(
                sequence, skip_special_tokens=True
            )

            logger.info(
                f"Decoded text from model (first 200 chars): {decoded_text[:200]}"
            )
            logger.debug("Full decoded text output: %s", decoded_text)

            # Parse JSON output
            try:
                result = json.loads(decoded_text)
                return result
            except json.JSONDecodeError:
                logger.debug("JSON parsing failed, trying CORD XML format")
                # Try parsing CORD-v2 XML format first
                cord_result = self._parse_cord_xml(decoded_text)
                if cord_result:
                    return cord_result

                logger.debug(
                    "CORD XML parsing failed, trying text extraction from: %s",
                    decoded_text[:200],
                )
                # Final fallback: try to extract structured data from text
                extracted = self._extract_from_text(decoded_text)
                # Return extracted data even if minimal - this allows the processor to continue
                return extracted if extracted else {}

        except Exception as e:
            logger.error("Inference failed: %s", e)
            return None

    def _parse_cord_xml(self, text: str) -> Any:
        """Parse CORD-v2 XML format when JSON parsing fails."""
        try:
            import re

            # Extract menu items from CORD XML structure
            items = []

            # Pattern for menu items: <s_nm>name</s_nm>...<s_price>price</s_price>
            pattern = r"<s_nm>\s*(.*?)\s*</s_nm>.*?<s_price>\s*(.*?)\s*</s_price>"
            matches = re.findall(pattern, text, re.DOTALL)

            logger.info(f"Found {len(matches)} CORD XML menu items")

            for name, price in matches:
                name = name.strip()
                price_str = price.strip()

                # Skip empty or very short names
                if not name or len(name) < 2:
                    continue

                # Parse price - handle German format
                try:
                    # Remove any trailing characters, keep only numbers and comma
                    price_clean = re.sub(r"[^\d,]", "", price_str)
                    if price_clean:
                        price_val = float(price_clean.replace(",", "."))
                        items.append({"nm": name, "price": price_val})
                        logger.debug(f"Parsed CORD item: {name} = {price_val}")
                except (ValueError, TypeError) as e:
                    logger.debug(
                        f"Failed to parse price '{price_str}' for item '{name}': {e}"
                    )
                    continue

            # If we found items, return them in a list format similar to CORD
            if items:
                logger.info(f"Successfully parsed {len(items)} items from CORD XML")
                return items
            else:
                logger.debug("No valid items found in CORD XML")
                return None

        except Exception as e:
            logger.error(f"Error parsing CORD XML: {e}")
            return None

    def _extract_from_text(self, text: str) -> Dict[str, Any]:
        """Extract structured data from text output when JSON parsing fails."""
        # This is a fallback when the model doesn't output valid JSON
        # For CORD-v2 format, try to extract basic information
        result = {}

        # Handle partial CORD-v2 output like "<s_menu><s_nm>"
        if "<s_menu>" in text or "<s_nm>" in text or "<s_cnt>" in text:
            # This indicates the model started generating CORD-v2 format
            logger.debug("Detected partial CORD-v2 format output")
            # Return empty structure to allow processing to continue
            return {}

        # Try to find total amount patterns
        total_patterns = [
            r"total.*?(\d+[.,]\d{2})",
            r"sum.*?(\d+[.,]\d{2})",
            r"(\d+[.,]\d{2}).*?total",
        ]

        for pattern in total_patterns:
            total_match = re.search(pattern, text, re.IGNORECASE)
            if total_match:
                total_str = total_match.group(1).replace(",", ".")
                try:
                    result["total"] = float(total_str)
                    break
                except ValueError:
                    continue

        # Try to find store/company name
        store_patterns = [
            r'company.*?:.*?"([^"]+)"',
            r'store.*?:.*?"([^"]+)"',
            r'"nm":\s*"([^"]+)"',
        ]

        for pattern in store_patterns:
            store_match = re.search(pattern, text, re.IGNORECASE)
            if store_match:
                result["company"] = store_match.group(1)
                break

        logger.debug("Extracted from text: %s", result)
        return result

    def _map_to_target_schema(self, donut_output: Any) -> Dict[str, Any]:
        """Map Donut's CORD-v2 output to the target standardized schema."""

        logger.debug(
            "Starting schema mapping with Donut output: %s", type(donut_output)
        )

        if not donut_output:
            logger.debug("Empty Donut output")
            donut_output = []

        # Extract components using helper functions
        store_logo = self._identify_german_stores(donut_output)
        payment_method = self._extract_payment_method(donut_output)
        receipt_date, receipt_time = self._extract_date_time(donut_output)
        receipt_total = self._extract_total_amount(donut_output)
        line_items = self._extract_line_items_from_raw_output(donut_output)

        logger.debug(
            "Extracted - Store: %s, Payment: %s, Total: %s, Items: %d",
            store_logo,
            payment_method,
            receipt_total,
            len(line_items),
        )

        # Build result structure
        result = {
            "currency": "EUR",
            "line_item": line_items,
            "payment_method": payment_method,
            "receipt_date": receipt_date,
            "receipt_time": receipt_time,
            "receipt_total": receipt_total,
            "store_location": {
                "store_city": "",
                "store_street": "",
                "store_zip_code": "",
            },
            "store_logo": store_logo,
        }

        # Validate and correct the output
        result = self._validate_and_correct_output(result)

        return result

    def _extract_line_items_from_raw_output(self, raw_output: Any) -> List[Dict]:
        """Extract line items from raw Donut output - handles nested structure with improved filtering"""
        line_items = []

        logger.debug("Raw output type: %s", type(raw_output))
        logger.debug("Raw output: %s", raw_output)

        if not raw_output:
            return []

        # Enhanced skip indicators for non-product items
        skip_indicators = [
            "TSE-",
            "Geg.",
            "Markt:",
            "Bon-Nr",
            "Kasse:",
            "Bed.:",
            "Steuer",
            "Netto",
            "Brutto",
            "Gesamt",
            "GESAMT",
            "B =",
            "A =",
            "%",
            "SUMME",
            "TOTAL",
            "REWE",
            "EDEKA",
            "ALDI",
            "LIDL",
            "BAR",
            "KARTE",
            "VISA",
            "MASTERCARD",
            "Gesambtstrag",
        ]

        # Payment/total indicators that should never be products
        payment_total_indicators = [
            "Geg. BAR",
            "Gegeben BAR",
            "SUMME",
            "TOTAL",
            "GESAMT",
            "Gesambtstrag",
            "STEUER",
            "NETTO",
            "BRUTTO",
            "TSE-",
        ]

        if isinstance(raw_output, list):
            for item in raw_output:
                if isinstance(item, dict) and "nm" in item:
                    item_name = str(item.get("nm", "")).strip()

                    # Check if this is a main item with nested products in unitprice
                    if "unitprice" in item and isinstance(item["unitprice"], list):
                        logger.debug("Processing nested structure for: %s", item_name)

                        # Process nested items in unitprice array
                        for nested_item in item["unitprice"]:
                            if isinstance(nested_item, dict) and "nm" in nested_item:
                                nested_name = str(nested_item.get("nm", "")).strip()

                                logger.debug("Examining nested item: '%s'", nested_name)

                                # Skip payment/total indicators completely
                                if any(
                                    indicator.upper() in nested_name.upper()
                                    for indicator in payment_total_indicators
                                ):
                                    logger.debug(
                                        "Skipped payment/total indicator: %s",
                                        nested_name,
                                    )
                                    continue

                                # Skip other system indicators
                                if any(
                                    indicator in nested_name.upper()
                                    for indicator in skip_indicators
                                ):
                                    logger.debug(
                                        "Skipped system indicator: %s", nested_name
                                    )
                                    continue

                                if len(nested_name) < 3:  # Skip very short names
                                    logger.debug("Skipped short name: %s", nested_name)
                                    continue

                                # Check for price in nested item
                                nested_price = 0.0
                                nested_tax_class = ""

                                if "price" in nested_item:
                                    price_str = str(nested_item["price"])
                                    nested_price = self._parse_german_price(price_str)
                                    nested_tax_class = self._extract_tax_class(
                                        price_str
                                    )

                                # If nested item has price, use it
                                if (
                                    nested_price > 0 and nested_price < 50
                                ):  # Reasonable single item price
                                    quantity, unit_price = (
                                        self._extract_quantity_and_unit_price(
                                            nested_name
                                        )
                                    )
                                    clean_name = self._clean_item_name(nested_name)

                                    if clean_name:
                                        line_item = {
                                            "item_name": clean_name,
                                            "item_amount": quantity,
                                            "item_price_per_unit": (
                                                unit_price if unit_price else ""
                                            ),
                                            "item_price_unit": (
                                                "EUR" if unit_price else ""
                                            ),
                                            "item_subtotal": nested_price,
                                            "item_taxclass": nested_tax_class,
                                            "item_additional_info": "",
                                            "item_internal_id": 0,
                                        }
                                        line_items.append(line_item)
                                        logger.debug(
                                            "Added nested line item: %s", line_item
                                        )

                    # Process the main item if it has a price and looks like a product
                    if "price" in item:
                        price_str = str(item["price"])
                        price = self._parse_german_price(price_str)
                        tax_class = self._extract_tax_class(price_str)

                        logger.debug(
                            "Examining main item: '%s' with price %s", item_name, price
                        )

                        # Skip payment/total indicators completely
                        if any(
                            indicator.upper() in item_name.upper()
                            for indicator in payment_total_indicators
                        ):
                            logger.debug(
                                "Skipped main payment/total indicator: %s", item_name
                            )
                            continue

                        # Skip other system entries
                        if any(
                            indicator in item_name.upper()
                            for indicator in skip_indicators
                        ):
                            logger.debug("Skipped main system indicator: %s", item_name)
                            continue

                        # Only add if it's a reasonable product price and name
                        if price > 0 and len(item_name) > 2 and price < 50:
                            quantity, unit_price = (
                                self._extract_quantity_and_unit_price(item_name)
                            )
                            clean_name = self._clean_item_name(item_name)

                            # Additional filtering for main items
                            if (
                                clean_name
                                and clean_name.upper()
                                not in ["REWE", "EDEKA", "ALDI", "LIDL"]
                                and not any(
                                    bad_word in clean_name.upper()
                                    for bad_word in ["TOTAL", "SUMME", "GESAMT", "%"]
                                )
                            ):

                                line_item = {
                                    "item_name": clean_name,
                                    "item_amount": quantity,
                                    "item_price_per_unit": (
                                        unit_price if unit_price else ""
                                    ),
                                    "item_price_unit": "EUR" if unit_price else "",
                                    "item_subtotal": price,
                                    "item_taxclass": tax_class,
                                    "item_additional_info": "",
                                    "item_internal_id": 0,
                                }
                                line_items.append(line_item)
                                logger.debug("Added main line item: %s", line_item)

        # Try to recover missing products from raw text
        logger.debug("Attempting to recover missing products from raw text...")
        missing_products = self._extract_missing_products_from_raw_text(raw_output)
        line_items.extend(missing_products)

        # Intelligent duplicate handling - prefer actual prices over estimates
        item_dict = {}
        for item in line_items:
            name = item["item_name"]
            is_estimated = "Estimated from parent group" in item.get(
                "item_additional_info", ""
            )

            if name not in item_dict:
                item_dict[name] = item
                logger.debug("Added first occurrence: %s", name)
            else:
                existing_item = item_dict[name]
                existing_estimated = "Estimated from parent group" in existing_item.get(
                    "item_additional_info", ""
                )

                # Prefer actual price over estimated price
                if existing_estimated and not is_estimated:
                    item_dict[name] = item
                    logger.debug("Replaced estimated with actual price for: %s", name)
                elif not existing_estimated and is_estimated:
                    logger.debug("Kept actual price over estimate for: %s", name)
                else:
                    logger.debug("Removed duplicate item: %s", name)

        unique_items = list(item_dict.values())
        logger.debug(
            "Extracted %d unique line items after intelligent deduplication",
            len(unique_items),
        )
        return unique_items

    def _parse_german_price(self, price_str: str) -> float:
        """Convert German price format to float"""
        if not price_str or not isinstance(price_str, str):
            return 0.0

        # Remove tax class indicators and extra spaces
        price_clean = re.sub(r"\s*[AB]\s*\*?$", "", price_str.strip())
        # Convert German decimal format (comma to dot)
        price_clean = price_clean.replace(",", ".")

        try:
            return float(price_clean)
        except (ValueError, TypeError):
            return 0.0

    def _extract_tax_class(self, price_str: str) -> str:
        """Extract tax class A/B from price string"""
        if not isinstance(price_str, str):
            return ""

        if re.search(r"\bA\b", price_str):
            return "A"
        elif re.search(r"\bB\b", price_str):
            return "B"
        return ""

    def _extract_quantity_and_unit_price(self, item_text: str) -> tuple:
        """Extract quantity and unit price from item text"""
        # Pattern for "X Stk x Y,YY" format
        qty_pattern = r"(\d+)\s*Stk\s*x\s*([\d,]+)"
        match = re.search(qty_pattern, item_text)

        if match:
            quantity = match.group(1)
            unit_price = match.group(2).replace(",", ".")
            return quantity, unit_price

        # Pattern for weight-based items "X,XX kg"
        weight_pattern = r"([\d,]+)\s*kg"
        weight_match = re.search(weight_pattern, item_text, re.IGNORECASE)

        if weight_match:
            return weight_match.group(1).replace(",", "."), ""

        return "1", ""

    def _clean_item_name(self, name: str) -> str:
        """Clean up item names by removing quantity prefixes and extra info"""
        if not isinstance(name, str):
            return ""

        # Remove quantity prefixes like "2 Stk x 0,49"
        name = re.sub(r"^\d+\s*Stk\s*x\s*[\d,]+\s*", "", name)

        # Remove leading/trailing whitespace
        name = name.strip()

        # Remove common German receipt artifacts
        name = re.sub(r"\s*\*+\s*$", "", name)  # Remove trailing asterisks

        return name

    def _identify_german_stores(self, text_content: Any) -> str:
        """Identify German store from receipt content"""
        german_stores = [
            "REWE",
            "EDEKA",
            "ALDI",
            "LIDL",
            "PENNY",
            "NETTO",
            "KAUFLAND",
            "REAL",
            "GLOBUS",
            "HIT",
            "TEGUT",
            "FAMILA",
            "MARKTKAUF",
        ]

        # Convert all content to string for searching
        all_text = str(text_content).upper()

        for store in german_stores:
            if store in all_text:
                return store

        return ""

    def _extract_payment_method(self, content: Any) -> str:
        """Extract payment method from receipt content"""
        payment_indicators = {
            "BAR": ["BAR", "CASH", "GEG. BAR", "GEGEBEN BAR"],
            "KARTE": ["KARTE", "CARD", "EC-KARTE", "VISA", "MASTERCARD", "MAESTRO"],
            "KONTAKTLOS": ["KONTAKTLOS", "CONTACTLESS", "NFC"],
        }

        all_text = str(content).upper()

        for method, indicators in payment_indicators.items():
            for indicator in indicators:
                if indicator in all_text:
                    return method

        return ""

    def _extract_date_time(self, content: Any) -> tuple:
        """Extract date and time from receipt content"""
        all_text = str(content)

        # Look for date patterns
        date_patterns = [
            r"(\d{2})[.-](\d{2})[.-](\d{4})",  # DD.MM.YYYY or DD-MM-YYYY
            r"(\d{4})-(\d{2})-(\d{2})",  # YYYY-MM-DD
            r"(\d{1,2})\.(\d{1,2})\.(\d{4})",  # D.M.YYYY
        ]

        date_str = ""
        for pattern in date_patterns:
            date_match = re.search(pattern, all_text)
            if date_match:
                if len(date_match.group(1)) == 4:  # Year first
                    year, month, day = date_match.groups()
                else:  # Day first
                    day, month, year = date_match.groups()
                date_str = f"{year}-{month.zfill(2)}-{day.zfill(2)}"
                break

        # Look for time
        time_pattern = r"(\d{1,2}):(\d{2}):?(\d{2})?"
        time_match = re.search(time_pattern, all_text)
        time_str = ""
        if time_match:
            hour, minute, second = time_match.groups()
            second = second if second else "00"
            time_str = f"{hour.zfill(2)}:{minute}:{second}"

        return date_str, time_str

    def _extract_total_amount(self, content: Any) -> float:
        """Extract total amount from receipt content"""
        all_text = str(content)

        # Look for total patterns
        total_patterns = [
            r"SUMME.*?([\d+,]\d{2})",
            r"GESAMT.*?([\d+,]\d{2})",
            r"TOTAL.*?([\d+,]\d{2})",
            r"Geg\.\s*BAR.*?([\d+,]\d{2})",
            r"EUR\s+([\d+,]\d{2})(?:\s|$)",
        ]

        for pattern in total_patterns:
            match = re.search(pattern, all_text)
            if match:
                price = self._parse_german_price(match.group(1))
                if price > 0:
                    return price

        # Fallback: find all price-like numbers and return the largest reasonable one
        price_pattern = r"([\d+,]\d{2})"
        prices = re.findall(price_pattern, all_text)

        valid_prices = []
        for price_str in prices:
            price = self._parse_german_price(price_str)
            if 1 <= price <= 1000:  # Reasonable total range
                valid_prices.append(price)

        return max(valid_prices) if valid_prices else 0.0

    def _extract_missing_products_from_raw_text(self, raw_output: Any) -> List[Dict]:
        """Try to extract products that might be completely missing from the structured output"""
        missing_products = []

        # Convert entire output to text for pattern matching
        all_text = str(raw_output)

        # Look for German product patterns that might be missed
        product_patterns = [
            r"([A-ZÄÖÜ][A-ZÄÖÜa-zäöüß\.\s]{3,25})\s+([\d,]+)\s+[AB]?\s*\*?",  # Product name + price + tax class
            r"([A-ZÄÖÜ][A-ZÄÖÜa-zäöüß\.\s]{3,25})\s+EUR\s+([\d,]+)",  # Product + EUR + price
        ]

        # Common German grocery product indicators
        grocery_indicators = [
            "LAUGEN",
            "BROT",
            "ERDBEERE",
            "TRAUBE",
            "SCHOKO",
            "KORN",
            "QUARK",
            "MILCH",
            "JOGHURT",
            "KÄSE",
            "WURST",
            "FLEISCH",
            "GEMÜSE",
            "OBST",
        ]

        for pattern in product_patterns:
            matches = re.findall(pattern, all_text)
            for match in matches:
                if len(match) == 2:
                    product_name, price_str = match
                    product_name = product_name.strip()

                    # Skip if this looks like system text or already extracted
                    if (
                        len(product_name) < 4
                        or any(
                            skip in product_name.upper()
                            for skip in [
                                "SUMME",
                                "TOTAL",
                                "STEUER",
                                "TSE-",
                                "Markt:",
                                "Bon-Nr",
                            ]
                        )
                        or any(
                            indicator in product_name.upper()
                            for indicator in ["REWE", "EDEKA", "ALDI"]
                        )
                    ):
                        continue

                    # Check if this looks like a grocery product
                    looks_like_grocery = any(
                        indicator in product_name.upper()
                        for indicator in grocery_indicators
                    )

                    if looks_like_grocery:
                        try:
                            price = self._parse_german_price(price_str)
                            if 0.25 <= price <= 20:  # Reasonable price range
                                missing_product = {
                                    "item_name": product_name,
                                    "item_amount": "1",
                                    "item_price_per_unit": "",
                                    "item_price_unit": "",
                                    "item_subtotal": price,
                                    "item_taxclass": "",
                                    "item_additional_info": "Recovered from raw text",
                                    "item_internal_id": 0,
                                }
                                missing_products.append(missing_product)
                                logger.debug(
                                    "Recovered missing product: %s", missing_product
                                )
                        except:
                            continue

        return missing_products

    def _validate_and_correct_output(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and correct the extracted data"""

        # Ensure required fields have values
        if not data.get("currency"):
            data["currency"] = "EUR"

        if not data.get("store_logo"):
            data["store_logo"] = "UNKNOWN"

        # Validate total against line items sum
        if data.get("line_item"):
            calculated_total = sum(
                item.get("item_subtotal", 0) for item in data["line_item"]
            )
            current_total = data.get("receipt_total", 0)

            # If we have line items but no total, use calculated total
            if calculated_total > 0 and current_total <= 0:
                data["receipt_total"] = calculated_total
            # If totals don't match significantly, prefer the explicit total
            elif abs(calculated_total - current_total) > 2.0 and current_total > 0:
                # Keep the extracted total as it's more reliable
                pass

        # Ensure receipt_total is a number
        if isinstance(data.get("receipt_total"), str):
            data["receipt_total"] = self._parse_german_price(data["receipt_total"])

        # Clean up line items
        valid_line_items = []
        for item in data.get("line_item", []):
            if item.get("item_name") and item.get("item_subtotal", 0) > 0:
                # Ensure all required fields exist
                item.setdefault("item_amount", "1")
                item.setdefault("item_price_per_unit", "")
                item.setdefault("item_price_unit", "")
                item.setdefault("item_taxclass", "")
                item.setdefault("item_additional_info", "")
                item.setdefault("item_internal_id", 0)

                valid_line_items.append(item)

        data["line_item"] = valid_line_items

        logger.debug(
            "Final validation - %d valid items, total: %s",
            len(valid_line_items),
            data["receipt_total"],
        )

        return data

    def _calculate_confidence_scores(
        self, raw_output: Any, structured_data: Dict[str, Any]
    ) -> Dict[str, float]:
        """Calculate confidence scores based on data completeness and quality."""
        scores = {}

        # Overall confidence based on data completeness
        total_fields = 8  # Number of main fields in schema
        filled_fields = 0

        if structured_data.get("currency"):
            filled_fields += 1
        if structured_data.get("store_logo"):
            filled_fields += 1
        if structured_data.get("receipt_total", 0) > 0:
            filled_fields += 1
        if structured_data.get("line_item"):
            filled_fields += 1
        if structured_data.get("payment_method"):
            filled_fields += 1
        if structured_data.get("receipt_date"):
            filled_fields += 1
        if structured_data.get("receipt_time"):
            filled_fields += 1
        if any(structured_data.get("store_location", {}).values()):
            filled_fields += 1

        scores["overall"] = filled_fields / total_fields

        # Line items confidence
        line_items = structured_data.get("line_item", [])
        if line_items:
            valid_items = sum(
                1
                for item in line_items
                if item.get("item_name") and item.get("item_subtotal", 0) > 0
            )
            scores["line_items"] = valid_items / max(1, len(line_items))
        else:
            scores["line_items"] = 0.0

        # Field-specific confidence
        scores["store_detection"] = 1.0 if structured_data.get("store_logo") else 0.0
        scores["total_extraction"] = (
            1.0 if structured_data.get("receipt_total", 0) > 0 else 0.0
        )
        scores["date_extraction"] = 1.0 if structured_data.get("receipt_date") else 0.0

        return scores

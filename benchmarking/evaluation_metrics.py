"""
Advanced evaluation metrics for OCR benchmarking.

This module provides sophisticated evaluation metrics that go beyond simple exact matching,
including fuzzy string matching, semantic similarity, and field-specific accuracy calculations.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from difflib import SequenceMatcher
import logging

from config_manager import get_logger


logger = get_logger(__name__)


@dataclass
class FieldAccuracy:
    """Represents accuracy metrics for a specific field."""

    exact_matches: int = 0
    fuzzy_matches: int = 0
    total_comparisons: int = 0
    exact_accuracy: float = 0.0
    fuzzy_accuracy: float = 0.0
    combined_accuracy: float = 0.0


@dataclass
class ProcessorEvaluation:
    """Complete evaluation results for a processor."""

    processor_name: str
    total_processed: int
    successful_processed: int
    field_accuracies: Dict[str, FieldAccuracy]
    line_item_accuracy: float
    line_item_field_accuracies: Dict[str, Dict[str, float]]
    overall_accuracy: float
    detailed_comparisons: List[Dict[str, Any]]


class EvaluationMetrics:
    """Advanced evaluation metrics calculator."""

    def __init__(self, fuzzy_threshold: float = 0.8):
        """
        Initialize evaluation metrics calculator.

        Args:
            fuzzy_threshold: Minimum similarity score for fuzzy matching (0.0-1.0)
        """
        self.fuzzy_threshold = fuzzy_threshold
        self.logger = get_logger(__name__)

    def normalize_string(self, text: str) -> str:
        """
        Normalize a string for comparison by removing extra whitespace,
        converting to lowercase, and removing special characters.
        """
        if not text:
            return ""

        # Convert to lowercase and strip
        normalized = str(text).lower().strip()

        # Remove extra whitespace
        normalized = re.sub(r"\s+", " ", normalized)

        # Remove common punctuation that might vary
        normalized = re.sub(r"[,.;:]$", "", normalized)

        return normalized

    def fuzzy_match(self, text1: str, text2: str) -> float:
        """
        Calculate fuzzy string similarity using sequence matching.

        Returns:
            Similarity score between 0.0 and 1.0
        """
        if not text1 or not text2:
            return 0.0

        norm1 = self.normalize_string(text1)
        norm2 = self.normalize_string(text2)

        if norm1 == norm2:
            return 1.0

        return SequenceMatcher(None, norm1, norm2).ratio()

    def normalize_amount(self, amount: Any) -> Optional[float]:
        """
        Normalize monetary amounts for comparison.

        Args:
            amount: Amount as string, float, or int

        Returns:
            Normalized float value or None if invalid
        """
        if amount is None:
            return None

        try:
            # Handle string amounts
            if isinstance(amount, str):
                # Remove currency symbols and spaces
                cleaned = re.sub(r"[^\d.,\-]", "", amount)
                # Handle different decimal separators
                cleaned = cleaned.replace(",", ".")
                return float(cleaned)

            return float(amount)
        except (ValueError, TypeError):
            return None

    def compare_amounts(
        self, amount1: Any, amount2: Any, tolerance: float = 0.01
    ) -> Tuple[bool, bool, float]:
        """
        Compare two monetary amounts with tolerance.

        Returns:
            Tuple of (exact_match, fuzzy_match, difference)
        """
        norm1 = self.normalize_amount(amount1)
        norm2 = self.normalize_amount(amount2)

        if norm1 is None or norm2 is None:
            return False, False, float("inf")

        difference = abs(norm1 - norm2)
        exact_match = difference < tolerance
        fuzzy_match = (
            exact_match  # For amounts, fuzzy is same as exact within tolerance
        )

        return exact_match, fuzzy_match, difference

    def normalize_date(self, date_str: str) -> Optional[str]:
        """
        Normalize date strings for comparison.

        Args:
            date_str: Date string in various formats

        Returns:
            Normalized date string in YYYY-MM-DD format or None
        """
        if not date_str:
            return None

        # Common date patterns
        patterns = [
            r"(\d{4})-(\d{1,2})-(\d{1,2})",  # YYYY-MM-DD
            r"(\d{1,2})\.(\d{1,2})\.(\d{4})",  # DD.MM.YYYY
            r"(\d{1,2})/(\d{1,2})/(\d{4})",  # DD/MM/YYYY or MM/DD/YYYY
            r"(\d{1,2})-(\d{1,2})-(\d{4})",  # DD-MM-YYYY
        ]

        for pattern in patterns:
            match = re.search(pattern, str(date_str))
            if match:
                parts = match.groups()
                if len(parts) == 3:
                    # Assume first pattern is YYYY-MM-DD, others are DD-MM-YYYY
                    if len(parts[0]) == 4:  # Year first
                        year, month, day = parts
                    else:  # Day first (European format)
                        day, month, year = parts

                    try:
                        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
                    except ValueError:
                        continue

        return None

    def find_best_item_match(
        self, target_item: Dict, candidate_items: List[Dict]
    ) -> Tuple[Optional[Dict], float, int]:
        """
        Find the best matching item from a list of candidates using multiple criteria.

        Args:
            target_item: The item to match
            candidate_items: List of potential matches

        Returns:
            Tuple of (best_match_item, similarity_score, match_index)
        """
        if not candidate_items:
            return None, 0.0, -1

        best_match = None
        best_score = 0.0
        best_index = -1

        # Handle both dict and ReceiptLineItem objects for target
        if hasattr(target_item, "name"):
            # ReceiptLineItem object
            target_name = getattr(target_item, "name", "") or ""
            target_price = self.normalize_amount(
                getattr(target_item, "item_subtotal", None)
                or getattr(target_item, "unit_price", None)
            )
            target_quantity = getattr(target_item, "quantity", None)
        else:
            # Dictionary - handle both 'name' and 'item_name' field names
            target_name = target_item.get("name", "") or target_item.get(
                "item_name", ""
            )
            target_price = self.normalize_amount(
                target_item.get("item_subtotal") or target_item.get("unit_price")
            )
            target_quantity = target_item.get("quantity") or target_item.get(
                "item_amount"
            )

        target_name = target_name.strip() if target_name else ""

        for i, candidate in enumerate(candidate_items):
            # Handle both dict and ReceiptLineItem objects for candidates
            if hasattr(candidate, "name"):
                # ReceiptLineItem object
                candidate_name = getattr(candidate, "name", "") or ""
                candidate_price = self.normalize_amount(
                    getattr(candidate, "item_subtotal", None)
                    or getattr(candidate, "unit_price", None)
                )
                candidate_quantity = getattr(candidate, "quantity", None)
            else:
                # Dictionary - handle both 'name' and 'item_name' field names
                candidate_name = candidate.get("name", "") or candidate.get(
                    "item_name", ""
                )
                candidate_price = self.normalize_amount(
                    candidate.get("item_subtotal") or candidate.get("unit_price")
                )
                candidate_quantity = candidate.get("quantity") or candidate.get(
                    "item_amount"
                )

            candidate_name = candidate_name.strip() if candidate_name else ""

            # Calculate name similarity (most important factor)
            name_similarity = self.fuzzy_match(target_name, candidate_name)

            # Calculate price similarity (if both have prices)
            price_similarity = 0.0
            if target_price is not None and candidate_price is not None:
                price_diff = abs(target_price - candidate_price)
                max_price = max(target_price, candidate_price)
                if max_price > 0:
                    price_similarity = max(0, 1 - (price_diff / max_price))
                else:
                    price_similarity = 1.0  # Both are zero
            elif target_price is None and candidate_price is None:
                price_similarity = 1.0  # Both have no price
            # If only one has price, similarity remains 0.0

            # Calculate quantity similarity (if both have quantities)
            quantity_similarity = 0.0
            if target_quantity is not None and candidate_quantity is not None:
                try:
                    target_qty = float(target_quantity)
                    candidate_qty = float(candidate_quantity)
                    if target_qty == candidate_qty:
                        quantity_similarity = 1.0
                    elif target_qty > 0 and candidate_qty > 0:
                        qty_diff = abs(target_qty - candidate_qty)
                        max_qty = max(target_qty, candidate_qty)
                        quantity_similarity = max(0, 1 - (qty_diff / max_qty))
                except (ValueError, TypeError):
                    quantity_similarity = 0.0
            elif target_quantity is None and candidate_quantity is None:
                quantity_similarity = 1.0  # Both have no quantity

            # Weighted composite score
            # Name is most important (70%), then price (20%), then quantity (10%)
            composite_score = (
                name_similarity * 0.7
                + price_similarity * 0.2
                + quantity_similarity * 0.1
            )

            # Round to handle floating-point precision issues
            composite_score = round(composite_score, 10)

            if composite_score > best_score:
                best_score = composite_score
                best_match = candidate
                best_index = i

        return best_match, round(best_score, 10), best_index

    def evaluate_line_item_fields(
        self, items1: List[Dict], items2: List[Dict]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate line item fields individually for field-wise accuracy heatmap.

        Returns:
            Dictionary mapping field names to their accuracy metrics
        """
        line_item_fields = [
            "item_name",
            "item_amount",
            "item_price_per_unit",
            "item_subtotal",
            "item_taxclass",
        ]
        field_accuracies = {}

        for field in line_item_fields:
            field_accuracies[field] = {
                "exact_matches": 0,
                "fuzzy_matches": 0,
                "total_comparisons": 0,
                "exact_accuracy": 0.0,
                "fuzzy_accuracy": 0.0,
                "combined_accuracy": 0.0,
            }

        if not items1 and not items2:
            # Both empty - perfect match for all fields
            for field in line_item_fields:
                field_accuracies[field]["exact_accuracy"] = 1.0
                field_accuracies[field]["fuzzy_accuracy"] = 1.0
                field_accuracies[field]["combined_accuracy"] = 1.0
            return field_accuracies

        if not items1 or not items2:
            # One is empty - zero accuracy for all fields
            for field in line_item_fields:
                field_accuracies[field]["exact_accuracy"] = 0.0
                field_accuracies[field]["fuzzy_accuracy"] = 0.0
                field_accuracies[field]["combined_accuracy"] = 0.0
            return field_accuracies

        # Find best matches for items
        matched_pairs = []
        used_indices = set()

        for item1 in items1:
            candidates = [
                items2[i] for i in range(len(items2)) if i not in used_indices
            ]
            candidate_indices = [i for i in range(len(items2)) if i not in used_indices]

            if candidates:
                best_match, similarity, relative_index = self.find_best_item_match(
                    item1, candidates
                )

                if best_match and similarity >= self.fuzzy_threshold:
                    actual_index = candidate_indices[relative_index]
                    matched_pairs.append((item1, best_match, similarity))
                    used_indices.add(actual_index)

        # Evaluate each field for matched pairs
        for item1, item2, _ in matched_pairs:
            for field in line_item_fields:
                # Extract field values with object compatibility and field name mapping
                def get_field_value(item, field_name):
                    """Get field value handling both object attributes and dict keys with field name mapping."""
                    if hasattr(item, field_name):
                        return getattr(item, field_name, None)
                    else:
                        # Handle field name mappings for dictionaries
                        field_mappings = {
                            "name": ["name", "item_name"],
                            "quantity": ["quantity", "item_amount"],
                            "unit_price": [
                                "unit_price",
                                "item_price_per_unit",
                                "item_subtotal",
                            ],
                            "total_price": ["total_price", "item_subtotal"],
                            "tax_class": ["tax_class", "item_taxclass"],
                        }
                        possible_fields = field_mappings.get(field_name, [field_name])
                        for possible_field in possible_fields:
                            value = item.get(possible_field)
                            if value is not None:
                                return value
                        return None

                value1 = get_field_value(item1, field)
                value2 = get_field_value(item2, field)

                # Note: We're evaluating extracted results vs ground truth
                # The defaulted value logic should only apply to ground truth data,
                # but this is line item evaluation where we don't have separate gt/ocr context
                # For now, let's evaluate all fields to get proper metrics

                # Count this comparison
                field_accuracies[field]["total_comparisons"] += 1

                # Evaluate field-specific matching
                exact_match = False
                fuzzy_match = False

                if field in ["unit_price", "total_price"]:
                    if value1 is not None and value2 is not None:
                        norm1 = self.normalize_amount(value1)
                        norm2 = self.normalize_amount(value2)
                        if norm1 is not None and norm2 is not None:
                            exact_match = abs(norm1 - norm2) < 0.01
                            fuzzy_match = exact_match
                    elif value1 is None and value2 is None:
                        exact_match = fuzzy_match = True
                elif field == "quantity":
                    try:
                        if value1 is not None and value2 is not None:
                            exact_match = float(value1) == float(value2)
                            fuzzy_match = exact_match
                        elif value1 is None and value2 is None:
                            exact_match = fuzzy_match = True
                    except (ValueError, TypeError):
                        pass
                else:  # String fields like name, tax_class
                    if value1 is not None and value2 is not None:
                        similarity = self.fuzzy_match(str(value1), str(value2))
                        exact_match = similarity == 1.0
                        fuzzy_match = similarity >= self.fuzzy_threshold
                    elif value1 is None and value2 is None:
                        exact_match = fuzzy_match = True

                if exact_match:
                    field_accuracies[field]["exact_matches"] += 1
                if fuzzy_match:
                    field_accuracies[field]["fuzzy_matches"] += 1

        # Calculate final accuracies for each field
        for field in line_item_fields:
            total = field_accuracies[field]["total_comparisons"]
            if total > 0:
                field_accuracies[field]["exact_accuracy"] = (
                    field_accuracies[field]["exact_matches"] / total
                )
                field_accuracies[field]["fuzzy_accuracy"] = (
                    field_accuracies[field]["fuzzy_matches"] / total
                )
                field_accuracies[field]["combined_accuracy"] = (
                    field_accuracies[field]["exact_accuracy"]
                    + field_accuracies[field]["fuzzy_accuracy"]
                ) / 2
            else:
                # No comparisons for this field (all defaulted or not applicable) - mark as N/A
                field_accuracies[field]["exact_accuracy"] = None  # N/A
                field_accuracies[field]["fuzzy_accuracy"] = None  # N/A
                field_accuracies[field]["combined_accuracy"] = None  # N/A

        return field_accuracies

    def compare_line_items(
        self, items1: List[Dict], items2: List[Dict]
    ) -> Dict[str, float]:
        """
        Compare line items between two receipts using intelligent matching.

        This method handles out-of-order items by finding the best matches
        based on name similarity, price, and quantity.

        Returns:
            Dictionary with various line item accuracy metrics
        """
        if not items1 and not items2:
            return {
                "count_accuracy": 1.0,
                "name_accuracy": 1.0,
                "price_accuracy": 1.0,
                "quantity_accuracy": 1.0,
                "total_accuracy": 1.0,
                "matched_items": 0,
                "total_possible_matches": 0,
                "unmatched_items1": 0,
                "unmatched_items2": 0,
            }

        if not items1 or not items2:
            return {
                "count_accuracy": 0.0,
                "name_accuracy": 0.0,
                "price_accuracy": 0.0,
                "quantity_accuracy": 0.0,
                "total_accuracy": 0.0,
                "matched_items": 0,
                "total_possible_matches": max(
                    len(items1) if items1 else 0, len(items2) if items2 else 0
                ),
                "unmatched_items1": len(items1) if items1 else 0,
                "unmatched_items2": len(items2) if items2 else 0,
            }

        # Count accuracy
        count_accuracy = min(len(items1), len(items2)) / max(len(items1), len(items2))

        # Find best matches for items from list1 in list2
        matched_pairs = []
        used_indices = set()

        for item1 in items1:
            # Find candidates that haven't been matched yet
            candidates = [
                items2[i] for i in range(len(items2)) if i not in used_indices
            ]
            candidate_indices = [i for i in range(len(items2)) if i not in used_indices]

            if candidates:
                best_match, similarity, relative_index = self.find_best_item_match(
                    item1, candidates
                )

                if best_match and similarity >= self.fuzzy_threshold:
                    actual_index = candidate_indices[relative_index]
                    matched_pairs.append((item1, best_match, similarity))
                    used_indices.add(actual_index)

        # Calculate various accuracy metrics
        name_matches = sum(
            1 for _, _, sim in matched_pairs if sim >= self.fuzzy_threshold
        )
        exact_name_matches = 0
        price_matches = 0
        quantity_matches = 0

        for item1, item2, similarity in matched_pairs:
            # Extract names with object compatibility (NEW SCHEMA: name -> item_name)
            name1 = (
                getattr(item1, "item_name", "")
                if hasattr(item1, "item_name")
                else item1.get("item_name", item1.get("name", ""))
            )
            name2 = (
                getattr(item2, "item_name", "")
                if hasattr(item2, "item_name")
                else item2.get("item_name", item2.get("name", ""))
            )

            # Exact name match
            if self.fuzzy_match(name1, name2) == 1.0:
                exact_name_matches += 1

            # Price match with object compatibility (NEW SCHEMA: unit_price -> item_price_per_unit, total_price -> item_subtotal)
            if hasattr(item1, "item_subtotal"):
                item_subtotal1 = self.normalize_amount(
                    getattr(item1, "item_subtotal", None)
                )
                unit_price1 = self.normalize_amount(
                    getattr(item1, "item_price_per_unit", None)
                )
                price1 = item_subtotal1 or unit_price1
            else:
                # Handle both new schema (item_subtotal) and old schema (total_price, unit_price)
                item_subtotal1 = self.normalize_amount(
                    item1.get("item_subtotal", item1.get("total_price"))
                )
                unit_price1 = self.normalize_amount(
                    item1.get("item_price_per_unit", item1.get("unit_price"))
                )
                price1 = item_subtotal1 or unit_price1

            if hasattr(item2, "item_subtotal"):
                item_subtotal2 = self.normalize_amount(
                    getattr(item2, "item_subtotal", None)
                )
                unit_price2 = self.normalize_amount(
                    getattr(item2, "item_price_per_unit", None)
                )
                price2 = item_subtotal2 or unit_price2
            else:
                # Handle both new schema (item_subtotal) and old schema (total_price, unit_price)
                item_subtotal2 = self.normalize_amount(
                    item2.get("item_subtotal", item2.get("total_price"))
                )
                unit_price2 = self.normalize_amount(
                    item2.get("item_price_per_unit", item2.get("unit_price"))
                )
                price2 = item_subtotal2 or unit_price2

            # Evaluate all prices (temporarily removed defaulted logic)
            if price1 is not None and price2 is not None:
                if abs(price1 - price2) < 0.01:  # Within 1 cent
                    price_matches += 1
            elif price1 is None and price2 is None:
                price_matches += 1  # Both missing counts as match

            # Quantity match with object compatibility (NEW SCHEMA: quantity -> item_amount)
            qty1 = (
                getattr(item1, "item_amount", None)
                if hasattr(item1, "item_amount")
                else item1.get("item_amount", item1.get("quantity"))
            )
            qty2 = (
                getattr(item2, "item_amount", None)
                if hasattr(item2, "item_amount")
                else item2.get("item_amount", item2.get("quantity"))
            )

            # Evaluate quantity for all items (temporarily removed defaulted logic)
            try:
                if qty1 is not None and qty2 is not None:
                    if float(qty1) == float(qty2):
                        quantity_matches += 1
                elif qty1 is None and qty2 is None:
                    quantity_matches += 1  # Both missing counts as match
            except (ValueError, TypeError):
                pass

        # Calculate accuracies
        total_items = max(len(items1), len(items2))
        matched_count = len(matched_pairs)

        # Count non-defaulted quantities and prices for accurate scoring
        non_defaulted_quantity_count = 0
        non_defaulted_price_count = 0

        for pair in matched_pairs:
            item1, item2, _ = pair

            # Count all quantities (temporarily removed defaulted logic)
            non_defaulted_quantity_count += 1

            # Count all prices (temporarily removed defaulted logic)
            non_defaulted_price_count += 1

        name_accuracy = name_matches / total_items if total_items > 0 else 0.0
        exact_name_accuracy = (
            exact_name_matches / total_items if total_items > 0 else 0.0
        )
        price_accuracy = (
            price_matches / non_defaulted_price_count
            if non_defaulted_price_count > 0
            else 1.0
        )
        quantity_accuracy = (
            quantity_matches / non_defaulted_quantity_count
            if non_defaulted_quantity_count > 0
            else 1.0
        )

        # Overall accuracy (weighted average)
        total_accuracy = (
            count_accuracy * 0.3  # 30% weight for count
            + name_accuracy * 0.4  # 40% weight for names
            + price_accuracy * 0.2  # 20% weight for prices
            + quantity_accuracy * 0.1  # 10% weight for quantities
        )

        return {
            "count_accuracy": count_accuracy,
            "name_accuracy": name_accuracy,
            "exact_name_accuracy": exact_name_accuracy,
            "price_accuracy": price_accuracy,
            "quantity_accuracy": quantity_accuracy,
            "total_accuracy": total_accuracy,
            "matched_items": matched_count,
            "total_possible_matches": min(len(items1), len(items2)),
            "unmatched_items1": len(items1) - matched_count,
            "unmatched_items2": len(items2) - matched_count,
            "matching_details": self._create_detailed_field_comparisons(matched_pairs),
        }

    def _create_detailed_field_comparisons(self, matched_pairs):
        """
        Create detailed field-by-field comparisons for matched line item pairs.

        Args:
            matched_pairs: List of tuples (item1, item2, similarity_score)

        Returns:
            List of detailed field comparison dictionaries
        """
        detailed_comparisons = []

        # Fields to compare in line items
        line_item_fields = [
            ("item_name", "item_name"),
            ("item_amount", "item_amount"),
            ("item_price_per_unit", "item_price_per_unit"),
            ("item_subtotal", "item_subtotal"),
            ("item_taxclass", "item_taxclass"),
            ("item_additional_info", "item_additional_info"),
        ]

        for ocr_item, gt_item, overall_similarity in matched_pairs:
            # Check for quantity-in-name extraction pattern
            ocr_name = (
                getattr(ocr_item, "item_name", None)
                if hasattr(ocr_item, "item_name")
                else ocr_item.get("item_name", "")
            )
            ocr_amount = (
                getattr(ocr_item, "item_amount", None)
                if hasattr(ocr_item, "item_amount")
                else ocr_item.get("item_amount", "")
            )
            gt_name = (
                getattr(gt_item, "item_name", None)
                if hasattr(gt_item, "item_name")
                else gt_item.get("item_name", "")
            )
            gt_amount = (
                getattr(gt_item, "item_amount", None)
                if hasattr(gt_item, "item_amount")
                else gt_item.get("item_amount", "")
            )

            # Detect if OCR correctly split quantity from name
            quantity_extraction_bonus = False
            if ocr_name and ocr_amount and gt_name and not gt_amount:
                # Check if combining OCR name + amount matches GT name
                combined_ocr = f"{ocr_name} {ocr_amount}".strip()
                if self.fuzzy_match(combined_ocr, gt_name) >= self.fuzzy_threshold:
                    quantity_extraction_bonus = True

            # Compare each field within the matched items
            for field_name, field_key in line_item_fields:
                # Get values from both items
                ocr_value = (
                    getattr(ocr_item, field_key, None)
                    if hasattr(ocr_item, field_key)
                    else ocr_item.get(field_key)
                )
                gt_value = (
                    getattr(gt_item, field_key, None)
                    if hasattr(gt_item, field_key)
                    else gt_item.get(field_key)
                )

                # Convert to strings for comparison
                ocr_str = str(ocr_value) if ocr_value is not None else ""
                gt_str = str(gt_value) if gt_value is not None else ""

                # Normalize null/empty values
                ocr_normalized = (
                    ocr_str.lower()
                    if ocr_str.lower() not in ["null", "none", ""]
                    else ""
                )
                gt_normalized = (
                    gt_str.lower() if gt_str.lower() not in ["null", "none", ""] else ""
                )

                # Skip comparison if GT is empty for calculated fields (LLMs may infer these)
                if (
                    field_name in ["item_taxclass", "item_price_per_unit"]
                    and not gt_normalized
                ):
                    field_comparison = {
                        "ocr_value": ocr_str,
                        "gt_value": gt_str,
                        "field_name": field_name,
                        "similarity": 0.0,
                        "exact_match": False,
                        "fuzzy_match": False,
                        "counted_in_scoring": False,
                        "evaluation_note": "Ground truth missing - not counted in scoring (LLMs may calculate this)",
                    }
                    detailed_comparisons.append(field_comparison)
                    continue

                # Skip if both values are empty after normalization
                if not ocr_normalized and not gt_normalized:
                    continue

                # Handle null/empty equivalence (should count as match)
                if not ocr_normalized and not gt_normalized:
                    exact_match = True
                    fuzzy_match = True
                    similarity = 1.0
                elif field_name == "item_name":
                    # Use fuzzy matching for names
                    similarity = self.fuzzy_match(ocr_str, gt_str)
                    exact_match = similarity >= 1.0
                    fuzzy_match = similarity >= self.fuzzy_threshold

                    # Apply quantity extraction bonus if OCR split quantity correctly
                    if quantity_extraction_bonus and not fuzzy_match:
                        # Give bonus credit for correctly extracting quantity from name
                        similarity = max(similarity, 0.9)  # Boost similarity
                        fuzzy_match = True
                elif field_name in [
                    "item_amount",
                    "item_price_per_unit",
                    "item_subtotal",
                ]:
                    # Numeric comparison
                    try:
                        # Handle null/empty as 0 for numeric fields
                        ocr_num = (
                            float(ocr_normalized.replace(",", "."))
                            if ocr_normalized
                            else 0.0
                        )
                        gt_num = (
                            float(gt_normalized.replace(",", "."))
                            if gt_normalized
                            else 0.0
                        )

                        # Check if both are effectively empty/null
                        if not ocr_normalized and not gt_normalized:
                            exact_match = True
                            fuzzy_match = True
                            similarity = 1.0
                        else:
                            exact_match = (
                                abs(ocr_num - gt_num) < 0.01
                            )  # Allow small floating point differences
                            fuzzy_match = exact_match
                            similarity = 1.0 if exact_match else 0.0

                            # Apply default quantity logic for item_amount
                            if (
                                field_name == "item_amount"
                                and ocr_str == "1"
                                and not gt_str
                            ):
                                # Default quantity of 1 when GT is empty should be considered correct
                                exact_match = True
                                fuzzy_match = True
                                similarity = 1.0
                    except (ValueError, TypeError):
                        # Handle non-numeric amount values (like "300g")
                        if field_name == "item_amount":
                            # For amounts, try string comparison
                            exact_match = ocr_normalized == gt_normalized
                            fuzzy_match = exact_match
                            similarity = 1.0 if exact_match else 0.0

                            # Apply special logic for empty GT amounts
                            if not gt_str:
                                if quantity_extraction_bonus and ocr_str:
                                    # OCR extracted amount from name, GT has empty amount - give credit
                                    exact_match = True
                                    fuzzy_match = True
                                    similarity = 1.0
                                elif ocr_str == "1":
                                    # Default quantity of 1 when GT is empty should be considered correct
                                    exact_match = True
                                    fuzzy_match = True
                                    similarity = 1.0
                        else:
                            # Fallback to string comparison for other numeric fields
                            exact_match = ocr_normalized == gt_normalized
                            fuzzy_match = exact_match
                            similarity = 1.0 if exact_match else 0.0
                else:
                    # Exact string comparison for other fields
                    exact_match = ocr_normalized == gt_normalized
                    fuzzy_match = exact_match
                    similarity = 1.0 if exact_match else 0.0

                # Create comparison entry
                field_comparison = {
                    "ocr_value": ocr_str,
                    "gt_value": gt_str,
                    "field_name": field_name,
                    "similarity": similarity,
                    "exact_match": exact_match,
                    "fuzzy_match": fuzzy_match,
                    "counted_in_scoring": True,
                }

                # Add evaluation note for quantity extraction bonus and default quantity logic
                if quantity_extraction_bonus and field_name in [
                    "item_name",
                    "item_amount",
                ]:
                    if field_name == "item_name":
                        field_comparison["evaluation_note"] = (
                            "Bonus credit: OCR correctly extracted quantity from product name"
                        )
                    elif field_name == "item_amount" and ocr_str and not gt_str:
                        field_comparison["evaluation_note"] = (
                            "Bonus credit: OCR correctly extracted quantity from product name to separate field"
                        )
                elif (
                    field_name == "item_amount"
                    and ocr_str == "1"
                    and not gt_str
                    and exact_match
                ):
                    field_comparison["evaluation_note"] = (
                        "Default quantity assumption: OCR correctly assumed quantity=1 when not specified"
                    )

                detailed_comparisons.append(field_comparison)

        return detailed_comparisons

    def split_address_components(self, address_str: str) -> Dict[str, str]:
        """
        Split a full address string into street, city, and postal code components.

        Args:
            address_str: Full address string

        Returns:
            Dictionary with street, city, and postal_code keys
        """
        if not address_str:
            return {"street": "", "city": "", "postal_code": ""}

        # Initialize components
        components = {"street": "", "city": "", "postal_code": ""}

        # Clean and normalize address
        address = str(address_str).strip()

        # Try to extract postal code (German pattern: 5 digits)
        postal_match = re.search(r"\b(\d{5})\b", address)
        if postal_match:
            components["postal_code"] = postal_match.group(1)
            # Remove postal code from address for further processing
            address = address.replace(postal_match.group(0), "").strip()

        # Split remaining address by common separators
        parts = [part.strip() for part in re.split(r"[,;\n]", address) if part.strip()]

        if len(parts) >= 2:
            # First part is typically street, last part is typically city
            components["street"] = parts[0]
            components["city"] = parts[-1]
        elif len(parts) == 1:
            # If only one part, try to determine if it's street or city
            part = parts[0]
            # If it contains numbers, likely a street address
            if re.search(r"\d", part):
                components["street"] = part
            else:
                components["city"] = part

        return components

    def evaluate_field(
        self, field_name: str, ocr_value: Any, gt_value: Any
    ) -> Tuple[bool, bool, Dict[str, Any], bool]:
        """
        Evaluate a specific field with appropriate comparison method.

        Returns:
            Tuple of (exact_match, fuzzy_match, details, should_count_in_scoring)
        """
        details = {
            "ocr_value": ocr_value,
            "gt_value": gt_value,
            "field_name": field_name,
        }

        # Special handling for fields when ground truth is missing - these shouldn't penalize evaluation
        excluded_when_null = [
            "receipt_date",
            "receipt_time",
            "transaction_date",
            "transaction_time",
            "payment_method",
            "subtotal",
            "tax_amount",
        ]
        if field_name in excluded_when_null and gt_value is None:
            # Don't count this field in scoring if ground truth doesn't have it
            details["evaluation_note"] = "Ground truth missing - not counted in scoring"
            return False, False, details, False

        # Handle None values for other fields
        if ocr_value is None and gt_value is None:
            return True, True, details, True
        if ocr_value is None or gt_value is None:
            # If ground truth has value but OCR doesn't, this IS a failure that counts
            return False, False, details, True

        # Handle empty strings for address components - should not count as matches
        if field_name in ["store_street", "store_city", "store_zip_code"]:
            # If both are empty strings, don't count this as a match or failure
            if str(ocr_value).strip() == "" and str(gt_value).strip() == "":
                return False, False, details, False  # Don't count in scoring
            # If one is empty and the other has content, that's a failure
            elif str(ocr_value).strip() == "" or str(gt_value).strip() == "":
                return False, False, details, True  # Count as failure

        # Field-specific comparison logic
        if field_name in ["receipt_total", "subtotal", "tax_amount"]:
            exact, fuzzy, diff = self.compare_amounts(ocr_value, gt_value)
            details["amount_difference"] = diff
            return exact, fuzzy, details, True

        elif field_name == "transaction_date":
            ocr_normalized = self.normalize_date(str(ocr_value))
            gt_normalized = self.normalize_date(str(gt_value))
            exact = ocr_normalized == gt_normalized
            details["ocr_normalized"] = ocr_normalized
            details["gt_normalized"] = gt_normalized
            return exact, exact, details, True

        elif field_name == "transaction_time":
            # Simple time comparison
            ocr_time = str(ocr_value).strip() if ocr_value else None
            gt_time = str(gt_value).strip() if gt_value else None
            exact = ocr_time == gt_time
            return exact, exact, details, True

        else:  # String fields like store_logo, store_location
            similarity = self.fuzzy_match(str(ocr_value), str(gt_value))
            exact = similarity == 1.0
            fuzzy = similarity >= self.fuzzy_threshold
            details["similarity"] = similarity
            return exact, fuzzy, details, True

    def find_ground_truth_match(
        self, image_name: str, ground_truth_data: List[Dict]
    ) -> Optional[Dict]:
        """
        Find the corresponding ground truth entry for an image.

        This function attempts to match based on various strategies:
        1. Direct filename match in editing_info
        2. Fuzzy filename matching
        3. Index-based matching as fallback
        """
        if not ground_truth_data:
            return None

        # Strategy 1: Look for direct filename match in editing_info
        for gt_entry in ground_truth_data:
            editing_info = gt_entry.get("editing_info", {})
            processing_info = editing_info.get("processing_info", {})
            source_file = processing_info.get("source_file", "")

            if source_file and Path(source_file).name == image_name:
                return gt_entry

        # Strategy 2: Try fuzzy matching on filenames
        best_match = None
        best_similarity = 0.0

        for gt_entry in ground_truth_data:
            editing_info = gt_entry.get("editing_info", {})
            processing_info = editing_info.get("processing_info", {})
            source_file = processing_info.get("source_file", "")

            if source_file:
                similarity = self.fuzzy_match(
                    Path(source_file).stem, Path(image_name).stem
                )
                if (
                    similarity > best_similarity and similarity >= 0.8
                ):  # High threshold for filename matching
                    best_similarity = similarity
                    best_match = gt_entry

        if best_match:
            return best_match

        # Strategy 3: Index-based fallback (not recommended but better than nothing)
        # This assumes ordered processing, which may not always be true
        self.logger.warning(
            f"Could not find ground truth match for {image_name}, using fallback strategy"
        )
        return None

    def evaluate_processor_results(
        self, processor_results: Dict, ground_truth_data: List[Dict]
    ) -> ProcessorEvaluation:
        """
        Evaluate all results for a single processor against ground truth.

        Args:
            processor_results: Results from processor benchmark
            ground_truth_data: List of ground truth entries

        Returns:
            ProcessorEvaluation with detailed metrics
        """
        processor_name = processor_results.get("processor_name", "Unknown")
        results = processor_results.get("results", [])
        successful_results = [r for r in results if r.get("success", False)]

        # Initialize field accuracy tracking
        field_accuracies = {}
        detailed_comparisons = []

        # Fields to evaluate with new schema field names
        # Split store_location into components for granular evaluation
        fields_to_check = [
            "store_street",
            "store_city",
            "store_zip_code",
            "receipt_total",
            "currency",
            "receipt_date",
            "receipt_time",
        ]

        for field in fields_to_check:
            field_accuracies[field] = FieldAccuracy()

        line_item_accuracies = []
        line_item_field_results = []

        # Process each successful result
        for result in successful_results:
            image_name = result.get("image_name", "")

            # Find corresponding ground truth
            gt_match = self.find_ground_truth_match(image_name, ground_truth_data)

            if not gt_match:
                self.logger.warning(f"No ground truth found for {image_name}")
                continue

            # Extract OCR data
            ocr_data = result.get("full_result", {}).get("receipt_data", {})
            gt_data = gt_match.get("receipt_data", {})

            comparison_detail = {
                "image_name": image_name,
                "ocr_data": ocr_data,
                "gt_data": gt_data,
                "field_comparisons": {},
            }

            # Evaluate each field (with address component splitting)
            for field in fields_to_check:
                if field in ["store_street", "store_city", "store_zip_code"]:
                    # Handle address components - NEW SCHEMA uses structured store_location
                    ocr_location = ocr_data.get("store_location", {})
                    gt_location = gt_data.get("store_location", {})

                    # Map field names to structured location keys
                    if field == "store_street":
                        ocr_value = (
                            ocr_location.get("store_street", "") if ocr_location else ""
                        )
                        gt_value = (
                            gt_location.get("store_street", "") if gt_location else ""
                        )
                    elif field == "store_city":
                        ocr_value = (
                            ocr_location.get("store_city", "") if ocr_location else ""
                        )
                        gt_value = (
                            gt_location.get("store_city", "") if gt_location else ""
                        )
                    elif field == "store_zip_code":
                        # Use consistent field name store_zip_code
                        ocr_value = (
                            ocr_location.get("store_zip_code", "")
                            if ocr_location
                            else ""
                        )
                        gt_value = (
                            gt_location.get("store_zip_code", "") if gt_location else ""
                        )
                else:
                    ocr_value = ocr_data.get(field)
                    gt_value = gt_data.get(field)

                exact, fuzzy, details, should_count = self.evaluate_field(
                    field, ocr_value, gt_value
                )

                # Only update field accuracy if this comparison should count
                if should_count:
                    field_acc = field_accuracies[field]
                    field_acc.total_comparisons += 1

                    if exact:
                        field_acc.exact_matches += 1
                    if fuzzy:
                        field_acc.fuzzy_matches += 1

                comparison_detail["field_comparisons"][field] = details
                comparison_detail["field_comparisons"][field]["exact_match"] = exact
                comparison_detail["field_comparisons"][field]["fuzzy_match"] = fuzzy
                comparison_detail["field_comparisons"][field][
                    "counted_in_scoring"
                ] = should_count

            # Evaluate line items
            ocr_items = ocr_data.get("line_item", [])
            gt_items = gt_data.get("line_item", [])
            line_item_metrics = self.compare_line_items(ocr_items, gt_items)
            line_item_field_metrics = self.evaluate_line_item_fields(
                ocr_items, gt_items
            )
            line_item_accuracies.append(line_item_metrics["total_accuracy"])

            comparison_detail["line_item_metrics"] = line_item_metrics
            comparison_detail["line_item_field_metrics"] = line_item_field_metrics
            line_item_field_results.append(line_item_field_metrics)
            detailed_comparisons.append(comparison_detail)

        # Calculate final accuracies
        for field, field_acc in field_accuracies.items():
            if field_acc.total_comparisons > 0:
                field_acc.exact_accuracy = (
                    field_acc.exact_matches / field_acc.total_comparisons
                )
                field_acc.fuzzy_accuracy = (
                    field_acc.fuzzy_matches / field_acc.total_comparisons
                )
                field_acc.combined_accuracy = (
                    field_acc.exact_accuracy + field_acc.fuzzy_accuracy
                ) / 2

        # Calculate overall metrics
        line_item_accuracy = (
            sum(line_item_accuracies) / len(line_item_accuracies)
            if line_item_accuracies
            else 0.0
        )

        # Aggregate line item field accuracies across all results
        aggregated_line_item_fields = {}
        line_item_fields = [
            "name",
            "quantity",
            "unit_price",
            "total_price",
            "tax_class",
        ]

        for field in line_item_fields:
            aggregated_line_item_fields[field] = {
                "exact_matches": 0,
                "fuzzy_matches": 0,
                "total_comparisons": 0,
                "exact_accuracy": 0.0,
                "fuzzy_accuracy": 0.0,
                "combined_accuracy": 0.0,
            }

        for result in line_item_field_results:
            for field in line_item_fields:
                field_data = result.get(field, {})
                aggregated_line_item_fields[field]["exact_matches"] += field_data.get(
                    "exact_matches", 0
                )
                aggregated_line_item_fields[field]["fuzzy_matches"] += field_data.get(
                    "fuzzy_matches", 0
                )
                aggregated_line_item_fields[field][
                    "total_comparisons"
                ] += field_data.get("total_comparisons", 0)

        # Calculate final accuracies for line item fields
        for field in line_item_fields:
            total = aggregated_line_item_fields[field]["total_comparisons"]
            if total > 0:
                aggregated_line_item_fields[field]["exact_accuracy"] = (
                    aggregated_line_item_fields[field]["exact_matches"] / total
                )
                aggregated_line_item_fields[field]["fuzzy_accuracy"] = (
                    aggregated_line_item_fields[field]["fuzzy_matches"] / total
                )
                aggregated_line_item_fields[field]["combined_accuracy"] = (
                    aggregated_line_item_fields[field]["exact_accuracy"]
                    + aggregated_line_item_fields[field]["fuzzy_accuracy"]
                ) / 2
            else:
                # No comparisons (all defaulted) - mark as N/A
                aggregated_line_item_fields[field]["exact_accuracy"] = None
                aggregated_line_item_fields[field]["fuzzy_accuracy"] = None
                aggregated_line_item_fields[field]["combined_accuracy"] = None

        # Overall accuracy (weighted average of field accuracies)
        field_scores = [
            fa.combined_accuracy
            for fa in field_accuracies.values()
            if fa.total_comparisons > 0
        ]
        overall_accuracy = (
            sum(field_scores) / len(field_scores) if field_scores else 0.0
        )

        return ProcessorEvaluation(
            processor_name=processor_name,
            total_processed=len(results),
            successful_processed=len(successful_results),
            field_accuracies=field_accuracies,
            line_item_accuracy=line_item_accuracy,
            line_item_field_accuracies=aggregated_line_item_fields,
            overall_accuracy=overall_accuracy,
            detailed_comparisons=detailed_comparisons,
        )

    def evaluate_all_processors(
        self, results_dir: Path, ground_truth_file: Path
    ) -> Dict[str, ProcessorEvaluation]:
        """
        Evaluate all processor results against ground truth.

        Args:
            results_dir: Directory containing processor result files
            ground_truth_file: Path to ground truth JSON file

        Returns:
            Dictionary mapping processor IDs to their evaluations
        """
        # Load ground truth data
        with open(ground_truth_file, "r", encoding="utf-8") as f:
            ground_truth_data = json.load(f)

        self.logger.info(f"Loaded {len(ground_truth_data)} ground truth entries")

        # Find all result files
        result_files = list(results_dir.glob("results_*.json"))
        self.logger.info(f"Found {len(result_files)} result files")

        evaluations = {}

        for result_file in result_files:
            # Extract processor ID from filename
            processor_id = result_file.stem.replace("results_", "")

            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    processor_results = json.load(f)

                evaluation = self.evaluate_processor_results(
                    processor_results, ground_truth_data
                )
                evaluations[processor_id] = evaluation

                self.logger.info(
                    f"Evaluated {processor_id}: {evaluation.overall_accuracy:.1%} overall accuracy"
                )

            except Exception as e:
                self.logger.error(f"Error evaluating {processor_id}: {e}")

        return evaluations

    def generate_evaluation_report(
        self, evaluations: Dict[str, ProcessorEvaluation]
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive evaluation report.

        Args:
            evaluations: Dictionary of processor evaluations

        Returns:
            Detailed report with rankings and insights
        """
        if not evaluations:
            return {"error": "No evaluations provided"}

        # Rank processors by overall accuracy
        ranked_processors = sorted(
            evaluations.items(), key=lambda x: x[1].overall_accuracy, reverse=True
        )

        # Calculate field-wise best performers
        field_leaders = {}
        all_fields = set()
        for eval_data in evaluations.values():
            all_fields.update(eval_data.field_accuracies.keys())

        for field in all_fields:
            best_processor = max(
                evaluations.items(),
                key=lambda x: x[1]
                .field_accuracies.get(field, FieldAccuracy())
                .combined_accuracy,
            )
            field_leaders[field] = {
                "processor": best_processor[0],
                "accuracy": best_processor[1]
                .field_accuracies.get(field, FieldAccuracy())
                .combined_accuracy,
            }

        # Generate summary statistics
        accuracies = [eval_data.overall_accuracy for eval_data in evaluations.values()]

        report = {
            "summary": {
                "total_processors": len(evaluations),
                "average_accuracy": sum(accuracies) / len(accuracies),
                "best_accuracy": max(accuracies),
                "worst_accuracy": min(accuracies),
                "accuracy_range": max(accuracies) - min(accuracies),
            },
            "rankings": [
                {
                    "rank": i + 1,
                    "processor_id": proc_id,
                    "processor_name": eval_data.processor_name,
                    "overall_accuracy": eval_data.overall_accuracy,
                    "successful_processed": eval_data.successful_processed,
                    "total_processed": eval_data.total_processed,
                }
                for i, (proc_id, eval_data) in enumerate(ranked_processors)
            ],
            "field_leaders": field_leaders,
            "detailed_evaluations": {
                proc_id: {
                    "processor_name": eval_data.processor_name,
                    "overall_accuracy": eval_data.overall_accuracy,
                    "line_item_accuracy": eval_data.line_item_accuracy,
                    "field_accuracies": {
                        field: {
                            "exact_accuracy": fa.exact_accuracy,
                            "fuzzy_accuracy": fa.fuzzy_accuracy,
                            "combined_accuracy": fa.combined_accuracy,
                            "total_comparisons": fa.total_comparisons,
                        }
                        for field, fa in eval_data.field_accuracies.items()
                    },
                    "line_item_field_accuracies": eval_data.line_item_field_accuracies,
                }
                for proc_id, eval_data in evaluations.items()
            },
        }

        return report

    def generate_detailed_comparison_file(
        self, evaluations: Dict[str, ProcessorEvaluation], ground_truth_file: Path
    ) -> Dict[str, Any]:
        """
        Generate a detailed field-by-field comparison file for manual verification.

        This creates a comprehensive report showing exactly what was compared with what,
        enabling manual verification of evaluation accuracy and methodology.

        Args:
            evaluations: Dictionary of processor evaluations
            ground_truth_file: Path to the ground truth file used

        Returns:
            Detailed comparison report with field-by-field breakdowns
        """
        comparison_report = {
            "evaluation_metadata": {
                "created_at": f"{__import__('datetime').datetime.now().isoformat()}",
                "purpose": "Detailed field-by-field comparison between ground truth and processor results for manual verification",
                "ground_truth_source": str(ground_truth_file),
                "processors_evaluated": list(evaluations.keys()),
                "evaluation_methodology": {
                    "fuzzy_threshold": self.fuzzy_threshold,
                    "field_weights": {
                        "store_street": "Fuzzy matching with normalization",
                        "store_city": "Fuzzy matching with normalization",
                        "store_zip_code": "Exact matching for postal codes",
                        "receipt_total": "Exact match within 0.01 tolerance",
                        "receipt_date": "Normalized date comparison",
                        "line_item": "Intelligent matching by name + price similarity",
                        "payment_method": "NOT EVALUATED - excluded from scoring",
                        "store_name": "NOT EVALUATED - excluded from scoring",
                    },
                    "line_item_scoring": {
                        "count_accuracy": "30% weight",
                        "name_accuracy": "40% weight",
                        "price_accuracy": "20% weight",
                        "quantity_accuracy": "10% weight",
                    },
                    "defaulted_value_handling": {
                        "quantity": "If ground truth quantity is 1, it's considered defaulted - extractors not penalized for missing it",
                        "unit_price": "If ground truth unit_price equals item_subtotal, it's considered defaulted - extractors not penalized for missing it",
                    },
                },
            },
            "evaluations": [],
        }

        # Get all unique images evaluated
        all_images = set()
        for eval_data in evaluations.values():
            for comparison in eval_data.detailed_comparisons:
                all_images.add(comparison["image_name"])

        # Process each image
        for image_name in sorted(all_images):
            image_evaluation = {
                "image_name": image_name,
                "ground_truth": None,
                "processors": {},
            }

            # Extract ground truth data for this image
            for eval_data in evaluations.values():
                for comparison in eval_data.detailed_comparisons:
                    if comparison["image_name"] == image_name:
                        image_evaluation["ground_truth"] = comparison["gt_data"]
                        break
                if image_evaluation["ground_truth"]:
                    break

            # Process each processor's results for this image
            for processor_id, eval_data in evaluations.items():
                # Find this processor's comparison for this image
                processor_comparison = None
                for comparison in eval_data.detailed_comparisons:
                    if comparison["image_name"] == image_name:
                        processor_comparison = comparison
                        break

                if not processor_comparison:
                    continue

                processor_data = {
                    "extracted_data": processor_comparison["ocr_data"],
                    "field_comparisons": {},
                    "line_item_analysis": processor_comparison.get(
                        "line_item_metrics", {}
                    ),
                    "technical_notes": [],
                }

                # Process field comparisons with detailed explanations
                for field_name, field_details in processor_comparison[
                    "field_comparisons"
                ].items():
                    gt_value = field_details.get("gt_value")
                    ocr_value = field_details.get("ocr_value")
                    exact_match = field_details.get("exact_match", False)
                    fuzzy_match = field_details.get("fuzzy_match", False)

                    comparison_detail = {
                        "ground_truth": gt_value,
                        "extracted": ocr_value,
                        "exact_match": exact_match,
                        "fuzzy_match": fuzzy_match,
                        "match_score": (
                            1.0 if exact_match else (0.8 if fuzzy_match else 0.0)
                        ),
                        "notes": [],
                    }

                    # Add field-specific analysis
                    if (
                        field_name in ["transaction_date", "transaction_time"]
                        and gt_value is None
                    ):
                        comparison_detail["notes"].append(
                            "Ground truth missing this field - not counted in scoring"
                        )
                        comparison_detail["evaluation_issue"] = (
                            "ground_truth_incomplete_not_scored"
                        )
                    elif gt_value is None and ocr_value is not None:
                        comparison_detail["notes"].append(
                            "Ground truth missing this field, processor extracted valid data"
                        )
                        comparison_detail["evaluation_issue"] = (
                            "ground_truth_incomplete"
                        )
                    elif gt_value is not None and ocr_value is None:
                        comparison_detail["notes"].append(
                            "Ground truth has data, processor failed to extract"
                        )
                        comparison_detail["evaluation_issue"] = "extraction_failure"
                    elif gt_value is None and ocr_value is None:
                        comparison_detail["notes"].append(
                            "Both ground truth and extraction are null - considered match"
                        )
                    elif field_name in ["receipt_total", "subtotal", "tax_amount"]:
                        if "amount_difference" in field_details:
                            diff = field_details["amount_difference"]
                            comparison_detail["amount_difference"] = diff
                            if diff < 0.01:
                                comparison_detail["notes"].append(
                                    "Amounts match within tolerance"
                                )
                            else:
                                comparison_detail["notes"].append(
                                    f"Amount difference: {diff:.2f}"
                                )
                    elif field_name == "store_address":
                        if not exact_match and fuzzy_match:
                            comparison_detail["notes"].append(
                                "Address components present but in different order"
                            )
                        similarity = field_details.get("similarity", 0.0)
                        comparison_detail["similarity_score"] = similarity

                    # Special handling for empty extraction but valid raw_output (mapping issues)
                    if not ocr_value and processor_id == "openai_vision":
                        processor_data["technical_notes"].append(
                            "CRITICAL: Data mapping failure - check raw_output for actual extracted data"
                        )

                    processor_data["field_comparisons"][field_name] = comparison_detail

                # Add line item analysis with detailed matching
                line_metrics = processor_comparison.get("line_item_metrics", {})
                if "matching_details" in line_metrics:
                    processor_data["line_item_matching"] = {
                        "total_ground_truth_items": len(
                            image_evaluation["ground_truth"].get("line_item", [])
                        ),
                        "total_extracted_items": len(
                            processor_comparison["ocr_data"].get("line_item", [])
                        ),
                        "successful_matches": line_metrics.get("matched_items", 0),
                        "match_details": line_metrics["matching_details"],
                        "accuracy_breakdown": {
                            "count_accuracy": line_metrics.get("count_accuracy", 0.0),
                            "name_accuracy": line_metrics.get("name_accuracy", 0.0),
                            "price_accuracy": line_metrics.get("price_accuracy", 0.0),
                            "quantity_accuracy": line_metrics.get(
                                "quantity_accuracy", 0.0
                            ),
                            "overall_accuracy": line_metrics.get("total_accuracy", 0.0),
                        },
                    }

                # Calculate overall field accuracy for this image
                field_scores = []
                for field_comp in processor_data["field_comparisons"].values():
                    # Only include fields that should be counted in scoring
                    if field_comp.get("evaluation_issue") not in [
                        "ground_truth_incomplete_not_scored"
                    ]:
                        field_scores.append(field_comp["match_score"])

                processor_data["image_field_accuracy"] = (
                    sum(field_scores) / len(field_scores) if field_scores else 0.0
                )
                processor_data["image_overall_accuracy"] = (
                    processor_data["image_field_accuracy"] * 0.6
                    + line_metrics.get("total_accuracy", 0.0) * 0.4
                )

                image_evaluation["processors"][processor_id] = processor_data

            comparison_report["evaluations"].append(image_evaluation)

        # Add summary insights
        comparison_report["evaluation_insights"] = self._generate_evaluation_insights(
            evaluations
        )

        return comparison_report

    def _generate_evaluation_insights(
        self, evaluations: Dict[str, ProcessorEvaluation]
    ) -> Dict[str, Any]:
        """Generate insights and recommendations from the evaluation results."""
        insights = {
            "processor_strengths": {},
            "common_issues": [],
            "ground_truth_quality": {},
            "recommendations": [],
        }

        # Analyze each processor's strengths and weaknesses
        for processor_id, eval_data in evaluations.items():
            strengths = []
            weaknesses = []

            # Check field accuracies
            for field, accuracy in eval_data.field_accuracies.items():
                if accuracy.combined_accuracy > 0.8:
                    strengths.append(
                        f"Excellent {field} extraction ({accuracy.combined_accuracy:.1%})"
                    )
                elif accuracy.combined_accuracy < 0.5:
                    weaknesses.append(
                        f"Poor {field} extraction ({accuracy.combined_accuracy:.1%})"
                    )

            # Check line item performance
            if eval_data.line_item_accuracy > 0.8:
                strengths.append(
                    f"Strong line item extraction ({eval_data.line_item_accuracy:.1%})"
                )
            elif eval_data.line_item_accuracy < 0.5:
                weaknesses.append(
                    f"Weak line item extraction ({eval_data.line_item_accuracy:.1%})"
                )

            # Check for technical issues
            for comparison in eval_data.detailed_comparisons:
                ocr_data = comparison["ocr_data"]
                if not any(ocr_data.values()) and processor_id == "openai_vision":
                    weaknesses.append("Critical data mapping pipeline failure")

            insights["processor_strengths"][processor_id] = {
                "strengths": strengths,
                "weaknesses": weaknesses,
                "overall_accuracy": eval_data.overall_accuracy,
            }

        # Identify common issues
        null_fields_count = {}
        for eval_data in evaluations.values():
            for comparison in eval_data.detailed_comparisons:
                gt_data = comparison["gt_data"]
                for field, value in gt_data.items():
                    if value is None:
                        null_fields_count[field] = null_fields_count.get(field, 0) + 1

        for field, count in null_fields_count.items():
            if count > len(evaluations) * 0.5:  # More than half have null values
                insights["common_issues"].append(
                    f"Ground truth frequently missing {field} data"
                )

        # Ground truth quality assessment
        total_comparisons = sum(
            len(eval_data.detailed_comparisons) for eval_data in evaluations.values()
        )
        if total_comparisons > 0:
            insights["ground_truth_quality"] = {
                "completeness_score": 1.0
                - (
                    sum(null_fields_count.values())
                    / (total_comparisons * len(null_fields_count))
                ),
                "missing_fields": [
                    field for field, count in null_fields_count.items() if count > 0
                ],
                "recommendation": "Consider updating ground truth to include all visible receipt fields",
            }

        # Generate actionable recommendations
        insights["recommendations"] = [
            "Review processors with data mapping failures immediately",
            "Consider updating ground truth data to include missing fields for more accurate evaluation",
            "Implement standardized quantity/unit_price extraction across all processors",
            "Review scoring methodology for cases where ground truth is incomplete but extraction is correct",
        ]

        return insights


def find_correct_ground_truth_file():
    """Find the correct ground truth file that contains our benchmark images."""

    # Load a sample result to get benchmark image names
    results_dir = Path("../results")
    sample_result_file = None

    for result_file in results_dir.glob("results_*.json"):
        sample_result_file = result_file
        break

    if not sample_result_file:
        return None

    with open(sample_result_file) as f:
        sample_data = json.load(f)

    benchmark_images = [r["image_name"] for r in sample_data.get("results", [])]

    # Check all available ground truth files
    gt_base_dir = Path("../ground-truth-webapp/results/output")
    gt_files = [
        gt_base_dir / "batch_processed_receipts_benchmark.json",
        gt_base_dir / "batch_processed_receipts_0-100_benchmark.json",
        gt_base_dir / "batch_processed_receipts_100-200_benchmark.json",
        gt_base_dir / "batch_processed_receipts_200-300_benchmark.json",
    ]

    for gt_file in gt_files:
        if not gt_file.exists():
            continue

        try:
            with open(gt_file) as f:
                gt_data = json.load(f)

            # Check if this file contains our benchmark images
            matches = 0
            for gt_entry in gt_data:
                editing_info = gt_entry.get("editing_info", {})
                processing_info = editing_info.get("processing_info", {})
                source_file = processing_info.get("source_file", "")

                if (
                    source_file in benchmark_images
                    or Path(source_file).name in benchmark_images
                ):
                    matches += 1

            if matches > 0:
                print(f"Found {matches} benchmark images in: {gt_file.name}")
                return gt_file

        except Exception as e:
            print(f"Error reading {gt_file}: {e}")
            continue

    return None


def main():
    """Example usage of the evaluation metrics."""
    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Initialize evaluator
    evaluator = EvaluationMetrics(fuzzy_threshold=0.6)

    # Find the correct ground truth file
    results_dir = Path("../results")
    ground_truth_file = find_correct_ground_truth_file()

    if not ground_truth_file:
        # Fallback to default
        ground_truth_file = Path(
            "../ground-truth-webapp/results/output/batch_processed_receipts_benchmark.json"
        )
        print("Using default ground truth file (may not contain benchmark images)")

    if results_dir.exists() and ground_truth_file.exists():
        print(f"Using ground truth file: {ground_truth_file.name}")
        evaluations = evaluator.evaluate_all_processors(results_dir, ground_truth_file)
        report = evaluator.generate_evaluation_report(evaluations)

        # Save detailed report
        report_file = results_dir / "detailed_evaluation_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)

        # Save detailed field-by-field comparison file for manual verification
        comparison_report = evaluator.generate_detailed_comparison_file(
            evaluations, ground_truth_file
        )
        comparison_file = results_dir / "detailed_field_comparison.json"
        with open(comparison_file, "w", encoding="utf-8") as f:
            json.dump(comparison_report, f, indent=2, ensure_ascii=False, default=str)

        print(f"Evaluation complete. Report saved to: {report_file}")
        print(f"Detailed comparison file saved to: {comparison_file}")

        # Print summary
        print("\n=== EVALUATION SUMMARY ===")
        for ranking in report["rankings"][:3]:  # Top 3
            print(
                f"{ranking['rank']}. {ranking['processor_name']}: {ranking['overall_accuracy']:.1%}"
            )

    else:
        print("Results directory or ground truth file not found")


if __name__ == "__main__":
    main()

"""
Evaluation Metrics Module for OCR Benchmarking Framework

This module implements comprehensive evaluation metrics for comparing
OCR approaches on receipt processing tasks.
"""

import logging
import json
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import asdict
from pathlib import Path
import datetime
from difflib import SequenceMatcher

from base_framework import (
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
    EvaluationMetrics,
    ProcessingResult,
)
from benchmarking.helper.data_management import TestDataManager
from config_manager import get_logger


logger = get_logger(__name__)


class EvaluationFramework:
    """
    Framework for evaluating and comparing OCR approaches on receipt processing.

    Provides:
    - Field-level accuracy metrics
    - Line item matching and accuracy
    - Statistical significance testing
    - Performance comparison
    """

    def __init__(self, data_manager: TestDataManager):
        """
        Initialize evaluation framework.

        Args:
            data_manager: Data manager instance for accessing test data
        """
        self.data_manager = data_manager
        self.results = {}

    def evaluate_approach(
        self, approach, receipt_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate an OCR approach against ground truth data.

        Args:
            approach: OCR approach instance to evaluate
            receipt_ids: Specific receipt IDs to test (None for all)

        Returns:
            Comprehensive evaluation results
        """
        logger.info(f"Evaluating approach: {approach.name}")

        if not approach._setup_complete:
            if not approach.setup():
                logger.error(f"Failed to setup approach: {approach.name}")
                return {"error": "Setup failed", "approach_name": approach.name}

        try:
            # Get test receipts
            test_receipts = self.data_manager.get_test_receipts(
                filter_with_ground_truth=True
            )
            if receipt_ids:
                test_receipts = [
                    (rid, path) for rid, path in test_receipts if rid in receipt_ids
                ]

            if not test_receipts:
                logger.warning("No test receipts found for evaluation")
                return {"error": "No test data", "approach_name": approach.name}

            results = []
            total_time = 0.0

            for receipt_id, image_path in test_receipts:
                logger.debug(f"Processing receipt: {receipt_id}")

                try:
                    # Process with OCR approach
                    processing_result = approach.process_receipt(image_path)
                    total_time += processing_result.processing_time_ms

                    # Load ground truth
                    ground_truth = self.data_manager.load_ground_truth(receipt_id)
                    if ground_truth is None:
                        logger.warning(f"Skipping {receipt_id} - no ground truth")
                        continue

                    # Calculate metrics
                    metrics = self.calculate_metrics(
                        processing_result.receipt_data, ground_truth
                    )
                    metrics.processing_time_ms = processing_result.processing_time_ms

                    results.append(
                        {
                            "receipt_id": receipt_id,
                            "metrics": asdict(metrics),
                            "processing_result": processing_result.to_dict(),
                            "ground_truth": asdict(ground_truth),
                        }
                    )

                except Exception as e:
                    logger.error(f"Error processing receipt {receipt_id}: {e}")
                    continue

            if not results:
                return {
                    "error": "No successful processing results",
                    "approach_name": approach.name,
                }

            # Calculate aggregate metrics
            aggregate_metrics = self.aggregate_metrics(results)

            evaluation_result = {
                "approach_name": approach.name,
                "evaluation_date": datetime.datetime.now().isoformat(),
                "total_receipts": len(results),
                "total_processing_time_ms": total_time,
                "average_processing_time_ms": total_time / len(results),
                "aggregate_metrics": aggregate_metrics,
                "individual_results": results,
            }

            self.results[approach.name] = evaluation_result
            return evaluation_result

        except Exception as e:
            logger.error(f"Error during evaluation of {approach.name}: {e}")
            return {"error": str(e), "approach_name": approach.name}

        finally:
            approach.cleanup()

    def calculate_metrics(
        self, extracted: ExtractedReceipt, ground_truth: ExtractedReceipt
    ) -> EvaluationMetrics:
        """
        Calculate comprehensive evaluation metrics between extracted and ground truth data.

        Args:
            extracted: Extracted receipt data from OCR approach
            ground_truth: Ground truth receipt data

        Returns:
            EvaluationMetrics with detailed accuracy scores
        """
        # Field-level accuracy
        field_accuracy = self._calculate_field_accuracy(extracted, ground_truth)

        # Line item accuracy
        line_item_accuracy = self._calculate_line_item_accuracy(
            extracted.line_item, ground_truth.line_item
        )

        # Overall accuracy (weighted average of field and line item accuracy)
        field_scores = list(field_accuracy.values())
        line_item_scores = list(line_item_accuracy.values())
        all_scores = field_scores + line_item_scores

        overall_accuracy = sum(all_scores) / len(all_scores) if all_scores else 0.0

        # Calculate precision, recall, F1 for line items
        precision, recall, f1_score = self._calculate_precision_recall_f1(
            extracted.line_item, ground_truth.line_item
        )

        return EvaluationMetrics(
            field_accuracy=field_accuracy,
            line_item_accuracy=line_item_accuracy,
            overall_accuracy=overall_accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            processing_time_ms=0.0,  # Will be set by caller
        )

    def _calculate_field_accuracy(
        self, extracted: ExtractedReceipt, ground_truth: ExtractedReceipt
    ) -> Dict[str, float]:
        """Calculate accuracy for individual receipt fields."""
        fields_to_check = [
            "store_logo",  # Old: store_name
            "store_location",  # Old: store_address
            "receipt_date",  # Old: transaction_date
            "receipt_time",  # Old: transaction_time
            "receipt_total",  # Old: total_amount
            "currency",
            "payment_method",
        ]

        field_accuracy = {}

        for field in fields_to_check:
            extracted_val = getattr(extracted, field, None)
            gt_val = getattr(ground_truth, field, None)

            accuracy = self._calculate_field_match_score(extracted_val, gt_val, field)
            field_accuracy[field] = accuracy

        return field_accuracy

    def _calculate_field_match_score(
        self, extracted_val: Any, gt_val: Any, field_name: str
    ) -> float:
        """Calculate match score for a specific field."""
        # Handle None values
        if gt_val is None and extracted_val is None:
            return 1.0
        if gt_val is None or extracted_val is None:
            return 0.0

        # Numeric fields (amounts)
        if field_name in ["receipt_total"] and isinstance(gt_val, (int, float)):
            if not isinstance(extracted_val, (int, float)):
                return 0.0

            # Use relative tolerance for price comparisons
            tolerance = max(abs(gt_val) * 0.02, 0.01)  # 2% or 1 cent minimum
            return 1.0 if abs(extracted_val - gt_val) <= tolerance else 0.0

        # String fields
        elif isinstance(gt_val, str):
            if not isinstance(extracted_val, str):
                return 0.0

            # Exact match for currency
            if field_name == "currency":
                return 1.0 if extracted_val.upper() == gt_val.upper() else 0.0

            # Date fields - normalize and compare
            if field_name in ["receipt_date", "receipt_time"]:
                return self._calculate_date_time_similarity(extracted_val, gt_val)

            # Text fields - use string similarity
            return self._calculate_string_similarity(extracted_val, gt_val)

        # Default: exact match
        return 1.0 if extracted_val == gt_val else 0.0

    def _calculate_date_time_similarity(
        self, extracted: str, ground_truth: str
    ) -> float:
        """Calculate similarity for date/time fields with format flexibility."""
        import re
        from datetime import datetime

        # Common date formats to try
        date_formats = [
            "%Y-%m-%d",
            "%d.%m.%Y",
            "%d/%m/%Y",
            "%m/%d/%Y",
            "%Y.%m.%d",
            "%d-%m-%Y",
            "%Y/%m/%d",
        ]

        time_formats = ["%H:%M:%S", "%H:%M", "%I:%M:%S %p", "%I:%M %p"]

        # Extract numbers from both strings
        extracted_nums = re.findall(r"\d+", extracted)
        gt_nums = re.findall(r"\d+", ground_truth)

        if not extracted_nums or not gt_nums:
            return self._calculate_string_similarity(extracted, ground_truth)

        # For dates, try to parse and compare
        try:
            # Try various date formats
            for fmt in date_formats:
                try:
                    gt_date = datetime.strptime(ground_truth, fmt)
                    ext_date = datetime.strptime(extracted, fmt)
                    return 1.0 if gt_date.date() == ext_date.date() else 0.0
                except ValueError:
                    continue
        except:
            pass

        # Fallback: compare extracted numbers
        if len(extracted_nums) == len(gt_nums):
            matches = sum(1 for e, g in zip(extracted_nums, gt_nums) if e == g)
            return matches / len(gt_nums)

        return 0.0

    def _calculate_string_similarity(
        self, s1: str, s2: str, threshold: float = 0.8
    ) -> float:
        """Calculate string similarity with normalization."""
        if not s1 or not s2:
            return 0.0

        # Normalize strings
        s1_norm = s1.lower().strip()
        s2_norm = s2.lower().strip()

        if s1_norm == s2_norm:
            return 1.0

        # Use difflib for similarity
        similarity = SequenceMatcher(None, s1_norm, s2_norm).ratio()

        # Apply threshold for binary decision, but return actual similarity
        return similarity

    def _calculate_line_item_accuracy(
        self, extracted_items: List[ReceiptLineItem], gt_items: List[ReceiptLineItem]
    ) -> Dict[str, float]:
        """Calculate line item matching and accuracy metrics."""
        if not gt_items:
            return {
                "item_detection_rate": 1.0 if not extracted_items else 0.0,
                "item_name_accuracy": 0.0,
                "item_price_accuracy": 0.0,
                "item_quantity_accuracy": 0.0,
            }

        # Find best matches between extracted and ground truth items
        matches = self._match_line_items(extracted_items, gt_items)

        # Calculate metrics
        detection_rate = len(matches) / len(gt_items)

        name_accuracy = 0.0
        price_accuracy = 0.0
        quantity_accuracy = 0.0

        if matches:
            name_scores = []
            price_scores = []
            quantity_scores = []

            for ext_item, gt_item, similarity in matches:
                # Name accuracy
                name_scores.append(similarity)

                # Price accuracy
                if (
                    gt_item.item_subtotal is not None
                    and ext_item.item_subtotal is not None
                ):
                    tolerance = max(abs(gt_item.item_subtotal) * 0.02, 0.01)
                    price_match = (
                        1.0
                        if abs(ext_item.item_subtotal - gt_item.item_subtotal)
                        <= tolerance
                        else 0.0
                    )
                    price_scores.append(price_match)

                # Quantity accuracy (comparing as strings if both are strings)
                if gt_item.item_amount is not None and ext_item.item_amount is not None:
                    # For string quantities, use exact match or string similarity
                    if isinstance(gt_item.item_amount, str) and isinstance(
                        ext_item.item_amount, str
                    ):
                        quantity_match = (
                            1.0 if gt_item.item_amount == ext_item.item_amount else 0.0
                        )
                    else:
                        # Try to parse as numbers if possible
                        try:
                            gt_num = float(gt_item.item_amount)
                            ext_num = float(ext_item.item_amount)
                            tolerance = max(abs(gt_num) * 0.05, 0.1)
                            quantity_match = (
                                1.0 if abs(ext_num - gt_num) <= tolerance else 0.0
                            )
                        except (ValueError, TypeError):
                            quantity_match = 0.0
                    quantity_scores.append(quantity_match)

            name_accuracy = sum(name_scores) / len(name_scores)
            price_accuracy = (
                sum(price_scores) / len(price_scores) if price_scores else 0.0
            )
            quantity_accuracy = (
                sum(quantity_scores) / len(quantity_scores) if quantity_scores else 0.0
            )

        return {
            "item_detection_rate": detection_rate,
            "item_name_accuracy": name_accuracy,
            "item_price_accuracy": price_accuracy,
            "item_quantity_accuracy": quantity_accuracy,
        }

    def _match_line_items(
        self,
        extracted_items: List[ReceiptLineItem],
        gt_items: List[ReceiptLineItem],
        threshold: float = 0.6,
    ) -> List[Tuple[ReceiptLineItem, ReceiptLineItem, float]]:
        """Match extracted line items to ground truth items using similarity."""
        matches = []
        used_gt_indices = set()

        for ext_item in extracted_items:
            best_match = None
            best_similarity = 0.0
            best_gt_idx = -1

            for gt_idx, gt_item in enumerate(gt_items):
                if gt_idx in used_gt_indices:
                    continue

                similarity = self._calculate_string_similarity(
                    ext_item.item_name, gt_item.item_name
                )

                if similarity > best_similarity and similarity >= threshold:
                    best_similarity = similarity
                    best_match = gt_item
                    best_gt_idx = gt_idx

            if best_match is not None:
                matches.append((ext_item, best_match, best_similarity))
                used_gt_indices.add(best_gt_idx)

        return matches

    def _calculate_precision_recall_f1(
        self, extracted_items: List[ReceiptLineItem], gt_items: List[ReceiptLineItem]
    ) -> Tuple[float, float, float]:
        """Calculate precision, recall, and F1 score for line item detection."""
        if not gt_items and not extracted_items:
            return 1.0, 1.0, 1.0

        if not gt_items:
            return 0.0, 1.0, 0.0  # No ground truth items, precision is 0

        if not extracted_items:
            return 1.0, 0.0, 0.0  # No extracted items, recall is 0

        # Find matches
        matches = self._match_line_items(extracted_items, gt_items)

        true_positives = len(matches)
        false_positives = len(extracted_items) - true_positives
        false_negatives = len(gt_items) - true_positives

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )

        f1_score = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return precision, recall, f1_score

    def aggregate_metrics(self, results: List[Dict]) -> Dict[str, float]:
        """Aggregate metrics across all test receipts."""
        if not results:
            return {}

        # Extract all metrics
        all_metrics = [r["metrics"] for r in results]

        # Calculate averages
        avg_metrics = {}

        # Field accuracies
        field_names = set()
        for metrics in all_metrics:
            field_names.update(metrics["field_accuracy"].keys())

        for field in field_names:
            values = [m["field_accuracy"].get(field, 0.0) for m in all_metrics]
            avg_metrics[f"{field}_accuracy"] = sum(values) / len(values)

        # Line item accuracies
        line_item_names = set()
        for metrics in all_metrics:
            line_item_names.update(metrics["line_item_accuracy"].keys())

        for field in line_item_names:
            values = [m["line_item_accuracy"].get(field, 0.0) for m in all_metrics]
            avg_metrics[f"line_item_{field}"] = sum(values) / len(values)

        # Overall metrics
        avg_metrics["overall_accuracy"] = sum(
            m["overall_accuracy"] for m in all_metrics
        ) / len(all_metrics)
        avg_metrics["precision"] = sum(m["precision"] for m in all_metrics) / len(
            all_metrics
        )
        avg_metrics["recall"] = sum(m["recall"] for m in all_metrics) / len(all_metrics)
        avg_metrics["f1_score"] = sum(m["f1_score"] for m in all_metrics) / len(
            all_metrics
        )
        avg_metrics["processing_time_ms"] = sum(
            m["processing_time_ms"] for m in all_metrics
        ) / len(all_metrics)

        return avg_metrics

    def compare_approaches(
        self, approach_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Compare multiple approaches and generate comparison report."""
        if approach_names is None:
            approach_names = list(self.results.keys())

        comparison = {
            "comparison_date": datetime.datetime.now().isoformat(),
            "approaches": approach_names,
            "comparison_matrix": {},
            "rankings": {},
            "summary": {},
        }

        # Extract key metrics for comparison
        metrics_to_compare = [
            "overall_accuracy",
            "precision",
            "recall",
            "f1_score",
            "store_logo_accuracy",
            "receipt_total_accuracy",
            "line_item_item_detection_rate",
            "line_item_item_name_accuracy",
        ]

        for metric in metrics_to_compare:
            comparison["comparison_matrix"][metric] = {}
            for name in approach_names:
                if name in self.results:
                    value = self.results[name]["aggregate_metrics"].get(metric, 0.0)
                    comparison["comparison_matrix"][metric][name] = value

        # Create rankings
        for metric in metrics_to_compare:
            if metric in comparison["comparison_matrix"]:
                values = comparison["comparison_matrix"][metric]
                if values:
                    sorted_approaches = sorted(
                        values.keys(), key=lambda k: values[k], reverse=True
                    )
                    comparison["rankings"][metric] = sorted_approaches

                    # Find best performing approach
                    best_approach = sorted_approaches[0]
                    comparison["summary"][f"best_{metric}"] = {
                        "approach": best_approach,
                        "value": values[best_approach],
                    }

        return comparison

    def calculate_statistical_significance(
        self, approach1: str, approach2: str, metric: str = "overall_accuracy"
    ) -> Dict[str, Any]:
        """Calculate statistical significance between two approaches."""
        if approach1 not in self.results or approach2 not in self.results:
            return {"error": "One or both approaches not found in results"}

        try:
            import scipy.stats as stats
        except ImportError:
            logger.warning(
                "scipy not available, cannot calculate statistical significance"
            )
            return {"error": "scipy not available"}

        # Extract metric values for both approaches
        results1 = self.results[approach1]["individual_results"]
        results2 = self.results[approach2]["individual_results"]

        values1 = []
        values2 = []

        for result in results1:
            if metric in result["metrics"]:
                values1.append(result["metrics"][metric])
            elif (
                "field_accuracy" in result["metrics"]
                and metric in result["metrics"]["field_accuracy"]
            ):
                values1.append(result["metrics"]["field_accuracy"][metric])
            elif (
                "line_item_accuracy" in result["metrics"]
                and metric in result["metrics"]["line_item_accuracy"]
            ):
                values1.append(result["metrics"]["line_item_accuracy"][metric])

        for result in results2:
            if metric in result["metrics"]:
                values2.append(result["metrics"][metric])
            elif (
                "field_accuracy" in result["metrics"]
                and metric in result["metrics"]["field_accuracy"]
            ):
                values2.append(result["metrics"]["field_accuracy"][metric])
            elif (
                "line_item_accuracy" in result["metrics"]
                and metric in result["metrics"]["line_item_accuracy"]
            ):
                values2.append(result["metrics"]["line_item_accuracy"][metric])

        if not values1 or not values2:
            return {"error": f"No values found for metric {metric}"}

        # Perform t-test
        t_stat, p_value = stats.ttest_ind(values1, values2)

        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt((np.var(values1) + np.var(values2)) / 2)
        cohens_d = (
            (np.mean(values1) - np.mean(values2)) / pooled_std if pooled_std > 0 else 0
        )

        return {
            "approach1": approach1,
            "approach2": approach2,
            "metric": metric,
            "sample_size1": len(values1),
            "sample_size2": len(values2),
            "mean1": np.mean(values1),
            "mean2": np.mean(values2),
            "std1": np.std(values1),
            "std2": np.std(values2),
            "t_statistic": t_stat,
            "p_value": p_value,
            "cohens_d": cohens_d,
            "significant": p_value < 0.05,
            "interpretation": self._interpret_significance(p_value, cohens_d),
        }

    def _interpret_significance(self, p_value: float, cohens_d: float) -> str:
        """Interpret statistical significance results."""
        significance = "significant" if p_value < 0.05 else "not significant"

        if abs(cohens_d) < 0.2:
            effect_size = "negligible"
        elif abs(cohens_d) < 0.5:
            effect_size = "small"
        elif abs(cohens_d) < 0.8:
            effect_size = "medium"
        else:
            effect_size = "large"

        return f"Difference is {significance} (p={p_value:.4f}) with {effect_size} effect size (d={cohens_d:.3f})"

    def save_results(self, output_path: str):
        """Save evaluation results to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Evaluation results saved to: {output_path}")


if __name__ == "__main__":
    from benchmarking.helper.data_management import (
        TestDataManager,
        create_sample_ground_truth,
    )

    # Test the evaluation framework
    data_manager = TestDataManager("test_data")

    # Create sample data
    sample_gt = create_sample_ground_truth()
    data_manager.save_ground_truth("sample_001", sample_gt)

    # Initialize evaluation framework
    eval_framework = EvaluationFramework(data_manager)

    # Test metric calculation using new schema
    store_location = StoreLocation(
        store_street="Musterstraße 123",
        store_city="Musterstadt",
        store_zip_code="12345",
    )

    test_extracted = ExtractedReceipt(
        store_logo="REWE",  # Exact match
        receipt_total=23.40,  # Close match (within tolerance)
        currency="EUR",
        line_item=[
            ReceiptLineItem(item_name="Bananen", item_subtotal=2.39),  # Exact match
            ReceiptLineItem(
                item_name="Milch", item_subtotal=1.19
            ),  # Partial name match
        ],
        store_location=store_location,
    )

    metrics = eval_framework.calculate_metrics(test_extracted, sample_gt)
    print(f"Test metrics calculated:")
    print(f"  Overall accuracy: {metrics.overall_accuracy:.3f}")
    print(f"  Store logo accuracy: {metrics.field_accuracy.get('store_logo', 0):.3f}")
    print(
        f"  Receipt total accuracy: {metrics.field_accuracy.get('receipt_total', 0):.3f}"
    )
    print(
        f"  Line item detection rate: {metrics.line_item_accuracy.get('item_detection_rate', 0):.3f}"
    )

#!/usr/bin/env python3
"""
Calculate item matching metrics including precision, recall, false positive/negative rates
from the actual benchmark data.
"""

import json
import pandas as pd
import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


def load_processor_results(results_dir: str) -> Dict[str, Dict]:
    """Load processor results from inline comparison data."""
    results = {}
    results_path = Path(results_dir)

    # Load the inline comparison results
    comparison_file = results_path / "enhanced_inline_comparison_results.json"
    if comparison_file.exists():
        try:
            with open(comparison_file, "r", encoding="utf-8") as f:
                comparison_data = json.load(f)

            # Also load individual processor results for line item data
            processor_files = {
                "results_google_document_ai.json": "Google Document AI",
                "results_gpt5_enhanced.json": "GPT-5 Enhanced",
                "results_gpt5_mini_enhanced.json": "GPT-5 Mini Enhanced",
                "results_gpt5_mini_vision.json": "GPT-5 Mini Vision",
                "results_gpt4o_mini_enhanced.json": "GPT-4o-mini Enhanced",
            }

            for filename, processor_name in processor_files.items():
                filepath = results_path / filename
                if filepath.exists():
                    try:
                        with open(filepath, "r", encoding="utf-8") as f:
                            processor_data = json.load(f)

                        # Find corresponding comparison data
                        processor_key = filename.replace("results_", "").replace(
                            ".json", ""
                        )
                        if processor_key in comparison_data:
                            # Combine processor results with comparison data
                            results[processor_name] = {
                                "results": processor_data.get("results", []),
                                "comparisons": comparison_data[processor_key].get(
                                    "comparisons", []
                                ),
                            }
                            print(
                                f"Loaded {processor_name}: {len(processor_data.get('results', []))} receipts, {len(comparison_data[processor_key].get('comparisons', []))} comparisons"
                            )
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
        except Exception as e:
            print(f"Error loading comparison file: {e}")

    return results


def calculate_line_item_metrics(processor_data: Dict, processor_name: str) -> Dict:
    """Calculate precision, recall, and false positive/negative rates for line items."""
    results = processor_data.get("results", [])
    comparisons = processor_data.get("comparisons", [])

    # Build a lookup for ground truth data from comparisons
    gt_lookup = {}
    for comp in comparisons:
        image_name = comp.get("image_name", "")
        if "line_item_comparisons" in comp:
            gt_lookup[image_name] = comp["line_item_comparisons"]

    total_tp = 0  # True Positives
    total_fp = 0  # False Positives
    total_fn = 0  # False Negatives
    total_ground_truth_items = 0
    total_extracted_items = 0

    promotional_receipts = 0
    non_promotional_receipts = 0
    promotional_accuracy_sum = 0
    non_promotional_accuracy_sum = 0

    for receipt in results:
        image_name = receipt.get("image_name", "")
        extracted_items = (
            receipt.get("full_result", {}).get("receipt_data", {}).get("line_items", [])
        )

        # Get ground truth from comparison data
        gt_line_items = gt_lookup.get(image_name, [])

        # Check if receipt has promotional content
        has_promotional = any(
            any(
                keyword in str(item.get("gt_item_name", "")).lower()
                for keyword in [
                    "rabatt",
                    "aktion",
                    "discount",
                    "coupon",
                    "gutschein",
                    "pfand",
                    "bonus",
                ]
            )
            for item in gt_line_items
        ) or any(
            any(
                keyword in str(item.get("item_name", "")).lower()
                for keyword in [
                    "rabatt",
                    "aktion",
                    "discount",
                    "coupon",
                    "gutschein",
                    "pfand",
                    "bonus",
                ]
            )
            for item in extracted_items
        )

        gt_count = len(gt_line_items)
        extracted_count = len(extracted_items)

        total_ground_truth_items += gt_count
        total_extracted_items += extracted_count

        # Calculate matching based on line item comparison data
        if gt_line_items:
            # Count successful matches from comparison data
            matched_items = sum(
                1 for item in gt_line_items if item.get("exact_match", False)
            )
            tp_items = matched_items
            fp_items = max(0, extracted_count - matched_items)
            fn_items = max(0, gt_count - matched_items)
        else:
            # Fallback to simple count-based matching
            matched_items = min(gt_count, extracted_count)
            tp_items = matched_items
            fp_items = max(0, extracted_count - gt_count)
            fn_items = max(0, gt_count - extracted_count)

        total_tp += tp_items
        total_fp += fp_items
        total_fn += fn_items

        # Calculate receipt-level accuracy for promotional analysis
        receipt_accuracy = matched_items / max(gt_count, 1) if gt_count > 0 else 1.0

        if has_promotional:
            promotional_receipts += 1
            promotional_accuracy_sum += receipt_accuracy
        else:
            non_promotional_receipts += 1
            non_promotional_accuracy_sum += receipt_accuracy

    # Calculate metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0

    false_positive_rate = (
        total_fp / total_extracted_items if total_extracted_items > 0 else 0
    )
    false_negative_rate = (
        total_fn / total_ground_truth_items if total_ground_truth_items > 0 else 0
    )

    promotional_avg_accuracy = (
        promotional_accuracy_sum / promotional_receipts
        if promotional_receipts > 0
        else 0
    )
    non_promotional_avg_accuracy = (
        non_promotional_accuracy_sum / non_promotional_receipts
        if non_promotional_receipts > 0
        else 0
    )

    promotional_impact = (
        (non_promotional_avg_accuracy - promotional_avg_accuracy) * 100
        if non_promotional_avg_accuracy > 0
        else 0
    )

    return {
        "processor": processor_name,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
        "promotional_receipts": promotional_receipts,
        "non_promotional_receipts": non_promotional_receipts,
        "promotional_accuracy": promotional_avg_accuracy,
        "non_promotional_accuracy": non_promotional_avg_accuracy,
        "promotional_impact_percentage_points": promotional_impact,
        "total_receipts": len(results),
        "total_line_items_gt": total_ground_truth_items,
        "total_line_items_extracted": total_extracted_items,
    }


def calculate_failure_modes(processor_data: Dict, processor_name: str) -> Dict:
    """Calculate specific failure mode percentages."""
    results = processor_data.get("results", [])

    total_line_items = 0
    quantity_price_misalignment = 0
    promotional_misinterpretation = 0
    multiline_parsing_errors = 0

    for receipt in results:
        ground_truth_items = receipt.get("ground_truth", {}).get("line_items", [])
        extracted_items = receipt.get("extracted_data", {}).get("line_items", [])

        total_line_items += len(ground_truth_items)

        # Simple heuristics for failure modes (this would be more sophisticated in practice)
        for i, gt_item in enumerate(ground_truth_items):
            if i < len(extracted_items):
                ext_item = extracted_items[i]

                # Check for quantity-price misalignment
                gt_total = gt_item.get("item_total_price", 0) or 0
                ext_total = ext_item.get("item_total_price", 0) or 0

                if abs(gt_total - ext_total) > 0.01 and gt_total > 0:
                    quantity_price_misalignment += 1

                # Check for promotional misinterpretation
                gt_name = str(gt_item.get("item_name", "")).lower()
                if any(
                    keyword in gt_name for keyword in ["rabatt", "aktion", "discount"]
                ):
                    promotional_misinterpretation += 1

                # Check for multi-line parsing errors (simplified)
                if (
                    len(str(gt_item.get("item_name", ""))) > 50
                ):  # Long names might indicate multi-line
                    multiline_parsing_errors += 1

    return {
        "quantity_price_misalignment_rate": (
            (quantity_price_misalignment / total_line_items) * 100
            if total_line_items > 0
            else 0
        ),
        "promotional_misinterpretation_rate": (
            (promotional_misinterpretation / total_line_items) * 100
            if total_line_items > 0
            else 0
        ),
        "multiline_parsing_error_rate": (
            (multiline_parsing_errors / total_line_items) * 100
            if total_line_items > 0
            else 0
        ),
    }


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"

    # Load processor results
    processor_results = load_processor_results(results_dir)

    if not processor_results:
        print("No processor results found!")
        return

    # Calculate metrics for each processor
    all_metrics = []

    for processor_name, data in processor_results.items():
        print(f"\nCalculating metrics for {processor_name}...")

        # Calculate line item metrics
        metrics = calculate_line_item_metrics(data, processor_name)

        # Calculate failure modes
        failure_modes = calculate_failure_modes(data, processor_name)
        metrics.update(failure_modes)

        all_metrics.append(metrics)

    # Save results
    df = pd.DataFrame(all_metrics)
    output_path = os.path.join(results_dir, "calculated_item_matching_metrics.csv")
    df.to_csv(output_path, index=False)

    # Save as JSON for easier reading
    json_output_path = os.path.join(
        results_dir, "calculated_item_matching_metrics.json"
    )
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

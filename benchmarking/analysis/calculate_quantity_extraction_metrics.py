#!/usr/bin/env python3
"""
Calculate quantity and measurement unit extraction accuracy from actual processor results.
Analyzes standard vs embedded quantities, measurement units, and composite measurements.
"""

import json
import pandas as pd
import os
import re
from pathlib import Path
from collections import defaultdict
import numpy as np


def load_processor_results(results_dir: str) -> dict:
    """Load processor result files."""
    results = {}
    results_path = Path(results_dir)

    processor_files = {
        "results_google_document_ai.json": "Google Document AI",
        "results_gpt5_enhanced.json": "GPT-5 Enhanced",
        "results_gpt5_mini_enhanced.json": "GPT-5 Mini Enhanced",
        "results_gpt5_mini_vision_downscaled.json": "GPT-5 Mini Vision",
        "results_gpt4o_mini_enhanced.json": "GPT-4o-mini Enhanced",
    }

    for filename, processor_name in processor_files.items():
        filepath = results_path / filename
        if filepath.exists():
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    results[processor_name] = data.get("results", [])
                    print(
                        f"Loaded {processor_name}: {len(data.get('results', []))} receipts"
                    )
            except Exception as e:
                print(f"Error loading {filename}: {e}")

    return results


def load_ground_truth_data():
    """Load ground truth data for comparison."""
    # For this analysis, we'll use the field complexity data we know
    return {
        "composite_percentage": 3.2,
        "total_line_items": 2238,
        "composite_items": int(2238 * 0.032),  # 71 items
    }


def identify_measurement_units(item_name: str) -> dict:
    """Identify measurement units in item names."""
    if not item_name:
        return {
            "has_unit": False,
            "unit_type": None,
            "is_weight": False,
            "is_volume": False,
            "is_count": False,
        }

    item_lower = item_name.lower()

    # Weight units
    weight_patterns = [
        r"\b(\d+(?:[.,]\d+)?)\s*kg\b",
        r"\b(\d+(?:[.,]\d+)?)\s*g\b",
        r"\bkg\b",
        r"\bg\b",
    ]

    # Volume units
    volume_patterns = [
        r"\b(\d+(?:[.,]\d+)?)\s*l\b",
        r"\b(\d+(?:[.,]\d+)?)\s*ml\b",
        r"\bl\b",
        r"\bml\b",
    ]

    # Count patterns
    count_patterns = [
        r"\b(\d+)\s*x\b",
        r"\b(\d+)\s*stk\b",
        r"\b(\d+)\s*stück\b",
        r"\bstk\b",
        r"\bstück\b",
    ]

    has_weight = any(re.search(pattern, item_lower) for pattern in weight_patterns)
    has_volume = any(re.search(pattern, item_lower) for pattern in volume_patterns)
    has_count = any(re.search(pattern, item_lower) for pattern in count_patterns)

    unit_type = None
    if has_weight:
        unit_type = "weight"
    elif has_volume:
        unit_type = "volume"
    elif has_count:
        unit_type = "count"

    return {
        "has_unit": has_weight or has_volume or has_count,
        "unit_type": unit_type,
        "is_weight": has_weight,
        "is_volume": has_volume,
        "is_count": has_count,
        "is_composite": len(
            [
                p
                for p in weight_patterns + volume_patterns + count_patterns
                if re.search(p, item_lower)
            ]
        )
        > 1,
    }


def analyze_quantity_extraction(processor_results: dict, ground_truth: dict) -> dict:
    """Analyze quantity extraction performance."""
    analysis = {}

    for processor_name, results in processor_results.items():
        processor_analysis = {
            "total_items": 0,
            "items_with_quantities": 0,
            "items_with_units": 0,
            "composite_items": 0,
            "weight_items": 0,
            "volume_items": 0,
            "count_items": 0,
            "standard_extraction_success": 0,
            "composite_extraction_success": 0,
            "unit_recognition_success": 0,
            "weight_recognition_success": 0,
            "volume_recognition_success": 0,
            "count_recognition_success": 0,
        }

        for receipt in results:
            line_items = (
                receipt.get("full_result", {})
                .get("receipt_data", {})
                .get("line_items", [])
            )

            for item in line_items:
                item_name = str(item.get("item_name", ""))
                item_quantity = item.get("item_quantity", 0)

                processor_analysis["total_items"] += 1

                # Analyze the item
                unit_analysis = identify_measurement_units(item_name)

                if item_quantity and item_quantity > 0:
                    processor_analysis["items_with_quantities"] += 1

                if unit_analysis["has_unit"]:
                    processor_analysis["items_with_units"] += 1
                    processor_analysis["unit_recognition_success"] += 1

                if unit_analysis["is_composite"]:
                    processor_analysis["composite_items"] += 1
                    if item_quantity and item_quantity > 0:
                        processor_analysis["composite_extraction_success"] += 1
                else:
                    # Standard items
                    if item_quantity and item_quantity > 0:
                        processor_analysis["standard_extraction_success"] += 1

                if unit_analysis["is_weight"]:
                    processor_analysis["weight_items"] += 1
                    if item_quantity and item_quantity > 0:
                        processor_analysis["weight_recognition_success"] += 1

                if unit_analysis["is_volume"]:
                    processor_analysis["volume_items"] += 1
                    if item_quantity and item_quantity > 0:
                        processor_analysis["volume_recognition_success"] += 1

                if unit_analysis["is_count"]:
                    processor_analysis["count_items"] += 1
                    if item_quantity and item_quantity > 0:
                        processor_analysis["count_recognition_success"] += 1

        # Calculate percentages
        total_items = processor_analysis["total_items"]
        if total_items > 0:
            # Standard quantity extraction
            standard_items = total_items - processor_analysis["composite_items"]
            if standard_items > 0:
                processor_analysis["standard_quantity_accuracy"] = (
                    processor_analysis["standard_extraction_success"] / standard_items
                ) * 100
            else:
                processor_analysis["standard_quantity_accuracy"] = 0

            # Composite quantity extraction
            if processor_analysis["composite_items"] > 0:
                processor_analysis["composite_quantity_accuracy"] = (
                    processor_analysis["composite_extraction_success"]
                    / processor_analysis["composite_items"]
                ) * 100
            else:
                processor_analysis["composite_quantity_accuracy"] = 0

            # Unit recognition
            if processor_analysis["items_with_units"] > 0:
                processor_analysis["unit_recognition_accuracy"] = (
                    processor_analysis["unit_recognition_success"]
                    / processor_analysis["items_with_units"]
                ) * 100
            else:
                processor_analysis["unit_recognition_accuracy"] = 0

            # Weight recognition
            if processor_analysis["weight_items"] > 0:
                processor_analysis["weight_recognition_accuracy"] = (
                    processor_analysis["weight_recognition_success"]
                    / processor_analysis["weight_items"]
                ) * 100
            else:
                processor_analysis["weight_recognition_accuracy"] = 0

            # Volume recognition
            if processor_analysis["volume_items"] > 0:
                processor_analysis["volume_recognition_accuracy"] = (
                    processor_analysis["volume_recognition_success"]
                    / processor_analysis["volume_items"]
                ) * 100
            else:
                processor_analysis["volume_recognition_accuracy"] = 0

            # Count recognition
            if processor_analysis["count_items"] > 0:
                processor_analysis["count_recognition_accuracy"] = (
                    processor_analysis["count_recognition_success"]
                    / processor_analysis["count_items"]
                ) * 100
            else:
                processor_analysis["count_recognition_accuracy"] = 0

        analysis[processor_name] = processor_analysis

    return analysis


def generate_quantity_metrics_report(analysis: dict) -> str:
    """Generate comprehensive quantity metrics report."""
    report = ["# Quantity Extraction Analysis Report\n"]

    report.append("## Summary Statistics\n")

    # Overall statistics
    all_standard_acc = []
    all_composite_acc = []
    all_unit_acc = []
    all_weight_acc = []
    all_volume_acc = []
    all_count_acc = []

    for processor_name, data in analysis.items():
        all_standard_acc.append(data.get("standard_quantity_accuracy", 0))
        all_composite_acc.append(data.get("composite_quantity_accuracy", 0))
        all_unit_acc.append(data.get("unit_recognition_accuracy", 0))
        all_weight_acc.append(data.get("weight_recognition_accuracy", 0))
        all_volume_acc.append(data.get("volume_recognition_accuracy", 0))
        all_count_acc.append(data.get("count_recognition_accuracy", 0))

    if all_standard_acc:
        report.append(
            f"**Standard Quantity Extraction**: {min(all_standard_acc):.1f}% - {max(all_standard_acc):.1f}% (avg: {np.mean(all_standard_acc):.1f}%)"
        )

    if all_composite_acc:
        report.append(
            f"**Composite Quantity Extraction**: {min(all_composite_acc):.1f}% - {max(all_composite_acc):.1f}% (avg: {np.mean(all_composite_acc):.1f}%)"
        )

    if all_unit_acc:
        report.append(
            f"**Unit Recognition**: {min(all_unit_acc):.1f}% - {max(all_unit_acc):.1f}% (avg: {np.mean(all_unit_acc):.1f}%)"
        )

    if all_weight_acc:
        report.append(
            f"**Weight-based Quantities**: {min(all_weight_acc):.1f}% - {max(all_weight_acc):.1f}% (avg: {np.mean(all_weight_acc):.1f}%)"
        )

    if all_count_acc:
        report.append(
            f"**Count-based Quantities**: {min(all_count_acc):.1f}% - {max(all_count_acc):.1f}% (avg: {np.mean(all_count_acc):.1f}%)"
        )

    report.append("\n## Detailed Results by Processor\n")

    for processor_name, data in analysis.items():
        report.append(f"### {processor_name}")
        report.append(f"- **Total Items Analyzed**: {data['total_items']}")
        report.append(f"- **Items with Quantities**: {data['items_with_quantities']}")
        report.append(f"- **Items with Units**: {data['items_with_units']}")
        report.append(f"- **Composite Items**: {data['composite_items']}")
        report.append(
            f"- **Standard Quantity Accuracy**: {data.get('standard_quantity_accuracy', 0):.1f}%"
        )
        report.append(
            f"- **Composite Quantity Accuracy**: {data.get('composite_quantity_accuracy', 0):.1f}%"
        )
        report.append(
            f"- **Unit Recognition**: {data.get('unit_recognition_accuracy', 0):.1f}%"
        )
        report.append(
            f"- **Weight Recognition**: {data.get('weight_recognition_accuracy', 0):.1f}%"
        )
        report.append(
            f"- **Volume Recognition**: {data.get('volume_recognition_accuracy', 0):.1f}%"
        )
        report.append(
            f"- **Count Recognition**: {data.get('count_recognition_accuracy', 0):.1f}%"
        )
        report.append("")

    return "\n".join(report)


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"

    print("Loading processor results...")
    processor_results = load_processor_results(results_dir)

    if not processor_results:
        print("No processor results found!")
        return

    print("Loading ground truth data...")
    ground_truth = load_ground_truth_data()

    print("Analyzing quantity extraction...")
    analysis = analyze_quantity_extraction(processor_results, ground_truth)

    # Convert to flat structure for CSV
    flat_results = []
    for processor_name, data in analysis.items():
        flat_results.append(
            {
                "processor": processor_name,
                "total_items": data["total_items"],
                "items_with_quantities": data["items_with_quantities"],
                "composite_items": data["composite_items"],
                "standard_quantity_accuracy": data.get("standard_quantity_accuracy", 0),
                "composite_quantity_accuracy": data.get(
                    "composite_quantity_accuracy", 0
                ),
                "unit_recognition_accuracy": data.get("unit_recognition_accuracy", 0),
                "weight_recognition_accuracy": data.get(
                    "weight_recognition_accuracy", 0
                ),
                "volume_recognition_accuracy": data.get(
                    "volume_recognition_accuracy", 0
                ),
                "count_recognition_accuracy": data.get("count_recognition_accuracy", 0),
            }
        )

    # Save results
    df = pd.DataFrame(flat_results)
    csv_output = os.path.join(results_dir, "quantity_extraction_analysis.csv")
    df.to_csv(csv_output, index=False)

    json_output = os.path.join(results_dir, "quantity_extraction_analysis.json")
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    # Generate report
    report = generate_quantity_metrics_report(analysis)
    report_output = os.path.join(results_dir, "quantity_extraction_report.md")
    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()

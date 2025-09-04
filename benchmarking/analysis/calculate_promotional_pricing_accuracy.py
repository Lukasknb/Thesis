#!/usr/bin/env python3
"""
Calculate promotional pricing accuracy by analyzing price extraction performance
for promotional vs standard items.
"""

import json
import pandas as pd
import os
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


def load_comparison_data(results_dir: str) -> dict:
    """Load the inline comparison results for receipt total accuracy."""
    comparison_file = Path(results_dir) / "enhanced_inline_comparison_results.json"

    if comparison_file.exists():
        with open(comparison_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def identify_promotional_receipts(processor_results: dict) -> dict:
    """Identify receipts containing promotional content."""
    promotional_keywords = [
        "rabatt",
        "aktion",
        "discount",
        "coupon",
        "gutschein",
        "pfand",
        "bonus",
        "angebot",
        "reduziert",
        "sale",
    ]

    receipt_classifications = {}

    for processor_name, results in processor_results.items():
        classifications = []

        for receipt in results:
            image_name = receipt.get("image_name", "")
            line_items = (
                receipt.get("full_result", {})
                .get("receipt_data", {})
                .get("line_items", [])
            )

            is_promotional = False

            # Check line items for promotional keywords
            for item in line_items:
                item_name = str(item.get("item_name", "")).lower()
                if any(keyword in item_name for keyword in promotional_keywords):
                    is_promotional = True
                    break

            classifications.append(
                {
                    "image_name": image_name,
                    "is_promotional": is_promotional,
                    "total_items": len(line_items),
                }
            )

        receipt_classifications[processor_name] = classifications

    return receipt_classifications


def analyze_promotional_pricing_accuracy(
    processor_results: dict, comparison_data: dict, classifications: dict
) -> dict:
    """Analyze pricing accuracy for promotional vs standard receipts."""
    analysis = {}

    key_processors = [
        "google_document_ai",
        "gpt5_enhanced",
        "gpt5_mini_enhanced",
        "gpt5_mini_vision_downscaled",
        "gpt4o_mini_enhanced",
    ]

    for processor_key, processor_data in comparison_data.items():
        if processor_key not in key_processors:
            continue

        processor_name = processor_data.get("processor_name", processor_key)
        comparisons = processor_data.get("comparisons", [])

        # Get classifications for this processor
        proc_classifications = classifications.get(processor_name, [])
        classification_lookup = {c["image_name"]: c for c in proc_classifications}

        # Track receipt total accuracy by promotional status
        promotional_receipts = {"count": 0, "correct": 0, "total_amount_accuracy": []}
        standard_receipts = {"count": 0, "correct": 0, "total_amount_accuracy": []}

        for comparison in comparisons:
            image_name = comparison.get("image_name", "")
            classification = classification_lookup.get(image_name)

            if not classification:
                continue

            field_comparisons = comparison.get("field_comparisons", {})
            receipt_total_data = field_comparisons.get("receipt_total")

            if receipt_total_data:
                is_promotional = classification["is_promotional"]
                is_correct = receipt_total_data.get("exact_match", False)
                amount_diff = abs(
                    receipt_total_data.get("amount_difference", 1000)
                )  # Default to large diff if missing

                # Calculate accuracy based on amount difference (within 0.01 euro tolerance)
                is_amount_accurate = amount_diff <= 0.01

                if is_promotional:
                    promotional_receipts["count"] += 1
                    if is_correct:
                        promotional_receipts["correct"] += 1
                    promotional_receipts["total_amount_accuracy"].append(
                        1.0 if is_amount_accurate else 0.0
                    )
                else:
                    standard_receipts["count"] += 1
                    if is_correct:
                        standard_receipts["correct"] += 1
                    standard_receipts["total_amount_accuracy"].append(
                        1.0 if is_amount_accurate else 0.0
                    )

        # Calculate accuracy percentages
        promotional_accuracy = 0
        standard_accuracy = 0

        if promotional_receipts["total_amount_accuracy"]:
            promotional_accuracy = (
                np.mean(promotional_receipts["total_amount_accuracy"]) * 100
            )

        if standard_receipts["total_amount_accuracy"]:
            standard_accuracy = (
                np.mean(standard_receipts["total_amount_accuracy"]) * 100
            )

        analysis[processor_name] = {
            "promotional_receipts_count": promotional_receipts["count"],
            "standard_receipts_count": standard_receipts["count"],
            "promotional_pricing_accuracy": promotional_accuracy,
            "standard_pricing_accuracy": standard_accuracy,
            "promotional_samples": len(promotional_receipts["total_amount_accuracy"]),
            "standard_samples": len(standard_receipts["total_amount_accuracy"]),
        }

    return analysis


def generate_promotional_pricing_report(analysis: dict) -> str:
    """Generate promotional pricing analysis report."""
    report = ["# Promotional Pricing Accuracy Analysis Report\n"]

    report.append("## Summary Statistics\n")

    all_promotional_acc = []
    all_standard_acc = []

    for processor_name, data in analysis.items():
        if data["promotional_samples"] > 0:
            all_promotional_acc.append(data["promotional_pricing_accuracy"])
        if data["standard_samples"] > 0:
            all_standard_acc.append(data["standard_pricing_accuracy"])

    if all_promotional_acc:
        report.append(
            f"**Promotional Pricing Accuracy**: {min(all_promotional_acc):.1f}% - {max(all_promotional_acc):.1f}% (avg: {np.mean(all_promotional_acc):.1f}%)"
        )

    if all_standard_acc:
        report.append(
            f"**Standard Pricing Accuracy**: {min(all_standard_acc):.1f}% - {max(all_standard_acc):.1f}% (avg: {np.mean(all_standard_acc):.1f}%)"
        )

    report.append("\n## Detailed Results by Processor\n")

    for processor_name, data in analysis.items():
        report.append(f"### {processor_name}")
        report.append(
            f"- **Promotional Receipts**: {data['promotional_receipts_count']}"
        )
        report.append(f"- **Standard Receipts**: {data['standard_receipts_count']}")
        report.append(
            f"- **Promotional Pricing Accuracy**: {data['promotional_pricing_accuracy']:.1f}% ({data['promotional_samples']} samples)"
        )
        report.append(
            f"- **Standard Pricing Accuracy**: {data['standard_pricing_accuracy']:.1f}% ({data['standard_samples']} samples)"
        )

        # Calculate impact
        impact = (
            data["standard_pricing_accuracy"] - data["promotional_pricing_accuracy"]
        )
        report.append(
            f"- **Promotional Impact**: {impact:.1f} percentage points reduction"
        )
        report.append("")

    return "\n".join(report)


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"

    print("Loading processor results...")
    processor_results = load_processor_results(results_dir)

    print("Loading comparison data...")
    comparison_data = load_comparison_data(results_dir)

    if not processor_results or not comparison_data:
        print("Required data not found!")
        return

    print("Identifying promotional receipts...")
    classifications = identify_promotional_receipts(processor_results)

    print("Analyzing promotional pricing accuracy...")
    analysis = analyze_promotional_pricing_accuracy(
        processor_results, comparison_data, classifications
    )

    # Convert to flat structure for CSV
    flat_results = []
    for processor_name, data in analysis.items():
        flat_results.append(
            {
                "processor": processor_name,
                "promotional_receipts_count": data["promotional_receipts_count"],
                "standard_receipts_count": data["standard_receipts_count"],
                "promotional_pricing_accuracy": data["promotional_pricing_accuracy"],
                "standard_pricing_accuracy": data["standard_pricing_accuracy"],
                "promotional_impact_points": data["standard_pricing_accuracy"]
                - data["promotional_pricing_accuracy"],
            }
        )

    # Save results
    df = pd.DataFrame(flat_results)
    csv_output = os.path.join(results_dir, "promotional_pricing_analysis.csv")
    df.to_csv(csv_output, index=False)

    json_output = os.path.join(results_dir, "promotional_pricing_analysis.json")
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False)

    # Generate report
    report = generate_promotional_pricing_report(analysis)
    report_output = os.path.join(results_dir, "promotional_pricing_report.md")
    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()

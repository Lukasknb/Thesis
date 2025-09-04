#!/usr/bin/env python3
"""
Calculate field-level accuracy metrics from the inline comparison data.
Analyzes accuracy for postal codes, cities, streets, currency, totals, etc.
"""

import json
import pandas as pd
import os
from pathlib import Path
from collections import defaultdict
import numpy as np


def load_comparison_data(results_dir: str) -> dict:
    """Load the inline comparison results."""
    comparison_file = Path(results_dir) / "enhanced_inline_comparison_results.json"

    if comparison_file.exists():
        with open(comparison_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def calculate_field_accuracies(comparison_data: dict) -> dict:
    """Calculate accuracy for each field type across processors."""
    field_accuracies = defaultdict(lambda: defaultdict(list))

    # Key processors to analyze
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

        # Track field-specific accuracy
        field_stats = defaultdict(lambda: {"total": 0, "correct": 0})

        for comparison in comparisons:
            field_comparisons = comparison.get("field_comparisons", {})

            for field_name, field_data in field_comparisons.items():
                if field_data.get("counted_in_scoring", True):
                    field_stats[field_name]["total"] += 1
                    if field_data.get("exact_match", False):
                        field_stats[field_name]["correct"] += 1

        # Calculate accuracy percentages
        for field_name, stats in field_stats.items():
            if stats["total"] > 0:
                accuracy = (stats["correct"] / stats["total"]) * 100
                field_accuracies[field_name][processor_name].append(accuracy)

    return field_accuracies


def categorize_fields(field_accuracies: dict) -> dict:
    """Categorize fields into logical groups."""
    categories = {
        "location_fields": [
            "store_street",
            "store_city",
            "store_zip_code",
            "store_auxiliary_location_info",
        ],
        "store_identification": ["store_name", "store_logo"],
        "transaction_metadata": [
            "currency",
            "receipt_total",
            "receipt_date",
            "receipt_time",
        ],
        "line_item_fields": [
            "item_name",
            "item_subtotal",
            "item_quantity",
            "item_price_per_unit",
            "item_taxclass",
        ],
    }

    categorized_results = {}

    for category, field_list in categories.items():
        category_results = {}

        for field in field_list:
            if field in field_accuracies:
                category_results[field] = field_accuracies[field]

        if category_results:
            categorized_results[category] = category_results

    return categorized_results


def calculate_summary_statistics(field_accuracies: dict) -> dict:
    """Calculate summary statistics for each field across processors."""
    summary_stats = {}

    for field_name, processor_data in field_accuracies.items():
        field_summary = {}
        all_accuracies = []

        for processor_name, accuracies in processor_data.items():
            if accuracies:
                avg_accuracy = np.mean(accuracies)
                field_summary[processor_name] = {
                    "accuracy": avg_accuracy,
                    "sample_size": len(accuracies),
                }
                all_accuracies.extend(accuracies)

        if all_accuracies:
            field_summary["overall_stats"] = {
                "min_accuracy": np.min(all_accuracies),
                "max_accuracy": np.max(all_accuracies),
                "mean_accuracy": np.mean(all_accuracies),
                "std_accuracy": np.std(all_accuracies),
                "total_samples": len(all_accuracies),
            }

        summary_stats[field_name] = field_summary

    return summary_stats


def generate_field_accuracy_report(field_accuracies: dict, summary_stats: dict) -> str:
    """Generate a comprehensive field accuracy report."""
    report = ["# Field-Level Accuracy Analysis Report\n"]

    # Key processors mapping
    processor_display_names = {
        "Google Document AI": "Google Document AI",
        "GPT-5 Enhanced": "GPT-5 Enhanced",
        "GPT-5 Mini Enhanced": "GPT-5 Mini Enhanced",
        "GPT-5 Mini Vision (Downscaled)": "GPT-5 Mini Vision",
        "GPT-4o-mini Enhanced": "GPT-4o-mini Enhanced",
    }

    categorized_results = categorize_fields(field_accuracies)

    for category, fields in categorized_results.items():
        report.append(f"## {category.replace('_', ' ').title()}\n")

        for field_name, processor_data in fields.items():
            if field_name in summary_stats:
                stats = summary_stats[field_name]
                overall = stats.get("overall_stats", {})

                report.append(f"### {field_name.replace('_', ' ').title()}")
                report.append(
                    f"- **Overall Range**: {overall.get('min_accuracy', 0):.1f}% - {overall.get('max_accuracy', 0):.1f}%"
                )
                report.append(
                    f"- **Mean Accuracy**: {overall.get('mean_accuracy', 0):.1f}%"
                )
                report.append(
                    f"- **Sample Size**: {overall.get('total_samples', 0)} comparisons"
                )

                report.append("\n**By Processor**:")
                for processor_name, proc_stats in stats.items():
                    if processor_name != "overall_stats":
                        display_name = processor_display_names.get(
                            processor_name, processor_name
                        )
                        accuracy = proc_stats.get("accuracy", 0)
                        sample_size = proc_stats.get("sample_size", 0)
                        report.append(
                            f"- {display_name}: {accuracy:.1f}% ({sample_size} samples)"
                        )

                report.append("")

    return "\n".join(report)


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"

    print("Loading comparison data...")
    comparison_data = load_comparison_data(results_dir)

    if not comparison_data:
        print("No comparison data found!")
        return

    print("Calculating field-level accuracies...")
    field_accuracies = calculate_field_accuracies(comparison_data)

    print("Computing summary statistics...")
    summary_stats = calculate_summary_statistics(field_accuracies)

    # Convert to flat structure for CSV export
    flat_results = []
    for field_name, processor_data in field_accuracies.items():
        for processor_name, accuracies in processor_data.items():
            if accuracies:
                avg_accuracy = np.mean(accuracies)
                flat_results.append(
                    {
                        "field_name": field_name,
                        "processor": processor_name,
                        "accuracy": avg_accuracy,
                        "sample_size": len(accuracies),
                        "std_dev": np.std(accuracies) if len(accuracies) > 1 else 0,
                    }
                )

    # Save results
    df = pd.DataFrame(flat_results)
    csv_output = os.path.join(results_dir, "field_level_accuracy_analysis.csv")
    df.to_csv(csv_output, index=False)

    json_output = os.path.join(results_dir, "field_level_accuracy_analysis.json")
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(
            {
                "field_accuracies": dict(field_accuracies),
                "summary_statistics": summary_stats,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Generate and save report
    report = generate_field_accuracy_report(field_accuracies, summary_stats)
    report_output = os.path.join(results_dir, "field_accuracy_report.md")
    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    main()

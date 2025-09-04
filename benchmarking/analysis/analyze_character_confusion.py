#!/usr/bin/env python3
"""
Analyze character confusion patterns in OCR results by comparing extracted vs ground truth text.
Identifies common substitution errors like 0/O, 1/l/I, 6/G, etc.
"""

import json
import pandas as pd
import os
from pathlib import Path
from collections import defaultdict, Counter
import difflib
import re


def load_comparison_data(results_dir: str) -> dict:
    """Load the inline comparison results."""
    comparison_file = Path(results_dir) / "enhanced_inline_comparison_results.json"

    if comparison_file.exists():
        with open(comparison_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def analyze_character_substitutions(ocr_text: str, gt_text: str) -> list:
    """Analyze character-level differences between OCR and ground truth text."""
    if not ocr_text or not gt_text:
        return []

    ocr_clean = str(ocr_text).strip()
    gt_clean = str(gt_text).strip()

    substitutions = []

    # Use SequenceMatcher to find character differences
    matcher = difflib.SequenceMatcher(None, gt_clean, ocr_clean)

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "replace" and i2 - i1 == 1 and j2 - j1 == 1:
            # Single character substitution
            gt_char = gt_clean[i1]
            ocr_char = ocr_clean[j1]
            if gt_char != ocr_char:
                substitutions.append((gt_char, ocr_char))

    return substitutions


def categorize_substitutions(substitutions: list) -> dict:
    """Categorize substitutions by type."""
    categories = {
        "0_O_substitutions": [],
        "1_l_I_substitutions": [],
        "6_G_substitutions": [],
        "german_special_chars": [],
        "number_letter_confusion": [],
        "other_substitutions": [],
    }

    for gt_char, ocr_char in substitutions:
        gt_lower = gt_char.lower()
        ocr_lower = ocr_char.lower()

        # 0/O confusion
        if (gt_char in "0Oo" and ocr_char in "0Oo") and gt_char != ocr_char:
            categories["0_O_substitutions"].append((gt_char, ocr_char))

        # 1/l/I confusion
        elif (gt_lower in "1li" and ocr_lower in "1li") and gt_char != ocr_char:
            categories["1_l_I_substitutions"].append((gt_char, ocr_char))

        # 6/G confusion
        elif (gt_lower in "6g" and ocr_lower in "6g") and gt_char != ocr_char:
            categories["6_G_substitutions"].append((gt_char, ocr_char))

        # German special characters
        elif gt_char in "äöüßÄÖÜ" or ocr_char in "äöüßÄÖÜ":
            categories["german_special_chars"].append((gt_char, ocr_char))

        # Number-letter confusion
        elif (gt_char.isdigit() and ocr_char.isalpha()) or (
            gt_char.isalpha() and ocr_char.isdigit()
        ):
            categories["number_letter_confusion"].append((gt_char, ocr_char))

        else:
            categories["other_substitutions"].append((gt_char, ocr_char))

    return categories


def analyze_confusion_patterns(comparison_data: dict) -> dict:
    """Analyze character confusion patterns across all processors."""
    processor_confusion = defaultdict(lambda: defaultdict(list))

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

        all_substitutions = []

        for comparison in comparisons:
            field_comparisons = comparison.get("field_comparisons", {})

            for field_name, field_data in field_comparisons.items():
                if not field_data.get("exact_match", True):
                    ocr_value = field_data.get("ocr_value", "")
                    gt_value = field_data.get("gt_value", "")

                    # Analyze character substitutions
                    substitutions = analyze_character_substitutions(ocr_value, gt_value)
                    all_substitutions.extend(substitutions)

        # Categorize all substitutions for this processor
        categorized = categorize_substitutions(all_substitutions)
        processor_confusion[processor_name] = categorized

    return dict(processor_confusion)


def calculate_confusion_statistics(confusion_data: dict) -> dict:
    """Calculate statistics for character confusion patterns."""
    stats = {}

    for processor_name, categories in confusion_data.items():
        processor_stats = {}
        total_substitutions = sum(len(subs) for subs in categories.values())

        if total_substitutions == 0:
            processor_stats = {
                category: {"count": 0, "percentage": 0.0}
                for category in categories.keys()
            }
        else:
            for category, substitutions in categories.items():
                count = len(substitutions)
                percentage = (count / total_substitutions) * 100
                processor_stats[category] = {
                    "count": count,
                    "percentage": percentage,
                    "examples": list(set(substitutions))[:5],  # Top 5 unique examples
                }

        processor_stats["total_substitutions"] = total_substitutions
        stats[processor_name] = processor_stats

    return stats


def generate_confusion_report(confusion_data: dict, stats: dict) -> str:
    """Generate character confusion analysis report."""
    report = ["# Character Confusion Analysis Report\n"]

    # Overall statistics
    report.append("## Summary Statistics\n")

    all_0_O = []
    all_1_l_I = []
    all_6_G = []
    all_german = []

    for processor_name, processor_stats in stats.items():
        total = processor_stats.get("total_substitutions", 0)
        if total > 0:
            all_0_O.append(
                processor_stats.get("0_O_substitutions", {}).get("percentage", 0)
            )
            all_1_l_I.append(
                processor_stats.get("1_l_I_substitutions", {}).get("percentage", 0)
            )
            all_6_G.append(
                processor_stats.get("6_G_substitutions", {}).get("percentage", 0)
            )
            all_german.append(
                processor_stats.get("german_special_chars", {}).get("percentage", 0)
            )

    if all_0_O:
        report.append(
            f"**0/O Substitutions**: {min(all_0_O):.1f}% - {max(all_0_O):.1f}% of character errors"
        )

    if all_1_l_I:
        report.append(
            f"**1/l/I Substitutions**: {min(all_1_l_I):.1f}% - {max(all_1_l_I):.1f}% of character errors"
        )

    if all_6_G:
        report.append(
            f"**6/G Substitutions**: {min(all_6_G):.1f}% - {max(all_6_G):.1f}% of character errors"
        )

    if all_german:
        report.append(
            f"**German Special Characters**: {min(all_german):.1f}% - {max(all_german):.1f}% of character errors"
        )

    report.append("\n## Detailed Results by Processor\n")

    for processor_name, processor_stats in stats.items():
        total = processor_stats.get("total_substitutions", 0)
        report.append(f"### {processor_name}")
        report.append(f"**Total Character Substitutions**: {total}")

        if total > 0:
            categories = [
                "0_O_substitutions",
                "1_l_I_substitutions",
                "6_G_substitutions",
                "german_special_chars",
            ]
            for category in categories:
                cat_data = processor_stats.get(category, {})
                count = cat_data.get("count", 0)
                percentage = cat_data.get("percentage", 0)
                examples = cat_data.get("examples", [])

                category_name = (
                    category.replace("_", "/").replace("substitutions", "").strip()
                )
                report.append(
                    f"- **{category_name}**: {count} substitutions ({percentage:.1f}%)"
                )

                if examples:
                    example_str = ", ".join(
                        [f"'{gt}'→'{ocr}'" for gt, ocr in examples[:3]]
                    )
                    report.append(f"  Examples: {example_str}")

        report.append("")

    return "\n".join(report)


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"

    print("Loading comparison data...")
    comparison_data = load_comparison_data(results_dir)

    if not comparison_data:
        print("No comparison data found!")
        return

    print("Analyzing character confusion patterns...")
    confusion_data = analyze_confusion_patterns(comparison_data)

    print("Calculating statistics...")
    stats = calculate_confusion_statistics(confusion_data)

    # Convert to flat structure for CSV
    flat_results = []
    for processor_name, processor_stats in stats.items():
        row = {"processor": processor_name}
        for category in [
            "0_O_substitutions",
            "1_l_I_substitutions",
            "6_G_substitutions",
            "german_special_chars",
        ]:
            cat_data = processor_stats.get(category, {})
            row[f"{category}_count"] = cat_data.get("count", 0)
            row[f"{category}_percentage"] = cat_data.get("percentage", 0)

        row["total_substitutions"] = processor_stats.get("total_substitutions", 0)
        flat_results.append(row)

    # Save results
    df = pd.DataFrame(flat_results)
    csv_output = os.path.join(results_dir, "character_confusion_analysis.csv")
    df.to_csv(csv_output, index=False)

    json_output = os.path.join(results_dir, "character_confusion_analysis.json")
    with open(json_output, "w", encoding="utf-8") as f:
        json.dump(
            {"confusion_data": confusion_data, "statistics": stats},
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Generate report
    report = generate_confusion_report(confusion_data, stats)
    report_output = os.path.join(results_dir, "character_confusion_report.md")
    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report)

    print("\nCharacter Confusion Analysis Results:")
    print("=" * 50)

    # Print summary statistics
    total_processors = len(
        [p for p in stats.values() if p.get("total_substitutions", 0) > 0]
    )
    if total_processors > 0:
        print(f"Analyzed {total_processors} processors with character errors")

        # Show ranges for each error type
        all_0_O = [
            s.get("0_O_substitutions", {}).get("percentage", 0) for s in stats.values()
        ]
        all_1_l_I = [
            s.get("1_l_I_substitutions", {}).get("percentage", 0)
            for s in stats.values()
        ]
        all_6_G = [
            s.get("6_G_substitutions", {}).get("percentage", 0) for s in stats.values()
        ]

        if max(all_0_O) > 0:
            print(
                f"0/O confusion: {min([x for x in all_0_O if x > 0]):.1f}% - {max(all_0_O):.1f}% of character errors"
            )

        if max(all_1_l_I) > 0:
            print(
                f"1/l/I confusion: {min([x for x in all_1_l_I if x > 0]):.1f}% - {max(all_1_l_I):.1f}% of character errors"
            )

        if max(all_6_G) > 0:
            print(
                f"6/G confusion: {min([x for x in all_6_G if x > 0]):.1f}% - {max(all_6_G):.1f}% of character errors"
            )


if __name__ == "__main__":
    main()

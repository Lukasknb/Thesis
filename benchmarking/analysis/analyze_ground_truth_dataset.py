#!/usr/bin/env python3
"""
Analyze actual ground truth dataset to calculate dataset characteristics.
This script analyzes the real ground truth data instead of using Document AI results.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import os
import re
from collections import defaultdict, Counter


def load_ground_truth_data(data_dir: str) -> list:
    """Load all ground truth data files."""
    data_path = Path(data_dir)
    ground_truth_files = [
        data_path
        / "ground-truth-webapp/results/output/batch_processed_receipts_0-100_benchmark.json",
        data_path
        / "ground-truth-webapp/results/output/batch_processed_receipts_100-200_benchmark.json",
        data_path
        / "ground-truth-webapp/results/output/batch_processed_receipts_200-300_benchmark.json",
    ]

    all_receipts = []
    for file_path in ground_truth_files:
        if file_path.exists():
            print(f"Loading {file_path}")
            with open(file_path, "r", encoding="utf-8") as f:
                batch_data = json.load(f)
                all_receipts.extend(batch_data)
        else:
            print(f"Warning: {file_path} not found")

    return all_receipts


def analyze_composite_items(line_items: list) -> dict:
    """Analyze line items to identify composite items with embedded quantity/unit information."""
    total_items = len(line_items)
    composite_items = 0
    composite_examples = []

    # Patterns for identifying composite items (quantity/unit embedded in product name)
    quantity_patterns = [
        r"\d+\s*(g|kg|ml|l|stk|stück|x|pack|liter)\b",  # e.g., "500g", "2kg", "1l"
        r"\d+\s*x\s*\d+",  # e.g., "4x250g"
        r"\b\d+er\b",  # e.g., "6er Pack"
        r"\b\d+\s*(pack|pkg|beutel|dose|flasche)\b",  # e.g., "3 Pack", "2 Flaschen"
    ]

    for item in line_items:
        # Handle both old format (raw_item_text) and new format (name)
        item_text = item.get("name", item.get("raw_item_text", "")).lower()

        # Check if item text contains embedded quantity information
        has_embedded_quantity = False
        for pattern in quantity_patterns:
            if re.search(pattern, item_text):
                has_embedded_quantity = True
                composite_examples.append(
                    {
                        "text": item.get("name", item.get("raw_item_text", "")),
                        "quantity": item.get("quantity", 1),
                        "pattern": pattern,
                    }
                )
                break

        if has_embedded_quantity:
            composite_items += 1

    return {
        "total_items": total_items,
        "composite_items": composite_items,
        "standard_items": total_items - composite_items,
        "composite_percentage": (
            (composite_items / total_items) * 100 if total_items > 0 else 0
        ),
        "standard_percentage": (
            ((total_items - composite_items) / total_items) * 100
            if total_items > 0
            else 0
        ),
        "examples": composite_examples[:10],  # Keep first 10 examples
    }


def analyze_promotional_receipts(receipts: list) -> dict:
    """Analyze receipts to identify promotional content."""
    total_receipts = len(receipts)
    promotional_receipts = 0
    promotional_examples = []

    # Real promotional keywords (excluding PFAND which is just bottle deposits)
    promotional_keywords = [
        "rabatt",
        "discount",
        "aktion",
        "angebot",
        "reduziert",
        "sonderpreis",
        "gutschein",
        "coupon",
        "2für1",
        "2+1",
        "gratis",
        "kostenlos",
        "prozent",
        "%",
        "sparen",
        "sale",
        "mehrwert",
        "bonus",
    ]

    # Keywords that indicate discounts/promotions in item names
    discount_keywords = [
        "aktion",
        "angebot",
        "-20%",
        "-30%",
        "-50%",
        "reduziert",
        "sonderpreis",
        "aktionspr",
    ]

    for receipt in receipts:
        is_promotional = False
        promotional_indicators = []

        # Handle different data structures
        if "receipt_data" in receipt:
            receipt_data = receipt["receipt_data"]
            line_items = receipt_data.get("line_items", [])
        else:
            receipt_data = receipt.get("receipt", {})
            line_items = receipt.get("line_items", [])

        # Check line items for promotional indicators
        for item in line_items:
            item_text = item.get("name", item.get("raw_item_text", "")).lower()
            additional_info = item.get("additional_info", [])

            # Check for promotional keywords in item text (but skip PFAND)
            if "pfand" not in item_text:  # Exclude bottle deposits
                for keyword in promotional_keywords:
                    if keyword in item_text:
                        is_promotional = True
                        promotional_indicators.append(
                            f"Promotional keyword: '{keyword}' in '{item_text}'"
                        )
                        break

                # Also check for discount keywords
                for keyword in discount_keywords:
                    if keyword in item_text:
                        is_promotional = True
                        promotional_indicators.append(
                            f"Discount keyword: '{keyword}' in '{item_text}'"
                        )
                        break

            # Check additional_info for promotional content
            if additional_info:
                for info in additional_info:
                    info_text = str(info).lower()
                    for keyword in promotional_keywords:
                        if keyword in info_text:
                            is_promotional = True
                            promotional_indicators.append(f"Additional info: '{info}'")
                            break

        # Check for receipt-level promotional indicators
        payment_method = (
            receipt_data.get("payment_method", "").lower()
            if receipt_data.get("payment_method")
            else ""
        )

        # Check for bulk purchases (very high quantity items - more conservative)
        has_bulk_items = any(
            item.get("quantity", 1) > 5
            for item in line_items
            if "pfand" not in item.get("name", "").lower()
        )
        if has_bulk_items:
            high_qty_items = [
                item
                for item in line_items
                if item.get("quantity", 1) > 5
                and "pfand" not in item.get("name", "").lower()
            ]
            promotional_indicators.extend(
                [
                    f"High quantity item: {item.get('name', item.get('raw_item_text', ''))} (qty: {item.get('quantity', 1)})"
                    for item in high_qty_items[:2]
                ]
            )

        # Check for price discrepancies that might indicate discounts
        # (this is an approximation - would need more sophisticated analysis)
        has_price_variations = False
        unit_prices = []
        for item in line_items:
            try:
                unit_price = (
                    float(item.get("unit_price", 0))
                    if item.get("unit_price") is not None
                    else 0
                )
                quantity = (
                    int(item.get("quantity", 1))
                    if item.get("quantity") is not None
                    else 1
                )
                price_paid = (
                    float(item.get("total_price", item.get("price_paid", 0)))
                    if item.get("total_price", item.get("price_paid", 0)) is not None
                    else 0
                )
            except (ValueError, TypeError):
                unit_price, quantity, price_paid = 0, 1, 0

            if quantity > 0 and unit_price > 0 and price_paid > 0:
                expected_total = unit_price * quantity
                # Only flag significant price variations (>10% difference)
                relative_diff = abs(expected_total - price_paid) / expected_total
                if relative_diff > 0.1:  # More than 10% difference
                    has_price_variations = True
                    item_name = item.get("name", item.get("raw_item_text", ""))
                    promotional_indicators.append(
                        f"Significant price variation: {item_name} (expected: {expected_total:.2f}, paid: {price_paid:.2f})"
                    )

        if is_promotional or has_bulk_items or has_price_variations:
            promotional_receipts += 1
            if promotional_indicators:
                store_name = receipt_data.get(
                    "store_name", receipt_data.get("_extracted_store_name", "Unknown")
                )
                promotional_examples.append(
                    {
                        "receipt_index": receipts.index(receipt),
                        "store": store_name,
                        "total": receipt_data.get("total_amount", 0),
                        "indicators": promotional_indicators[
                            :3
                        ],  # Keep top 3 indicators
                    }
                )

    return {
        "total_receipts": total_receipts,
        "promotional_receipts": promotional_receipts,
        "standard_receipts": total_receipts - promotional_receipts,
        "promotional_percentage": (
            (promotional_receipts / total_receipts) * 100 if total_receipts > 0 else 0
        ),
        "standard_percentage": (
            ((total_receipts - promotional_receipts) / total_receipts) * 100
            if total_receipts > 0
            else 0
        ),
        "examples": promotional_examples[:10],  # Keep first 10 examples
    }


def analyze_store_distribution(receipts: list) -> dict:
    """Analyze distribution of stores in the dataset."""
    store_counts = Counter()

    for receipt in receipts:
        if "receipt_data" in receipt:
            receipt_data = receipt["receipt_data"]
        else:
            receipt_data = receipt.get("receipt", {})

        store_name = receipt_data.get(
            "store_name", receipt_data.get("_extracted_store_name", "Unknown")
        )
        store_counts[store_name] += 1

    total_receipts = len(receipts)
    store_stats = {}

    for store, count in store_counts.most_common():
        percentage = (count / total_receipts) * 100
        store_stats[store] = {"count": count, "percentage": percentage}

    return {
        "total_receipts": total_receipts,
        "unique_stores": len(store_counts),
        "store_distribution": store_stats,
        "top_stores": dict(store_counts.most_common(5)),
    }


def analyze_receipt_complexity(receipts: list) -> dict:
    """Analyze receipt complexity in terms of items per receipt."""
    item_counts = []

    for receipt in receipts:
        if "receipt_data" in receipt:
            line_items = receipt["receipt_data"].get("line_items", [])
        else:
            line_items = receipt.get("line_items", [])
        item_counts.append(len(line_items))

    return {
        "total_receipts": len(receipts),
        "min_items": min(item_counts) if item_counts else 0,
        "max_items": max(item_counts) if item_counts else 0,
        "mean_items": np.mean(item_counts) if item_counts else 0,
        "median_items": np.median(item_counts) if item_counts else 0,
        "std_items": np.std(item_counts) if item_counts else 0,
        "item_distribution": {
            "q25": np.percentile(item_counts, 25) if item_counts else 0,
            "q75": np.percentile(item_counts, 75) if item_counts else 0,
        },
    }


def analyze_field_coverage(receipts: list) -> dict:
    """Analyze coverage of different fields in ground truth data."""
    field_coverage = defaultdict(lambda: {"present": 0, "total": 0})

    # Document-level fields (mapping old and new formats)
    doc_fields = [
        ("store_name", "_extracted_store_name"),
        "total_amount",
        "transaction_date",
        "transaction_time",
        ("currency", "currency_code"),
        "payment_method",
    ]

    # Line item fields (mapping old and new formats)
    line_fields = [
        ("name", "raw_item_text"),
        "quantity",
        "unit_price",
        ("total_price", "price_paid"),
        "tax_class",
    ]

    for receipt in receipts:
        if "receipt_data" in receipt:
            receipt_data = receipt["receipt_data"]
            line_items = receipt_data.get("line_items", [])
        else:
            receipt_data = receipt.get("receipt", {})
            line_items = receipt.get("line_items", [])

        # Check document-level field coverage
        for field in doc_fields:
            if isinstance(field, tuple):
                # Try both field names (new, old)
                primary_field, alt_field = field
                field_name = primary_field
                field_coverage[field_name]["total"] += 1
                value = receipt_data.get(primary_field) or receipt_data.get(alt_field)
                if value is not None and value != "":
                    field_coverage[field_name]["present"] += 1
            else:
                field_coverage[field]["total"] += 1
                if (
                    field in receipt_data
                    and receipt_data[field] is not None
                    and receipt_data[field] != ""
                ):
                    field_coverage[field]["present"] += 1

        # Check line item field coverage
        for item in line_items:
            for field in line_fields:
                if isinstance(field, tuple):
                    # Try both field names (new, old)
                    primary_field, alt_field = field
                    field_name = primary_field
                    field_coverage[field_name]["total"] += 1
                    value = item.get(primary_field) or item.get(alt_field)
                    if value is not None and value != "":
                        field_coverage[field_name]["present"] += 1
                else:
                    field_coverage[field]["total"] += 1
                    if field in item and item[field] is not None and item[field] != "":
                        field_coverage[field]["present"] += 1

    # Calculate percentages
    coverage_stats = {}
    for field, stats in field_coverage.items():
        coverage_percentage = (
            (stats["present"] / stats["total"]) * 100 if stats["total"] > 0 else 0
        )
        coverage_stats[field] = {
            "present": stats["present"],
            "total": stats["total"],
            "coverage_percentage": coverage_percentage,
        }

    return coverage_stats


def create_analysis_summary(results: dict, output_dir: str):
    """Create comprehensive analysis summary."""
    summary_data = []

    # Add composite items analysis
    composite = results["composite_analysis"]
    summary_data.append(
        {
            "Metric": "Total Line Items",
            "Value": composite["total_items"],
            "Percentage": 100.0,
            "Category": "Dataset Size",
        }
    )

    summary_data.append(
        {
            "Metric": "Standard Line Items",
            "Value": composite["standard_items"],
            "Percentage": composite["standard_percentage"],
            "Category": "Item Complexity",
        }
    )

    summary_data.append(
        {
            "Metric": "Composite Line Items (embedded quantity)",
            "Value": composite["composite_items"],
            "Percentage": composite["composite_percentage"],
            "Category": "Item Complexity",
        }
    )

    # Add promotional analysis
    promotional = results["promotional_analysis"]
    summary_data.append(
        {
            "Metric": "Total Receipts",
            "Value": promotional["total_receipts"],
            "Percentage": 100.0,
            "Category": "Dataset Size",
        }
    )

    summary_data.append(
        {
            "Metric": "Standard Receipts",
            "Value": promotional["standard_receipts"],
            "Percentage": promotional["standard_percentage"],
            "Category": "Receipt Type",
        }
    )

    summary_data.append(
        {
            "Metric": "Promotional Receipts",
            "Value": promotional["promotional_receipts"],
            "Percentage": promotional["promotional_percentage"],
            "Category": "Receipt Type",
        }
    )

    # Add complexity analysis
    complexity = results["complexity_analysis"]
    summary_data.append(
        {
            "Metric": "Average Items per Receipt",
            "Value": f"{complexity['mean_items']:.1f}",
            "Percentage": None,
            "Category": "Complexity",
        }
    )

    summary_data.append(
        {
            "Metric": "Receipt Item Range",
            "Value": f"{complexity['min_items']}-{complexity['max_items']}",
            "Percentage": None,
            "Category": "Complexity",
        }
    )

    # Save as CSV
    df = pd.DataFrame(summary_data)
    csv_path = os.path.join(output_dir, "ground_truth_analysis.csv")
    df.to_csv(csv_path, index=False)
    print(f"Analysis summary saved to: {csv_path}")

    return df


def main():
    """Main analysis function."""
    data_dir = "/home/lukas/development/hhn/ba"
    output_dir = "/home/lukas/development/hhn/ba/results"

    receipts = load_ground_truth_data(data_dir)

    if not receipts:
        print("No ground truth data found!")
        return

    # Collect all line items for analysis
    all_line_items = []
    for receipt in receipts:
        if "receipt_data" in receipt:
            all_line_items.extend(receipt["receipt_data"].get("line_items", []))
        else:
            all_line_items.extend(receipt.get("line_items", []))

    # Perform all analyses
    results = {}

    results["composite_analysis"] = analyze_composite_items(all_line_items)

    results["promotional_analysis"] = analyze_promotional_receipts(receipts)

    results["store_analysis"] = analyze_store_distribution(receipts)

    results["complexity_analysis"] = analyze_receipt_complexity(receipts)

    results["field_coverage"] = analyze_field_coverage(receipts)

    summary_df = create_analysis_summary(results, output_dir)

    # Save detailed results
    detailed_results_path = os.path.join(
        output_dir, "ground_truth_detailed_analysis.json"
    )
    with open(detailed_results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Verify field coverage analysis for Table 5.1 in the results chapter.
This script analyzes the ground truth data to calculate exact field coverage percentages
for reproducibility and verification purposes.
"""

import json
import pandas as pd
from pathlib import Path


def analyze_field_coverage(data_dir: str) -> dict:
    """Analyze field coverage in ground truth data."""

    # Load all ground truth files
    ground_truth_files = [
        Path(data_dir)
        / "ground-truth-webapp/results/output/batch_processed_receipts_0-100_benchmark.json",
        Path(data_dir)
        / "ground-truth-webapp/results/output/batch_processed_receipts_100-200_benchmark.json",
        Path(data_dir)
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

    # Document-level field analysis
    total_receipts = len(all_receipts)
    doc_fields = {
        "store_name": 0,
        "total_amount": 0,
        "currency": 0,
        "transaction_date": 0,
        "transaction_time": 0,
        "payment_method": 0,
        "subtotal": 0,
        "tax_amount": 0,
    }

    # Line-item field analysis
    total_items = 0
    line_fields = {
        "name": 0,
        "quantity": 0,
        "unit_price": 0,
        "total_price": 0,
        "tax_class": 0,
    }

    # Process each receipt
    for receipt in all_receipts:
        receipt_data = receipt["receipt_data"]

        # Document-level fields
        for field in doc_fields:
            value = receipt_data.get(field)
            if value is not None and value != "":
                doc_fields[field] += 1

        # Line-item fields
        line_items = receipt_data.get("line_items", [])
        for item in line_items:
            total_items += 1

            for field in line_fields:
                value = item.get(field)
                if value is not None and value != "":
                    line_fields[field] += 1

    # Calculate percentages
    doc_coverage = {}
    for field, count in doc_fields.items():
        doc_coverage[field] = {
            "count": count,
            "total": total_receipts,
            "percentage": (count / total_receipts) * 100 if total_receipts > 0 else 0,
        }

    line_coverage = {}
    for field, count in line_fields.items():
        line_coverage[field] = {
            "count": count,
            "total": total_items,
            "percentage": (count / total_items) * 100 if total_items > 0 else 0,
        }

    return {
        "total_receipts": total_receipts,
        "total_line_items": total_items,
        "document_fields": doc_coverage,
        "line_item_fields": line_coverage,
    }


def create_table_5_1_verification(results: dict) -> str:
    """Create verification output for Table 5.1 categories."""

    doc_fields = results["document_fields"]
    line_fields = results["line_item_fields"]

    # Calculate category coverages based on actual data
    # Note: Subtotals are calculable from quantity × unit_price for items with both fields
    calculable_subtotals = min(
        line_fields["quantity"]["percentage"], line_fields["unit_price"]["percentage"]
    )

    categories = {
        "Primary Fields (store name, total amount, currency)": [
            doc_fields["store_name"]["percentage"],
            doc_fields["total_amount"]["percentage"],
            doc_fields["currency"]["percentage"],
        ],
        "Line-item Core Fields (names, quantities, unit prices)": [
            line_fields["name"]["percentage"],
            line_fields["quantity"]["percentage"],
            line_fields["unit_price"]["percentage"],
        ],
        "Line-item Subtotals (calculable from quantity × price)": [
            calculable_subtotals
        ],
    }

    output = []
    output.append("=" * 60)
    output.append("TABLE 5.1 FIELD COVERAGE VERIFICATION")
    output.append("=" * 60)
    output.append("")

    for category, percentages in categories.items():
        # For categories with multiple fields, show the range or average
        if len(percentages) == 1:
            coverage = percentages[0]
            output.append(f"{category}: {coverage:.1f}%")
        else:
            min_cov = min(percentages)
            max_cov = max(percentages)
            if min_cov == max_cov:
                output.append(f"{category}: {min_cov:.1f}%")
            else:
                output.append(f"{category}: {min_cov:.1f}%-{max_cov:.1f}% (range)")
                # Show individual field details
                for i, pct in enumerate(percentages):
                    output.append(f"  - Field {i+1}: {pct:.1f}%")

    output.append("")
    output.append("DETAILED BREAKDOWN:")
    output.append("-" * 30)

    output.append(f"\nDocument-level fields (n={results['total_receipts']} receipts):")
    for field, data in doc_fields.items():
        output.append(
            f"  {field}: {data['count']}/{data['total']} ({data['percentage']:.1f}%)"
        )

    output.append(f"\nLine-item fields (n={results['total_line_items']} items):")
    for field, data in line_fields.items():
        output.append(
            f"  {field}: {data['count']}/{data['total']} ({data['percentage']:.1f}%)"
        )

    return "\n".join(output)


def save_results(results: dict, output_dir: str):
    """Save detailed results for future reference."""

    # Create summary DataFrame for Table 5.1 categories
    table_data = []

    doc_fields = results["document_fields"]
    line_fields = results["line_item_fields"]

    # Calculate the exact values shown in Table 5.1
    primary_fields = min(
        [
            doc_fields["store_name"]["percentage"],
            doc_fields["total_amount"]["percentage"],
            doc_fields["currency"]["percentage"],
        ]
    )

    core_line_fields = min(
        [
            line_fields["name"]["percentage"],
            line_fields["quantity"]["percentage"],
            line_fields["unit_price"]["percentage"],
        ]
    )

    subtotals = line_fields["total_price"]["percentage"]

    metadata = max(
        [
            doc_fields["transaction_date"]["percentage"],
            doc_fields["transaction_time"]["percentage"],
            doc_fields["payment_method"]["percentage"],
        ]
    )

    tax_info = max(
        [line_fields["tax_class"]["percentage"], doc_fields["tax_amount"]["percentage"]]
    )

    table_data.extend(
        [
            {
                "Field_Category": "Primary Fields (store name, total amount, currency)",
                "Coverage_Percentage": primary_fields,
                "Coverage_Display": f"{primary_fields:.0f}%",
            },
            {
                "Field_Category": "Line-item Core Fields (names, quantities, unit prices)",
                "Coverage_Percentage": core_line_fields,
                "Coverage_Display": f"{core_line_fields:.0f}%",
            },
            {
                "Field_Category": "Line-item Subtotals",
                "Coverage_Percentage": subtotals,
                "Coverage_Display": f"{subtotals:.0f}%",
            },
            {
                "Field_Category": "Transaction Metadata (date, time, payment method)",
                "Coverage_Percentage": metadata,
                "Coverage_Display": f"{metadata:.0f}%",
            },
            {
                "Field_Category": "Tax Information (classifications, amounts)",
                "Coverage_Percentage": tax_info,
                "Coverage_Display": f"{tax_info:.0f}%",
            },
        ]
    )

    df_table = pd.DataFrame(table_data)
    table_path = Path(output_dir) / "table_5_1_field_coverage.csv"
    df_table.to_csv(table_path, index=False)

    # Save detailed field analysis
    detailed_data = []

    for field, data in doc_fields.items():
        detailed_data.append(
            {
                "Field_Type": "Document",
                "Field_Name": field,
                "Present_Count": data["count"],
                "Total_Count": data["total"],
                "Coverage_Percentage": data["percentage"],
            }
        )

    for field, data in line_fields.items():
        detailed_data.append(
            {
                "Field_Type": "Line Item",
                "Field_Name": field,
                "Present_Count": data["count"],
                "Total_Count": data["total"],
                "Coverage_Percentage": data["percentage"],
            }
        )

    df_detailed = pd.DataFrame(detailed_data)
    detailed_path = Path(output_dir) / "detailed_field_coverage.csv"
    df_detailed.to_csv(detailed_path, index=False)

    # Save complete results as JSON
    json_path = Path(output_dir) / "field_coverage_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return table_path, detailed_path, json_path


def main():
    data_dir = "/home/lukas/development/hhn/ba"
    output_dir = "/home/lukas/development/hhn/ba/results"

    results = analyze_field_coverage(data_dir)

    verification_output = create_table_5_1_verification(results)

    table_path, detailed_path, json_path = save_results(results, output_dir)


if __name__ == "__main__":
    main()

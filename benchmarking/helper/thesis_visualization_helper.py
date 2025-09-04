"""
Advanced thesis visualization helper for OCR benchmarking.

This module provides sophisticated visualizations specifically designed for the bachelor thesis,
focusing on real benchmark data from implemented processors:
- Google Document AI
- OpenAI Vision (standard and downscaled)
- OpenAI Enhanced
- OpenAI Simple
- OpenAI Chunked

The visualizations are designed to provide academic-level analysis while remaining practical
for startup decision-making.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging
import json
from datetime import datetime
from collections import Counter, defaultdict
from scipy import stats
from config_manager import get_logger


logger = get_logger(__name__)

# Set consistent style for thesis-quality plots
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")


def analyze_accuracy_vs_complexity(
    comparison_results: Dict[str, Any],
    all_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Path:
    """
    Deep analysis of how accuracy varies with receipt complexity.

    Provides insights into:
    - Performance degradation patterns
    - Processor-specific complexity handling
    - Optimal complexity ranges
    - Scaling characteristics
    """
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle(
        "Comprehensive Accuracy vs Receipt Complexity Analysis",
        fontsize=16,
        fontweight="bold",
    )

    # Collect detailed complexity data
    complexity_data = []

    for processor_id, comp_data in comparison_results.items():
        processor_name = comp_data["processor_name"]

        for comparison in comp_data.get("comparisons", []):
            # Get line item count as complexity metric
            line_item_metrics = comparison.get("line_item_comparisons", {})
            gt_item_count = line_item_metrics.get("total_possible_matches", 0)
            matched_items = line_item_metrics.get("matched_items", 0)
            item_accuracy = line_item_metrics.get("total_accuracy", 0) * 100

            # Get field accuracies
            field_comps = comparison.get("field_comparisons", {})
            field_accuracy = sum(
                1
                for f in field_comps.values()
                if f.get("counted_in_scoring", True)
                and (f.get("exact_match", False) or f.get("fuzzy_match", False))
            )
            total_fields = sum(
                1 for f in field_comps.values() if f.get("counted_in_scoring", True)
            )
            field_acc_pct = (
                field_accuracy / total_fields * 100 if total_fields > 0 else 0
            )

            # Get overall accuracy
            overall_accuracy = comparison.get("overall_accuracy", 0)

            # Get processing time from all_results
            image_name = comparison.get("image_name", "")
            processing_time = None
            cost = 0
            if processor_id in all_results:
                for result in all_results[processor_id].get("results", []):
                    if result.get("image_name") == image_name:
                        processing_time = result.get("processing_time_ms", 0)
                        cost = result.get("cost", 0)
                        break

            complexity_data.append(
                {
                    "processor": processor_name,
                    "processor_type": (
                        "Cloud API" if "Google" in processor_name else "LLM-based"
                    ),
                    "item_count": gt_item_count,
                    "accuracy": overall_accuracy * 100,
                    "field_accuracy": field_acc_pct,
                    "item_accuracy": item_accuracy,
                    "matched_items": matched_items,
                    "processing_time_ms": processing_time or 0,
                    "cost": cost,
                    "image": image_name,
                }
            )

    df_complexity = pd.DataFrame(complexity_data)

    if df_complexity.empty:
        logger.warning("No complexity data available for analysis")
        return None

    # 1. Overall accuracy vs complexity with trend lines
    ax1 = axes[0, 0]
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        ax1.scatter(
            proc_data["item_count"],
            proc_data["accuracy"],
            label=processor,
            alpha=0.6,
            s=50,
        )

        # Add polynomial trend line if enough data
        if len(proc_data) > 3:
            z = np.polyfit(proc_data["item_count"], proc_data["accuracy"], 2)
            p = np.poly1d(z)
            x_trend = np.linspace(
                proc_data["item_count"].min(), proc_data["item_count"].max(), 100
            )
            ax1.plot(x_trend, p(x_trend), "--", alpha=0.5)

    ax1.set_xlabel("Number of Line Items")
    ax1.set_ylabel("Overall Accuracy (%)")
    ax1.set_title("Overall Accuracy vs Receipt Length")
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax1.grid(True, alpha=0.3)

    # 2. Field accuracy vs complexity
    ax2 = axes[0, 1]
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        ax2.scatter(
            proc_data["item_count"],
            proc_data["field_accuracy"],
            label=processor,
            alpha=0.6,
            s=50,
        )

    ax2.set_xlabel("Number of Line Items")
    ax2.set_ylabel("Field Accuracy (%)")
    ax2.set_title("Field Extraction Accuracy vs Complexity")
    ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax2.grid(True, alpha=0.3)

    # 3. Line item accuracy vs complexity
    ax3 = axes[0, 2]
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        ax3.scatter(
            proc_data["item_count"],
            proc_data["item_accuracy"],
            label=processor,
            alpha=0.6,
            s=50,
        )

        # Add trend line
        if len(proc_data) > 3:
            z = np.polyfit(proc_data["item_count"], proc_data["item_accuracy"], 1)
            p = np.poly1d(z)
            x_trend = np.linspace(
                proc_data["item_count"].min(), proc_data["item_count"].max(), 100
            )
            ax3.plot(x_trend, p(x_trend), "--", alpha=0.5)

    ax3.set_xlabel("Number of Line Items")
    ax3.set_ylabel("Line Item Accuracy (%)")
    ax3.set_title("Line Item Extraction vs Complexity")
    ax3.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax3.grid(True, alpha=0.3)

    # 4. Binned accuracy analysis
    ax4 = axes[1, 0]
    bins = [0, 5, 10, 15, 20, 25, 100]
    bin_labels = ["1-5", "6-10", "11-15", "16-20", "21-25", "26+"]
    df_complexity["complexity_bin"] = pd.cut(
        df_complexity["item_count"], bins=bins, labels=bin_labels
    )

    # Calculate mean accuracy per bin per processor
    binned_accuracy = (
        df_complexity.groupby(["processor", "complexity_bin"])["accuracy"]
        .agg(["mean", "std"])
        .unstack()
    )
    binned_accuracy["mean"].plot(kind="bar", ax=ax4, yerr=binned_accuracy["std"])
    ax4.set_xlabel("Receipt Complexity (Line Items)")
    ax4.set_ylabel("Average Accuracy (%)")
    ax4.set_title("Binned Accuracy Analysis with Error Bars")
    ax4.legend(title="Complexity Bin", bbox_to_anchor=(1.05, 1), fontsize=7)
    ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45, ha="right")

    # 5. Processing time scaling
    ax5 = axes[1, 1]
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        if proc_data["processing_time_ms"].sum() > 0:
            ax5.scatter(
                proc_data["item_count"],
                proc_data["processing_time_ms"],
                label=processor,
                alpha=0.6,
                s=50,
            )

            # Add logarithmic trend line
            if len(proc_data) > 3 and proc_data["processing_time_ms"].min() > 0:
                x = proc_data["item_count"].values
                y = np.log(proc_data["processing_time_ms"].values + 1)
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                x_trend = np.linspace(x.min(), x.max(), 100)
                ax5.plot(x_trend, np.exp(p(x_trend)) - 1, "--", alpha=0.5)

    ax5.set_xlabel("Number of Line Items")
    ax5.set_ylabel("Processing Time (ms)")
    ax5.set_title("Processing Time Scaling Analysis")
    ax5.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax5.grid(True, alpha=0.3)

    # 6. Efficiency metric (accuracy per second)
    ax6 = axes[1, 2]
    df_complexity["efficiency"] = df_complexity.apply(
        lambda row: (
            row["accuracy"] / (row["processing_time_ms"] / 1000)
            if row["processing_time_ms"] > 0
            else 0
        ),
        axis=1,
    )

    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        ax6.scatter(
            proc_data["item_count"],
            proc_data["efficiency"],
            label=processor,
            alpha=0.6,
            s=50,
        )

    ax6.set_xlabel("Number of Line Items")
    ax6.set_ylabel("Efficiency (Accuracy % per Second)")
    ax6.set_title("Processing Efficiency vs Complexity")
    ax6.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax6.grid(True, alpha=0.3)

    # 7. Accuracy degradation rate
    ax7 = axes[2, 0]
    degradation_rates = []
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        if len(proc_data) > 3:
            # Calculate slope of accuracy vs complexity
            slope, intercept = np.polyfit(
                proc_data["item_count"], proc_data["accuracy"], 1
            )
            degradation_rates.append(
                {
                    "processor": processor,
                    "degradation_rate": -slope,  # Negative slope = degradation
                    "baseline_accuracy": intercept,
                }
            )

    if degradation_rates:
        df_deg = pd.DataFrame(degradation_rates)
        bars = ax7.bar(
            df_deg["processor"],
            df_deg["degradation_rate"],
            color=["red" if r > 0 else "green" for r in df_deg["degradation_rate"]],
            alpha=0.7,
        )
        ax7.set_ylabel("Accuracy Degradation Rate (% per item)")
        ax7.set_title("Performance Degradation Analysis")
        ax7.set_xticklabels(df_deg["processor"], rotation=45, ha="right")
        ax7.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

        # Add value labels
        for bar, rate in zip(bars, df_deg["degradation_rate"]):
            height = bar.get_height()
            ax7.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{rate:.2f}",
                ha="center",
                va="bottom" if rate > 0 else "top",
                fontsize=8,
            )

    # 8. Complexity distribution per processor
    ax8 = axes[2, 1]
    complexity_by_proc = []
    for processor in df_complexity["processor"].unique():
        proc_data = df_complexity[df_complexity["processor"] == processor]
        complexity_by_proc.append(proc_data["item_count"].values)

    bp = ax8.boxplot(
        complexity_by_proc,
        labels=df_complexity["processor"].unique(),
        patch_artist=True,
    )
    ax8.set_ylabel("Receipt Complexity (Line Items)")
    ax8.set_title("Complexity Distribution Handled by Each Processor")
    ax8.set_xticklabels(ax8.get_xticklabels(), rotation=45, ha="right")
    ax8.grid(True, alpha=0.3, axis="y")

    # Color the boxes
    colors = plt.cm.Set3(np.linspace(0, 1, len(bp["boxes"])))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)

    # 9. Success rate by complexity bins
    ax9 = axes[2, 2]
    success_by_complexity = (
        df_complexity.groupby(["processor", "complexity_bin"])
        .size()
        .unstack(fill_value=0)
    )
    success_by_complexity.plot(kind="bar", stacked=True, ax=ax9)
    ax9.set_xlabel("Processor")
    ax9.set_ylabel("Number of Receipts Processed")
    ax9.set_title("Receipt Distribution Across Complexity Bins")
    ax9.legend(title="Complexity", bbox_to_anchor=(1.05, 1), fontsize=7)
    ax9.set_xticklabels(ax9.get_xticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    # Save the figure
    output_file = Path(results_dir) / "accuracy_vs_complexity_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Accuracy vs complexity analysis saved to: {output_file}")

    plt.show()
    return output_file


def analyze_ground_truth_data_quality(
    comparison_results: Dict[str, Any],
    all_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Path:
    """
    Comprehensive analysis of ground truth data characteristics and quality.

    Provides deep insights into:
    - Data distribution and patterns
    - Field completeness and quality
    - Store and product characteristics
    - Temporal and financial patterns
    """
    fig, axes = plt.subplots(4, 3, figsize=(20, 20))
    fig.suptitle(
        "Comprehensive Ground Truth Data Analysis", fontsize=16, fontweight="bold"
    )

    # Collect extensive ground truth statistics
    gt_stats = defaultdict(list)
    receipt_details = []

    # Extract ground truth data from comparisons (only once)
    for processor_id, comp_data in comparison_results.items():
        for comparison in comp_data.get("comparisons", []):
            # Get ground truth data
            image_name = comparison.get("image_name", "")

            # Line item details
            line_metrics = comparison.get("line_item_comparisons", {})
            item_count = line_metrics.get("total_possible_matches", 0)

            # Field details
            field_comps = comparison.get("field_comparisons", {})

            receipt_detail = {
                "image": image_name,
                "item_count": item_count,
                "fields": {},
            }

            # Extract all field values
            for field_name, field_data in field_comps.items():
                gt_value = field_data.get("gt_value")
                receipt_detail["fields"][field_name] = gt_value

                if gt_value not in [None, "", "None"]:
                    gt_stats[field_name].append(gt_value)

            receipt_details.append(receipt_detail)

        # Only process first processor to avoid duplicates
        break

    # 1. Receipt complexity distribution with statistics
    ax1 = axes[0, 0]
    complexities = [r["item_count"] for r in receipt_details]
    if complexities:
        ax1.hist(complexities, bins=20, color="steelblue", alpha=0.7, edgecolor="black")
        ax1.axvline(
            np.mean(complexities),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(complexities):.1f}",
        )
        ax1.axvline(
            np.median(complexities),
            color="green",
            linestyle="--",
            label=f"Median: {np.median(complexities):.1f}",
        )
        ax1.set_xlabel("Number of Line Items")
        ax1.set_ylabel("Frequency")
        ax1.set_title(f"Receipt Complexity Distribution (n={len(complexities)})")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Add text box with statistics
        stats_text = f"Min: {min(complexities)}\nMax: {max(complexities)}\nStd: {np.std(complexities):.1f}"
        ax1.text(
            0.98,
            0.98,
            stats_text,
            transform=ax1.transAxes,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            verticalalignment="top",
            horizontalalignment="right",
        )

    # 2. Field completeness heatmap
    ax2 = axes[0, 1]
    field_presence = {}
    important_fields = [
        "store_logo",
        "receipt_total",
        "currency",
        "store_street",
        "store_city",
        "store_zip_code",
        "receipt_date",
        "receipt_time",
    ]

    for field in important_fields:
        field_presence[field] = sum(
            1
            for r in receipt_details
            if r["fields"].get(field) not in [None, "", "None"]
        )

    if field_presence and receipt_details:
        presence_pct = {
            k: v / len(receipt_details) * 100 for k, v in field_presence.items()
        }
        bars = ax2.bar(
            presence_pct.keys(),
            presence_pct.values(),
            color=plt.cm.RdYlGn([v / 100 for v in presence_pct.values()]),
            alpha=0.7,
        )
        ax2.set_ylabel("Presence (%)")
        ax2.set_title("Field Completeness in Ground Truth")
        ax2.set_xticklabels(presence_pct.keys(), rotation=45, ha="right")
        ax2.axhline(y=80, color="green", linestyle="--", alpha=0.5, label="Good (80%)")
        ax2.axhline(y=50, color="orange", linestyle="--", alpha=0.5, label="Fair (50%)")
        ax2.legend()

        # Add value labels
        for bar, pct in zip(bars, presence_pct.values()):
            height = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # 3. Store distribution
    ax3 = axes[0, 2]
    if "store_logo" in gt_stats and gt_stats["store_logo"]:
        store_counts = Counter(gt_stats["store_logo"])
        top_stores = dict(store_counts.most_common(15))

        bars = ax3.barh(
            list(top_stores.keys())[::-1],
            list(top_stores.values())[::-1],
            color="coral",
            alpha=0.7,
        )
        ax3.set_xlabel("Number of Receipts")
        ax3.set_title(f"Top 15 Stores (Total unique: {len(store_counts)})")

        # Add value labels
        for bar, count in zip(bars, list(top_stores.values())[::-1]):
            width = bar.get_width()
            ax3.text(
                width,
                bar.get_y() + bar.get_height() / 2.0,
                f"{count}",
                ha="left",
                va="center",
                fontsize=8,
            )

    # 4. Receipt total distribution
    ax4 = axes[1, 0]
    if "receipt_total" in gt_stats:
        totals = []
        for val in gt_stats["receipt_total"]:
            try:
                totals.append(float(str(val).replace(",", ".")))
            except:
                pass

        if totals:
            ax4.hist(totals, bins=30, color="gold", alpha=0.7, edgecolor="black")
            ax4.axvline(
                np.median(totals),
                color="red",
                linestyle="--",
                label=f"Median: €{np.median(totals):.2f}",
            )
            ax4.axvline(
                np.mean(totals),
                color="blue",
                linestyle="--",
                label=f"Mean: €{np.mean(totals):.2f}",
            )
            ax4.set_xlabel("Receipt Total (€)")
            ax4.set_ylabel("Frequency")
            ax4.set_title(f"Receipt Total Distribution (n={len(totals)})")
            ax4.legend()
            ax4.grid(True, alpha=0.3)

            # Add percentile markers
            percentiles = [25, 75]
            for p in percentiles:
                val = np.percentile(totals, p)
                ax4.axvline(
                    val,
                    color="gray",
                    linestyle=":",
                    alpha=0.5,
                    label=f"P{p}: €{val:.2f}",
                )

    # 5. Currency distribution
    ax5 = axes[1, 1]
    if "currency" in gt_stats and gt_stats["currency"]:
        currency_counts = Counter(gt_stats["currency"])
        if currency_counts:
            wedges, texts, autotexts = ax5.pie(
                currency_counts.values(),
                labels=currency_counts.keys(),
                autopct="%1.1f%%",
                startangle=90,
            )
            ax5.set_title("Currency Distribution")

    # 6. Address completeness analysis
    ax6 = axes[1, 2]
    address_completeness = []
    for receipt in receipt_details:
        address_fields = ["store_street", "store_city", "store_zip_code"]
        complete = sum(
            1
            for f in address_fields
            if receipt["fields"].get(f) not in [None, "", "None"]
        )
        address_completeness.append(complete)

    if address_completeness:
        completeness_counts = Counter(address_completeness)
        labels = ["No Address", "1 Field", "2 Fields", "Complete"]
        sizes = [completeness_counts.get(i, 0) for i in range(4)]
        colors = ["red", "orange", "yellow", "green"]

        wedges, texts, autotexts = ax6.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct=lambda p: f"{p:.1f}%\n({int(p*sum(sizes)/100)})",
            startangle=90,
        )
        ax6.set_title("Address Completeness Distribution")

    # 7. Temporal data presence
    ax7 = axes[2, 0]
    temporal_completeness = []
    for receipt in receipt_details:
        has_date = receipt["fields"].get("receipt_date") not in [None, "", "None"]
        has_time = receipt["fields"].get("receipt_time") not in [None, "", "None"]

        if has_date and has_time:
            temporal_completeness.append("Both")
        elif has_date:
            temporal_completeness.append("Date Only")
        elif has_time:
            temporal_completeness.append("Time Only")
        else:
            temporal_completeness.append("Neither")

    if temporal_completeness:
        temp_counts = Counter(temporal_completeness)
        bars = ax7.bar(
            temp_counts.keys(),
            temp_counts.values(),
            color=["green", "yellow", "orange", "red"],
            alpha=0.7,
        )
        ax7.set_ylabel("Number of Receipts")
        ax7.set_title("Temporal Data Completeness")

        # Add value labels and percentages
        for bar, (label, count) in zip(bars, temp_counts.items()):
            height = bar.get_height()
            pct = count / len(temporal_completeness) * 100
            ax7.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # 8. Receipt complexity vs total amount correlation
    ax8 = axes[2, 1]
    complexity_totals = []
    for receipt in receipt_details:
        if receipt["fields"].get("receipt_total"):
            try:
                total = float(str(receipt["fields"]["receipt_total"]).replace(",", "."))
                complexity_totals.append((receipt["item_count"], total))
            except:
                pass

    if complexity_totals:
        x, y = zip(*complexity_totals)
        ax8.scatter(x, y, alpha=0.5, s=30, color="blue")

        # Add trend line
        z = np.polyfit(x, y, 1)
        p = np.poly1d(z)
        ax8.plot(
            sorted(x),
            p(sorted(x)),
            "r--",
            alpha=0.8,
            label=f"Trend: €{z[0]:.2f} per item",
        )

        # Calculate correlation
        correlation = np.corrcoef(x, y)[0, 1]
        ax8.set_xlabel("Number of Line Items")
        ax8.set_ylabel("Receipt Total (€)")
        ax8.set_title(f"Complexity vs Total Correlation (r={correlation:.3f})")
        ax8.legend()
        ax8.grid(True, alpha=0.3)

    # 9. Field value length distribution
    ax9 = axes[2, 2]
    field_lengths = defaultdict(list)
    for field in ["store_logo", "store_street", "store_city"]:
        if field in gt_stats:
            for val in gt_stats[field]:
                if val not in [None, "", "None"]:
                    field_lengths[field].append(len(str(val)))

    if field_lengths:
        bp = ax9.boxplot(
            [field_lengths[f] for f in field_lengths.keys()],
            labels=field_lengths.keys(),
            patch_artist=True,
        )
        ax9.set_ylabel("Character Length")
        ax9.set_title("Field Value Length Distribution")
        ax9.grid(True, alpha=0.3, axis="y")

        # Color the boxes
        colors = ["lightblue", "lightgreen", "lightcoral"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)

    # 10. Data quality score distribution
    ax10 = axes[3, 0]
    quality_scores = []
    for receipt in receipt_details:
        score = 0
        max_score = 0

        # Check important fields
        important_fields_weighted = {
            "store_logo": 2,
            "receipt_total": 3,
            "currency": 1,
            "store_street": 1,
            "store_city": 1,
            "store_zip_code": 1,
            "receipt_date": 2,
            "receipt_time": 1,
        }

        for field, weight in important_fields_weighted.items():
            max_score += weight
            if receipt["fields"].get(field) not in [None, "", "None"]:
                score += weight

        # Add line item complexity bonus
        if receipt["item_count"] > 0:
            score += min(receipt["item_count"] / 10, 2)  # Max 2 points for complexity
            max_score += 2

        quality_scores.append((score / max_score) * 100 if max_score > 0 else 0)

    if quality_scores:
        ax10.hist(quality_scores, bins=20, color="purple", alpha=0.7, edgecolor="black")
        ax10.axvline(
            np.mean(quality_scores),
            color="red",
            linestyle="--",
            label=f"Mean: {np.mean(quality_scores):.1f}%",
        )
        ax10.set_xlabel("Quality Score (%)")
        ax10.set_ylabel("Number of Receipts")
        ax10.set_title("Ground Truth Data Quality Score Distribution")
        ax10.legend()
        ax10.grid(True, alpha=0.3)

    # 11. Missing fields analysis
    ax11 = axes[3, 1]
    missing_counts = defaultdict(int)
    for receipt in receipt_details:
        for field in important_fields:
            if receipt["fields"].get(field) in [None, "", "None"]:
                missing_counts[field] += 1

    if missing_counts and receipt_details:
        missing_pct = {
            k: v / len(receipt_details) * 100 for k, v in missing_counts.items()
        }
        bars = ax11.bar(
            missing_pct.keys(), missing_pct.values(), color="red", alpha=0.7
        )
        ax11.set_ylabel("Missing (%)")
        ax11.set_title("Missing Field Analysis")
        ax11.set_xticklabels(missing_pct.keys(), rotation=45, ha="right")

        # Add value labels
        for bar, pct in zip(bars, missing_pct.values()):
            height = bar.get_height()
            ax11.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{pct:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # 12. Summary statistics
    ax12 = axes[3, 2]
    ax12.axis("off")

    summary_stats = [
        ["Metric", "Value"],
        ["Total Receipts", str(len(receipt_details))],
        ["Avg Line Items", f"{np.mean(complexities):.1f}" if complexities else "N/A"],
        [
            "Avg Total (€)",
            f"{np.mean(totals):.2f}" if "totals" in locals() and totals else "N/A",
        ],
        ["Unique Stores", str(len(Counter(gt_stats.get("store_logo", []))))],
        [
            "Avg Quality Score",
            f"{np.mean(quality_scores):.1f}%" if quality_scores else "N/A",
        ],
        [
            "Complete Addresses",
            (
                f"{(address_completeness.count(3)/len(address_completeness)*100):.1f}%"
                if address_completeness
                else "N/A"
            ),
        ],
    ]

    table = ax12.table(cellText=summary_stats, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)

    # Style the table
    for i in range(len(summary_stats)):
        if i == 0:
            for j in range(2):
                table[(i, j)].set_facecolor("#40466e")
                table[(i, j)].set_text_props(weight="bold", color="white")
        else:
            for j in range(2):
                table[(i, j)].set_facecolor("#f0f0f0" if i % 2 == 0 else "white")

    ax12.set_title("Summary Statistics", fontweight="bold")

    plt.tight_layout()

    # Save the figure
    output_file = Path(results_dir) / "ground_truth_data_quality_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Ground truth data quality analysis saved to: {output_file}")

    plt.show()
    return output_file


def analyze_processing_performance_detailed(
    all_results: Dict[str, Any],
    comparison_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Path:
    """
    Comprehensive processing performance analysis.

    Deep insights into:
    - Performance consistency and reliability
    - Error patterns and failure modes
    - Processing time characteristics
    - Resource utilization patterns
    """
    fig, axes = plt.subplots(3, 3, figsize=(20, 18))
    fig.suptitle(
        "Comprehensive Processing Performance Analysis", fontsize=16, fontweight="bold"
    )

    # Collect detailed performance data
    performance_data = []
    error_details = []

    for processor_id, processor_data in all_results.items():
        processor_name = processor_data["processor_name"]

        # Get all results
        all_res = processor_data["results"]
        successful = [r for r in all_res if r.get("success", False)]
        failed = [r for r in all_res if not r.get("success", False)]

        # Processing times
        success_times = [
            r.get("processing_time_ms") or 0
            for r in successful
            if (r.get("processing_time_ms") or 0) > 0
        ]

        # Costs
        costs = [r.get("cost") or 0 for r in successful if (r.get("cost") or 0) > 0]

        # Get accuracy if available
        accuracy = 0
        if processor_id in comparison_results:
            accuracy = comparison_results[processor_id].get("avg_accuracy", 0) * 100

        # Collect error details
        for failed_result in failed:
            error_details.append(
                {
                    "processor": processor_name,
                    "image": failed_result.get("image_name", "unknown"),
                    "error": failed_result.get("error", "unknown error"),
                }
            )

        performance_data.append(
            {
                "processor": processor_name,
                "processor_type": (
                    "Cloud API" if "Google" in processor_name else "LLM-based"
                ),
                "success_rate": len(successful) / len(all_res) * 100 if all_res else 0,
                "failure_rate": len(failed) / len(all_res) * 100 if all_res else 0,
                "avg_time": np.mean(success_times) if success_times else 0,
                "median_time": np.median(success_times) if success_times else 0,
                "std_time": np.std(success_times) if success_times else 0,
                "min_time": min(success_times) if success_times else 0,
                "max_time": max(success_times) if success_times else 0,
                "p95_time": np.percentile(success_times, 95) if success_times else 0,
                "accuracy": accuracy,
                "success_times": success_times,
                "total_processed": len(all_res),
                "successful_processed": len(successful),
                "avg_cost": np.mean(costs) if costs else 0,
                "total_cost": sum(costs) if costs else 0,
            }
        )

    df_perf = pd.DataFrame(performance_data)

    # 1. Processing time distribution (violin plot with outliers)
    ax1 = axes[0, 0]
    time_data = []
    labels = []
    for _, proc in df_perf.iterrows():
        if proc["success_times"]:
            time_data.append(proc["success_times"])
            labels.append(proc["processor"])

    if time_data:
        parts = ax1.violinplot(
            time_data, showmeans=True, showmedians=True, showextrema=True
        )
        ax1.set_xticks(range(1, len(labels) + 1))
        ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax1.set_ylabel("Processing Time (ms)")
        ax1.set_title("Processing Time Distribution with Quartiles")
        ax1.grid(True, alpha=0.3, axis="y")

        # Add percentile lines
        for i, times in enumerate(time_data):
            p95 = np.percentile(times, 95)
            ax1.hlines(p95, i + 0.8, i + 1.2, colors="red", linestyles="--", alpha=0.5)

    # 2. Success/Failure rate comparison
    ax2 = axes[0, 1]
    x = np.arange(len(df_perf))
    width = 0.35

    bars1 = ax2.bar(
        x - width / 2,
        df_perf["success_rate"],
        width,
        label="Success",
        color="green",
        alpha=0.7,
    )
    bars2 = ax2.bar(
        x + width / 2,
        df_perf["failure_rate"],
        width,
        label="Failure",
        color="red",
        alpha=0.7,
    )

    ax2.set_ylabel("Rate (%)")
    ax2.set_title("Success vs Failure Rates")
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_perf["processor"], rotation=45, ha="right", fontsize=8)
    ax2.legend()
    ax2.set_ylim(0, 105)

    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height,
                    f"{height:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

    # 3. Processing time consistency (coefficient of variation)
    ax3 = axes[0, 2]
    cv_data = []
    for _, proc in df_perf.iterrows():
        if proc["avg_time"] > 0 and proc["std_time"] > 0:
            cv = (proc["std_time"] / proc["avg_time"]) * 100
            cv_data.append(
                {
                    "processor": proc["processor"],
                    "cv": cv,
                    "consistency": (
                        "High" if cv < 30 else "Medium" if cv < 60 else "Low"
                    ),
                }
            )

    if cv_data:
        df_cv = pd.DataFrame(cv_data)
        colors = [
            "green" if c == "High" else "orange" if c == "Medium" else "red"
            for c in df_cv["consistency"]
        ]
        bars = ax3.bar(df_cv["processor"], df_cv["cv"], color=colors, alpha=0.7)
        ax3.set_ylabel("Coefficient of Variation (%)")
        ax3.set_title("Processing Time Consistency Analysis")
        ax3.set_xticklabels(df_cv["processor"], rotation=45, ha="right", fontsize=8)

        # Add reference lines
        ax3.axhline(y=30, color="green", linestyle="--", alpha=0.5, label="High")
        ax3.axhline(y=60, color="orange", linestyle="--", alpha=0.5, label="Medium")
        ax3.legend(fontsize=8)

        # Add value labels
        for bar, cv in zip(bars, df_cv["cv"]):
            height = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{cv:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 4. Speed vs Accuracy trade-off
    ax4 = axes[1, 0]
    for _, proc in df_perf.iterrows():
        if proc["avg_time"] > 0 and proc["accuracy"] > 0:
            marker = "o" if proc["processor_type"] == "Cloud API" else "s"
            color = "blue" if proc["processor_type"] == "Cloud API" else "red"
            size = 100 + proc["success_rate"]  # Size based on success rate
            ax4.scatter(
                proc["avg_time"],
                proc["accuracy"],
                s=size,
                alpha=0.7,
                marker=marker,
                color=color,
            )
            ax4.annotate(
                proc["processor"],
                (proc["avg_time"], proc["accuracy"]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=7,
            )

    ax4.set_xlabel("Average Processing Time (ms)")
    ax4.set_ylabel("Accuracy (%)")
    ax4.set_title("Speed vs Accuracy Trade-off (size = success rate)")
    ax4.grid(True, alpha=0.3)

    # Add legend for processor types
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="blue", alpha=0.7, label="Cloud API"),
        Patch(facecolor="red", alpha=0.7, label="LLM-based"),
    ]
    ax4.legend(handles=legend_elements, fontsize=8)

    # 5. Processing time percentiles
    ax5 = axes[1, 1]
    percentiles = ["Min", "P25", "Median", "P75", "P95", "Max"]
    percentile_data = []

    for _, proc in df_perf.iterrows():
        if proc["success_times"]:
            times = proc["success_times"]
            percentile_values = [
                min(times),
                np.percentile(times, 25),
                np.median(times),
                np.percentile(times, 75),
                np.percentile(times, 95),
                max(times),
            ]
            percentile_data.append(percentile_values)

    if percentile_data:
        x = np.arange(len(percentiles))
        width = 0.8 / len(percentile_data)

        for i, (proc_name, values) in enumerate(
            zip(df_perf["processor"], percentile_data)
        ):
            offset = (i - len(percentile_data) / 2) * width
            ax5.bar(x + offset, values, width, label=proc_name, alpha=0.7)

        ax5.set_xlabel("Percentile")
        ax5.set_ylabel("Processing Time (ms)")
        ax5.set_title("Processing Time Percentile Distribution")
        ax5.set_xticks(x)
        ax5.set_xticklabels(percentiles)
        ax5.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
        ax5.grid(True, alpha=0.3, axis="y")

    # 6. Cost efficiency analysis
    ax6 = axes[1, 2]
    cost_efficiency = []
    for _, proc in df_perf.iterrows():
        if proc["avg_cost"] > 0 and proc["accuracy"] > 0:
            efficiency = proc["accuracy"] / proc["avg_cost"]  # Accuracy per dollar
            cost_efficiency.append(
                {
                    "processor": proc["processor"],
                    "efficiency": efficiency,
                    "total_cost": proc["total_cost"],
                }
            )

    if cost_efficiency:
        df_ce = pd.DataFrame(cost_efficiency)
        bars = ax6.bar(df_ce["processor"], df_ce["efficiency"], color="gold", alpha=0.7)
        ax6.set_ylabel("Accuracy per Dollar")
        ax6.set_title("Cost Efficiency Analysis")
        ax6.set_xticklabels(df_ce["processor"], rotation=45, ha="right", fontsize=8)

        # Add value labels with total cost
        for bar, (eff, cost) in zip(
            bars, zip(df_ce["efficiency"], df_ce["total_cost"])
        ):
            height = bar.get_height()
            ax6.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{eff:.1f}\n(${cost:.2f})",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 7. Throughput analysis
    ax7 = axes[2, 0]
    throughput_data = []
    for _, proc in df_perf.iterrows():
        if proc["avg_time"] > 0:
            # Documents per minute
            throughput = 60000 / proc["avg_time"]
            throughput_data.append(
                {
                    "processor": proc["processor"],
                    "throughput": throughput,
                    "type": proc["processor_type"],
                }
            )

    if throughput_data:
        df_tp = pd.DataFrame(throughput_data)
        colors = ["blue" if t == "Cloud API" else "red" for t in df_tp["type"]]
        bars = ax7.bar(df_tp["processor"], df_tp["throughput"], color=colors, alpha=0.7)
        ax7.set_ylabel("Documents per Minute")
        ax7.set_title("Processing Throughput Capability")
        ax7.set_xticklabels(df_tp["processor"], rotation=45, ha="right", fontsize=8)

        # Add value labels
        for bar, tp in zip(bars, df_tp["throughput"]):
            height = bar.get_height()
            ax7.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{tp:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 8. Reliability score
    ax8 = axes[2, 1]
    reliability_scores = []
    for _, proc in df_perf.iterrows():
        # Composite reliability score
        success_weight = proc["success_rate"] / 100 * 0.4
        consistency_weight = (
            1
            - min(proc["std_time"] / proc["avg_time"] if proc["avg_time"] > 0 else 1, 1)
        ) * 0.3
        accuracy_weight = proc["accuracy"] / 100 * 0.3

        reliability = (success_weight + consistency_weight + accuracy_weight) * 100
        reliability_scores.append(
            {
                "processor": proc["processor"],
                "reliability": reliability,
                "components": {
                    "success": success_weight * 100,
                    "consistency": consistency_weight * 100,
                    "accuracy": accuracy_weight * 100,
                },
            }
        )

    if reliability_scores:
        df_rel = pd.DataFrame(
            [
                {"processor": r["processor"], "reliability": r["reliability"]}
                for r in reliability_scores
            ]
        )
        bars = ax8.bar(
            df_rel["processor"],
            df_rel["reliability"],
            color=plt.cm.RdYlGn(df_rel["reliability"] / 100),
            alpha=0.7,
        )
        ax8.set_ylabel("Reliability Score (%)")
        ax8.set_title("Composite Reliability Score (Success + Consistency + Accuracy)")
        ax8.set_xticklabels(df_rel["processor"], rotation=45, ha="right", fontsize=8)
        ax8.set_ylim(0, 100)

        # Add value labels
        for bar, score in zip(bars, df_rel["reliability"]):
            height = bar.get_height()
            ax8.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{score:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 9. Performance summary table
    ax9 = axes[2, 2]
    ax9.axis("off")

    summary_data = []
    summary_data.append(["Processor", "Avg Time", "Success", "Accuracy"])

    for _, proc in df_perf.iterrows():
        summary_data.append(
            [
                proc["processor"][:15],  # Truncate long names
                f"{proc['avg_time']:.0f}ms",
                f"{proc['success_rate']:.1f}%",
                f"{proc['accuracy']:.1f}%",
            ]
        )

    table = ax9.table(cellText=summary_data, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.5)

    # Style the table
    for i in range(len(summary_data)):
        for j in range(4):
            if i == 0:
                table[(i, j)].set_facecolor("#40466e")
                table[(i, j)].set_text_props(weight="bold", color="white")
            else:
                table[(i, j)].set_facecolor("#f0f0f0" if i % 2 == 0 else "white")

    ax9.set_title("Performance Summary Table", fontweight="bold")

    plt.tight_layout()

    # Save the figure
    output_file = Path(results_dir) / "processing_performance_detailed_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Processing performance detailed analysis saved to: {output_file}")

    plt.show()
    return output_file


def analyze_field_extraction_detailed(
    comparison_results: Dict[str, Any],
    evaluation_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Path:
    """
    Comprehensive field-by-field extraction analysis.

    Deep insights into:
    - Field-specific accuracy patterns
    - Error types and distributions
    - Cross-processor comparisons
    - Field difficulty analysis
    """
    fig, axes = plt.subplots(4, 3, figsize=(20, 20))
    fig.suptitle(
        "Comprehensive Field Extraction Analysis", fontsize=16, fontweight="bold"
    )

    # Define all fields to analyze
    all_fields = [
        "store_logo",
        "receipt_total",
        "currency",
        "store_street",
        "store_city",
        "store_zip_code",
        "receipt_date",
        "receipt_time",
        "subtotal",
        "tax_amount",
    ]

    # Collect field extraction data
    field_extraction_data = defaultdict(lambda: defaultdict(dict))

    for processor_id, comp_data in comparison_results.items():
        processor_name = comp_data["processor_name"]

        for field in all_fields:
            exact_matches = 0
            fuzzy_matches = 0
            total_comparisons = 0
            extraction_attempts = 0
            empty_extractions = 0

            for comparison in comp_data.get("comparisons", []):
                field_comps = comparison.get("field_comparisons", {})
                if field in field_comps:
                    field_comp = field_comps[field]
                    if field_comp.get("counted_in_scoring", True):
                        total_comparisons += 1

                        # Check extraction attempt
                        ocr_value = field_comp.get("ocr_value")
                        if ocr_value not in [None, "", "None"]:
                            extraction_attempts += 1
                        else:
                            empty_extractions += 1

                        # Check matches
                        if field_comp.get("exact_match", False):
                            exact_matches += 1
                        if field_comp.get("fuzzy_match", False):
                            fuzzy_matches += 1

            if total_comparisons > 0:
                field_extraction_data[processor_name][field] = {
                    "exact_rate": exact_matches / total_comparisons * 100,
                    "fuzzy_rate": fuzzy_matches / total_comparisons * 100,
                    "extraction_rate": extraction_attempts / total_comparisons * 100,
                    "empty_rate": empty_extractions / total_comparisons * 100,
                    "exact_matches": exact_matches,
                    "fuzzy_matches": fuzzy_matches,
                    "total": total_comparisons,
                }

    # 1. Overall field accuracy heatmap
    ax1 = axes[0, 0]
    if field_extraction_data:
        # Create matrix for heatmap
        processors = list(field_extraction_data.keys())
        heatmap_data = []

        for proc in processors:
            row = []
            for field in all_fields:
                if field in field_extraction_data[proc]:
                    row.append(field_extraction_data[proc][field]["fuzzy_rate"])
                else:
                    row.append(0)
            heatmap_data.append(row)

        im = ax1.imshow(heatmap_data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=100)
        ax1.set_xticks(range(len(all_fields)))
        ax1.set_xticklabels(all_fields, rotation=45, ha="right", fontsize=8)
        ax1.set_yticks(range(len(processors)))
        ax1.set_yticklabels(processors, fontsize=8)
        ax1.set_title("Field Extraction Accuracy Heatmap (%)")

        # Add colorbar
        plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

        # Add text annotations
        for i, proc in enumerate(processors):
            for j, field in enumerate(all_fields):
                value = heatmap_data[i][j]
                text = ax1.text(
                    j,
                    i,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    color="white" if value < 50 else "black",
                    fontsize=6,
                )

    # 2. Extraction attempt rate
    ax2 = axes[0, 1]
    extraction_rates = defaultdict(list)
    for proc, fields in field_extraction_data.items():
        for field, data in fields.items():
            extraction_rates[field].append(data["extraction_rate"])

    if extraction_rates:
        df_extract = pd.DataFrame(extraction_rates)
        df_extract.index = processors
        df_extract.plot(kind="bar", ax=ax2, width=0.8)
        ax2.set_ylabel("Extraction Attempt Rate (%)")
        ax2.set_title("Field Extraction Attempt Rates")
        ax2.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax2.grid(True, alpha=0.3, axis="y")

    # 3. Exact vs Fuzzy match distribution
    ax3 = axes[0, 2]
    match_types = defaultdict(lambda: {"exact": 0, "fuzzy_only": 0, "none": 0})

    for proc, fields in field_extraction_data.items():
        for field, data in fields.items():
            exact = data["exact_matches"]
            fuzzy = data["fuzzy_matches"]
            total = data["total"]

            match_types[proc]["exact"] += exact
            match_types[proc]["fuzzy_only"] += fuzzy - exact
            match_types[proc]["none"] += total - fuzzy

    if match_types:
        df_matches = pd.DataFrame(match_types).T
        df_matches.plot(
            kind="bar",
            stacked=True,
            ax=ax3,
            color=["green", "yellow", "red"],
            alpha=0.7,
        )
        ax3.set_ylabel("Number of Matches")
        ax3.set_title("Match Type Distribution")
        ax3.legend(["Exact", "Fuzzy Only", "No Match"])
        ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45, ha="right", fontsize=8)

    # 4. Field difficulty ranking
    ax4 = axes[1, 0]
    field_difficulty = {}
    for field in all_fields:
        accuracies = []
        for proc, fields in field_extraction_data.items():
            if field in fields:
                accuracies.append(fields[field]["fuzzy_rate"])

        if accuracies:
            field_difficulty[field] = {
                "mean": np.mean(accuracies),
                "std": np.std(accuracies),
                "min": min(accuracies),
                "max": max(accuracies),
            }

    if field_difficulty:
        # Sort by mean accuracy (lower = harder)
        sorted_fields = sorted(field_difficulty.items(), key=lambda x: x[1]["mean"])

        fields_sorted = [f[0] for f in sorted_fields]
        means = [f[1]["mean"] for f in sorted_fields]
        stds = [f[1]["std"] for f in sorted_fields]

        bars = ax4.barh(
            range(len(fields_sorted)),
            means,
            xerr=stds,
            color=plt.cm.RdYlGn([m / 100 for m in means]),
            alpha=0.7,
        )
        ax4.set_yticks(range(len(fields_sorted)))
        ax4.set_yticklabels(fields_sorted, fontsize=8)
        ax4.set_xlabel("Average Accuracy (%)")
        ax4.set_title("Field Difficulty Ranking (with std deviation)")
        ax4.grid(True, alpha=0.3, axis="x")

        # Add value labels
        for i, (bar, mean) in enumerate(zip(bars, means)):
            width = bar.get_width()
            ax4.text(
                width,
                bar.get_y() + bar.get_height() / 2.0,
                f"{mean:.1f}%",
                ha="left",
                va="center",
                fontsize=7,
            )

    # 5. Address fields analysis
    ax5 = axes[1, 1]
    address_fields = ["store_street", "store_city", "store_zip_code"]
    address_data = []

    for proc, fields in field_extraction_data.items():
        proc_address = {"processor": proc}
        for addr_field in address_fields:
            if addr_field in fields:
                proc_address[addr_field] = fields[addr_field]["fuzzy_rate"]
            else:
                proc_address[addr_field] = 0
        address_data.append(proc_address)

    if address_data:
        df_addr = pd.DataFrame(address_data)
        df_addr.set_index("processor")[address_fields].plot(kind="bar", ax=ax5)
        ax5.set_ylabel("Accuracy (%)")
        ax5.set_title("Address Field Extraction Accuracy")
        ax5.legend(title="Address Component")
        ax5.set_xticklabels(ax5.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax5.grid(True, alpha=0.3, axis="y")

    # 6. Financial fields analysis
    ax6 = axes[1, 2]
    financial_fields = ["receipt_total", "subtotal", "tax_amount"]
    financial_data = []

    for proc, fields in field_extraction_data.items():
        proc_financial = {"processor": proc}
        for fin_field in financial_fields:
            if fin_field in fields:
                proc_financial[fin_field] = fields[fin_field][
                    "exact_rate"
                ]  # Use exact for amounts
            else:
                proc_financial[fin_field] = 0
        financial_data.append(proc_financial)

    if financial_data:
        df_fin = pd.DataFrame(financial_data)
        df_fin.set_index("processor")[financial_fields].plot(kind="bar", ax=ax6)
        ax6.set_ylabel("Exact Match Rate (%)")
        ax6.set_title("Financial Field Extraction Accuracy (Exact Match)")
        ax6.legend(title="Financial Field")
        ax6.set_xticklabels(ax6.get_xticklabels(), rotation=45, ha="right", fontsize=8)
        ax6.grid(True, alpha=0.3, axis="y")

    # 7. Temporal fields analysis
    ax7 = axes[2, 0]
    temporal_fields = ["receipt_date", "receipt_time"]
    temporal_data = []

    for proc, fields in field_extraction_data.items():
        proc_temporal = {"processor": proc}
        for temp_field in temporal_fields:
            if temp_field in fields:
                proc_temporal[temp_field] = fields[temp_field]["fuzzy_rate"]
            else:
                proc_temporal[temp_field] = 0
        temporal_data.append(proc_temporal)

    if temporal_data:
        df_temp = pd.DataFrame(temporal_data)
        x = np.arange(len(df_temp))
        width = 0.35

        bars1 = ax7.bar(
            x - width / 2,
            df_temp["receipt_date"],
            width,
            label="Date",
            color="blue",
            alpha=0.7,
        )
        bars2 = ax7.bar(
            x + width / 2,
            df_temp["receipt_time"],
            width,
            label="Time",
            color="orange",
            alpha=0.7,
        )

        ax7.set_ylabel("Accuracy (%)")
        ax7.set_title("Temporal Field Extraction Accuracy")
        ax7.set_xticks(x)
        ax7.set_xticklabels(df_temp["processor"], rotation=45, ha="right", fontsize=8)
        ax7.legend()
        ax7.grid(True, alpha=0.3, axis="y")

    # 8. Critical fields performance
    ax8 = axes[2, 1]
    critical_fields = ["store_logo", "receipt_total", "currency"]
    critical_performance = []

    for proc, fields in field_extraction_data.items():
        total_accuracy = 0
        count = 0
        for crit_field in critical_fields:
            if crit_field in fields:
                total_accuracy += fields[crit_field]["fuzzy_rate"]
                count += 1

        if count > 0:
            critical_performance.append(
                {"processor": proc, "critical_accuracy": total_accuracy / count}
            )

    if critical_performance:
        df_crit = pd.DataFrame(critical_performance)
        bars = ax8.bar(
            df_crit["processor"],
            df_crit["critical_accuracy"],
            color=plt.cm.RdYlGn(df_crit["critical_accuracy"] / 100),
            alpha=0.7,
        )
        ax8.set_ylabel("Average Accuracy (%)")
        ax8.set_title("Critical Fields Performance (Store, Total, Currency)")
        ax8.set_xticklabels(df_crit["processor"], rotation=45, ha="right", fontsize=8)
        ax8.axhline(y=80, color="green", linestyle="--", alpha=0.5, label="Good")
        ax8.axhline(y=60, color="orange", linestyle="--", alpha=0.5, label="Fair")
        ax8.legend(fontsize=8)

        # Add value labels
        for bar, acc in zip(bars, df_crit["critical_accuracy"]):
            height = bar.get_height()
            ax8.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{acc:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 9. Field extraction consistency
    ax9 = axes[2, 2]
    consistency_scores = []

    for proc, fields in field_extraction_data.items():
        accuracies = [data["fuzzy_rate"] for data in fields.values()]
        if accuracies:
            # Lower std = more consistent
            consistency = 100 - np.std(accuracies)
            consistency_scores.append(
                {"processor": proc, "consistency": max(0, consistency)}
            )

    if consistency_scores:
        df_cons = pd.DataFrame(consistency_scores)
        bars = ax9.bar(
            df_cons["processor"], df_cons["consistency"], color="purple", alpha=0.7
        )
        ax9.set_ylabel("Consistency Score")
        ax9.set_title("Field Extraction Consistency (100 - std dev)")
        ax9.set_xticklabels(df_cons["processor"], rotation=45, ha="right", fontsize=8)

        # Add value labels
        for bar, cons in zip(bars, df_cons["consistency"]):
            height = bar.get_height()
            ax9.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{cons:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    # 10-12. Summary statistics tables
    for idx, (ax, title) in enumerate(
        [
            (axes[3, 0], "Best Performers"),
            (axes[3, 1], "Worst Performers"),
            (axes[3, 2], "Field Statistics"),
        ]
    ):
        ax.axis("off")

        if idx == 0:  # Best performers
            best_data = [["Field", "Best Processor", "Accuracy"]]
            for field in all_fields[:5]:  # Top 5 fields
                best_proc = ""
                best_acc = 0
                for proc, fields in field_extraction_data.items():
                    if field in fields and fields[field]["fuzzy_rate"] > best_acc:
                        best_acc = fields[field]["fuzzy_rate"]
                        best_proc = proc[:15]  # Truncate
                if best_proc:
                    best_data.append([field, best_proc, f"{best_acc:.1f}%"])

            table = ax.table(cellText=best_data, loc="center", cellLoc="left")

        elif idx == 1:  # Worst performers
            worst_data = [["Field", "Worst Processor", "Accuracy"]]
            for field in all_fields[:5]:
                worst_proc = ""
                worst_acc = 100
                for proc, fields in field_extraction_data.items():
                    if field in fields and fields[field]["fuzzy_rate"] < worst_acc:
                        worst_acc = fields[field]["fuzzy_rate"]
                        worst_proc = proc[:15]
                if worst_proc:
                    worst_data.append([field, worst_proc, f"{worst_acc:.1f}%"])

            table = ax.table(cellText=worst_data, loc="center", cellLoc="left")

        else:  # Field statistics
            stats_data = [["Metric", "Value"]]

            # Calculate overall statistics
            all_accuracies = []
            for proc, fields in field_extraction_data.items():
                for field, data in fields.items():
                    all_accuracies.append(data["fuzzy_rate"])

            if all_accuracies:
                stats_data.extend(
                    [
                        ["Avg Accuracy", f"{np.mean(all_accuracies):.1f}%"],
                        ["Median Accuracy", f"{np.median(all_accuracies):.1f}%"],
                        ["Std Deviation", f"{np.std(all_accuracies):.1f}%"],
                        ["Min Accuracy", f"{min(all_accuracies):.1f}%"],
                        ["Max Accuracy", f"{max(all_accuracies):.1f}%"],
                    ]
                )

            table = ax.table(cellText=stats_data, loc="center", cellLoc="left")

        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1.2, 1.5)

        # Style the table - get_celld() returns a dict with (row, col) keys
        cells = table.get_celld()
        for (i, j), cell in cells.items():
            if i == 0:
                cell.set_facecolor("#40466e")
                cell.set_text_props(weight="bold", color="white")
            else:
                cell.set_facecolor("#f0f0f0" if i % 2 == 0 else "white")

        ax.set_title(title, fontweight="bold")

    plt.tight_layout()

    # Save the figure
    output_file = Path(results_dir) / "field_extraction_detailed_analysis.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Field extraction detailed analysis saved to: {output_file}")

    plt.show()
    return output_file


def analyze_processor_comparison_comprehensive(
    all_results: Dict[str, Any],
    comparison_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Path:
    """
    Ultimate processor comparison with all metrics.

    Provides the most comprehensive view for decision-making.
    """
    fig = plt.figure(figsize=(24, 16))

    # Create a complex grid layout
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

    # Collect all metrics
    processor_metrics = []

    for processor_id, processor_data in all_results.items():
        processor_name = processor_data["processor_name"]

        # Basic metrics
        total_processed = len(processor_data["results"])
        successful = [r for r in processor_data["results"] if r.get("success", False)]
        success_rate = (
            len(successful) / total_processed * 100 if total_processed > 0 else 0
        )

        # Cost metrics
        costs = [r.get("cost") or 0 for r in successful if (r.get("cost") or 0) > 0]
        avg_cost = np.mean(costs) if costs else 0
        total_cost = sum(costs)

        # Time metrics
        times = [
            r.get("processing_time_ms") or 0
            for r in successful
            if (r.get("processing_time_ms") or 0) > 0
        ]
        avg_time = np.mean(times) if times else 0
        median_time = np.median(times) if times else 0
        p95_time = np.percentile(times, 95) if times else 0

        # Accuracy metrics from comparison
        accuracy = 0
        field_accuracy = 0
        line_item_accuracy = 0

        if processor_id in comparison_results:
            comp_data = comparison_results[processor_id]
            accuracy = comp_data.get("avg_accuracy", 0) * 100

            # Calculate detailed accuracies
            field_accs = []
            line_item_accs = []

            for comparison in comp_data.get("comparisons", []):
                # Field accuracy
                field_comps = comparison.get("field_comparisons", {})
                if field_comps:
                    matched = sum(
                        1
                        for f in field_comps.values()
                        if f.get("counted_in_scoring", True)
                        and (f.get("exact_match", False) or f.get("fuzzy_match", False))
                    )
                    total = sum(
                        1
                        for f in field_comps.values()
                        if f.get("counted_in_scoring", True)
                    )
                    if total > 0:
                        field_accs.append(matched / total * 100)

                # Line item accuracy
                line_metrics = comparison.get("line_item_comparisons", {})
                if line_metrics:
                    line_item_accs.append(line_metrics.get("total_accuracy", 0) * 100)

            field_accuracy = np.mean(field_accs) if field_accs else 0
            line_item_accuracy = np.mean(line_item_accs) if line_item_accs else 0

        processor_metrics.append(
            {
                "Processor": processor_name,
                "Type": "Cloud API" if "Google" in processor_name else "LLM-based",
                "Success Rate": success_rate,
                "Overall Accuracy": accuracy,
                "Field Accuracy": field_accuracy,
                "Line Item Accuracy": line_item_accuracy,
                "Avg Cost": avg_cost,
                "Total Cost": total_cost,
                "Avg Time": avg_time,
                "Median Time": median_time,
                "P95 Time": p95_time,
                "Throughput": 60000 / avg_time if avg_time > 0 else 0,
                "Cost Efficiency": (
                    accuracy / avg_cost
                    if avg_cost > 0 and accuracy > 0
                    else float("inf")
                ),
                "Reliability": (
                    (success_rate * 0.4 + accuracy * 0.6)
                    if accuracy > 0
                    else success_rate * 0.4
                ),
            }
        )

    df_metrics = pd.DataFrame(processor_metrics)

    # 1. Main heatmap (top-left, large)
    ax1 = fig.add_subplot(gs[0:2, 0:2])

    # Normalize metrics for heatmap
    metrics_to_show = [
        "Success Rate",
        "Overall Accuracy",
        "Field Accuracy",
        "Line Item Accuracy",
        "Throughput",
    ]

    heatmap_data = []
    for _, proc in df_metrics.iterrows():
        row = []
        for metric in metrics_to_show:
            value = proc[metric]
            # Normalize based on metric type
            if metric == "Throughput":
                max_val = df_metrics["Throughput"].max()
                normalized = value / max_val if max_val > 0 else 0
            else:
                normalized = value / 100
            row.append(normalized)
        heatmap_data.append(row)

    im = ax1.imshow(heatmap_data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    ax1.set_xticks(range(len(metrics_to_show)))
    ax1.set_xticklabels(metrics_to_show, rotation=45, ha="right")
    ax1.set_yticks(range(len(df_metrics)))
    ax1.set_yticklabels(df_metrics["Processor"])
    ax1.set_title("Normalized Performance Matrix", fontsize=14, fontweight="bold")

    # Add text annotations
    for i in range(len(df_metrics)):
        for j in range(len(metrics_to_show)):
            value = heatmap_data[i][j]
            text = ax1.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value < 0.5 else "black",
                fontsize=8,
            )

    plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # 2. Radar chart for top processors (top-right)
    ax2 = fig.add_subplot(gs[0:2, 2:4], projection="polar")

    top_processors = df_metrics.nlargest(3, "Overall Accuracy")
    radar_metrics = [
        "Success Rate",
        "Overall Accuracy",
        "Field Accuracy",
        "Line Item Accuracy",
    ]

    angles = np.linspace(0, 2 * np.pi, len(radar_metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))

    for _, proc in top_processors.iterrows():
        values = [proc[m] for m in radar_metrics]
        values += [values[0]]
        ax2.plot(angles, values, "o-", linewidth=2, label=proc["Processor"])
        ax2.fill(angles, values, alpha=0.25)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(radar_metrics, size=9)
    ax2.set_ylim(0, 100)
    ax2.set_title(
        "Top 3 Processors - Multi-Metric Comparison", fontsize=12, fontweight="bold"
    )
    ax2.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax2.grid(True)

    # 3. Cost vs Performance scatter (bottom-left)
    ax3 = fig.add_subplot(gs[2, 0:2])

    for _, proc in df_metrics.iterrows():
        if proc["Avg Cost"] > 0:
            marker = "o" if proc["Type"] == "Cloud API" else "s"
            size = 100 + proc["Success Rate"]
            ax3.scatter(
                proc["Avg Cost"],
                proc["Overall Accuracy"],
                s=size,
                alpha=0.7,
                marker=marker,
                label=proc["Processor"],
            )
        else:
            # Free services
            ax3.scatter(
                0.0001,
                proc["Overall Accuracy"],
                s=100,
                alpha=0.7,
                marker="^",
                color="green",
                label=proc["Processor"],
            )

    ax3.set_xlabel("Average Cost per Document ($)")
    ax3.set_ylabel("Overall Accuracy (%)")
    ax3.set_title("Cost vs Accuracy Analysis (size = success rate)")
    ax3.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=7)
    ax3.grid(True, alpha=0.3)
    ax3.set_xscale("log")

    # 4. Processing time distribution (bottom-right)
    ax4 = fig.add_subplot(gs[2, 2:4])

    time_metrics = ["Avg Time", "Median Time", "P95 Time"]
    x = np.arange(len(df_metrics))
    width = 0.25

    for i, metric in enumerate(time_metrics):
        offset = (i - 1) * width
        bars = ax4.bar(x + offset, df_metrics[metric], width, label=metric, alpha=0.7)

    ax4.set_ylabel("Processing Time (ms)")
    ax4.set_title("Processing Time Characteristics")
    ax4.set_xticks(x)
    ax4.set_xticklabels(df_metrics["Processor"], rotation=45, ha="right", fontsize=8)
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis="y")

    # 5. Ranking table (bottom)
    ax5 = fig.add_subplot(gs[3, 0:2])
    ax5.axis("off")

    # Create ranking by different metrics
    rankings = []
    rankings.append(["Metric", "Best", "Second", "Third"])

    for metric in ["Overall Accuracy", "Cost Efficiency", "Throughput", "Reliability"]:
        if metric == "Cost Efficiency":
            # Filter out infinite values
            finite_df = df_metrics[df_metrics["Cost Efficiency"] != float("inf")]
            if not finite_df.empty:
                top3 = finite_df.nlargest(3, metric)["Processor"].values
            else:
                top3 = ["N/A", "N/A", "N/A"]
        else:
            top3 = df_metrics.nlargest(3, metric)["Processor"].values

        # Pad if less than 3
        top3 = list(top3) + ["N/A"] * (3 - len(top3))
        rankings.append([metric] + [p[:15] for p in top3[:3]])

    table = ax5.table(cellText=rankings, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)

    # Style the table
    for i in range(len(rankings)):
        for j in range(4):
            if i == 0:
                table[(i, j)].set_facecolor("#40466e")
                table[(i, j)].set_text_props(weight="bold", color="white")
            else:
                table[(i, j)].set_facecolor("#f0f0f0" if i % 2 == 0 else "white")

    ax5.set_title("Performance Rankings", fontweight="bold")

    # 6. Key insights (bottom-right)
    ax6 = fig.add_subplot(gs[3, 2:4])
    ax6.axis("off")

    insights = []

    # Best overall
    best_overall = df_metrics.nlargest(1, "Overall Accuracy").iloc[0]
    insights.append(
        f"Best Overall: {best_overall['Processor']} ({best_overall['Overall Accuracy']:.1f}% accuracy)"
    )

    # Most cost-effective
    finite_df = df_metrics[df_metrics["Cost Efficiency"] != float("inf")]
    if not finite_df.empty:
        most_efficient = finite_df.nlargest(1, "Cost Efficiency").iloc[0]
        insights.append(f"Most Cost-Effective: {most_efficient['Processor']}")

    # Fastest
    fastest = df_metrics.nsmallest(1, "Avg Time").iloc[0]
    insights.append(
        f"Fastest: {fastest['Processor']} ({fastest['Avg Time']:.0f}ms avg)"
    )

    # Most reliable
    most_reliable = df_metrics.nlargest(1, "Reliability").iloc[0]
    insights.append(
        f"Most Reliable: {most_reliable['Processor']} ({most_reliable['Reliability']:.1f}% score)"
    )

    # Type comparison
    cloud_apis = df_metrics[df_metrics["Type"] == "Cloud API"]
    llm_based = df_metrics[df_metrics["Type"] == "LLM-based"]

    if not cloud_apis.empty and not llm_based.empty:
        avg_cloud = cloud_apis["Overall Accuracy"].mean()
        avg_llm = llm_based["Overall Accuracy"].mean()
        if avg_cloud > avg_llm:
            insights.append(
                f"Cloud APIs average {avg_cloud - avg_llm:.1f}% higher accuracy"
            )
        else:
            insights.append(
                f"LLM-based average {avg_llm - avg_cloud:.1f}% higher accuracy"
            )

    # Display insights
    for i, insight in enumerate(insights):
        ax6.text(
            0.05,
            0.9 - i * 0.15,
            f"• {insight}",
            transform=ax6.transAxes,
            fontsize=10,
            verticalalignment="top",
        )

    ax6.set_title("Key Insights", fontweight="bold")

    plt.suptitle(
        "Comprehensive Processor Comparison Dashboard", fontsize=16, fontweight="bold"
    )

    # Save the figure
    output_file = Path(results_dir) / "processor_comparison_comprehensive.png"
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    logger.info(f"Comprehensive processor comparison saved to: {output_file}")

    plt.show()

    # Also save detailed metrics as CSV
    csv_file = Path(results_dir) / "processor_metrics_comprehensive.csv"
    df_metrics.to_csv(csv_file, index=False)
    logger.info(f"Comprehensive metrics table saved to: {csv_file}")

    return output_file


def create_comprehensive_thesis_dashboard(
    all_results: Dict[str, Any],
    comparison_results: Dict[str, Any],
    evaluation_results: Dict[str, Any],
    results_dir: str = "../results",
) -> Dict[str, Any]:
    """
    Create the ultimate thesis dashboard with all analyses.
    """
    logger.info("Creating comprehensive thesis dashboard with deep insights")

    visualizations = {}

    # Generate all comprehensive analyses
    analyses = [
        ("accuracy_vs_complexity", analyze_accuracy_vs_complexity),
        ("ground_truth_quality", analyze_ground_truth_data_quality),
        ("processing_performance", analyze_processing_performance_detailed),
        ("field_extraction", analyze_field_extraction_detailed),
        ("processor_comparison", analyze_processor_comparison_comprehensive),
    ]

    for name, func in analyses:
        try:
            if "ground_truth" in name or "accuracy" in name or "field" in name:
                viz_path = func(comparison_results, all_results, results_dir)
            else:
                viz_path = func(all_results, comparison_results, results_dir)

            if viz_path:
                visualizations[name] = str(viz_path)
                logger.info(f"Generated {name} analysis")
        except Exception as e:
            logger.error(f"Error generating {name}: {e}")

    # Generate comprehensive summary statistics
    summary_stats = generate_thesis_summary_statistics(
        all_results, comparison_results, evaluation_results
    )

    # Save everything
    summary_file = Path(results_dir) / "thesis_comprehensive_analysis.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now().isoformat(),
                "visualizations": visualizations,
                "summary_statistics": summary_stats,
                "analysis_version": "2.0_comprehensive",
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(f"Comprehensive thesis analysis saved to: {summary_file}")

    return {
        "visualizations": visualizations,
        "summary_statistics": summary_stats,
        "summary_file": str(summary_file),
    }


def generate_thesis_summary_statistics(
    all_results: Dict[str, Any],
    comparison_results: Dict[str, Any],
    evaluation_results: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate extremely detailed summary statistics for the thesis.
    """
    summary = {
        "benchmark_overview": {},
        "processor_rankings": {},
        "detailed_insights": {},
        "recommendations": {},
        "statistical_analysis": {},
    }

    # Comprehensive benchmark overview
    total_images = 0
    total_processing_time = 0
    total_cost = 0
    all_processing_times = []
    all_costs = []

    for processor_data in all_results.values():
        total_images = max(total_images, len(processor_data["results"]))
        proc_time = processor_data.get("benchmark_metadata", {}).get(
            "total_time_seconds", 0
        )
        total_processing_time += proc_time

        for result in processor_data["results"]:
            if result.get("success", False):
                cost = result.get("cost", 0)
                time = result.get("processing_time_ms", 0)
                if cost > 0:
                    all_costs.append(cost)
                if time > 0:
                    all_processing_times.append(time)
                total_cost += cost

    summary["benchmark_overview"] = {
        "total_processors_tested": len(all_results),
        "total_images_processed": total_images,
        "total_benchmark_time_hours": total_processing_time / 3600,
        "total_benchmark_cost": total_cost,
        "avg_cost_per_image": np.mean(all_costs) if all_costs else 0,
        "median_cost_per_image": np.median(all_costs) if all_costs else 0,
        "avg_processing_time_ms": (
            np.mean(all_processing_times) if all_processing_times else 0
        ),
        "median_processing_time_ms": (
            np.median(all_processing_times) if all_processing_times else 0
        ),
        "processors": list(all_results.keys()),
    }

    # Detailed processor rankings
    detailed_rankings = []

    for processor_id, processor_data in all_results.items():
        processor_name = processor_data["processor_name"]

        # Get all metrics
        results = processor_data["results"]
        successful = [r for r in results if r.get("success", False)]

        # Accuracy metrics
        accuracy = 0
        field_accuracy = 0
        line_item_accuracy = 0

        if processor_id in comparison_results:
            comp_data = comparison_results[processor_id]
            accuracy = comp_data.get("avg_accuracy", 0) * 100

            # Detailed accuracy calculation
            field_accs = []
            line_accs = []

            for comparison in comp_data.get("comparisons", []):
                # Field accuracy
                field_comps = comparison.get("field_comparisons", {})
                if field_comps:
                    matched = sum(
                        1
                        for f in field_comps.values()
                        if f.get("counted_in_scoring", True)
                        and (f.get("exact_match", False) or f.get("fuzzy_match", False))
                    )
                    total = sum(
                        1
                        for f in field_comps.values()
                        if f.get("counted_in_scoring", True)
                    )
                    if total > 0:
                        field_accs.append(matched / total * 100)

                # Line item accuracy
                line_metrics = comparison.get("line_item_comparisons", {})
                if line_metrics:
                    line_accs.append(line_metrics.get("total_accuracy", 0) * 100)

            field_accuracy = np.mean(field_accs) if field_accs else 0
            line_item_accuracy = np.mean(line_accs) if line_accs else 0

        # Cost analysis
        costs = [r.get("cost") or 0 for r in successful if (r.get("cost") or 0) > 0]

        # Time analysis
        times = [
            r.get("processing_time_ms") or 0
            for r in successful
            if (r.get("processing_time_ms") or 0) > 0
        ]

        detailed_rankings.append(
            {
                "processor": processor_name,
                "processor_id": processor_id,
                "overall_accuracy": accuracy,
                "field_accuracy": field_accuracy,
                "line_item_accuracy": line_item_accuracy,
                "success_rate": len(successful) / len(results) * 100 if results else 0,
                "avg_cost_per_doc": np.mean(costs) if costs else 0,
                "median_cost_per_doc": np.median(costs) if costs else 0,
                "total_cost": sum(costs),
                "avg_processing_time_ms": np.mean(times) if times else 0,
                "median_processing_time_ms": np.median(times) if times else 0,
                "p95_processing_time_ms": np.percentile(times, 95) if times else 0,
                "processor_type": (
                    "Cloud API" if "Google" in processor_name else "LLM-based"
                ),
                "throughput_per_minute": 60000 / np.mean(times) if times else 0,
            }
        )

    # Sort by different metrics
    summary["processor_rankings"] = {
        "by_accuracy": sorted(
            detailed_rankings, key=lambda x: x["overall_accuracy"], reverse=True
        ),
        "by_cost": sorted(
            [r for r in detailed_rankings if r["avg_cost_per_doc"] > 0],
            key=lambda x: x["avg_cost_per_doc"],
        ),
        "by_speed": sorted(
            detailed_rankings, key=lambda x: x["avg_processing_time_ms"]
        ),
        "by_reliability": sorted(
            detailed_rankings, key=lambda x: x["success_rate"], reverse=True
        ),
    }

    # Detailed insights
    if detailed_rankings:
        # Best performers
        best_accuracy = max(detailed_rankings, key=lambda x: x["overall_accuracy"])
        best_speed = min(
            detailed_rankings,
            key=lambda x: (
                x["avg_processing_time_ms"]
                if x["avg_processing_time_ms"] > 0
                else float("inf")
            ),
        )

        summary["detailed_insights"] = {
            "best_accuracy": {
                "processor": best_accuracy["processor"],
                "accuracy": best_accuracy["overall_accuracy"],
                "field_accuracy": best_accuracy["field_accuracy"],
                "line_item_accuracy": best_accuracy["line_item_accuracy"],
            },
            "fastest_processor": {
                "processor": best_speed["processor"],
                "avg_time_ms": best_speed["avg_processing_time_ms"],
                "throughput_per_minute": best_speed["throughput_per_minute"],
            },
        }

        # Type comparison
        cloud_apis = [
            r for r in detailed_rankings if r["processor_type"] == "Cloud API"
        ]
        llm_based = [r for r in detailed_rankings if r["processor_type"] == "LLM-based"]

        if cloud_apis and llm_based:
            summary["detailed_insights"]["type_comparison"] = {
                "cloud_api": {
                    "count": len(cloud_apis),
                    "avg_accuracy": np.mean(
                        [r["overall_accuracy"] for r in cloud_apis]
                    ),
                    "avg_cost": np.mean(
                        [
                            r["avg_cost_per_doc"]
                            for r in cloud_apis
                            if r["avg_cost_per_doc"] > 0
                        ]
                    ),
                    "avg_speed": np.mean(
                        [r["avg_processing_time_ms"] for r in cloud_apis]
                    ),
                },
                "llm_based": {
                    "count": len(llm_based),
                    "avg_accuracy": np.mean([r["overall_accuracy"] for r in llm_based]),
                    "avg_cost": np.mean(
                        [
                            r["avg_cost_per_doc"]
                            for r in llm_based
                            if r["avg_cost_per_doc"] > 0
                        ]
                    ),
                    "avg_speed": np.mean(
                        [r["avg_processing_time_ms"] for r in llm_based]
                    ),
                },
            }

    # Statistical analysis
    if all_processing_times and all_costs:
        summary["statistical_analysis"] = {
            "processing_time": {
                "mean": np.mean(all_processing_times),
                "median": np.median(all_processing_times),
                "std": np.std(all_processing_times),
                "min": min(all_processing_times),
                "max": max(all_processing_times),
                "p25": np.percentile(all_processing_times, 25),
                "p75": np.percentile(all_processing_times, 75),
                "p95": np.percentile(all_processing_times, 95),
            },
            "cost": {
                "mean": np.mean(all_costs),
                "median": np.median(all_costs),
                "std": np.std(all_costs),
                "min": min(all_costs),
                "max": max(all_costs),
                "total": sum(all_costs),
            },
        }

    # Comprehensive recommendations
    recommendations = []

    if detailed_rankings:
        # For different scenarios
        scenarios = [
            {
                "name": "High Accuracy Required (>80%)",
                "filter": lambda r: r["overall_accuracy"] > 80,
                "sort_key": "overall_accuracy",
            },
            {
                "name": "Budget Conscious (<$0.01/doc)",
                "filter": lambda r: 0 < r["avg_cost_per_doc"] < 0.01,
                "sort_key": "overall_accuracy",
            },
            {
                "name": "High Volume (>50K/month)",
                "filter": lambda r: r["throughput_per_minute"] > 10,
                "sort_key": "throughput_per_minute",
            },
            {
                "name": "Maximum Reliability",
                "filter": lambda r: r["success_rate"] > 95,
                "sort_key": "success_rate",
            },
        ]

        for scenario in scenarios:
            matching = [r for r in detailed_rankings if scenario["filter"](r)]
            if matching:
                best = max(matching, key=lambda x: x[scenario["sort_key"]])
                recommendations.append(
                    {
                        "scenario": scenario["name"],
                        "recommendation": best["processor"],
                        "reasoning": f"Best {scenario['sort_key'].replace('_', ' ')}: {best[scenario['sort_key']]:.2f}",
                    }
                )

    summary["recommendations"] = recommendations

    return summary

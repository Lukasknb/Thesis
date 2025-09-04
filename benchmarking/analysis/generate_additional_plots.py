#!/usr/bin/env python3
"""
Generate additional visualization plots for the new calculated metrics.
Creates charts for field accuracy, character confusion, promotional pricing, etc.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import numpy as np
from pathlib import Path
import os

# Set style
plt.style.use("default")
sns.set_palette("husl")


def load_new_analysis_data(results_dir: str) -> dict:
    """Load all newly calculated analysis data."""
    data = {}

    files_to_load = [
        ("field_accuracy", "field_level_accuracy_analysis.csv"),
        ("character_confusion", "character_confusion_analysis.csv"),
        ("promotional_pricing", "promotional_pricing_analysis.csv"),
        ("quantity_extraction", "quantity_extraction_analysis.csv"),
    ]

    for data_key, filename in files_to_load:
        filepath = Path(results_dir) / filename
        if filepath.exists():
            data[data_key] = pd.read_csv(filepath)
            print(f"Loaded {data_key}: {len(data[data_key])} records")

    return data


def create_field_accuracy_breakdown_chart(data: dict, output_dir: str):
    """Create field accuracy breakdown visualization."""
    if "field_accuracy" not in data:
        return

    df = data["field_accuracy"]

    # Filter for key fields and processors
    key_fields = [
        "store_zip_code",
        "store_city",
        "store_street",
        "currency",
        "receipt_total",
    ]
    key_processors = [
        "Google Document AI",
        "GPT-5 Enhanced",
        "GPT-5 Mini Enhanced",
        "GPT-5 Mini Vision (Downscaled)",
        "GPT-4o-mini Enhanced",
    ]

    df_filtered = df[
        df["field_name"].isin(key_fields) & df["processor"].isin(key_processors)
    ]

    if df_filtered.empty:
        print("No field accuracy data to plot")
        return

    # Create pivot table for heatmap
    pivot_data = df_filtered.pivot(
        index="processor", columns="field_name", values="accuracy"
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Heatmap
    sns.heatmap(
        pivot_data, annot=True, fmt=".1f", cmap="RdYlGn", vmin=90, vmax=100, ax=ax1
    )
    ax1.set_title("Field-Level Accuracy Heatmap (%)", fontsize=14, fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("Processor", fontsize=12, fontweight="bold")

    # Bar chart for specific fields
    field_ranges = []
    field_names_display = []

    for field in key_fields:
        field_data = df_filtered[df_filtered["field_name"] == field]["accuracy"]
        if not field_data.empty:
            field_ranges.append([field_data.min(), field_data.max()])
            field_names_display.append(field.replace("_", " ").title())

    if field_ranges:
        x_pos = range(len(field_names_display))
        mins = [r[0] for r in field_ranges]
        ranges = [r[1] - r[0] for r in field_ranges]

        bars = ax2.bar(x_pos, ranges, bottom=mins, alpha=0.7)

        # Add labels
        for i, (bar, field_range) in enumerate(zip(bars, field_ranges)):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                field_range[1] + 0.5,
                f"{field_range[0]:.1f}%-{field_range[1]:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax2.set_xlabel("Field Type", fontsize=12, fontweight="bold")
        ax2.set_ylabel("Accuracy Range (%)", fontsize=12, fontweight="bold")
        ax2.set_title(
            "Field Accuracy Ranges Across Processors", fontsize=13, fontweight="bold"
        )
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(field_names_display, rotation=45, ha="right")
        ax2.set_ylim(90, 102)
        ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "field_accuracy_breakdown.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def create_character_confusion_chart(data: dict, output_dir: str):
    """Create character confusion analysis visualization."""
    if "character_confusion" not in data:
        return

    df = data["character_confusion"]

    # Filter processors with actual confusion data
    df_filtered = df[df["total_substitutions"] > 0]

    if df_filtered.empty:
        print("No character confusion data to plot")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Substitution types breakdown
    confusion_types = [
        "0_O_substitutions",
        "1_l_I_substitutions",
        "6_G_substitutions",
        "german_special_chars",
    ]
    type_labels = [
        "0/O Confusion",
        "1/l/I Confusion",
        "6/G Confusion",
        "German Special Chars",
    ]

    # Calculate average percentages
    avg_percentages = []
    for conf_type in confusion_types:
        col_name = f"{conf_type}_percentage"
        if col_name in df_filtered.columns:
            avg_pct = df_filtered[df_filtered[col_name] > 0][col_name].mean()
            avg_percentages.append(avg_pct if not np.isnan(avg_pct) else 0)
        else:
            avg_percentages.append(0)

    # Pie chart
    valid_data = [
        (label, pct) for label, pct in zip(type_labels, avg_percentages) if pct > 0
    ]
    if valid_data:
        labels, percentages = zip(*valid_data)
        colors = sns.color_palette("husl", len(labels))

        ax1.pie(
            percentages, labels=labels, autopct="%1.1f%%", colors=colors, startangle=90
        )
        ax1.set_title(
            "Character Confusion Distribution\n(% of Total Character Errors)",
            fontsize=13,
            fontweight="bold",
        )

    # Total substitutions by processor
    processors = (
        df_filtered["processor"]
        .str.replace("GPT-5 ", "G5 ")
        .str.replace("GPT-4o-mini", "G4o-m")
    )
    total_subs = df_filtered["total_substitutions"]

    bars = ax2.bar(range(len(processors)), total_subs, alpha=0.7)

    # Add value labels
    for bar, value in zip(bars, total_subs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + bar.get_height() * 0.05,
            str(int(value)),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    ax2.set_xlabel("Processor", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Total Character Substitutions", fontsize=12, fontweight="bold")
    ax2.set_title(
        "Character Substitution Errors by Processor", fontsize=13, fontweight="bold"
    )
    ax2.set_xticks(range(len(processors)))
    ax2.set_xticklabels(processors, rotation=45, ha="right")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "character_confusion_analysis.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def create_comprehensive_accuracy_comparison(data: dict, output_dir: str):
    """Create comprehensive accuracy comparison across all metrics."""
    if "field_accuracy" not in data:
        return

    df = data["field_accuracy"]

    # Calculate average accuracy for each processor across all fields
    processor_avg = (
        df.groupby("processor")["accuracy"].mean().sort_values(ascending=False)
    )

    # Get field-specific accuracies for key fields
    key_fields = ["store_zip_code", "store_city", "store_street", "receipt_total"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    for i, field in enumerate(key_fields):
        field_data = df[df["field_name"] == field]

        if not field_data.empty:
            processors = (
                field_data["processor"]
                .str.replace("GPT-5 ", "G5 ")
                .str.replace("GPT-4o-mini", "G4o-m")
            )
            accuracies = field_data["accuracy"]

            bars = axes[i].bar(range(len(processors)), accuracies, alpha=0.7)

            # Add value labels
            for bar, acc in zip(bars, accuracies):
                axes[i].text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() - 2,
                    f"{acc:.1f}%",
                    ha="center",
                    va="top",
                    fontweight="bold",
                    color="white",
                )

            axes[i].set_title(
                f"{field.replace('_', ' ').title()} Accuracy", fontweight="bold"
            )
            axes[i].set_ylabel("Accuracy (%)", fontweight="bold")
            axes[i].set_xticks(range(len(processors)))
            axes[i].set_xticklabels(processors, rotation=45, ha="right")
            axes[i].set_ylim(90, 102)
            axes[i].grid(axis="y", alpha=0.3)

    plt.suptitle(
        "Field-Specific Accuracy Comparison Across Processors",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "comprehensive_field_accuracy.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"
    output_dir = results_dir

    data = load_new_analysis_data(results_dir)

    create_field_accuracy_breakdown_chart(data, output_dir)

    create_character_confusion_chart(data, output_dir)

    create_comprehensive_accuracy_comparison(data, output_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Create volume-based cost projection and break-even analysis charts
for startup decision-making context.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import os

# Set style
plt.style.use("default")
sns.set_palette("husl")


def load_cost_data(results_dir: str) -> pd.DataFrame:
    """Load comprehensive metrics with cost data."""
    csv_path = Path(results_dir) / "processor_metrics_comprehensive.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path)
    return pd.DataFrame()


def create_volume_cost_projection_chart(df: pd.DataFrame, output_dir: str):
    """Create volume-based cost projection visualization."""

    # Key processors for cost analysis
    key_processors = [
        "Google Document AI",
        "GPT-5 Enhanced",
        "GPT-5 Mini Enhanced",
        "GPT-5 Nano Enhanced",
        "GPT-4o-mini Enhanced",
    ]

    df_filtered = df[df["Processor"].isin(key_processors)]

    if df_filtered.empty:
        print("No cost data available")
        return

    # Volume scenarios (receipts per month)
    volumes = [100, 500, 1000, 5000, 10000, 50000, 100000]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # Cost projection chart
    colors = sns.color_palette("husl", len(df_filtered))

    for i, (_, row) in enumerate(df_filtered.iterrows()):
        processor = row["Processor"]
        cost_per_receipt = row["Avg Cost"]

        monthly_costs = [vol * cost_per_receipt for vol in volumes]

        # Convert to display format (shorter names)
        display_name = processor.replace("GPT-5 ", "G5 ").replace(
            "GPT-4o-mini", "G4o-m"
        )

        ax1.plot(
            volumes,
            monthly_costs,
            marker="o",
            linewidth=2,
            label=display_name,
            color=colors[i],
        )

    ax1.set_xlabel("Monthly Receipt Volume", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Monthly Cost (USD)", fontsize=12, fontweight="bold")
    ax1.set_title(
        "Volume-Based Cost Projections for Startup Planning",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    # Add cost thresholds
    startup_thresholds = [10, 100, 1000]  # Budget thresholds
    threshold_labels = ["$10/month", "$100/month", "$1K/month"]

    for threshold, label in zip(startup_thresholds, threshold_labels):
        ax1.axhline(y=threshold, color="red", linestyle="--", alpha=0.5)
        ax1.text(
            volumes[-1],
            threshold,
            label,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    # Cost efficiency at different volumes
    volumes_small = [100, 1000, 10000]
    volume_labels = ["100/mo", "1K/mo", "10K/mo"]

    processors_short = (
        df_filtered["Processor"]
        .str.replace("GPT-5 ", "G5 ")
        .str.replace("GPT-4o-mini", "G4o-m")
    )

    x_pos = np.arange(len(processors_short))
    width = 0.25

    for i, (vol, label) in enumerate(zip(volumes_small, volume_labels)):
        costs = df_filtered["Avg Cost"] * vol

        bars = ax2.bar(x_pos + i * width, costs, width, label=label, alpha=0.8)

        # Add value labels on bars
        for bar, cost in zip(bars, costs):
            height = bar.get_height()
            if height > 100:
                label_text = f"${height:.0f}"
            elif height > 10:
                label_text = f"${height:.1f}"
            else:
                label_text = f"${height:.2f}"

            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                height + height * 0.05,
                label_text,
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax2.set_xlabel("Processor", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Monthly Cost (USD)", fontsize=12, fontweight="bold")
    ax2.set_title(
        "Monthly Cost Comparison at Key Startup Volumes", fontsize=13, fontweight="bold"
    )
    ax2.set_xticks(x_pos + width)
    ax2.set_xticklabels(processors_short, rotation=45, ha="right")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_yscale("log")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "volume_based_cost_projections.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def create_breakeven_analysis_chart(df: pd.DataFrame, output_dir: str):
    """Create break-even analysis for self-hosted vs cloud solutions."""

    # Self-hosted cost assumptions (one-time setup + operational)
    self_hosted_scenarios = {
        "Basic Self-hosted": {"setup_cost": 500, "monthly_operational": 20},
        "Professional Self-hosted": {"setup_cost": 2000, "monthly_operational": 100},
        "Enterprise Self-hosted": {"setup_cost": 10000, "monthly_operational": 500},
    }

    # Key cloud processors for comparison
    cloud_processors = [
        "Google Document AI",
        "GPT-5 Enhanced",
        "GPT-5 Mini Enhanced",
        "GPT-5 Nano Enhanced",
    ]

    df_cloud = df[df["Processor"].isin(cloud_processors)]

    if df_cloud.empty:
        print("No cloud cost data available")
        return

    # Time horizon (months)
    months = np.arange(1, 37)  # 3 years

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Break-even analysis at 1000 receipts/month
    volume_per_month = 1000

    # Plot self-hosted costs over time
    colors_self_hosted = ["#2E8B57", "#228B22", "#006400"]  # Green shades

    for i, (scenario, costs) in enumerate(self_hosted_scenarios.items()):
        total_costs = costs["setup_cost"] + months * costs["monthly_operational"]
        ax1.plot(
            months,
            total_costs,
            linewidth=2,
            label=scenario,
            color=colors_self_hosted[i],
            linestyle="--",
        )

    # Plot cloud costs over time
    colors_cloud = sns.color_palette("husl", len(df_cloud))

    for i, (_, row) in enumerate(df_cloud.iterrows()):
        processor = row["Processor"]
        monthly_cloud_cost = row["Avg Cost"] * volume_per_month
        total_costs = months * monthly_cloud_cost

        display_name = processor.replace("GPT-5 ", "G5 ").replace(
            "GPT-4o-mini", "G4o-m"
        )

        ax1.plot(
            months, total_costs, linewidth=2, label=display_name, color=colors_cloud[i]
        )

    ax1.set_xlabel("Months of Operation", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cumulative Cost (USD)", fontsize=12, fontweight="bold")
    ax1.set_title(
        "Break-even Analysis (1,000 receipts/month)", fontsize=13, fontweight="bold"
    )
    ax1.grid(True, alpha=0.3)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc="upper left")

    # Volume sensitivity analysis - break-even points
    volumes = [100, 500, 1000, 2500, 5000, 10000]

    # Calculate break-even months for each volume
    basic_self_hosted = self_hosted_scenarios["Basic Self-hosted"]

    breakeven_months = []
    google_costs = []
    gpt5_nano_costs = []

    google_cost_per_receipt = df[df["Processor"] == "Google Document AI"][
        "Avg Cost"
    ].iloc[0]
    gpt5_nano_cost_per_receipt = df[df["Processor"] == "GPT-5 Nano Enhanced"][
        "Avg Cost"
    ].iloc[0]

    for vol in volumes:
        google_monthly = google_cost_per_receipt * vol
        gpt5_nano_monthly = gpt5_nano_cost_per_receipt * vol

        google_costs.append(google_monthly)
        gpt5_nano_costs.append(gpt5_nano_monthly)

        # Break-even calculation: setup_cost + months * operational = months * cloud_cost
        # months * (cloud_cost - operational) = setup_cost
        # months = setup_cost / (cloud_cost - operational)

        if google_monthly > basic_self_hosted["monthly_operational"]:
            breakeven = basic_self_hosted["setup_cost"] / (
                google_monthly - basic_self_hosted["monthly_operational"]
            )
            breakeven_months.append(breakeven)
        else:
            breakeven_months.append(float("inf"))

    ax2.bar(range(len(volumes)), breakeven_months, alpha=0.7, color="#2E8B57")

    # Add value labels
    for i, months in enumerate(breakeven_months):
        if months != float("inf") and months < 100:
            ax2.text(
                i,
                months + 0.5,
                f"{months:.1f}mo",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        elif months == float("inf"):
            ax2.text(
                i, 5, "Never", ha="center", va="bottom", fontweight="bold", color="red"
            )

    ax2.set_xlabel("Monthly Receipt Volume", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Break-even Time (Months)", fontsize=12, fontweight="bold")
    ax2.set_title(
        "Break-even Time vs Google Document AI\n(Basic Self-hosted Setup)",
        fontsize=13,
        fontweight="bold",
    )
    ax2.set_xticks(range(len(volumes)))
    ax2.set_xticklabels([f"{v:,}" for v in volumes])
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_ylim(0, max([m for m in breakeven_months if m != float("inf")]) * 1.2)

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "breakeven_analysis.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


def main():
    results_dir = "/home/lukas/development/hhn/ba/results"
    output_dir = results_dir

    df = load_cost_data(results_dir)

    if df.empty:
        print("No cost data found!")
        return

    create_volume_cost_projection_chart(df, output_dir)

    create_breakeven_analysis_chart(df, output_dir)


if __name__ == "__main__":
    main()

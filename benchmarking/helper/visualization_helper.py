"""
Visualization helper functions for OCR benchmarking results.

This module contains helper functions to create visualizations for OCR processor
benchmark results, including performance comparisons, accuracy heatmaps, and
cost analysis charts.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import logging

from config_manager import get_logger


logger = get_logger(__name__)


def group_processors_by_model(processors: List[str]) -> List[str]:
    """
    Group and sort processors by their base model for better visualization.

    Args:
        processors: List of processor names

    Returns:
        List of processors sorted by model groups
    """
    model_groups = {
        "google": [],
        "gpt4o": [],
        "gpt5_mini": [],
        "gpt5_nano": [],
        "o3": [],
        "regex": [],
    }

    for processor in processors:
        processor_lower = processor.lower()
        if "google" in processor_lower or "document ai" in processor_lower:
            model_groups["google"].append(processor)
        elif "gpt-4o-mini" in processor_lower:
            model_groups["gpt4o"].append(processor)
        elif "gpt-5 mini" in processor_lower:
            model_groups["gpt5_mini"].append(processor)
        elif "gpt-5 nano" in processor_lower:
            model_groups["gpt5_nano"].append(processor)
        elif "o3-mini" in processor_lower:
            model_groups["o3"].append(processor)
        elif "regex" in processor_lower:
            model_groups["regex"].append(processor)
        else:
            # Default to gpt4o group for unknown processors
            model_groups["gpt4o"].append(processor)

    # Sort within each group and combine
    grouped_processors = []
    for group_name in ["google", "gpt4o", "gpt5_mini", "gpt5_nano", "o3", "regex"]:
        sorted_group = sorted(model_groups[group_name])
        grouped_processors.extend(sorted_group)

    return grouped_processors


def remove_outliers_iqr(
    data: np.ndarray, multiplier: float = 1.5
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Remove outliers using the IQR method.

    Args:
        data: Input data array
        multiplier: IQR multiplier for outlier bounds (default 1.5)

    Returns:
        Tuple of (filtered_data, outlier_mask) where outlier_mask indicates which values were outliers
    """
    if len(data) == 0:
        return data, np.array([], dtype=bool)

    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1

    lower_bound = q1 - multiplier * iqr
    upper_bound = q3 + multiplier * iqr

    outlier_mask = (data < lower_bound) | (data > upper_bound)
    filtered_data = data[~outlier_mask]

    if outlier_mask.any():
        logger.info(
            "Removed %d outliers (%.1f%%) from data. Range before: [%.2f, %.2f], after: [%.2f, %.2f]",
            outlier_mask.sum(),
            100 * outlier_mask.sum() / len(data),
            data.min(),
            data.max(),
            filtered_data.min() if len(filtered_data) > 0 else 0,
            filtered_data.max() if len(filtered_data) > 0 else 0,
        )

    return filtered_data, outlier_mask


def prepare_visualization_data(
    all_results: Dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare data for visualization from benchmark results with cache awareness.

    Args:
        all_results: Dictionary containing processor benchmark results

    Returns:
        Tuple of (viz_data DataFrame, processing_times DataFrame)
    """
    viz_data = []
    processing_times_data = []

    for processor_id, processor_data in all_results.items():
        successful_results = [
            r for r in processor_data["results"] if r.get("success", False)
        ]

        if successful_results:
            times = [r.get("processing_time_ms", 0) for r in successful_results]
            avg_time = sum(times) / len(times)

            # Store detailed time data for distribution plot with cache information
            for result in successful_results:
                time_ms = result.get("processing_time_ms", 0)
                time_entry = {
                    "processor": processor_data["processor_name"],
                    "time_ms": time_ms,
                }

                # Add cache information if available
                if "cache_status" in result:
                    time_entry["cache_status"] = result["cache_status"]
                if "ocr_time_ms" in result:
                    time_entry["ocr_time_ms"] = result["ocr_time_ms"]

                processing_times_data.append(time_entry)

            # Calculate cache statistics
            cache_hits = sum(
                1 for r in successful_results if r.get("cache_status") == "hit"
            )
            cache_misses = sum(
                1 for r in successful_results if r.get("cache_status") == "miss"
            )
            total_with_cache_info = cache_hits + cache_misses

            viz_entry = {
                "processor": processor_data["processor_name"],
                "success_rate": len(successful_results)
                / len(processor_data["results"]),
                "avg_processing_time_ms": avg_time,
                "total_cost": processor_data.get("total_cost", 0),
                "total_processed": len(processor_data["results"]),
            }

            # Add cache statistics if available
            if total_with_cache_info > 0:
                viz_entry["cache_hit_rate"] = cache_hits / total_with_cache_info
                viz_entry["cache_hits"] = cache_hits
                viz_entry["cache_misses"] = cache_misses

                # Calculate average times for cached vs non-cached
                cached_times = [
                    r.get("processing_time_ms", 0)
                    for r in successful_results
                    if r.get("cache_status") == "hit"
                ]
                uncached_times = [
                    r.get("processing_time_ms", 0)
                    for r in successful_results
                    if r.get("cache_status") == "miss"
                ]

                if cached_times:
                    viz_entry["avg_cached_time_ms"] = sum(cached_times) / len(
                        cached_times
                    )
                if uncached_times:
                    viz_entry["avg_uncached_time_ms"] = sum(uncached_times) / len(
                        uncached_times
                    )

            viz_data.append(viz_entry)

    return pd.DataFrame(viz_data), pd.DataFrame(processing_times_data)


def create_processing_time_distribution(
    ax, df_times: pd.DataFrame, df_results: pd.DataFrame
):
    """
    Create processing time distribution violin plot with cache-aware visualization.

    Args:
        ax: Matplotlib axis to plot on
        df_times: DataFrame with detailed processing times
        df_results: DataFrame with aggregated results
    """
    if not df_times.empty:
        processors = df_times["processor"].unique()
        # Group processors by model for better visualization
        processors = group_processors_by_model(processors.tolist())

        # Check if we have cache status information
        has_cache_info = "cache_status" in df_times.columns

        if has_cache_info:
            _create_cache_aware_time_distribution(ax, df_times, processors)
        else:
            _create_standard_time_distribution(ax, df_times, processors)
    else:
        ax.text(
            0.5,
            0.5,
            "No processing time data",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Processing Time Distribution")


def _create_cache_aware_time_distribution(
    ax, df_times: pd.DataFrame, processors: List[str]
):
    """Create cache-aware processing time distribution."""
    colors = [
        "#90EE90",
        "#87CEEB",
        "#D3D3D3",
    ]  # Light green (hit), light blue (miss), gray (unknown)
    cache_labels = ["Cache Hit", "Cache Miss", "Unknown/No Cache"]

    # Prepare data for each processor
    for i, processor in enumerate(processors):
        proc_data = df_times[df_times["processor"] == processor]

        # Separate by cache status
        cache_hits = proc_data[proc_data["cache_status"] == "hit"]["time_ms"].values
        cache_misses = proc_data[proc_data["cache_status"] == "miss"]["time_ms"].values
        unknown_cache = proc_data[
            proc_data["cache_status"].isna() | (proc_data["cache_status"] == "disabled")
        ]["time_ms"].values

        # Plot different cache statuses with different colors
        y_offset = i
        if len(cache_hits) > 0:
            ax.scatter(
                [y_offset] * len(cache_hits),
                cache_hits,
                color=colors[0],
                alpha=0.6,
                s=20,
                label=cache_labels[0] if i == 0 else "",
            )

        if len(cache_misses) > 0:
            # Remove outliers from cache misses for better visualization
            filtered_misses, outlier_mask = remove_outliers_iqr(cache_misses)
            ax.scatter(
                [y_offset] * len(filtered_misses),
                filtered_misses,
                color=colors[1],
                alpha=0.6,
                s=20,
                label=cache_labels[1] if i == 0 else "",
            )

            if outlier_mask.any():
                logger.info(
                    "Processor %s: Removed %d outliers from cache misses",
                    processor,
                    outlier_mask.sum(),
                )

        if len(unknown_cache) > 0:
            filtered_unknown, _ = remove_outliers_iqr(unknown_cache)
            ax.scatter(
                [y_offset] * len(filtered_unknown),
                filtered_unknown,
                color=colors[2],
                alpha=0.6,
                s=20,
                label=cache_labels[2] if i == 0 else "",
            )

        # Add cache hit rate annotation
        total_requests = len(proc_data)
        cache_hit_rate = (
            len(cache_hits) / total_requests * 100 if total_requests > 0 else 0
        )
        if cache_hit_rate > 0:
            ax.text(
                i,
                ax.get_ylim()[1] * 0.95,
                f"{cache_hit_rate:.0f}% cached",
                ha="center",
                va="top",
                fontsize=8,
                rotation=45,
            )

    ax.set_title("Processing Time Distribution (Cache-Aware)")
    ax.set_ylabel("Processing Time (ms)")
    ax.set_xticks(range(len(processors)))
    ax.set_xticklabels(processors, rotation=90, ha="right", fontsize=8)
    ax.legend()


def _create_standard_time_distribution(
    ax, df_times: pd.DataFrame, processors: List[str]
):
    """Create standard processing time distribution (fallback for no cache info)."""
    times_by_processor = []
    filtered_means = []
    outlier_counts = []

    for p in processors:
        original_times = df_times[df_times["processor"] == p]["time_ms"].values
        filtered_times, outlier_mask = remove_outliers_iqr(original_times)
        times_by_processor.append(
            filtered_times if len(filtered_times) > 0 else original_times
        )
        filtered_means.append(
            np.mean(filtered_times)
            if len(filtered_times) > 0
            else np.mean(original_times)
        )
        outlier_counts.append(outlier_mask.sum())

    # Create violin plot with filtered data
    if all(len(times) > 0 for times in times_by_processor):
        parts = ax.violinplot(
            times_by_processor, positions=range(len(processors)), showmeans=True
        )

    ax.set_title("Processing Time Distribution (Outliers Removed)")
    ax.set_ylabel("Processing Time (ms)")
    ax.set_xticks(range(len(processors)))
    ax.set_xticklabels(processors, rotation=90, ha="right", fontsize=8)

    # Add mean markers for filtered data
    for i, (processor_name, filtered_mean, outlier_count) in enumerate(
        zip(processors, filtered_means, outlier_counts)
    ):
        ax.scatter(
            i,
            filtered_mean,
            color="red",
            marker="D",
            s=50,
            zorder=10,
            label="Mean (filtered)" if i == 0 else "",
        )

    if len(processors) > 0:
        ax.legend()


def create_cost_comparison(ax, all_results: Dict[str, Any]):
    """
    Create total cost comparison bar chart with projection indicators.
    Shows actual costs with clear indication of projected costs for partial datasets.

    Args:
        ax: Matplotlib axis to plot on
        all_results: Dictionary containing processor benchmark results
    """
    cost_data = []
    outlier_info = {}
    projection_data = []

    for processor_id, processor_data in all_results.items():
        successful_results = [
            r for r in processor_data["results"] if r.get("success", False)
        ]
        if successful_results:
            costs = np.array([r.get("cost", 0) for r in successful_results])
            filtered_costs, outlier_mask = remove_outliers_iqr(costs)

            # Use filtered costs for total if we have any left after filtering
            if len(filtered_costs) > 0:
                total_cost = np.sum(filtered_costs)
                outlier_info[processor_data["processor_name"]] = outlier_mask.sum()
            else:
                # If all values were outliers, use original total
                total_cost = np.sum(costs)
                outlier_info[processor_data["processor_name"]] = 0

            # Check if this is projection data (GPT-5 full model)
            # The notebook loads files and the projection metadata is at root level
            is_projection = processor_data.get("is_projection", False)
            projected_total = processor_data.get("projected_total_cost", 0)
            actual_images = processor_data.get("actual_images", len(successful_results))
            projected_images = processor_data.get(
                "projected_images", len(successful_results)
            )

            # If not found at root, check first result for projection info
            if not is_projection and successful_results:
                first_result = successful_results[0]
                is_projection = first_result.get("is_projection_data", False)

                # For projections, use default 6x if no projected_total specified
                if is_projection and projected_total == 0:
                    projected_total = total_cost * 6
                    actual_images = len(successful_results)
                    projected_images = 300

            cost_data.append(
                {
                    "processor": processor_data["processor_name"],
                    "total_cost": total_cost,
                    "is_projection": is_projection,
                    "projected_total": projected_total if is_projection else total_cost,
                    "actual_images": actual_images,
                    "projected_images": projected_images,
                }
            )

    if cost_data:
        df_cost = pd.DataFrame(cost_data)
        # Group processors by model for better visualization
        grouped_processors = group_processors_by_model(df_cost["processor"].tolist())
        df_cost = (
            df_cost.set_index("processor").reindex(grouped_processors).reset_index()
        )

        colors = plt.cm.viridis(np.linspace(0, 1, len(df_cost)))

        # Create bars - show projected costs for projections, actual costs for others
        display_costs = []
        bar_patterns = []

        for idx, row in df_cost.iterrows():
            if row["is_projection"]:
                display_costs.append(row["projected_total"])
                bar_patterns.append("////")  # Hatched pattern for projections
            else:
                display_costs.append(row["total_cost"])
                bar_patterns.append(None)  # Solid for actual data

        bars = ax.bar(
            df_cost["processor"],
            display_costs,
            color=colors,
            alpha=0.7,
            edgecolor="black",
            linewidth=0.5,
            width=0.8,
        )

        # Apply hatching to projection bars
        for bar, pattern in zip(bars, bar_patterns):
            if pattern:
                bar.set_hatch(pattern)
                bar.set_alpha(0.5)  # More transparent for projections

        ax.set_title("Total Cost Comparison", fontsize=16, fontweight="bold")
        ax.set_ylabel("Total Cost ($)", fontsize=14, fontweight="bold")
        ax.tick_params(axis="x", rotation=90, labelsize=10)
        ax.tick_params(axis="y", labelsize=12)

        # Add padding at top for labels to avoid overlap with legend
        ax.set_ylim(0, max(display_costs) * 1.2)

        # Add value labels with consistent 2 decimal place formatting
        for bar, idx in zip(bars, df_cost.index):
            row = df_cost.iloc[idx]
            height = bar.get_height()

            if row["is_projection"]:
                # Show only projected cost for projections, no overlay
                projected_cost = row["projected_total"]

                # Main label showing projected cost
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + max(display_costs) * 0.01,
                    f"${projected_cost:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )
            else:
                # Regular cost label - rounded to 2 decimal places
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + max(display_costs) * 0.01,
                    f"${row['total_cost']:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )

            # Add outlier count annotation if outliers were removed
            if outlier_info.get(row["processor"], 0) > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    0,
                    f"({outlier_info[row['processor']]} outliers)",
                    ha="center",
                    va="top",
                    fontsize=6,
                    rotation=45,
                )

        # Add legend for projections
        if any(df_cost["is_projection"]):
            from matplotlib.patches import Patch

            legend_elements = [
                Patch(facecolor="gray", alpha=0.7, label="Actual costs (300 images)"),
                Patch(
                    facecolor="gray",
                    alpha=0.5,
                    hatch="////",
                    label="GPT-5 projected costs* (50→300 images)",
                ),
            ]
            ax.legend(handles=legend_elements, loc="upper right", fontsize=10)

    else:
        ax.text(
            0.5,
            0.5,
            "No cost data available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Total Cost Comparison")


def create_accuracy_chart(ax, comparison_results: Dict[str, Any]):
    """
    Create ground truth accuracy chart with error bars.

    Args:
        ax: Matplotlib axis to plot on
        comparison_results: Dictionary containing accuracy comparison results
    """
    if not comparison_results:
        ax.text(
            0.5,
            0.5,
            "No accuracy data available\n(Ground truth evaluation not performed)",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Ground Truth Accuracy (with Standard Deviation)")
        return

    accuracy_data = []
    for processor_id, comp_data in comparison_results.items():
        # Extract individual accuracy scores
        individual_accuracies = []
        if "comparisons" in comp_data and comp_data["comparisons"]:
            for c in comp_data["comparisons"]:
                if "overall_accuracy" in c:
                    individual_accuracies.append(c["overall_accuracy"] * 100)
                elif "accuracy" in c:
                    individual_accuracies.append(c["accuracy"] * 100)
                elif "combined_accuracy" in c:
                    individual_accuracies.append(c["combined_accuracy"] * 100)
                else:
                    individual_accuracies.append(comp_data.get("avg_accuracy", 0) * 100)

        if not individual_accuracies:
            individual_accuracies = [comp_data.get("avg_accuracy", 0) * 100]

        mean_accuracy = comp_data.get("avg_accuracy", 0) * 100
        std_accuracy = (
            np.std(individual_accuracies) if len(individual_accuracies) > 1 else 0
        )

        accuracy_data.append(
            {
                "processor": comp_data["processor_name"],
                "accuracy": mean_accuracy,
                "std": std_accuracy,
                "individual_scores": individual_accuracies,
            }
        )

    if accuracy_data:
        df_accuracy = pd.DataFrame(accuracy_data)
        # Group processors by model for better visualization
        grouped_processors = group_processors_by_model(
            df_accuracy["processor"].tolist()
        )
        df_accuracy = (
            df_accuracy.set_index("processor").reindex(grouped_processors).reset_index()
        )

        x_pos = np.arange(len(df_accuracy))
        colors = plt.cm.viridis(np.linspace(0, 1, len(df_accuracy)))

        # Create bar chart with error bars
        bars = ax.bar(
            x_pos,
            df_accuracy["accuracy"],
            yerr=df_accuracy["std"],
            color=colors,
            alpha=0.7,
            capsize=5,
            error_kw={"linewidth": 2, "ecolor": "black"},
        )

        ax.set_title("Ground Truth Accuracy (with Standard Deviation)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            df_accuracy["processor"], rotation=45, ha="right", fontsize=9
        )
        ax.set_ylim(0, 100)

        # Add value labels on bars
        for i, (bar, acc, std) in enumerate(
            zip(bars, df_accuracy["accuracy"], df_accuracy["std"])
        ):
            height = bar.get_height()
            # Show accuracy percentage rotated 90 degrees at fixed low position
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                10,
                f"{acc:.1f}%",
                ha="center",
                va="center",
                fontsize=14,
                rotation=90,
            )


def create_field_accuracy_heatmap(ax, comparison_results: Dict[str, Any]):
    """
    Create field-wise accuracy heatmap.

    Args:
        ax: Matplotlib axis to plot on
        comparison_results: Dictionary containing accuracy comparison results
    """
    if not comparison_results:
        ax.text(
            0.5,
            0.5,
            "No field accuracy data available\n(Ground truth evaluation not performed)",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Field-wise Accuracy Heatmap")
        return

    try:
        # Define the fields that are actually evaluated (only those counted in scoring)
        evaluated_fields = {
            "store_street",
            "store_city",
            "store_zip_code",
            "receipt_total",
            "subtotal",
            "tax_amount",
            "currency",
            # Note: transaction_date and transaction_time are often not counted due to missing ground truth
        }

        # Create field accuracy matrix
        field_accuracy_matrix = {}
        all_fields = set()

        # Debug: Log what we're working with
        logger.info(
            "DEBUG: Field accuracy heatmap - processing %d processors",
            len(comparison_results),
        )
        logger.info("DEBUG: Evaluated fields filter: %s", evaluated_fields)
        for processor_id, comp_data in list(comparison_results.items())[:1]:
            logger.info("DEBUG: Sample processor keys: %s", comp_data.keys())
            if comp_data.get("comparisons"):
                sample_comp = comp_data["comparisons"][0]
                logger.info("DEBUG: Sample comparison keys: %s", sample_comp.keys())
                # Log which fields are available vs which we're evaluating
                if "field_comparisons" in sample_comp:
                    available_fields = set(sample_comp["field_comparisons"].keys())
                    scored_fields = {
                        f
                        for f, details in sample_comp["field_comparisons"].items()
                        if details.get("counted_in_scoring", True)
                    }
                    logger.info("DEBUG: Available fields: %s", available_fields)
                    logger.info("DEBUG: Scored fields: %s", scored_fields)
                    logger.info(
                        "DEBUG: Filtered fields (scored + in evaluated_fields): %s",
                        scored_fields & evaluated_fields,
                    )

        # Collect all unique fields from all processors (only those that are scored)
        for processor_id, comp_data in comparison_results.items():
            processor_name = comp_data["processor_name"]
            field_accuracy_matrix[processor_name] = {}

            # Try multiple sources for field accuracy data
            field_data_found = False

            # Check if we have direct field_accuracies in comp_data (from evaluation_results)
            if "field_accuracies" in comp_data:
                logger.info(
                    "DEBUG: Found field_accuracies directly in %s with fields: %s",
                    processor_name,
                    list(comp_data["field_accuracies"].keys()),
                )
                field_accuracies = comp_data["field_accuracies"]
                for field_name, field_acc in field_accuracies.items():
                    # Only include fields that are in our evaluated fields set
                    if field_name in evaluated_fields:
                        all_fields.add(field_name)
                        if isinstance(field_acc, dict):
                            if field_acc.get("total_comparisons", 0) > 0:
                                # Use combined_accuracy if available, otherwise calculate as exact OR fuzzy success rate
                                if "combined_accuracy" in field_acc:
                                    combined_acc = field_acc["combined_accuracy"]
                                else:
                                    # Combined accuracy should be exact + fuzzy, not their average
                                    exact_acc = field_acc.get("exact_accuracy", 0)
                                    fuzzy_acc = field_acc.get("fuzzy_accuracy", 0)
                                    combined_acc = (
                                        exact_acc + fuzzy_acc
                                    )  # Success rate (exact OR fuzzy)
                                field_accuracy_matrix[processor_name][field_name] = (
                                    combined_acc * 100
                                )
                                logger.debug(
                                    "DEBUG: %s.%s = %.1f%% (exact: %.1f%%, fuzzy: %.1f%%)",
                                    processor_name,
                                    field_name,
                                    combined_acc * 100,
                                    field_acc.get("exact_accuracy", 0) * 100,
                                    field_acc.get("fuzzy_accuracy", 0) * 100,
                                )
                            else:
                                field_accuracy_matrix[processor_name][
                                    field_name
                                ] = np.nan
                                logger.debug(
                                    "DEBUG: %s.%s = N/A (no comparisons)",
                                    processor_name,
                                    field_name,
                                )
                        else:
                            # Direct value
                            field_accuracy_matrix[processor_name][field_name] = (
                                field_acc * 100
                            )
                            logger.debug(
                                "DEBUG: %s.%s = %.1f%% (direct value)",
                                processor_name,
                                field_name,
                                field_acc * 100,
                            )
                field_data_found = True

            # Fallback: aggregate from individual comparisons
            if not field_data_found and "comparisons" in comp_data:
                logger.info(
                    "DEBUG: Aggregating field data from comparisons for %s (%d comparisons available)",
                    processor_name,
                    len(comp_data["comparisons"]),
                )
                field_totals = {}
                comparison_count = 0

                for comparison in comp_data["comparisons"]:
                    comparison_count += 1
                    field_comparisons = comparison.get("field_comparisons", {})

                    for field_name, field_details in field_comparisons.items():
                        # Only include fields that are in our evaluated set AND counted in scoring
                        if field_name in evaluated_fields and field_details.get(
                            "counted_in_scoring", True
                        ):
                            all_fields.add(field_name)
                            if field_name not in field_totals:
                                field_totals[field_name] = {
                                    "exact": 0,
                                    "fuzzy": 0,
                                    "total": 0,
                                }

                            field_totals[field_name]["total"] += 1
                            if field_details.get("exact_match", False):
                                field_totals[field_name]["exact"] += 1
                            elif field_details.get("fuzzy_match", False):
                                field_totals[field_name]["fuzzy"] += 1

                # Calculate combined accuracies
                for field_name in field_totals:
                    total = field_totals[field_name]["total"]
                    if total > 0:
                        exact_matches = field_totals[field_name]["exact"]
                        fuzzy_matches = field_totals[field_name]["fuzzy"]
                        # Combined accuracy is the percentage of successful matches (exact OR fuzzy)
                        combined_acc = (exact_matches + fuzzy_matches) / total
                        field_accuracy_matrix[processor_name][field_name] = (
                            combined_acc * 100
                        )
                        logger.debug(
                            "DEBUG: Fallback %s.%s = %.1f%% (%d/%d exact, %d/%d fuzzy)",
                            processor_name,
                            field_name,
                            combined_acc * 100,
                            exact_matches,
                            total,
                            fuzzy_matches,
                            total,
                        )
                    else:
                        field_accuracy_matrix[processor_name][field_name] = np.nan
                        logger.debug(
                            "DEBUG: Fallback %s.%s = N/A (no data)",
                            processor_name,
                            field_name,
                        )

                if comparison_count > 0:
                    field_data_found = True
                    logger.info(
                        "DEBUG: Aggregated data from %d comparisons", comparison_count
                    )

            if not field_data_found:
                logger.warning(
                    "DEBUG: No field accuracy data found for %s", processor_name
                )

        if all_fields and any(field_accuracy_matrix.values()):
            # Convert to DataFrame for heatmap
            heatmap_data = []
            for processor_name in field_accuracy_matrix.keys():
                row = {"Processor": processor_name}
                for field in sorted(all_fields):
                    row[field] = field_accuracy_matrix[processor_name].get(
                        field, np.nan
                    )
                heatmap_data.append(row)

            df_heatmap = pd.DataFrame(heatmap_data).set_index("Processor")

            # Group processors by model for better visualization
            processor_names = df_heatmap.index.tolist()
            grouped_processors = group_processors_by_model(processor_names)
            df_heatmap = df_heatmap.reindex(grouped_processors)

            # Create heatmap
            sns.heatmap(
                df_heatmap,
                annot=True,
                fmt=".1f",
                cmap="RdYlGn",
                vmin=0,
                vmax=100,
                cbar_kws={"label": "Accuracy (%)"},
                ax=ax,
                linewidths=0.5,
                annot_kws={"size": 14},
            )

            ax.set_title("Field-wise Accuracy Heatmap")
            ax.set_xlabel("Fields")
            ax.set_ylabel("Processors")
        else:
            ax.text(
                0.5,
                0.5,
                "No field accuracy data available",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title("Field-wise Accuracy Heatmap")
    except Exception as e:
        logger.error("Error creating field accuracy heatmap: %s", e)
        ax.text(
            0.5,
            0.5,
            f"Error creating heatmap: {str(e)}",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Field-wise Accuracy Heatmap")


def create_benchmark_visualization(
    all_results: Dict[str, Any],
    comparison_results: Optional[Dict[str, Any]] = None,
    results_dir: str = "../results",
) -> Path:
    """
    Create comprehensive benchmark visualization with all charts.

    Args:
        all_results: Dictionary containing processor benchmark results
        comparison_results: Optional dictionary containing accuracy comparison results
        results_dir: Directory to save the visualization

    Returns:
        Path to the saved visualization file
    """
    if not all_results:
        logger.warning("No results available for visualization")
        return None

    logger.info(
        "Generating comprehensive visualization plots for %d processors",
        len(all_results),
    )

    # Prepare data for visualization
    df_results, df_times = prepare_visualization_data(all_results)

    # Create enhanced visualizations as separate figures
    plt.style.use("default")

    # 1. Processing Time Distribution
    fig1, ax1 = plt.subplots(1, 1, figsize=(12, 8))
    create_processing_time_distribution(ax1, df_times, df_results)
    plt.tight_layout()
    plt.show()

    # 2. Cost per Document Comparison
    fig2, ax2 = plt.subplots(1, 1, figsize=(12, 8))
    create_cost_comparison(ax2, all_results)
    plt.tight_layout()
    plt.show()

    # 3. Ground Truth Accuracy with Error Bars
    fig3, ax3 = plt.subplots(1, 1, figsize=(12, 8))
    create_accuracy_chart(ax3, comparison_results)
    plt.tight_layout()
    plt.show()

    # 4. Field-wise Accuracy Heatmap
    fig4, ax4 = plt.subplots(1, 1, figsize=(12, 8))
    create_field_accuracy_heatmap(ax4, comparison_results)
    plt.tight_layout()
    plt.show()

    logger.info(
        "All visualization plots displayed separately. Save them manually as needed."
    )
    return None


def create_line_item_heatmap(
    comparison_results: Dict[str, Any],
    results_dir: str = "../results",
    evaluation_results: Optional[Dict[str, Any]] = None,
) -> Optional[Path]:
    """
    Create line item field-wise accuracy heatmap.

    Args:
        comparison_results: Dictionary containing accuracy comparison results
        results_dir: Directory to save the heatmap
        evaluation_results: Optional dictionary containing evaluation results

    Returns:
        Path to the saved heatmap file, or None if no data available
    """
    if not comparison_results:
        logger.warning(
            "No comparison results available for line item field visualization"
        )
        return None

    try:
        # Extract line item field accuracies (only fields that are actually evaluated)
        line_item_processors = []
        line_item_fields = [
            "item_name",
            "item_amount",
            "item_price_per_unit",
            "item_subtotal",
            "item_taxclass",
        ]
        line_item_accuracy_matrix = {}

        # Debug: Log the structure of comparison_results
        logger.info(
            "DEBUG: Creating line item heatmap with %d processors",
            len(comparison_results),
        )
        for processor_id, comp_data in list(comparison_results.items())[
            :1
        ]:  # Just log first one
            logger.info("DEBUG: Sample processor data keys: %s", comp_data.keys())
            if comp_data.get("comparisons"):
                sample_comparison = comp_data["comparisons"][0]
                logger.info(
                    "DEBUG: Sample comparison keys: %s", sample_comparison.keys()
                )
                # Look for any field containing 'line_item' or 'item'
                line_item_related = [
                    k for k in sample_comparison.keys() if "item" in k.lower()
                ]
                logger.info("DEBUG: Line item related fields: %s", line_item_related)

        # Try both comparison_results and evaluation_results for line item data
        data_sources = []
        if comparison_results:
            data_sources.append(("comparison_results", comparison_results))
        if evaluation_results:
            data_sources.append(("evaluation_results", evaluation_results))

        # Prioritize comparison_results for line item data as it has new detailed matching
        data_source = None
        source_name = None

        if comparison_results:
            # Check if comparison results have the new matching_details structure
            sample_processor = next(iter(comparison_results.values()))
            if "comparisons" in sample_processor:
                sample_comparison = (
                    sample_processor["comparisons"][0]
                    if sample_processor["comparisons"]
                    else {}
                )
                if (
                    "line_item_comparisons" in sample_comparison
                    and "matching_details" in sample_comparison["line_item_comparisons"]
                ):
                    data_source = comparison_results
                    source_name = "comparison_results"
                    logger.info(
                        "DEBUG: Using comparison_results for line item data (has new detailed matching)"
                    )

        if not data_source and evaluation_results:
            # Fallback to evaluation_results if no new detailed data
            sample_processor = next(iter(evaluation_results.values()))
            if "line_item_field_accuracies" in sample_processor:
                data_source = evaluation_results
                source_name = "evaluation_results"
                logger.info(
                    "DEBUG: Using evaluation_results for line item data (fallback)"
                )

        if not data_source:
            logger.warning("No line item data found in any source")
            return None

        for processor_id, comp_data in data_source.items():
            processor_name = comp_data["processor_name"]
            line_item_processors.append(processor_name)
            line_item_accuracy_matrix[processor_name] = {}

            # Check if we have direct line_item_field_accuracies
            if "line_item_field_accuracies" in comp_data:
                logger.info(
                    "DEBUG: Found direct line_item_field_accuracies for %s",
                    processor_name,
                )
                line_item_field_accuracies = comp_data["line_item_field_accuracies"]
                for field in line_item_fields:
                    if field in line_item_field_accuracies:
                        accuracy = line_item_field_accuracies[field]
                        if isinstance(accuracy, dict):
                            # Check if there were actual comparisons
                            total_comparisons = accuracy.get("total_comparisons", 0)
                            if total_comparisons > 0:
                                # Use combined_accuracy if available, otherwise calculate
                                combined_acc = accuracy.get("combined_accuracy")
                                if combined_acc is None:
                                    exact_acc = accuracy.get("exact_accuracy", 0) or 0
                                    fuzzy_acc = accuracy.get("fuzzy_accuracy", 0) or 0
                                    combined_acc = (exact_acc + fuzzy_acc) / 2
                                line_item_accuracy_matrix[processor_name][field] = (
                                    combined_acc * 100
                                )
                            else:
                                # No comparisons - this field wasn't evaluated for this processor
                                line_item_accuracy_matrix[processor_name][
                                    field
                                ] = np.nan
                        else:
                            # Direct value
                            line_item_accuracy_matrix[processor_name][field] = (
                                accuracy * 100 if accuracy is not None else np.nan
                            )
                    else:
                        line_item_accuracy_matrix[processor_name][field] = np.nan
                continue

            # Fall back to aggregating from individual comparisons
            field_totals = {
                field: {"exact": 0, "fuzzy": 0, "total": 0}
                for field in line_item_fields
            }

            for comparison in comp_data.get("comparisons", []):
                # Check for new detailed matching structure
                if "line_item_comparisons" in comparison:
                    line_item_comparisons = comparison["line_item_comparisons"]
                    if "matching_details" in line_item_comparisons:
                        # Aggregate from detailed field comparisons
                        matching_details = line_item_comparisons["matching_details"]
                        for detail in matching_details:
                            field_name = detail.get("field_name")
                            if field_name in line_item_fields:
                                # Only count fields that are marked as counted in scoring
                                if detail.get("counted_in_scoring", True):
                                    field_totals[field_name]["total"] += 1
                                    if detail.get("exact_match", False):
                                        field_totals[field_name]["exact"] += 1
                                    elif detail.get("fuzzy_match", False):
                                        field_totals[field_name]["fuzzy"] += 1
                        continue

                # Try legacy locations for line item metrics
                line_item_metrics = None
                if "line_item_field_metrics" in comparison:
                    line_item_metrics = comparison["line_item_field_metrics"]
                elif "line_item_metrics" in comparison:
                    line_item_metrics = comparison["line_item_metrics"]

                if line_item_metrics:
                    for field in line_item_fields:
                        field_data = line_item_metrics.get(field, {})
                        field_totals[field]["exact"] += field_data.get(
                            "exact_matches", 0
                        )
                        field_totals[field]["fuzzy"] += field_data.get(
                            "fuzzy_matches", 0
                        )
                        field_totals[field]["total"] += field_data.get(
                            "total_comparisons", 0
                        )

            # Calculate combined accuracies for each field
            for field in line_item_fields:
                total_comparisons = field_totals[field]["total"]
                if total_comparisons > 0:
                    exact_matches = field_totals[field]["exact"]
                    fuzzy_matches = field_totals[field]["fuzzy"]
                    # Combined accuracy is success rate (exact OR fuzzy)
                    combined_acc = (exact_matches + fuzzy_matches) / total_comparisons
                    line_item_accuracy_matrix[processor_name][field] = (
                        combined_acc * 100
                    )
                else:
                    line_item_accuracy_matrix[processor_name][field] = np.nan

        if line_item_processors and line_item_fields:
            # Create DataFrame for heatmap
            line_item_heatmap_data = []
            for processor in line_item_processors:
                row = [
                    line_item_accuracy_matrix[processor].get(field, np.nan)
                    for field in line_item_fields
                ]
                line_item_heatmap_data.append(row)

            line_item_heatmap_df = pd.DataFrame(
                line_item_heatmap_data,
                index=line_item_processors,
                columns=line_item_fields,
            )

            # Group processors by model for better visualization
            grouped_processors = group_processors_by_model(line_item_processors)
            line_item_heatmap_df = line_item_heatmap_df.reindex(grouped_processors)

            # Update the processor list to match the new order
            line_item_processors = grouped_processors

            # Create the heatmap with larger figure size to accommodate long processor names
            plt.figure(figsize=(12, 10))

            # Create a mask for NaN values
            mask = line_item_heatmap_df.isnull()

            # Create heatmap with NaN handling
            sns.heatmap(
                line_item_heatmap_df,
                annot=True,
                fmt=".1f",
                cmap="RdYlGn",
                cbar_kws={"label": "Accuracy (%)"},
                vmin=0,
                vmax=100,
                mask=mask,
                cbar=True,
                annot_kws={"size": 14},  # Increased annotation text size
            )

            # Add text for NaN values
            for i, processor in enumerate(line_item_processors):
                for j, field in enumerate(line_item_fields):
                    if pd.isna(line_item_heatmap_df.iloc[i, j]):
                        plt.text(
                            j + 0.5,
                            i + 0.5,
                            "N/A",
                            ha="center",
                            va="center",
                            color="gray",
                            fontweight="bold",
                        )

            plt.title(
                "Line Item Field-wise Accuracy Heatmap", fontsize=14, fontweight="bold"
            )
            plt.xlabel("Line Item Fields", fontsize=11)
            plt.ylabel("Processors", fontsize=11)
            plt.xticks(rotation=45, ha="right", fontsize=10)
            plt.yticks(rotation=0, fontsize=9)  # Keep y-labels horizontal but smaller
            plt.tight_layout()

            # Save the heatmap
            line_item_viz_file = (
                Path(results_dir) / "line_item_field_accuracy_heatmap.png"
            )
            plt.savefig(line_item_viz_file, dpi=300, bbox_inches="tight")
            logger.info(
                "Line item field accuracy heatmap saved to: %s", line_item_viz_file
            )

            plt.show()

            # Print summary statistics
            print("\n=== LINE ITEM FIELD ACCURACY SUMMARY ===")
            print(
                "Note: N/A indicates processor doesn't perform detailed line item field evaluation"
            )

            for field in line_item_fields:
                field_scores = [
                    line_item_accuracy_matrix[proc][field]
                    for proc in line_item_processors
                    if not pd.isna(line_item_accuracy_matrix[proc][field])
                ]
                na_count = sum(
                    1
                    for proc in line_item_processors
                    if pd.isna(line_item_accuracy_matrix[proc][field])
                )

                if field_scores:
                    avg_score = np.mean(field_scores)
                    best_idx = np.argmax(
                        [
                            (
                                line_item_accuracy_matrix[proc][field]
                                if not pd.isna(line_item_accuracy_matrix[proc][field])
                                else -1
                            )
                            for proc in line_item_processors
                        ]
                    )
                    best_processor = line_item_processors[best_idx]
                    best_score = max(field_scores)
                    print(
                        f"{field.upper():15s}: Avg {avg_score:5.1f}% | Best: {best_processor} ({best_score:.1f}%) | N/A: {na_count}/{len(line_item_processors)}"
                    )
                else:
                    print(
                        f"{field.upper():15s}: All N/A ({na_count}/{len(line_item_processors)} processors don't evaluate this field)"
                    )

            return line_item_viz_file
        else:
            logger.warning("No line item field data available for visualization")
            return None

    except Exception as e:
        logger.error("Error creating line item field heatmap: %s", e)
        return None

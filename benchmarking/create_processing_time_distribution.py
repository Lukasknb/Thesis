#!/usr/bin/env python3
"""
Standalone script to create processing time distribution visualization.

This script generates the same processing time distribution chart as used in the comprehensive
benchmark visualization, showing time distributions with outliers removed.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Any, Tuple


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

    return filtered_data, outlier_mask


def group_processors_by_model(processors: List[str]) -> List[str]:
    """
    Group and sort processors by their base model for better visualization.
    
    Args:
        processors: List of processor names
        
    Returns:
        List of processors sorted by model groups
    """
    model_groups = {
        'google': [],
        'gpt4o': [],
        'gpt5_mini': [],
        'gpt5_nano': [],
        'o3': [],
        'regex': []
    }
    
    for processor in processors:
        processor_lower = processor.lower()
        if 'google' in processor_lower or 'document ai' in processor_lower:
            model_groups['google'].append(processor)
        elif 'gpt-4o-mini' in processor_lower:
            model_groups['gpt4o'].append(processor)
        elif 'gpt-5 mini' in processor_lower:
            model_groups['gpt5_mini'].append(processor)
        elif 'gpt-5 nano' in processor_lower:
            model_groups['gpt5_nano'].append(processor)
        elif 'o3-mini' in processor_lower:
            model_groups['o3'].append(processor)
        elif 'regex' in processor_lower:
            model_groups['regex'].append(processor)
    
    # Flatten in order, maintaining the grouping
    ordered_processors = []
    for group in ['google', 'gpt4o', 'gpt5_mini', 'gpt5_nano', 'o3', 'regex']:
        ordered_processors.extend(sorted(model_groups[group]))
    
    return ordered_processors


def load_all_results(results_dir: str = "../results") -> Dict[str, Any]:
    """
    Load all benchmark results from JSON files.
    
    Args:
        results_dir: Directory containing result files
        
    Returns:
        Dictionary containing all processor results
    """
    results_path = Path(results_dir)
    all_results = {}
    
    # Look for result files
    result_files = list(results_path.glob("results_*.json"))
    
    for file_path in result_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            # Extract processor name from filename
            filename = file_path.stem
            processor_id = filename.replace("results_", "")
            
            # Get processor name and results from JSON structure
            processor_name = data.get("processor_name", processor_id.replace("_", "-").title())
            results_data = data.get("results", [])
            
            # Handle cases where processor_name needs formatting
            if "google" in processor_id.lower():
                processor_name = "Google Document AI"
            elif "gpt4o" in processor_id.lower():
                processor_name = processor_name.replace("Gpt4O", "GPT-4o")
            elif "gpt5" in processor_id.lower():
                processor_name = processor_name.replace("Gpt5", "GPT-5")
            elif "o3" in processor_id.lower():
                processor_name = processor_name.replace("O3", "O3")
            elif "regex" in processor_id.lower():
                processor_name = "Regex-based Extraction"
                
            all_results[processor_id] = {
                "processor_name": processor_name,
                "results": results_data
            }
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    return all_results


def prepare_processing_times_data(all_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Prepare processing times data for visualization.
    
    Args:
        all_results: Dictionary containing processor benchmark results
        
    Returns:
        DataFrame with processing times
    """
    processing_times_data = []
    
    for processor_id, processor_data in all_results.items():
        successful_results = [
            r for r in processor_data["results"] if r.get("success", False)
        ]
        
        for result in successful_results:
            # Try both field names for processing time
            processing_time = result.get("processing_time_ms", result.get("processing_time", 0))
            if "processing_time_ms" not in result and "processing_time" in result:
                processing_time = processing_time * 1000  # Convert to ms if needed
                
            if processing_time > 0:
                processing_times_data.append({
                    "processor": processor_data["processor_name"],
                    "time_ms": processing_time,
                    "cache_status": result.get("cache_status", "unknown")
                })
    
    return pd.DataFrame(processing_times_data)


def create_standard_time_distribution(ax, df_times: pd.DataFrame, processors: List[str]):
    """Create standard processing time distribution (fallback for no cache info)."""
    times_by_processor = []
    filtered_means = []
    outlier_counts = []

    for p in processors:
        original_times = df_times[df_times["processor"] == p]["time_ms"].values
        if len(original_times) == 0:
            continue
            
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
    if times_by_processor and all(len(times) > 0 for times in times_by_processor):
        parts = ax.violinplot(
            times_by_processor, positions=range(len(processors)), showmeans=True
        )

    ax.set_title("Processing Time Distribution (Outliers Removed)")
    ax.set_ylabel("Processing Time (ms)")
    ax.set_xticks(range(len(processors)))
    ax.set_xticklabels(processors, rotation=90, ha='right', fontsize=8)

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


def create_cache_aware_time_distribution(ax, df_times: pd.DataFrame, processors: List[str]):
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
                print(
                    f"Processor {processor}: Removed {outlier_mask.sum()} outliers from cache misses"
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
        if total_requests > 0:
            cache_hit_rate = len(cache_hits) / total_requests * 100
            if cache_hit_rate > 0:
                ax.text(
                    i,
                    ax.get_ylim()[1] * 0.9,
                    f"{cache_hit_rate:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color="darkgreen",
                    fontweight="bold",
                )

    ax.set_title("Processing Time Distribution (Outliers Removed)")
    ax.set_ylabel("Processing Time (ms)")
    ax.set_xticks(range(len(processors)))
    ax.set_xticklabels(processors, rotation=90, ha='right', fontsize=8)

    # Add legend
    ax.legend(loc='upper right', fontsize=8)


def create_processing_time_distribution(all_results: Dict[str, Any]) -> plt.Figure:
    """
    Create processing time distribution visualization.

    Args:
        all_results: Dictionary containing processor benchmark results
        
    Returns:
        Matplotlib figure
    """
    # Prepare data
    df_times = prepare_processing_times_data(all_results)
    
    if df_times.empty:
        print("No processing time data available")
        return None

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    processors = df_times["processor"].unique()
    # Group processors by model for better visualization
    processors = group_processors_by_model(processors.tolist())

    # Check if we have cache status information
    has_cache_info = "cache_status" in df_times.columns and df_times["cache_status"].notna().any()

    if has_cache_info:
        create_cache_aware_time_distribution(ax, df_times, processors)
    else:
        create_standard_time_distribution(ax, df_times, processors)
    
    plt.tight_layout()
    return fig


def main():
    """Main function to generate and save the processing time distribution chart."""
    print("Loading benchmark results...")
    all_results = load_all_results()
    
    if not all_results:
        print("No results found!")
        return
    
    print(f"Found {len(all_results)} processors")
    
    print("Creating processing time distribution visualization...")
    fig = create_processing_time_distribution(all_results)
    
    if fig is None:
        print("Failed to create visualization")
        return
    
    # Save the figure
    output_path = Path("../results/standalone_processing_time_distribution.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Processing time distribution saved to: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Standalone script to create total cost comparison visualization.

This script generates the same cost comparison chart as used in the comprehensive
benchmark visualization, showing actual vs projected costs with clear visual
indicators for data projections.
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
                "results": results_data,
                "is_projection": len(results_data) == 50,  # GPT-5 models have 50 samples
                "actual_images": len(results_data),
                "projected_images": 300,
                "projected_total_cost": 0  # Will be calculated
            }
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            continue
    
    return all_results


def create_cost_comparison(all_results: Dict[str, Any]) -> plt.Figure:
    """
    Create total cost comparison bar chart with projection indicators.
    Shows actual costs with clear indication of projected costs for partial datasets.

    Args:
        all_results: Dictionary containing processor benchmark results
        
    Returns:
        Matplotlib figure
    """
    cost_data = []
    outlier_info = {}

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
            is_projection = processor_data.get("is_projection", False)
            projected_total = processor_data.get("projected_total_cost", 0)
            actual_images = processor_data.get("actual_images", len(successful_results))
            projected_images = processor_data.get("projected_images", len(successful_results))
            
            # For projections, calculate 6x projection if no projected_total specified
            if is_projection and projected_total == 0:
                projected_total = total_cost * 6
                actual_images = len(successful_results)  
                projected_images = 300

            cost_data.append({
                "processor": processor_data["processor_name"], 
                "total_cost": total_cost,
                "is_projection": is_projection,
                "projected_total": projected_total if is_projection else total_cost,
                "actual_images": actual_images,
                "projected_images": projected_images
            })

    if not cost_data:
        print("No cost data available")
        return None

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    
    df_cost = pd.DataFrame(cost_data)
    # Group processors by model for better visualization
    grouped_processors = group_processors_by_model(df_cost["processor"].tolist())
    df_cost = df_cost.set_index("processor").reindex(grouped_processors).reset_index()
    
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
        df_cost["processor"], display_costs, 
        color=colors, alpha=0.7, 
        edgecolor='black', linewidth=0.5,
        width=0.8
    )
    
    # Apply hatching to projection bars
    for bar, pattern in zip(bars, bar_patterns):
        if pattern:
            bar.set_hatch(pattern)
            bar.set_alpha(0.5)  # More transparent for projections

    ax.set_title("Total Cost Comparison")
    ax.set_ylabel("Total Cost ($)")
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    
    # Add padding at top for labels to avoid overlap with legend
    ax.set_ylim(0, max(display_costs) * 1.2)

    # Add value labels with consistent 2 decimal place formatting
    for bar, idx in zip(bars, df_cost.index):
        row = df_cost.iloc[idx]
        height = bar.get_height()
        
        # Format cost value
        if height >= 1:
            cost_text = f"${height:.2f}"
        else:
            cost_text = f"${height:.2f}"
        
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max(display_costs) * 0.01,
            cost_text,
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=0
        )

    # Add legend to distinguish actual vs projected costs
    legend_elements = []
    if any(df_cost["is_projection"]):
        from matplotlib.patches import Rectangle
        legend_elements.append(
            Rectangle((0, 0), 1, 1, facecolor='gray', alpha=0.7, 
                     label=f'Actual costs ({df_cost[~df_cost["is_projection"]]["actual_images"].iloc[0] if not df_cost[~df_cost["is_projection"]].empty else 300} images)')
        )
        legend_elements.append(
            Rectangle((0, 0), 1, 1, facecolor='gray', alpha=0.5, hatch='/////',
                     label=f'GPT-5 projected costs* ({df_cost[df_cost["is_projection"]]["actual_images"].iloc[0]}→{df_cost[df_cost["is_projection"]]["projected_images"].iloc[0]} images)')
        )
        ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    return fig


def main():
    """Main function to generate and save the cost comparison chart."""
    print("Loading benchmark results...")
    all_results = load_all_results()
    
    if not all_results:
        print("No results found!")
        return
    
    print(f"Found {len(all_results)} processors")
    
    print("Creating cost comparison visualization...")
    fig = create_cost_comparison(all_results)
    
    if fig is None:
        print("Failed to create visualization")
        return
    
    # Save the figure
    output_path = Path("../results/standalone_cost_comparison.png")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Cost comparison saved to: {output_path}")
    
    plt.show()


if __name__ == "__main__":
    main()
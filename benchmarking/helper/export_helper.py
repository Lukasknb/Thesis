"""
Export helper functions for OCR benchmarking results.

This module contains helper functions to export OCR processor benchmark results
to various formats including JSON, CSV, and detailed evaluation reports.
"""

import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any, Optional
import logging

# Import the standardized schema types
from benchmark_schema import (
    AllResultsSchema,
    ProcessorResultsSchema,
    BenchmarkResultSchema,
    validate_all_results,
)
from config_manager import get_logger


logger = get_logger(__name__)


def export_individual_processor_results(
    all_results: AllResultsSchema,
    results_dir: str,
    test_images: Optional[List] = None,
    evaluation_mode: bool = False,
    evaluation_results: Optional[Dict[str, Any]] = None,
    comparison_results: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """
    Export individual processor results to separate JSON files.

    Args:
        all_results: Dictionary containing all processor benchmark results
        results_dir: Directory to save results files
        test_images: List of test images processed
        evaluation_mode: Whether evaluation was performed
        evaluation_results: Ground truth evaluation results
        comparison_results: Inline comparison results

    Returns:
        List of paths to exported files
    """
    exported_files = []

    logger.info("Exporting individual processor results to JSON files")

    for processor_id, processor_data in all_results.items():
        processor_file = Path(results_dir) / f"results_{processor_id}.json"

        export_data = {
            "processor_id": processor_id,
            "processor_name": processor_data["processor_name"],
            "benchmark_metadata": {
                "timestamp": pd.Timestamp.now().isoformat(),
                "total_images": len(test_images) if test_images else 0,
                "total_time_seconds": processor_data["total_time"],
                "evaluation_mode": evaluation_mode,
            },
            "results": processor_data["results"],
        }

        # Add evaluation results if available
        if evaluation_results and processor_id in evaluation_results:
            export_data["ground_truth_evaluation"] = evaluation_results[processor_id]

        # Add inline comparison results if available
        if comparison_results and processor_id in comparison_results:
            export_data["inline_comparisons"] = comparison_results[processor_id]

        with open(processor_file, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False, default=str)

        exported_files.append(processor_file)
        logger.info(
            "Exported results for %s to: %s",
            processor_data["processor_name"],
            processor_file,
        )

    return exported_files


def export_combined_comparison_results(
    all_results: Dict[str, Any],
    results_dir: str,
    test_images: Optional[List] = None,
    evaluation_mode: bool = False,
    webapp_integration: bool = False,
    ground_truth_available: bool = False,
    evaluation_results: Optional[Dict[str, Any]] = None,
    comparison_results: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Export combined comparison results to a single JSON file.

    Args:
        all_results: Dictionary containing all processor benchmark results
        results_dir: Directory to save results file
        test_images: List of test images processed
        evaluation_mode: Whether evaluation was performed
        webapp_integration: Whether webapp integration is available
        ground_truth_available: Whether ground truth data is available
        evaluation_results: Ground truth evaluation results
        comparison_results: Inline comparison results

    Returns:
        Path to the exported comparison file
    """
    comparison_file = Path(results_dir) / "benchmark_comparison.json"

    # Use inline comparison results as the primary evaluation data if available
    # since it has been verified to be correct
    if comparison_results and evaluation_mode:
        # Convert inline comparison format to evaluation format for consistency
        converted_eval_results = {}
        for processor_id, comp_data in comparison_results.items():
            if "comparisons" in comp_data and comp_data["comparisons"]:
                # Aggregate field accuracies from all comparisons
                field_accuracies = {}
                for comparison in comp_data["comparisons"]:
                    for field_name, field_data in comparison.get(
                        "field_comparisons", {}
                    ).items():
                        if field_data.get("counted_in_scoring", True):
                            if field_name not in field_accuracies:
                                field_accuracies[field_name] = {
                                    "exact_matches": 0,
                                    "fuzzy_matches": 0,
                                    "total_comparisons": 0,
                                }
                            field_accuracies[field_name]["total_comparisons"] += 1
                            if field_data.get("exact_match", False):
                                field_accuracies[field_name]["exact_matches"] += 1
                            if field_data.get("fuzzy_match", False):
                                field_accuracies[field_name]["fuzzy_matches"] += 1

                # Calculate accuracies
                for field_name, stats in field_accuracies.items():
                    total = stats["total_comparisons"]
                    if total > 0:
                        stats["exact_accuracy"] = stats["exact_matches"] / total
                        stats["fuzzy_accuracy"] = stats["fuzzy_matches"] / total
                        stats["combined_accuracy"] = (
                            stats["exact_accuracy"] + stats["fuzzy_accuracy"]
                        ) / 2
                    else:
                        stats["exact_accuracy"] = 0.0
                        stats["fuzzy_accuracy"] = 0.0
                        stats["combined_accuracy"] = 0.0

                # Calculate line item accuracy from comparison data
                line_item_accuracy = 0.0
                line_item_field_accuracies = {}
                for comparison in comp_data["comparisons"]:
                    line_metrics = comparison.get("line_item_comparisons", {})
                    if line_metrics:
                        line_item_accuracy = line_metrics.get("total_accuracy", 0.0)
                        # Note: line_item_field_accuracies would need more detailed extraction
                        break

                converted_eval_results[processor_id] = {
                    "processor_name": comp_data["processor_name"],
                    "avg_accuracy": comp_data.get("avg_accuracy", 0.0),
                    "line_item_accuracy": line_item_accuracy,
                    "successful_processed": len(comp_data.get("comparisons", [])),
                    "total_processed": len(comp_data.get("comparisons", [])),
                    "field_accuracies": field_accuracies,
                    "line_item_field_accuracies": line_item_field_accuracies,
                    "comparisons": comp_data.get("comparisons", []),
                }

        # Use the converted inline comparison results as evaluation results
        evaluation_results = converted_eval_results

    comparison_data = {
        "benchmark_metadata": {
            "timestamp": pd.Timestamp.now().isoformat(),
            "framework_version": "2.0.0",
            "total_processors": len(all_results),
            "total_images": len(test_images) if test_images else 0,
            "evaluation_mode": evaluation_mode,
            "webapp_integration": webapp_integration,
            "ground_truth_available": ground_truth_available,
        },
        "processor_summary": {},
        "evaluation_results": evaluation_results if evaluation_results else {},
        "inline_comparisons": comparison_results if comparison_results else {},
    }

    # Add processor summaries
    for processor_id, processor_data in all_results.items():
        successful = [r for r in processor_data["results"] if r["success"]]
        failed = [r for r in processor_data["results"] if not r["success"]]

        summary = {
            "processor_name": processor_data["processor_name"],
            "total_processed": len(processor_data["results"]),
            "successful": len(successful),
            "failed": len(failed),
            "success_rate": (
                len(successful) / len(processor_data["results"])
                if processor_data["results"]
                else 0
            ),
            "total_time_seconds": processor_data["total_time"],
        }

        if successful:
            summary["average_processing_time_ms"] = sum(
                r["processing_time_ms"] for r in successful
            ) / len(successful)
            summary["total_cost"] = sum(r["cost"] for r in successful if r["cost"])

            # Add cache statistics if available
            cache_hits = sum(1 for r in successful if r.get("cache_status") == "hit")
            cache_misses = sum(1 for r in successful if r.get("cache_status") == "miss")
            total_with_cache_info = cache_hits + cache_misses

            if total_with_cache_info > 0:
                summary["cache_statistics"] = {
                    "cache_hits": cache_hits,
                    "cache_misses": cache_misses,
                    "cache_hit_rate": cache_hits / total_with_cache_info,
                    "total_requests_with_cache_info": total_with_cache_info,
                }

                # Separate timing statistics for cached vs non-cached
                cached_times = [
                    r["processing_time_ms"]
                    for r in successful
                    if r.get("cache_status") == "hit"
                ]
                uncached_times = [
                    r["processing_time_ms"]
                    for r in successful
                    if r.get("cache_status") == "miss"
                ]
                ocr_times = [
                    r.get("ocr_time_ms")
                    for r in successful
                    if r.get("ocr_time_ms") is not None
                ]

                if cached_times:
                    summary["cache_statistics"]["avg_cached_time_ms"] = sum(
                        cached_times
                    ) / len(cached_times)
                if uncached_times:
                    summary["cache_statistics"]["avg_uncached_time_ms"] = sum(
                        uncached_times
                    ) / len(uncached_times)
                if ocr_times:
                    summary["cache_statistics"]["avg_ocr_time_ms"] = sum(
                        ocr_times
                    ) / len(ocr_times)
        else:
            summary["average_processing_time_ms"] = None
            summary["total_cost"] = 0

        # Add inline comparison summary if available
        if comparison_results and processor_id in comparison_results:
            summary["inline_evaluation_accuracy"] = comparison_results[processor_id][
                "avg_accuracy"
            ]
            summary["images_compared"] = len(
                comparison_results[processor_id]["comparisons"]
            )

        comparison_data["processor_summary"][processor_id] = summary

        logger.debug(
            "Summary for %s: %d successful, %.1f%% success rate",
            processor_data["processor_name"],
            len(successful),
            summary["success_rate"] * 100,
        )

    with open(comparison_file, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2, ensure_ascii=False, default=str)

    logger.info("Exported comparison results to: %s", comparison_file)
    return comparison_file


def export_csv_summary(
    df_results: Optional[pd.DataFrame], results_dir: str
) -> Optional[Path]:
    """
    Export results summary as CSV for easy analysis.

    Args:
        df_results: DataFrame containing results summary
        results_dir: Directory to save CSV file

    Returns:
        Path to the exported CSV file, or None if no data available
    """
    if df_results is not None and not df_results.empty:
        csv_file = Path(results_dir) / "benchmark_summary.csv"
        df_results.to_csv(csv_file, index=False)
        logger.info("Exported summary CSV to: %s", csv_file)
        return csv_file
    else:
        logger.warning("No DataFrame results available for CSV export")
        return None


# Function removed - ground truth evaluation now integrated into comparison results


def export_inline_comparison_details(
    comparison_results: Dict[str, Any], results_dir: str
) -> Path:
    """
    Export inline comparison results separately for easy access.

    Args:
        comparison_results: Dictionary containing comparison results
        results_dir: Directory to save comparison file

    Returns:
        Path to the exported comparison file
    """
    inline_file = Path(results_dir) / "inline_comparison_detailed.json"
    with open(inline_file, "w", encoding="utf-8") as f:
        json.dump(comparison_results, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Exported detailed inline comparisons to: %s", inline_file)
    return inline_file


def export_all_results(
    all_results: AllResultsSchema,
    results_dir: str,
    test_images: Optional[List] = None,
    evaluation_mode: bool = False,
    webapp_integration: bool = False,
    ground_truth_available: bool = False,
    evaluation_results: Optional[Dict[str, Any]] = None,
    comparison_results: Optional[Dict[str, Any]] = None,
    df_results: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Export all benchmark results to various formats.

    This is the main export function that orchestrates all export operations.

    Args:
        all_results: Dictionary containing all processor benchmark results
        results_dir: Directory to save all results files
        test_images: List of test images processed
        evaluation_mode: Whether evaluation was performed
        webapp_integration: Whether webapp integration is available
        ground_truth_available: Whether ground truth data is available
        evaluation_results: Ground truth evaluation results
        comparison_results: Inline comparison results
        df_results: DataFrame containing results summary for CSV export

    Returns:
        Dictionary containing paths to all exported files
    """
    if not all_results:
        logger.warning("No results available for export")
        return {}

    logger.info("Exporting benchmark results to various formats")

    exported_files = {
        "individual_processor_files": [],
        "comparison_file": None,
        "csv_file": None,
        "evaluation_file": None,
        "inline_comparison_file": None,
    }

    # Export individual processor results
    exported_files["individual_processor_files"] = export_individual_processor_results(
        all_results=all_results,
        results_dir=results_dir,
        test_images=test_images,
        evaluation_mode=evaluation_mode,
        evaluation_results=evaluation_results,
        comparison_results=comparison_results,
    )

    # Export combined comparison results
    exported_files["comparison_file"] = export_combined_comparison_results(
        all_results=all_results,
        results_dir=results_dir,
        test_images=test_images,
        evaluation_mode=evaluation_mode,
        webapp_integration=webapp_integration,
        ground_truth_available=ground_truth_available,
        evaluation_results=evaluation_results,
        comparison_results=comparison_results,
    )

    # Export CSV summary
    exported_files["csv_file"] = export_csv_summary(df_results, results_dir)

    # Note: Separate ground truth evaluation file removed - all evaluation data in comparison results

    # Export inline comparison results separately if available
    if comparison_results:
        exported_files["inline_comparison_file"] = export_inline_comparison_details(
            comparison_results, results_dir
        )

    logger.info("All results exported to directory: %s", results_dir)

    # Log summary of exported files
    total_files = len(exported_files["individual_processor_files"])
    if exported_files["comparison_file"]:
        total_files += 1
    if exported_files["csv_file"]:
        total_files += 1
    if exported_files["evaluation_file"]:
        total_files += 1
    if exported_files["inline_comparison_file"]:
        total_files += 1

    logger.info("Exported %d files total:", total_files)
    for file_list in exported_files["individual_processor_files"]:
        logger.info("  - %s", file_list.name)

    for file_key, file_path in exported_files.items():
        if file_key != "individual_processor_files" and file_path:
            logger.info("  - %s", file_path.name)

    return exported_files


def load_all_results_from_files(results_dir: str) -> tuple:
    """
    Load all saved benchmark data from files and reconstruct the variables.

    This function loads all exported result files and reconstructs the original
    variables that would have been available in a live run, allowing seamless
    switching between live and file-based data sources.

    Args:
        results_dir: Directory containing saved result files

    Returns:
        Tuple containing:
            - all_results: Processor benchmark results (Dict)
            - comparison_results: Inline comparison results (Dict)
            - evaluation_results: Ground truth evaluation results (Dict)
            - evaluation_mode: Whether evaluation was performed (bool)
            - ground_truth_available: Whether ground truth was available (bool)
            - webapp_integration: Whether webapp integration was used (bool)
    """
    logger.info("Loading all benchmark data from saved files in %s", results_dir)

    # Initialize variables to return
    all_results = {}
    comparison_results = {}
    evaluation_results = {}
    evaluation_mode = False
    ground_truth_available = False
    webapp_integration = False

    # First try to load the combined comparison file which has metadata
    comparison_file = Path(results_dir) / "benchmark_comparison.json"
    if comparison_file.exists():
        try:
            with open(comparison_file, "r", encoding="utf-8") as f:
                comparison_data = json.load(f)

            # Extract metadata
            metadata = comparison_data.get("benchmark_metadata", {})
            evaluation_mode = metadata.get("evaluation_mode", False)
            ground_truth_available = metadata.get("ground_truth_available", False)
            webapp_integration = metadata.get("webapp_integration", False)

            # Extract evaluation results if available
            if "evaluation_results" in comparison_data:
                evaluation_results = comparison_data["evaluation_results"]

            # Extract inline comparisons if available
            if "inline_comparisons" in comparison_data:
                comparison_results = comparison_data["inline_comparisons"]

            logger.info("Loaded metadata from benchmark_comparison.json")
        except Exception as e:
            logger.error("Error loading comparison file: %s", e)

    # Load enhanced inline comparison results if available (may have more recent data)
    inline_comparison_file = (
        Path(results_dir) / "enhanced_inline_comparison_results.json"
    )
    if inline_comparison_file.exists():
        try:
            with open(inline_comparison_file, "r", encoding="utf-8") as f:
                inline_data = json.load(f)
            comparison_results = inline_data
            logger.info("Loaded enhanced inline comparison results")
        except Exception as e:
            logger.error("Error loading inline comparison file: %s", e)

    # Load individual processor results
    result_files = list(Path(results_dir).glob("results_*.json"))

    if result_files:
        for result_file in result_files:
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    file_data = json.load(f)

                processor_id = file_data.get("processor_id")
                processor_name = file_data.get("processor_name")

                if processor_id and "results" in file_data:
                    # Reconstruct the all_results format
                    total_time = file_data.get("benchmark_metadata", {}).get(
                        "total_time_seconds", 0
                    )

                    all_results[processor_id] = {
                        "processor_name": processor_name,
                        "results": file_data["results"],
                        "total_time": total_time,
                    }

                    # Check if this file has inline comparisons (backup source)
                    if (
                        "inline_comparisons" in file_data
                        and processor_id not in comparison_results
                    ):
                        comparison_results[processor_id] = file_data[
                            "inline_comparisons"
                        ]

                    # Check if this file has ground truth evaluation (backup source)
                    if (
                        "ground_truth_evaluation" in file_data
                        and processor_id not in evaluation_results
                    ):
                        evaluation_results[processor_id] = file_data[
                            "ground_truth_evaluation"
                        ]

                    logger.info(
                        "Loaded results for %s from %s",
                        processor_name,
                        result_file.name,
                    )

            except Exception as e:
                logger.error("Error loading results from %s: %s", result_file.name, e)

        logger.info("Loaded results for %d processors from files", len(all_results))
    else:
        logger.warning("No result files found in %s", results_dir)

    # Log summary of what was loaded
    logger.info("Data reconstruction complete:")
    logger.info("  - Processors loaded: %d", len(all_results))
    logger.info("  - Comparison results: %d processors", len(comparison_results))
    logger.info("  - Evaluation results: %d processors", len(evaluation_results))
    logger.info("  - Evaluation mode: %s", evaluation_mode)
    logger.info("  - Ground truth available: %s", ground_truth_available)
    logger.info("  - Webapp integration: %s", webapp_integration)

    return (
        all_results,
        comparison_results,
        evaluation_results,
        evaluation_mode,
        ground_truth_available,
        webapp_integration,
    )


def create_export_summary_report(
    exported_files: Dict[str, Any], all_results: Dict[str, Any], results_dir: str
) -> str:
    """
    Create a summary report of all exported files and their contents.

    Args:
        exported_files: Dictionary containing paths to exported files
        all_results: Dictionary containing all processor benchmark results
        results_dir: Directory where files were saved

    Returns:
        String containing the summary report
    """
    report_lines = []
    report_lines.append("=" * 70)
    report_lines.append("EXPORT SUMMARY REPORT")
    report_lines.append("=" * 70)

    # Files exported summary
    total_files = len(exported_files.get("individual_processor_files", []))
    if exported_files.get("comparison_file"):
        total_files += 1
    if exported_files.get("csv_file"):
        total_files += 1
    if exported_files.get("evaluation_file"):
        total_files += 1
    if exported_files.get("inline_comparison_file"):
        total_files += 1

    report_lines.append(f"Total files exported: {total_files}")
    report_lines.append(f"Export directory: {results_dir}")
    report_lines.append("")

    # Individual processor files
    if exported_files.get("individual_processor_files"):
        report_lines.append("Individual Processor Results:")
        for file_path in exported_files["individual_processor_files"]:
            report_lines.append(f"  - {file_path.name}")
        report_lines.append("")

    # Other files
    file_descriptions = {
        "comparison_file": "Combined Comparison Results",
        "csv_file": "Summary CSV File",
        "evaluation_file": "Ground Truth Evaluation",
        "inline_comparison_file": "Detailed Inline Comparisons",
    }

    for file_key, description in file_descriptions.items():
        file_path = exported_files.get(file_key)
        if file_path:
            report_lines.append(f"{description}: {file_path.name}")

    report_lines.append("")

    # Processor summary
    report_lines.append("Processor Summary:")
    for processor_id, processor_data in all_results.items():
        successful = [r for r in processor_data["results"] if r["success"]]
        report_lines.append(
            f"  {processor_data['processor_name']}: {len(successful)} successful results"
        )

    report_lines.append("")
    report_lines.append("Export completed successfully!")

    return "\n".join(report_lines)

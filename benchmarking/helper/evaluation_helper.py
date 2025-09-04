"""
Ground truth evaluation helper functions for OCR benchmarking.

This module contains helper functions to perform ground truth evaluation
of OCR processor results, including inline evaluation and advanced metrics.
"""

import json
import importlib
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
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


def fix_schema_mapping_retroactively(all_results: AllResultsSchema) -> AllResultsSchema:
    """
    Fix schema mapping issues for processors that don't use structured output.
    
    This function retroactively fixes the schema mapping by using the raw_output data
    that's stored in each result, allowing us to recover properly mapped data without
    re-running the entire benchmark.
    
    Args:
        all_results: The original benchmark results
        
    Returns:
        Fixed benchmark results with proper schema mapping
    """
    from processors.standardized_schema import convert_standardized_to_framework_format
    
    logger.info("🔧 Applying retroactive schema mapping fix...")
    
    fixed_results = {}
    processors_fixed = 0
    results_fixed = 0
    
    for processor_id, processor_data in all_results.items():
        processor_name = processor_data["processor_name"]
        logger.debug("Checking processor: %s", processor_name)
        
        fixed_processor_results = []
        processor_results_fixed = 0
        
        for result in processor_data["results"]:
            # Check if this result needs fixing
            needs_fixing = False
            
            # Check if we have raw_output and the framework data has missing store_location
            if (result.get("success") and 
                result.get("full_result") and 
                result["full_result"].get("raw_output")):
                
                raw_output = result["full_result"]["raw_output"]
                receipt_data = result["full_result"].get("receipt_data", {})
                
                # Check if store_location is null but we have flat store data in raw_output
                missing_store_location = (receipt_data.get("store_location") is None and
                    (raw_output.get("store_street") or 
                     raw_output.get("store_city") or 
                     raw_output.get("store_postal_code") or
                     raw_output.get("store_zip_code")))
                
                # Check if line_item is empty but we have line_items data in raw_output  
                missing_line_items = (
                    not receipt_data.get("line_item") and  # Empty or None
                    raw_output.get("line_items")  # Has data
                )
                
                if missing_store_location or missing_line_items:
                    needs_fixing = True
            
            if needs_fixing:
                logger.debug("Fixing schema mapping for %s - %s", processor_name, result.get("image_name"))
                
                try:
                    # Use the enhanced conversion function on the raw_output
                    fixed_receipt_data = convert_standardized_to_framework_format(raw_output)
                    
                    # Create a copy of the result with fixed receipt_data
                    fixed_result = result.copy()
                    fixed_full_result = result["full_result"].copy()
                    fixed_full_result["receipt_data"] = fixed_receipt_data.to_dict()
                    fixed_result["full_result"] = fixed_full_result
                    
                    # Update the top-level fields that are derived from receipt_data
                    if hasattr(fixed_receipt_data, 'store_logo') and fixed_receipt_data.store_logo:
                        fixed_result["store_logo"] = fixed_receipt_data.store_logo
                    if hasattr(fixed_receipt_data, 'line_item') and fixed_receipt_data.line_item:
                        fixed_result["item_count"] = len(fixed_receipt_data.line_item)
                    
                    fixed_processor_results.append(fixed_result)
                    processor_results_fixed += 1
                    results_fixed += 1
                    
                except Exception as e:
                    logger.warning("Failed to fix result for %s - %s: %s", 
                                 processor_name, result.get("image_name"), e)
                    # Keep original result if fixing fails
                    fixed_processor_results.append(result)
            else:
                # No fixing needed
                fixed_processor_results.append(result)
        
        # Create fixed processor data
        fixed_processor_data = processor_data.copy()
        fixed_processor_data["results"] = fixed_processor_results
        fixed_results[processor_id] = fixed_processor_data
        
        if processor_results_fixed > 0:
            processors_fixed += 1
            logger.info("✅ Fixed %d results for %s", processor_results_fixed, processor_name)
    
    if results_fixed > 0:
        logger.info("🎉 Schema mapping fix complete: %d processors, %d results fixed", 
                   processors_fixed, results_fixed)
    else:
        logger.info("ℹ️ No schema mapping issues found - all processors already have correct format")
    
    return fixed_results


def reload_evaluation_metrics():
    """Reload the evaluation_metrics module to pick up any changes."""
    try:
        import evaluation_metrics

        importlib.reload(evaluation_metrics)
        logger.info("Successfully reloaded evaluation_metrics module")
        return True
    except Exception as e:
        logger.error("Failed to reload evaluation_metrics module: %s", e)
        return False


def load_ground_truth_data(
    config_manager, ground_truth_file: Optional[Path] = None
) -> Tuple[List[Dict], Optional[Path]]:
    """
    Load ground truth data from webapp using the adapter to convert to new schema format.

    Args:
        config_manager: Configuration manager instance
        ground_truth_file: Optional specific ground truth file to load

    Returns:
        Tuple of (ground_truth_data_converted_to_new_schema, ground_truth_file_path)
    """
    # Use the webapp adapter to properly load and convert ground truth data
    from adapters.webapp_adapter import WebappGroundTruthAdapter

    webapp_data_dir = config_manager.get_default_setting(
        "webapp_data_directory", "../ground-truth-webapp/results"
    )
    webapp_parent_dir = str(Path(webapp_data_dir).parent)

    try:
        # Create webapp adapter with specific dataset preference
        adapter = WebappGroundTruthAdapter(webapp_parent_dir)

        # Force loading of the correct benchmark file by checking for specific receipt IDs
        # The benchmark likely processes specific receipts, so we should use the file containing them
        gt_files = list(Path(webapp_data_dir).glob("output/*benchmark*.json"))
        target_file = None

        # Check which file contains receipts that would be in a typical benchmark run
        for gt_file in gt_files:
            if (
                "100-200" in gt_file.name
            ):  # This file contains our test receipt 20250717_181859
                target_file = gt_file
                break

        if not target_file:
            # Fallback to first available
            target_file = gt_files[0] if gt_files else None

        # Load ground truth using the adapter with specific file (this converts to new schema)
        if target_file:
            ground_truth_receipts = adapter.load_ground_truth_dataset(
                specific_file=str(target_file)
            )
        else:
            ground_truth_receipts = adapter.load_ground_truth_dataset()

        if not ground_truth_receipts:
            logger.warning("No ground truth receipts loaded from webapp adapter")
            return [], None

        logger.info(
            "Loaded %d ground truth entries using webapp adapter (converted to new schema)",
            len(ground_truth_receipts),
        )

        # Convert ExtractedReceipt objects to dictionary format expected by evaluation system
        ground_truth_data = []
        for receipt_id, receipt in ground_truth_receipts.items():
            # The receipt_id from webapp adapter should be the actual image filename stem
            # (e.g., "20250717_181859" from "20250717_181859.jpg")
            # We need to add the extension back for proper matching
            source_file = f"{receipt_id}.jpg"  # Assume jpg extension (most common)

            # Create a dictionary that matches the expected evaluation format
            # but uses the NEW schema field names
            receipt_dict = {
                "editing_info": {
                    "reviewed": True,  # Adapter only returns reviewed receipts
                    "processing_info": {
                        "source_file": source_file  # Use proper filename
                    },
                },
                "receipt_data": {
                    "store_logo": receipt.store_logo,  # NEW SCHEMA: store_name -> store_logo
                    "receipt_total": receipt.receipt_total,  # NEW SCHEMA: total_amount -> receipt_total
                    "currency": receipt.currency,
                    "receipt_date": receipt.receipt_date,  # NEW SCHEMA: transaction_date -> receipt_date
                    "receipt_time": receipt.receipt_time,  # NEW SCHEMA: transaction_time -> receipt_time
                    "payment_method": receipt.payment_method,
                    "line_item": [  # NEW SCHEMA: line_items -> line_item
                        {
                            "item_name": item.item_name,
                            "item_subtotal": item.item_subtotal,
                            "item_amount": item.item_amount,
                            "item_price_per_unit": item.item_price_per_unit,
                            "item_taxclass": item.item_taxclass,
                            "item_additional_info": item.item_additional_info,
                        }
                        for item in receipt.line_item
                    ],
                    "store_location": (
                        {
                            "store_street": (
                                receipt.store_location.store_street
                                if receipt.store_location
                                else None
                            ),
                            "store_city": (
                                receipt.store_location.store_city
                                if receipt.store_location
                                else None
                            ),
                            "store_zip_code": (
                                receipt.store_location.store_zip_code
                                if receipt.store_location
                                else None
                            ),
                        }
                        if receipt.store_location
                        else None
                    ),
                },
            }
            ground_truth_data.append(receipt_dict)

        # Return the converted data and a placeholder file path
        gt_file = Path(webapp_data_dir) / "output" / "converted_ground_truth.json"
        return ground_truth_data, gt_file

    except Exception as e:
        logger.error("Error loading ground truth data with webapp adapter: %s", e)
        # Fallback to old method for backward compatibility
        logger.info("Falling back to direct file loading (old schema)")
        return load_ground_truth_data_direct(config_manager, ground_truth_file)


def load_ground_truth_data_direct(
    config_manager, ground_truth_file: Optional[Path] = None
) -> Tuple[List[Dict], Optional[Path]]:
    """
    Fallback method to load ground truth data directly from file (old schema).
    """
    if ground_truth_file and ground_truth_file.exists():
        gt_file = ground_truth_file
        logger.info("Using specified ground truth file: %s", gt_file.name)
    else:
        # Load ground truth data for evaluation
        webapp_data_dir = config_manager.get_default_setting(
            "webapp_data_directory", "../ground-truth-webapp/results"
        )
        gt_dir = Path(webapp_data_dir) / "output"

        # Look for benchmark ground truth files (prioritize these over others)
        gt_files = []
        if gt_dir.exists():
            gt_files = list(gt_dir.glob("*benchmark*.json"))
            if not gt_files:
                gt_files = list(gt_dir.glob("*.json"))

        if not gt_files:
            logger.warning("No ground truth files found in: %s", gt_dir)
            return [], None

        gt_file = gt_files[0]
        logger.info("Using auto-detected ground truth file: %s", gt_file.name)

    try:
        with open(gt_file, "r", encoding="utf-8") as f:
            ground_truth_data = json.load(f)

        # Filter for reviewed entries only
        if isinstance(ground_truth_data, list):
            reviewed_entries = [
                entry
                for entry in ground_truth_data
                if entry.get("editing_info", {}).get("reviewed", False)
            ]

            if reviewed_entries:
                ground_truth_data = reviewed_entries
                logger.info(
                    "Loaded %d reviewed ground truth entries from: %s",
                    len(ground_truth_data),
                    gt_file.name,
                )
            else:
                logger.warning(
                    "No reviewed ground truth entries found in: %s", gt_file.name
                )
                return [], gt_file
        else:
            # Single entry format
            if ground_truth_data.get("editing_info", {}).get("reviewed", False):
                ground_truth_data = [ground_truth_data]
                logger.info(
                    "Loaded 1 reviewed ground truth entry from: %s", gt_file.name
                )
            else:
                logger.warning("Ground truth entry not reviewed in: %s", gt_file.name)
                return [], gt_file

        return ground_truth_data, gt_file

    except Exception as e:
        logger.error("Error loading ground truth file %s: %s", gt_file, e)
        return [], gt_file


def perform_inline_evaluation(
    results_to_evaluate: AllResultsSchema,
    config_manager,
    evaluation_data_source: str = "live",
) -> Dict[str, Any]:
    """
    Perform inline evaluation of processor results against ground truth.

    Args:
        results_to_evaluate: Typed dictionary of processor results conforming to AllResultsSchema
        config_manager: Configuration manager instance
        evaluation_data_source: Source of evaluation data ("live" or "files")

    Returns:
        Dictionary containing comparison results
    """
    comparison_results = {}

    if not results_to_evaluate:
        logger.warning("No results available for inline evaluation")
        return comparison_results

    # Validate input conforms to schema
    try:
        validate_all_results(results_to_evaluate)
        logger.info("✓ Input results validated against schema before evaluation")
    except ValueError as e:
        logger.error("Schema validation failed for evaluation input: %s", e)
        raise

    logger.info(
        "Starting ENHANCED inline evaluation for %d processors with expanded field list",
        len(results_to_evaluate),
    )

    # Reload evaluation metrics to pick up any changes
    if not reload_evaluation_metrics():
        return comparison_results

    # Load ground truth data
    ground_truth_data, gt_file = load_ground_truth_data(config_manager)

    if not ground_truth_data:
        logger.warning("No ground truth data available for inline evaluation")
        return comparison_results

    try:
        # Import evaluation metrics with updated field list
        from evaluation_metrics import EvaluationMetrics

        evaluator = EvaluationMetrics(fuzzy_threshold=0.6)

        # Log the expanded field list being used
        logger.info(
            "ENHANCED EVALUATION: Now checking expanded field list including currency, subtotal, tax_amount"
        )

        # Evaluate each processor
        for processor_id, processor_data in results_to_evaluate.items():
            logger.info(
                "Evaluating %s with EXPANDED field list",
                processor_data["processor_name"],
            )

            processor_comparisons = []
            successful_results = [r for r in processor_data["results"] if r["success"]]

            for result in successful_results:
                image_name = result["image_name"]

                # Find matching ground truth entry
                gt_entry = None
                for gt_receipt in ground_truth_data:
                    gt_image_name = (
                        gt_receipt.get("editing_info", {})
                        .get("processing_info", {})
                        .get("source_file", "")
                    )
                    if gt_image_name == image_name:
                        gt_entry = gt_receipt
                        break

                if gt_entry:
                    # Convert processor result to expected format for evaluation
                    temp_processor_result = {
                        "processor_name": processor_data["processor_name"],
                        "results": [result],
                    }

                    # Perform evaluation for this single image
                    try:
                        single_evaluation = evaluator.evaluate_processor_results(
                            temp_processor_result, [gt_entry]
                        )

                        # Extract comparison data from detailed comparisons
                        if single_evaluation.detailed_comparisons:
                            comparison = single_evaluation.detailed_comparisons[0]

                            comparison_data = {
                                "image_name": image_name,
                                "processor": processor_data["processor_name"],
                                "overall_accuracy": single_evaluation.overall_accuracy,
                                "field_comparisons": comparison.get(
                                    "field_comparisons", {}
                                ),
                                "line_item_comparisons": comparison.get(
                                    "line_item_metrics", {}
                                ),
                            }

                            processor_comparisons.append(comparison_data)

                            # Log detailed information about field evaluation
                            field_comparisons = comparison.get("field_comparisons", {})
                            scored_fields = [
                                f
                                for f, details in field_comparisons.items()
                                if details.get("counted_in_scoring", True)
                            ]

                            logger.info(
                                "ENHANCED evaluation for %s with %s: %.1f%% accuracy (%d/%d fields scored)",
                                image_name,
                                processor_data["processor_name"],
                                single_evaluation.overall_accuracy * 100,
                                len(
                                    [
                                        f
                                        for f in scored_fields
                                        if field_comparisons[f].get(
                                            "exact_match", False
                                        )
                                        or field_comparisons[f].get(
                                            "fuzzy_match", False
                                        )
                                    ]
                                ),
                                len(scored_fields),
                            )

                    except Exception as e:
                        logger.debug("Error in evaluation for %s: %s", image_name, e)
                else:
                    logger.debug("No ground truth found for %s", image_name)

            # Store comparison results if any were generated
            if processor_comparisons:
                # Aggregate field accuracies for visualization
                field_totals = {}
                for comparison in processor_comparisons:
                    field_comparisons = comparison.get("field_comparisons", {})
                    for field_name, field_details in field_comparisons.items():
                        if field_details.get("counted_in_scoring", True):
                            if field_name not in field_totals:
                                field_totals[field_name] = {
                                    "exact_matches": 0,
                                    "fuzzy_matches": 0,
                                    "total_comparisons": 0
                                }
                            
                            field_totals[field_name]["total_comparisons"] += 1
                            if field_details.get("exact_match", False):
                                field_totals[field_name]["exact_matches"] += 1
                            elif field_details.get("fuzzy_match", False):
                                field_totals[field_name]["fuzzy_matches"] += 1

                # Calculate field accuracies
                field_accuracies = {}
                for field_name, totals in field_totals.items():
                    total_comparisons = totals["total_comparisons"]
                    if total_comparisons > 0:
                        exact_accuracy = totals["exact_matches"] / total_comparisons
                        fuzzy_accuracy = totals["fuzzy_matches"] / total_comparisons
                        # Combined accuracy is success rate (exact OR fuzzy)
                        combined_accuracy = (totals["exact_matches"] + totals["fuzzy_matches"]) / total_comparisons
                        
                        field_accuracies[field_name] = {
                            "exact_accuracy": exact_accuracy,
                            "fuzzy_accuracy": fuzzy_accuracy,
                            "combined_accuracy": combined_accuracy,
                            "total_comparisons": total_comparisons,
                            "exact_matches": totals["exact_matches"],
                            "fuzzy_matches": totals["fuzzy_matches"]
                        }

                comparison_results[processor_id] = {
                    "processor_name": processor_data["processor_name"],
                    "comparisons": processor_comparisons,
                    "avg_accuracy": sum(
                        c["overall_accuracy"] for c in processor_comparisons
                    )
                    / len(processor_comparisons),
                    "field_accuracies": field_accuracies,
                }

                logger.info(
                    "ENHANCED evaluation completed for %s: %.1f%% avg accuracy across %d images",
                    processor_data["processor_name"],
                    comparison_results[processor_id]["avg_accuracy"] * 100,
                    len(processor_comparisons),
                )

        # Log summary statistics
        if comparison_results:
            logger.info("=== ENHANCED EVALUATION SUMMARY (with expanded fields) ===")
            for processor_id, comp_data in comparison_results.items():
                avg_acc = comp_data["avg_accuracy"] * 100
                img_count = len(comp_data["comparisons"])
                logger.info(
                    "%s: %.1f%% accuracy across %d images",
                    comp_data["processor_name"],
                    avg_acc,
                    img_count,
                )

                # Show field breakdown for first image
                if comp_data["comparisons"]:
                    first_comp = comp_data["comparisons"][0]
                    field_details = first_comp.get("field_comparisons", {})
                    scored_fields = [
                        (f, details)
                        for f, details in field_details.items()
                        if details.get("counted_in_scoring", True)
                    ]
                    logger.info(
                        "  Fields evaluated (%d total): %s",
                        len(scored_fields),
                        [f for f, _ in scored_fields],
                    )

    except Exception as e:
        logger.error("Error during inline evaluation: %s", e)

    return comparison_results


def load_processor_results_from_files(results_dir: str) -> Dict[str, Any]:
    """
    Load processor results from saved result files.

    Args:
        results_dir: Directory containing result files

    Returns:
        Dictionary of loaded processor results
    """
    logger.info("Loading processor results from saved files for evaluation")
    results_to_evaluate = {}

    # Look for result files, but exclude backup files
    all_result_files = list(Path(results_dir).glob("results_*.json"))
    result_files = [f for f in all_result_files if ".backup" not in f.name]
    backup_files = [f for f in all_result_files if ".backup" in f.name]
    
    if backup_files:
        logger.info("Excluding %d backup files from evaluation: %s", 
                   len(backup_files), [f.name for f in backup_files[:3]])  # Show first 3

    if result_files:
        for result_file in result_files:
            try:
                with open(result_file, "r", encoding="utf-8") as f:
                    file_data = json.load(f)

                processor_id = file_data.get("processor_id")
                processor_name = file_data.get("processor_name")

                if processor_id and "results" in file_data:
                    # Convert file format to the format expected by evaluation
                    total_time = file_data.get("benchmark_metadata", {}).get(
                        "total_time_seconds", 0
                    )

                    results_to_evaluate[processor_id] = {
                        "processor_name": processor_name,
                        "results": file_data["results"],
                        "total_time": total_time,
                    }
                    logger.info(
                        "Loaded results for %s from %s",
                        processor_name,
                        result_file.name,
                    )

            except Exception as e:
                logger.error("Error loading results from %s: %s", result_file.name, e)

        logger.info(
            "Loaded results for %d processors from files", len(results_to_evaluate)
        )
    else:
        logger.warning("No result files found in %s", results_dir)

    return results_to_evaluate


# REMOVED: Advanced evaluation logic was flawed and has been removed.
# All evaluation now uses the verified inline evaluation method.
# A more sophisticated evaluation system can be implemented later if needed.


def save_inline_comparison_results(
    comparison_results: Dict[str, Any], results_dir: str
) -> Optional[Path]:
    """
    Save inline comparison results to file.

    Args:
        comparison_results: Dictionary containing comparison results
        results_dir: Directory to save results

    Returns:
        Path to saved file, or None if save failed
    """
    if not comparison_results:
        return None

    try:
        inline_comparison_file = (
            Path(results_dir) / "enhanced_inline_comparison_results.json"
        )
        with open(inline_comparison_file, "w", encoding="utf-8") as f:
            json.dump(comparison_results, f, indent=2, ensure_ascii=False, default=str)
        logger.info(
            "ENHANCED inline comparison results saved to: %s", inline_comparison_file
        )
        return inline_comparison_file
    except Exception as e:
        logger.error("Error saving inline comparison results: %s", e)
        return None


def perform_comprehensive_evaluation(
    all_results: AllResultsSchema,
    config_manager,
    evaluation_mode: bool,
    ground_truth_available: bool,
    results_dir: str,
    evaluation_data_source: str = "live",
    ground_truth_file: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Perform comprehensive evaluation using the verified inline evaluation method.

    This is the main evaluation orchestrator function.

    Args:
        all_results: Dictionary containing processor benchmark results
        config_manager: Configuration manager instance
        evaluation_mode: Whether evaluation mode is enabled
        ground_truth_available: Whether ground truth data is available
        results_dir: Directory for saving results
        evaluation_data_source: Source of evaluation data ("live" or "files")
        ground_truth_file: Optional specific ground truth file to use (not used anymore)

    Returns:
        Tuple of (comparison_results, empty_dict) - second element kept for compatibility
    """
    comparison_results = {}
    evaluation_results = {}  # Kept empty for compatibility

    # Apply retroactive schema mapping fix to handle GPT-5 Vision and similar processors
    logger.info("Applying retroactive schema mapping fix before evaluation...")
    all_results = fix_schema_mapping_retroactively(all_results)

    # Determine data source for evaluation
    if evaluation_data_source == "live":
        # Use results from the previous processing cell
        if all_results:
            results_to_evaluate = all_results
            logger.info("Using live results from previous processing for evaluation")
        else:
            logger.warning(
                "No live results available. Set evaluation_data_source = 'files' to load from saved files"
            )
            results_to_evaluate = {}
    elif evaluation_data_source == "files":
        # Load results from saved files
        results_to_evaluate = load_processor_results_from_files(results_dir)
    else:
        logger.error("Invalid evaluation_data_source: %s", evaluation_data_source)
        return comparison_results, evaluation_results

    # Perform inline evaluation if data is available - THIS IS THE ONLY EVALUATION NOW
    if results_to_evaluate and evaluation_mode and ground_truth_available:
        comparison_results = perform_inline_evaluation(
            results_to_evaluate=results_to_evaluate,
            config_manager=config_manager,
            evaluation_data_source=evaluation_data_source,
        )

        # Save inline comparison results
        if comparison_results:
            save_inline_comparison_results(comparison_results, results_dir)

    # Log detailed evaluation results
    if comparison_results:
        logger.info("=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 60)

        # Log individual processor results
        for processor_id, results in comparison_results.items():
            processor_name = results["processor_name"]
            avg_accuracy = results["avg_accuracy"] * 100
            num_comparisons = len(results.get("comparisons", []))

            logger.info("Processor: %s", processor_name)
            logger.info("  Overall Accuracy: %.1f%%", avg_accuracy)
            logger.info("  Images Evaluated: %d", num_comparisons)

            # Show field-level details if available
            if results.get("comparisons"):
                sample_comparison = results["comparisons"][0]
                field_comparisons = sample_comparison.get("field_comparisons", {})

                if field_comparisons:
                    matched_fields = sum(
                        1
                        for field_data in field_comparisons.values()
                        if field_data.get("exact_match")
                        or field_data.get("fuzzy_match")
                    )
                    total_fields = len(
                        [
                            f
                            for f, data in field_comparisons.items()
                            if data.get("counted_in_scoring", True)
                        ]
                    )
                    logger.info(
                        "  Field Accuracy: %d/%d fields matched",
                        matched_fields,
                        total_fields,
                    )

                # Show line item details if available
                line_item_data = sample_comparison.get("line_item_comparisons", {})
                if line_item_data:
                    matched_items = line_item_data.get("matched_items", 0)
                    total_items = line_item_data.get("total_possible_matches", 0)
                    logger.info(
                        "  Line Item Accuracy: %d/%d items matched",
                        matched_items,
                        total_items,
                    )

            logger.info("")  # Empty line for spacing

        logger.info("Evaluation Summary:")
        logger.info(
            "  Ground truth evaluation: %s",
            "✓ Complete" if comparison_results else "✗ Skipped",
        )
        logger.info("  Total processors evaluated: %d", len(comparison_results))
        logger.info("=" * 60)

    elif not evaluation_mode:
        logger.info("Evaluation mode disabled - skipping ground truth evaluation")
    elif not ground_truth_available:
        logger.warning("No ground truth available for evaluation")
    else:
        logger.warning("No processor results available for evaluation")

    return comparison_results, evaluation_results

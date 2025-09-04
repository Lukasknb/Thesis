"""
Webapp Ground Truth Adapter for OCR Benchmarking Framework

This module provides functionality to integrate ground truth data from the
ground-truth webapp with the benchmarking framework. It handles loading,
validating, and converting webapp output to benchmarking format.
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import asdict
import datetime

from base_framework import (
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
    ProcessingResult,
)

from config_manager import get_logger


logger = get_logger(__name__)


class WebappGroundTruthAdapter:
    """
    Adapter for integrating ground truth data from the webapp with the benchmarking framework.

    Handles:
    - Auto-detection of webapp results folders
    - Loading and parsing webapp output files
    - Converting webapp format to benchmarking ground truth format
    - Validation of ground truth data quality
    """

    def __init__(self, data_dir: str):
        """
        Initialize the webapp adapter.

        Args:
            data_dir: Root directory to search for webapp results
        """
        self.data_dir = Path(data_dir)
        self.webapp_results_folders = []
        self.ground_truth_cache = {}

        # Auto-detect webapp results folders
        self._detect_webapp_folders()

    def _detect_webapp_folders(self) -> None:
        """
        Auto-detect webapp results folders in the data directory.

        Looks for folders containing the webapp structure:
        - images/ directory with receipt images
        - output/ directory with JSON files
        """
        logger.info("Scanning for webapp results folders in: %s", self.data_dir)

        if not self.data_dir.exists():
            logger.warning("Data directory does not exist: %s", self.data_dir)
            return

        for folder in self.data_dir.iterdir():
            if folder.is_dir() and self._is_webapp_results_folder(folder):
                self.webapp_results_folders.append(folder)
                logger.info("Found webapp results folder: %s", folder.name)

        if not self.webapp_results_folders:
            logger.warning("No webapp results folders found in: %s", self.data_dir)
        else:
            logger.info(
                "Detected %d webapp results folder(s)", len(self.webapp_results_folders)
            )

    def _is_webapp_results_folder(self, folder: Path) -> bool:
        """
        Check if a folder contains webapp results structure.

        Args:
            folder: Path to check

        Returns:
            True if folder contains webapp structure
        """
        # Check for required subdirectories
        images_dir = folder / "images"
        output_dir = folder / "output"

        if not (images_dir.exists() and output_dir.exists()):
            return False

        # Check for images in images directory
        image_extensions = {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}
        has_images = any(
            f.suffix.lower() in image_extensions
            for f in images_dir.iterdir()
            if f.is_file()
        )

        # Check for JSON files in output directory
        has_json = any(
            f.suffix.lower() == ".json" for f in output_dir.iterdir() if f.is_file()
        )

        return has_images and has_json

    def get_available_datasets(self) -> List[Dict[str, Any]]:
        """
        Get information about all available webapp datasets.

        Returns:
            List of dataset information dictionaries
        """
        datasets = []

        for folder in self.webapp_results_folders:
            dataset_info = self._analyze_dataset(folder)
            datasets.append(dataset_info)

        return datasets

    def _analyze_dataset(self, folder: Path) -> Dict[str, Any]:
        """
        Analyze a webapp results folder and extract dataset information.

        Args:
            folder: Path to webapp results folder

        Returns:
            Dataset information dictionary
        """
        images_dir = folder / "images"
        output_dir = folder / "output"

        # Count images
        image_extensions = {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}
        image_files = [
            f
            for f in images_dir.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

        # Find ground truth files (edited output or benchmark files)
        ground_truth_files = [
            f
            for f in output_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() == ".json"
            and ("edited" in f.name or "benchmark" in f.name)
        ]

        # Find latest ground truth file
        latest_gt_file = None
        if ground_truth_files:
            latest_gt_file = max(ground_truth_files, key=lambda f: f.stat().st_mtime)

        return {
            "folder_name": folder.name,
            "folder_path": str(folder),
            "image_count": len(image_files),
            "ground_truth_files": len(ground_truth_files),
            "latest_ground_truth": str(latest_gt_file) if latest_gt_file else None,
            "has_ground_truth": latest_gt_file is not None,
            "creation_date": datetime.datetime.fromtimestamp(folder.stat().st_mtime),
            "total_size_mb": sum(
                f.stat().st_size for f in folder.rglob("*") if f.is_file()
            )
            / (1024 * 1024),
        }

    def load_ground_truth_dataset(
        self, dataset_name: Optional[str] = None, specific_file: Optional[str] = None
    ) -> Dict[str, ExtractedReceipt]:
        """
        Load ground truth data from webapp results.

        Args:
            dataset_name: Name of specific dataset to load (None for latest)
            specific_file: Specific file path to load (takes precedence over dataset_name)

        Returns:
            Dictionary mapping receipt IDs to ExtractedReceipt objects
        """
        if not self.webapp_results_folders:
            logger.error("No webapp results folders available")
            return {}

        # Handle specific file loading
        if specific_file and Path(specific_file).exists():
            logger.info("Loading ground truth from specific file: %s", specific_file)
            try:
                return self._load_from_specific_file(Path(specific_file))
            except Exception as e:
                logger.error(
                    "Failed to load from specific file %s: %s", specific_file, e
                )
                # Fall through to regular loading

        # Select dataset
        if dataset_name:
            selected_folder = None
            for folder in self.webapp_results_folders:
                if folder.name == dataset_name:
                    selected_folder = folder
                    break
            if not selected_folder:
                logger.error("Dataset '%s' not found", dataset_name)
                return {}
        else:
            # Use most recent dataset
            selected_folder = max(
                self.webapp_results_folders, key=lambda f: f.stat().st_mtime
            )

        logger.info("Loading ground truth from: %s", selected_folder.name)

        # Clear cache for debugging
        self.ground_truth_cache.clear()
        print(f"DEBUG: Cache cleared, loading fresh data from {selected_folder.name}")

        # Check cache (disabled for debugging)
        cache_key = str(selected_folder)
        if False and cache_key in self.ground_truth_cache:  # Temporarily disable cache
            logger.info("Using cached ground truth data")
            return self.ground_truth_cache[cache_key]

        # Load ground truth data
        ground_truth = self._load_from_folder(selected_folder)

        # Cache the results
        self.ground_truth_cache[cache_key] = ground_truth

        logger.info("Loaded %d ground truth receipts", len(ground_truth))
        return ground_truth

    def _load_from_folder(self, folder: Path) -> Dict[str, ExtractedReceipt]:
        """
        Load ground truth data from a specific webapp results folder.

        Args:
            folder: Path to webapp results folder

        Returns:
            Dictionary mapping receipt IDs to ExtractedReceipt objects
        """
        output_dir = folder / "output"
        images_dir = folder / "images"
        # Find ALL edited ground truth files and benchmark files
        ground_truth_files = [
            f
            for f in output_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() == ".json"
            and ("edited" in f.name.lower() or "benchmark" in f.name.lower())
        ]

        if not ground_truth_files:
            logger.warning("No edited ground truth files found in: %s", output_dir)
            return {}

        # Load ALL ground truth files and combine them
        logger.info(
            "Loading ground truth from %d files: %s",
            len(ground_truth_files),
            [f.name for f in ground_truth_files],
        )
        ground_truth = {}

        for gt_file in ground_truth_files:
            try:
                with open(gt_file, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Handle different data structures
                if isinstance(data, dict) and "receipt_data" in data:
                    # Single receipt format
                    receipts_data = [data]
                elif isinstance(data, list):
                    # Multiple receipts format
                    receipts_data = data
                else:
                    logger.error("Unexpected data format in: %s", gt_file)
                    continue

                logger.info(
                    "Processing %d receipts from %s", len(receipts_data), gt_file.name
                )

                for receipt_data in receipts_data:
                    # Extract receipt ID from image filename or processing info
                    receipt_id = self._extract_receipt_id(receipt_data, images_dir)

                    if not receipt_id:
                        continue

                    # Convert webapp format to ExtractedReceipt
                    extracted_receipt = self._convert_to_extracted_receipt(receipt_data)

                    if extracted_receipt:
                        ground_truth[receipt_id] = extracted_receipt

            except Exception as e:
                logger.error("Error loading ground truth from %s: %s", gt_file, e)
                continue

        logger.info("Total receipts loaded from all files: %d", len(ground_truth))
        return ground_truth

    def _extract_receipt_id(
        self, receipt_data: Dict[str, Any], images_dir: Path
    ) -> Optional[str]:
        """
        Extract receipt ID from webapp data.

        Args:
            receipt_data: Webapp receipt data
            images_dir: Path to images directory

        Returns:
            Receipt ID or None if not found
        """
        # Try to get from processing info (check both top level and inside editing_info)
        processing_info = receipt_data.get("processing_info", {})
        if not processing_info and "editing_info" in receipt_data:
            processing_info = receipt_data["editing_info"].get("processing_info", {})

        source_file = processing_info.get("source_file")

        if source_file:
            # Remove extension to get base ID
            receipt_id = Path(source_file).stem

            # Verify image exists
            image_extensions = {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}
            for ext in image_extensions:
                image_path = images_dir / f"{receipt_id}{ext}"
                if image_path.exists():
                    return receipt_id

        # Fallback: try to find matching image by any available identifier
        for key in ["source_file_relative", "source_file_absolute"]:
            if key in processing_info:
                potential_id = Path(processing_info[key]).stem
                for ext in {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}:
                    if (images_dir / f"{potential_id}{ext}").exists():
                        return potential_id

        return None

    def _load_from_specific_file(self, file_path: Path) -> Dict[str, ExtractedReceipt]:
        """
        Load ground truth data from a specific file.

        Args:
            file_path: Path to specific ground truth file

        Returns:
            Dictionary mapping receipt IDs to ExtractedReceipt objects
        """

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Handle different data structures
            if isinstance(data, dict) and "receipt_data" in data:
                # Single receipt format
                receipts_data = [data]
            elif isinstance(data, list):
                # Multiple receipts format
                receipts_data = data
            else:
                logger.error("Unexpected data format in: %s", file_path)
                return {}

            ground_truth = {}
            images_dir = (
                file_path.parent.parent / "images"
            )  # Assume images are in ../images relative to output folder

            for receipt_data in receipts_data:
                # Extract receipt ID from processing info
                receipt_id = self._extract_receipt_id(receipt_data, images_dir)

                if not receipt_id:
                    continue

                # Convert webapp format to ExtractedReceipt
                extracted_receipt = self._convert_to_extracted_receipt(receipt_data)

                if extracted_receipt:
                    ground_truth[receipt_id] = extracted_receipt

            logger.info("Loaded %d receipts from %s", len(ground_truth), file_path.name)
            return ground_truth

        except Exception as e:
            logger.error("Error loading ground truth from %s: %s", file_path, e)
            return {}

    def _convert_to_extracted_receipt(
        self, webapp_data: Dict[str, Any]
    ) -> Optional[ExtractedReceipt]:
        """
        Convert webapp ProcessingResult format to ExtractedReceipt.

        Args:
            webapp_data: Webapp receipt data

        Returns:
            ExtractedReceipt object or None if conversion fails
        """
        try:
            # Check if this receipt was reviewed (only use reviewed data as ground truth)
            # For files from ground-truth-webapp, assume they are reviewed if they exist
            is_reviewed = webapp_data.get(
                "reviewed", True
            )  # Default to True for ground truth files
            if not is_reviewed:
                logger.debug("Skipping unreviewed receipt")
                return None

            receipt_data = webapp_data.get("receipt_data", {})

            # Extract line items from raw_output entities (manually corrected data)
            line_items = []
            raw_output = webapp_data.get("raw_output", {})
            entities = raw_output.get("entities", [])

            # Find all line_item entities
            for entity in entities:
                if entity.get("type") == "line_item":
                    # Extract properties from the line item entity
                    properties = entity.get("properties", [])

                    # Initialize line item data
                    item_data = {
                        "item_name": "",
                        "item_amount": None,
                        "item_price_per_unit": None,
                        "item_price_unit": None,
                        "item_subtotal": 0.0,
                        "item_taxclass": None,
                        "item_additional_info": None,
                    }

                    # Extract each property
                    for prop in properties:
                        prop_type = prop.get("type")
                        mention_text = prop.get("mention_text", "")

                        if prop_type == "item_name":
                            item_data["item_name"] = mention_text
                        elif prop_type == "item_amount":
                            item_data["item_amount"] = mention_text
                        elif prop_type == "item_price_per_unit":
                            item_data["item_price_per_unit"] = mention_text
                        elif prop_type == "item_price_unit":
                            item_data["item_price_unit"] = mention_text
                        elif prop_type == "item_subtotal":
                            # Try to parse subtotal as float, handling German comma format
                            try:
                                subtotal_text = mention_text.replace(",", ".")
                                item_data["item_subtotal"] = float(subtotal_text)
                            except (ValueError, TypeError):
                                item_data["item_subtotal"] = 0.0
                        elif prop_type == "item_taxclass":
                            item_data["item_taxclass"] = mention_text

                    # Create ReceiptLineItem object
                    line_item = ReceiptLineItem(
                        item_name=item_data["item_name"],
                        item_subtotal=item_data["item_subtotal"],
                        item_amount=item_data["item_amount"],
                        item_price_per_unit=item_data["item_price_per_unit"],
                        item_price_unit=item_data["item_price_unit"],
                        item_taxclass=item_data["item_taxclass"],
                        item_additional_info=item_data["item_additional_info"],
                    )
                    line_items.append(line_item)

            # Create store location from address if available
            store_location = None
            store_address = receipt_data.get("store_address")
            if store_address:
                # Try to parse address into components (basic implementation)
                address_parts = [part.strip() for part in store_address.split(",")]
                if len(address_parts) >= 3:
                    store_location = StoreLocation(
                        store_street=(
                            address_parts[0] if len(address_parts) > 0 else None
                        ),
                        store_city=address_parts[1] if len(address_parts) > 1 else None,
                        store_zip_code=(
                            address_parts[2] if len(address_parts) > 2 else None
                        ),
                    )

            # Extract other fields from entities (manually corrected data) with fallback to receipt_data
            currency = "EUR"  # Default
            receipt_total = receipt_data.get("total_amount")
            store_logo = receipt_data.get("store_name")

            # Look for currency and total in entities
            for entity in entities:
                if entity.get("type") == "currency":
                    currency = entity.get("mention_text", "EUR")
                elif entity.get("type") == "receipt_total":
                    try:
                        total_text = entity.get("mention_text", "").replace(",", ".")
                        receipt_total = float(total_text)
                    except (ValueError, TypeError):
                        pass  # Keep receipt_data value
                elif entity.get("type") == "store_logo":
                    store_logo = entity.get("mention_text")

            # Create ExtractedReceipt using new schema with entity data
            extracted_receipt = ExtractedReceipt(
                currency=currency,
                receipt_total=receipt_total,
                store_logo=store_logo,
                line_item=line_items,
                payment_method=receipt_data.get("payment_method"),
                receipt_date=receipt_data.get("transaction_date"),
                receipt_time=receipt_data.get("transaction_time"),
                store_location=store_location,
            )

            return extracted_receipt

        except Exception as e:
            logger.error("Error converting webapp data to ExtractedReceipt: %s", e)
            return None

    def get_image_path(
        self, receipt_id: str, dataset_name: Optional[str] = None
    ) -> Optional[str]:
        """
        Get the full path to an image file for a receipt ID.

        Args:
            receipt_id: Receipt identifier
            dataset_name: Name of dataset (None for latest)

        Returns:
            Full path to image file or None if not found
        """
        # Select dataset
        if dataset_name:
            selected_folder = None
            for folder in self.webapp_results_folders:
                if folder.name == dataset_name:
                    selected_folder = folder
                    break
            if not selected_folder:
                return None
        else:
            if not self.webapp_results_folders:
                return None
            selected_folder = max(
                self.webapp_results_folders, key=lambda f: f.stat().st_mtime
            )

        images_dir = selected_folder / "images"

        # Try different image extensions
        image_extensions = {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}
        for ext in image_extensions:
            image_path = images_dir / f"{receipt_id}{ext}"
            if image_path.exists():
                return str(image_path)

        return None

    def validate_ground_truth_quality(
        self, dataset_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Validate the quality and completeness of ground truth data.

        Args:
            dataset_name: Name of dataset to validate (None for latest)

        Returns:
            Validation report with statistics and issues
        """
        ground_truth = self.load_ground_truth_dataset(dataset_name)

        if not ground_truth:
            return {
                "valid": False,
                "total_receipts": 0,
                "issues": ["No ground truth data found"],
            }

        issues = []
        stats = {
            "total_receipts": len(ground_truth),
            "receipts_with_store_logo": 0,
            "receipts_with_receipt_total": 0,
            "receipts_with_line_item": 0,
            "total_line_items": 0,
            "avg_line_items_per_receipt": 0,
            "receipts_with_dates": 0,
        }

        for receipt_id, receipt in ground_truth.items():
            # Check store logo
            if receipt.store_logo:
                stats["receipts_with_store_logo"] += 1
            else:
                issues.append(f"Receipt {receipt_id}: Missing store logo")

            # Check receipt total
            if receipt.receipt_total is not None and receipt.receipt_total > 0:
                stats["receipts_with_receipt_total"] += 1
            else:
                issues.append(f"Receipt {receipt_id}: Missing or invalid receipt total")

            # Check line items
            if receipt.line_item:
                stats["receipts_with_line_item"] += 1
                stats["total_line_items"] += len(receipt.line_item)
            else:
                issues.append(f"Receipt {receipt_id}: No line items")

            # Check date
            if receipt.receipt_date:
                stats["receipts_with_dates"] += 1

            # Check image file exists
            image_path = self.get_image_path(receipt_id, dataset_name)
            if not image_path:
                issues.append(f"Receipt {receipt_id}: Image file not found")

        if stats["total_receipts"] > 0:
            stats["avg_line_items_per_receipt"] = (
                stats["total_line_items"] / stats["total_receipts"]
            )

        # Determine overall validity
        critical_issues = [
            issue
            for issue in issues
            if "Missing store logo" in issue or "No line items" in issue
        ]
        is_valid = (
            len(critical_issues) < len(ground_truth) * 0.1
        )  # Less than 10% critical issues

        return {
            "valid": is_valid,
            "statistics": stats,
            "issues": issues,
            "critical_issues": len(critical_issues),
            "quality_score": (
                (
                    stats["receipts_with_store_logo"]
                    + stats["receipts_with_receipt_total"]
                    + stats["receipts_with_line_item"]
                )
                / (stats["total_receipts"] * 3)
                if stats["total_receipts"] > 0
                else 0
            ),
        }


def create_webapp_adapter(data_dir: str) -> WebappGroundTruthAdapter:
    """
    Factory function to create a webapp adapter instance.

    Args:
        data_dir: Root directory containing webapp results

    Returns:
        Configured WebappGroundTruthAdapter instance
    """
    return WebappGroundTruthAdapter(data_dir)


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) != 2:
        print("Usage: python webapp_adapter.py <data_directory>")
        sys.exit(1)

    # Create adapter and scan for datasets
    adapter = create_webapp_adapter(sys.argv[1])

    print("Webapp Ground Truth Adapter")
    print("=" * 40)

    datasets = adapter.get_available_datasets()

    if not datasets:
        print("No webapp datasets found.")
        sys.exit(0)

    print(f"Found {len(datasets)} dataset(s):")
    for dataset in datasets:
        print(f"\n📁 {dataset['folder_name']}")
        print(f"   Images: {dataset['image_count']}")
        print(f"   Ground truth files: {dataset['ground_truth_files']}")
        print(f"   Has reviewed data: {dataset['has_ground_truth']}")
        print(f"   Size: {dataset['total_size_mb']:.1f} MB")
        print(f"   Created: {dataset['creation_date'].strftime('%Y-%m-%d %H:%M')}")

    # Load and validate the latest dataset
    if datasets:
        latest_dataset = max(datasets, key=lambda d: d["creation_date"])
        print(f"\n🔍 Analyzing latest dataset: {latest_dataset['folder_name']}")

        ground_truth = adapter.load_ground_truth_dataset()
        validation = adapter.validate_ground_truth_quality()

        print(f"\n📊 Ground Truth Quality Report:")
        print(f"   Total receipts: {validation['statistics']['total_receipts']}")
        print(f"   Quality score: {validation['quality_score']:.2f}")
        print(f"   Valid for benchmarking: {validation['valid']}")

        if validation["issues"]:
            print(f"   Issues found: {len(validation['issues'])}")
            if len(validation["issues"]) <= 5:
                for issue in validation["issues"]:
                    print(f"     - {issue}")
            else:
                print(f"     - First 5 issues:")
                for issue in validation["issues"][:5]:
                    print(f"       - {issue}")
                print(f"     - ... and {len(validation['issues']) - 5} more")

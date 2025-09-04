"""
Data Management Module for OCR Benchmarking Framework

This module implements the TestDataManager class and related functionality
for managing receipt images, ground truth annotations, and dataset operations.
"""

import json
import logging
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from dataclasses import asdict
import hashlib
import datetime
import sys
import os

# Add the parent directory to sys.path to import the webapp adapter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from base_framework import ExtractedReceipt, ReceiptLineItem, StoreLocation

try:
    from adapters.webapp_adapter import WebappGroundTruthAdapter
except ImportError:
    # Fallback if webapp adapter is not available
    WebappGroundTruthAdapter = None

from config_manager import get_logger


logger = get_logger(__name__)


class TestDataManager:
    """
    Manages test datasets and ground truth data for OCR benchmarking.

    Handles:
    - Loading and organizing receipt images
    - Managing ground truth annotations
    - Data validation and consistency checks
    - Dataset statistics and reporting
    - Integration with webapp ground truth data
    """

    def __init__(self, data_dir: str, enable_webapp_detection: bool = True):
        """
        Initialize data manager.

        Args:
            data_dir: Root directory containing receipts and ground truth data
            enable_webapp_detection: Whether to auto-detect webapp results folders
        """
        self.data_dir = Path(data_dir)
        self.receipts_dir = self.data_dir / "receipts"
        self.ground_truth_dir = self.data_dir / "ground_truth"
        self.metadata_dir = self.data_dir / "metadata"

        # Create directories if they don't exist
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        self.ground_truth_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

        # Supported image formats
        self.supported_formats = {".jpg", ".jpeg", ".png", ".pdf", ".tiff", ".bmp"}

        # Webapp integration
        self.enable_webapp_detection = enable_webapp_detection
        self.webapp_adapter = None
        self._webapp_ground_truth = None

        # Initialize webapp adapter if available and enabled
        if enable_webapp_detection and WebappGroundTruthAdapter is not None:
            try:
                self.webapp_adapter = WebappGroundTruthAdapter(str(self.data_dir))
                datasets = self.webapp_adapter.get_available_datasets()
                if datasets:
                    logger.info(f"Found {len(datasets)} webapp dataset(s)")
                    # Load ground truth from the most recent dataset
                    self._webapp_ground_truth = (
                        self.webapp_adapter.load_ground_truth_dataset()
                    )
                    if self._webapp_ground_truth:
                        logger.info(
                            f"Loaded {len(self._webapp_ground_truth)} webapp ground truth receipts"
                        )
                else:
                    logger.info("No webapp datasets found")
            except Exception as e:
                logger.warning(f"Failed to initialize webapp adapter: {e}")
                self.webapp_adapter = None
        elif enable_webapp_detection:
            logger.warning("Webapp detection enabled but adapter not available")

        logger.info(f"TestDataManager initialized with data directory: {data_dir}")
        if self._webapp_ground_truth:
            logger.info(
                f"Webapp integration active with {len(self._webapp_ground_truth)} ground truth receipts"
            )

    def load_ground_truth(self, receipt_id: str) -> Optional[ExtractedReceipt]:
        """
        Load ground truth data for a receipt.

        First checks webapp ground truth data, then falls back to traditional files.

        Args:
            receipt_id: Unique identifier for the receipt

        Returns:
            ExtractedReceipt or None if not found
        """
        # First try webapp ground truth if available
        if self._webapp_ground_truth and receipt_id in self._webapp_ground_truth:
            logger.debug(f"Loading ground truth for {receipt_id} from webapp data")
            return self._webapp_ground_truth[receipt_id]

        # Fall back to traditional file-based approach
        gt_file = self.ground_truth_dir / f"{receipt_id}.json"

        if not gt_file.exists():
            logger.warning(
                f"Ground truth not found for {receipt_id} in webapp data or file: {gt_file}"
            )
            return None

        try:
            with open(gt_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            # Create line items using new schema
            line_items = []
            for item_data in data.get("line_item", []):
                line_items.append(ReceiptLineItem(**item_data))

            # Create store location if available
            store_location = None
            if "store_location" in data and data["store_location"]:
                store_location = StoreLocation(**data["store_location"])

            # Create ExtractedReceipt using new schema
            return ExtractedReceipt(
                currency=data.get("currency", "EUR"),
                receipt_total=data.get("receipt_total"),
                store_logo=data.get("store_logo"),
                line_item=line_items,
                payment_method=data.get("payment_method"),
                receipt_date=data.get("receipt_date"),
                receipt_time=data.get("receipt_time"),
                store_location=store_location,
            )

        except Exception as e:
            logger.error(f"Error loading ground truth for {receipt_id}: {e}")
            return None

    def save_ground_truth(self, receipt_id: str, ground_truth: ExtractedReceipt):
        """
        Save ground truth data for a receipt.

        Args:
            receipt_id: Unique identifier for the receipt
            ground_truth: Ground truth data to save
        """
        gt_file = self.ground_truth_dir / f"{receipt_id}.json"

        try:
            # Convert to dict for JSON serialization
            data = asdict(ground_truth)

            # Add metadata
            data["_metadata"] = {
                "receipt_id": receipt_id,
                "created_at": datetime.datetime.now().isoformat(),
                "version": "1.0",
            }

            with open(gt_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            logger.info(f"Ground truth saved for {receipt_id}")

        except Exception as e:
            logger.error(f"Error saving ground truth for {receipt_id}: {e}")
            raise

    def get_test_receipts(
        self, filter_with_ground_truth: bool = True
    ) -> List[Tuple[str, str]]:
        """
        Get list of test receipts available for processing.

        Includes both traditional receipts and webapp results.

        Args:
            filter_with_ground_truth: Only return receipts that have ground truth data

        Returns:
            List of (receipt_id, image_path) tuples
        """
        receipts = []

        # Get webapp receipts first if available
        if self._webapp_ground_truth and self.webapp_adapter:
            for receipt_id in self._webapp_ground_truth.keys():
                image_path = self.webapp_adapter.get_image_path(receipt_id)
                if image_path:
                    receipts.append((receipt_id, image_path))
                    logger.debug(f"Added webapp receipt: {receipt_id}")

        # Get traditional receipts
        if self.receipts_dir.exists():
            # Find all supported image files
            for img_file in self.receipts_dir.iterdir():
                if (
                    img_file.is_file()
                    and img_file.suffix.lower() in self.supported_formats
                ):
                    receipt_id = img_file.stem

                    # Skip if already added from webapp
                    if any(r[0] == receipt_id for r in receipts):
                        continue

                    # Check if ground truth exists if filtering is enabled
                    if filter_with_ground_truth:
                        # Check webapp ground truth first, then file-based
                        has_webapp_gt = (
                            self._webapp_ground_truth
                            and receipt_id in self._webapp_ground_truth
                        )
                        gt_file = self.ground_truth_dir / f"{receipt_id}.json"
                        has_file_gt = gt_file.exists()

                        if not (has_webapp_gt or has_file_gt):
                            continue

                    receipts.append((receipt_id, str(img_file)))
        elif not self._webapp_ground_truth:
            logger.warning(
                f"No receipts directory found and no webapp data: {self.receipts_dir}"
            )

        # Sort by receipt_id for consistent ordering
        receipts.sort(key=lambda x: x[0])

        logger.info(
            f"Found {len(receipts)} test receipts ({len([r for r in receipts if self._webapp_ground_truth and r[0] in self._webapp_ground_truth])} from webapp)"
        )
        return receipts

    def get_webapp_datasets(self) -> List[Dict[str, Any]]:
        """
        Get information about available webapp datasets.

        Returns:
            List of webapp dataset information
        """
        if not self.webapp_adapter:
            return []

        return self.webapp_adapter.get_available_datasets()

    def load_specific_webapp_dataset(self, dataset_name: str) -> bool:
        """
        Load a specific webapp dataset as ground truth.

        Args:
            dataset_name: Name of the webapp dataset to load

        Returns:
            True if successfully loaded, False otherwise
        """
        if not self.webapp_adapter:
            logger.error("Webapp adapter not available")
            return False

        try:
            self._webapp_ground_truth = self.webapp_adapter.load_ground_truth_dataset(
                dataset_name
            )
            if self._webapp_ground_truth:
                logger.info(
                    f"Loaded webapp dataset '{dataset_name}' with {len(self._webapp_ground_truth)} receipts"
                )
                return True
            else:
                logger.warning(
                    f"No ground truth data found in dataset '{dataset_name}'"
                )
                return False
        except Exception as e:
            logger.error(f"Error loading webapp dataset '{dataset_name}': {e}")
            return False

    def validate_webapp_ground_truth(self) -> Dict[str, Any]:
        """
        Validate webapp ground truth data quality.

        Returns:
            Validation report for webapp data
        """
        if not self.webapp_adapter:
            return {"valid": False, "error": "Webapp adapter not available"}

        return self.webapp_adapter.validate_ground_truth_quality()

    def get_ground_truth_source_info(self) -> Dict[str, Any]:
        """
        Get information about ground truth data sources.

        Returns:
            Information about available ground truth sources
        """
        sources = {
            "traditional_files": 0,
            "webapp_receipts": 0,
            "total_unique_receipts": 0,
            "webapp_datasets": [],
            "has_webapp_adapter": self.webapp_adapter is not None,
        }

        # Count traditional ground truth files
        if self.ground_truth_dir.exists():
            sources["traditional_files"] = len(
                list(self.ground_truth_dir.glob("*.json"))
            )

        # Count webapp ground truth
        if self._webapp_ground_truth:
            sources["webapp_receipts"] = len(self._webapp_ground_truth)

        # Get webapp dataset info
        if self.webapp_adapter:
            sources["webapp_datasets"] = self.webapp_adapter.get_available_datasets()

        # Count unique receipts (combine both sources)
        all_receipts = self.get_test_receipts(filter_with_ground_truth=True)
        sources["total_unique_receipts"] = len(all_receipts)

        return sources

    def validate_dataset(self) -> Dict[str, Any]:
        """
        Validate dataset integrity and completeness.

        Includes validation of both traditional and webapp ground truth data.

        Returns:
            Validation report with statistics and issues found
        """
        logger.info("Validating dataset...")

        validation_report = {
            "validation_date": datetime.datetime.now().isoformat(),
            "receipts_found": 0,
            "ground_truth_found": 0,
            "matched_pairs": 0,
            "orphaned_receipts": [],
            "orphaned_ground_truth": [],
            "invalid_ground_truth": [],
            "format_distribution": {},
            "issues": [],
            "webapp_data": {
                "available": self.webapp_adapter is not None,
                "datasets_found": 0,
                "receipts_with_ground_truth": 0,
                "validation_report": None,
            },
        }

        # Validate webapp data if available
        if self.webapp_adapter:
            try:
                webapp_datasets = self.webapp_adapter.get_available_datasets()
                validation_report["webapp_data"]["datasets_found"] = len(
                    webapp_datasets
                )

                if self._webapp_ground_truth:
                    validation_report["webapp_data"]["receipts_with_ground_truth"] = (
                        len(self._webapp_ground_truth)
                    )
                    webapp_validation = (
                        self.webapp_adapter.validate_ground_truth_quality()
                    )
                    validation_report["webapp_data"][
                        "validation_report"
                    ] = webapp_validation

                    if not webapp_validation.get("valid", False):
                        validation_report["issues"].append(
                            "Webapp ground truth validation failed"
                        )

                    logger.info(
                        f"Webapp validation: {len(self._webapp_ground_truth)} receipts, quality score: {webapp_validation.get('quality_score', 0):.2f}"
                    )

            except Exception as e:
                validation_report["issues"].append(
                    f"Error validating webapp data: {str(e)}"
                )
                logger.error(f"Error validating webapp data: {e}")

        # Get all receipt files (traditional + webapp)
        receipt_files = {}

        # Add webapp images
        if self._webapp_ground_truth and self.webapp_adapter:
            for receipt_id in self._webapp_ground_truth.keys():
                image_path = self.webapp_adapter.get_image_path(receipt_id)
                if image_path:
                    receipt_files[receipt_id] = image_path
                    # Track format distribution
                    ext = Path(image_path).suffix.lower()
                    validation_report["format_distribution"][ext] = (
                        validation_report["format_distribution"].get(ext, 0) + 1
                    )

        # Add traditional receipt files
        if self.receipts_dir.exists():
            for img_file in self.receipts_dir.iterdir():
                if (
                    img_file.is_file()
                    and img_file.suffix.lower() in self.supported_formats
                ):
                    receipt_id = img_file.stem
                    if receipt_id not in receipt_files:  # Don't override webapp images
                        receipt_files[receipt_id] = str(img_file)

                        # Track format distribution
                        ext = img_file.suffix.lower()
                        validation_report["format_distribution"][ext] = (
                            validation_report["format_distribution"].get(ext, 0) + 1
                        )

        validation_report["receipts_found"] = len(receipt_files)

        # Get all ground truth files (traditional + webapp)
        ground_truth_files = {}

        # Add webapp ground truth
        if self._webapp_ground_truth:
            for receipt_id in self._webapp_ground_truth.keys():
                ground_truth_files[receipt_id] = f"webapp:{receipt_id}"

        # Add traditional ground truth files
        if self.ground_truth_dir.exists():
            for gt_file in self.ground_truth_dir.glob("*.json"):
                receipt_id = gt_file.stem
                if receipt_id not in ground_truth_files:  # Don't override webapp data
                    ground_truth_files[receipt_id] = str(gt_file)

                # Validate ground truth file
                try:
                    ground_truth = self.load_ground_truth(receipt_id)
                    if ground_truth is None:
                        validation_report["invalid_ground_truth"].append(receipt_id)
                except Exception as e:
                    validation_report["invalid_ground_truth"].append(receipt_id)
                    validation_report["issues"].append(
                        f"Invalid ground truth {receipt_id}: {str(e)}"
                    )

        validation_report["ground_truth_found"] = len(ground_truth_files)

        # Find matched pairs and orphans
        receipt_ids = set(receipt_files.keys())
        gt_ids = set(ground_truth_files.keys())

        matched_ids = receipt_ids.intersection(gt_ids)
        validation_report["matched_pairs"] = len(matched_ids)

        validation_report["orphaned_receipts"] = list(receipt_ids - gt_ids)
        validation_report["orphaned_ground_truth"] = list(gt_ids - receipt_ids)

        # Generate summary
        if validation_report["orphaned_receipts"]:
            validation_report["issues"].append(
                f"Found {len(validation_report['orphaned_receipts'])} receipts without ground truth"
            )

        if validation_report["orphaned_ground_truth"]:
            validation_report["issues"].append(
                f"Found {len(validation_report['orphaned_ground_truth'])} ground truth files without receipts"
            )

        if validation_report["invalid_ground_truth"]:
            validation_report["issues"].append(
                f"Found {len(validation_report['invalid_ground_truth'])} invalid ground truth files"
            )

        # Save validation report
        report_file = (
            self.metadata_dir
            / f"validation_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(validation_report, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Dataset validation complete. Found {validation_report['matched_pairs']} valid pairs"
        )
        return validation_report

    def get_dataset_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive dataset statistics.

        Returns:
            Dataset statistics and analysis
        """
        stats = {
            "generation_date": datetime.datetime.now().isoformat(),
            "total_receipts": 0,
            "total_ground_truth": 0,
            "valid_pairs": 0,
            "format_breakdown": {},
            "store_distribution": {},
            "line_item_statistics": {
                "total_items": 0,
                "avg_items_per_receipt": 0,
                "min_items": float("inf"),
                "max_items": 0,
            },
            "price_statistics": {
                "total_amounts": [],
                "avg_total": 0,
                "min_total": float("inf"),
                "max_total": 0,
            },
        }

        test_receipts = self.get_test_receipts(filter_with_ground_truth=True)
        stats["valid_pairs"] = len(test_receipts)

        total_items = 0
        item_counts = []
        total_amounts = []
        store_counts = {}

        for receipt_id, image_path in test_receipts:
            # Load ground truth
            ground_truth = self.load_ground_truth(receipt_id)
            if ground_truth:
                # Store distribution
                store_name = ground_truth.store_logo or "Unknown"
                store_counts[store_name] = store_counts.get(store_name, 0) + 1

                # Line item statistics
                num_items = len(ground_truth.line_item)
                total_items += num_items
                item_counts.append(num_items)

                # Price statistics
                if ground_truth.receipt_total:
                    total_amounts.append(ground_truth.receipt_total)

            # Format statistics
            img_path = Path(image_path)
            ext = img_path.suffix.lower()
            stats["format_breakdown"][ext] = stats["format_breakdown"].get(ext, 0) + 1

        # Calculate aggregated statistics
        stats["store_distribution"] = store_counts
        stats["line_item_statistics"]["total_items"] = total_items

        if item_counts:
            stats["line_item_statistics"]["avg_items_per_receipt"] = sum(
                item_counts
            ) / len(item_counts)
            stats["line_item_statistics"]["min_items"] = min(item_counts)
            stats["line_item_statistics"]["max_items"] = max(item_counts)

        if total_amounts:
            stats["price_statistics"]["avg_total"] = sum(total_amounts) / len(
                total_amounts
            )
            stats["price_statistics"]["min_total"] = min(total_amounts)
            stats["price_statistics"]["max_total"] = max(total_amounts)
            stats["price_statistics"][
                "total_amounts"
            ] = total_amounts  # For further analysis

        # Save statistics
        stats_file = (
            self.metadata_dir
            / f"dataset_statistics_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        with open(stats_file, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False, default=str)

        logger.info(
            f"Dataset statistics generated for {stats['valid_pairs']} receipt pairs"
        )
        return stats

    def create_dataset_split(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ) -> Dict[str, List[str]]:
        """
        Create train/validation/test splits of the dataset.

        Args:
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            random_seed: Random seed for reproducible splits

        Returns:
            Dictionary with 'train', 'val', 'test' keys containing receipt IDs
        """
        import random

        # Validate ratios
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Train, validation, and test ratios must sum to 1.0")

        # Get all valid receipt pairs
        test_receipts = self.get_test_receipts(filter_with_ground_truth=True)
        receipt_ids = [receipt_id for receipt_id, _ in test_receipts]

        # Shuffle with fixed seed for reproducibility
        random.seed(random_seed)
        random.shuffle(receipt_ids)

        total_count = len(receipt_ids)
        train_count = int(total_count * train_ratio)
        val_count = int(total_count * val_ratio)

        splits = {
            "train": receipt_ids[:train_count],
            "val": receipt_ids[train_count : train_count + val_count],
            "test": receipt_ids[train_count + val_count :],
        }

        # Save split information
        split_info = {
            "creation_date": datetime.datetime.now().isoformat(),
            "random_seed": random_seed,
            "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
            "counts": {
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
                "total": total_count,
            },
            "splits": splits,
        }

        split_file = self.metadata_dir / f"dataset_split_{random_seed}.json"
        with open(split_file, "w", encoding="utf-8") as f:
            json.dump(split_info, f, indent=2, ensure_ascii=False)

        logger.info(
            f"Dataset split created: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test"
        )
        return splits

    def load_dataset_split(
        self, random_seed: int = 42
    ) -> Optional[Dict[str, List[str]]]:
        """
        Load previously created dataset split.

        Args:
            random_seed: Random seed used to create the split

        Returns:
            Split dictionary or None if not found
        """
        split_file = self.metadata_dir / f"dataset_split_{random_seed}.json"

        if not split_file.exists():
            logger.warning(f"Dataset split file not found: {split_file}")
            return None

        try:
            with open(split_file, "r", encoding="utf-8") as f:
                split_info = json.load(f)

            return split_info["splits"]

        except Exception as e:
            logger.error(f"Error loading dataset split: {e}")
            return None

    def calculate_image_hash(self, image_path: str) -> str:
        """
        Calculate hash of image file for deduplication.

        Args:
            image_path: Path to image file

        Returns:
            SHA256 hash of the image file
        """
        try:
            with open(image_path, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()
        except Exception as e:
            logger.error(f"Error calculating hash for {image_path}: {e}")
            return ""

    def find_duplicate_images(self) -> Dict[str, List[str]]:
        """
        Find duplicate images in the dataset based on file hashes.

        Returns:
            Dictionary mapping hashes to lists of duplicate file paths
        """
        hash_map = {}
        test_receipts = self.get_test_receipts(filter_with_ground_truth=False)

        for receipt_id, image_path in test_receipts:
            image_hash = self.calculate_image_hash(image_path)
            if image_hash:
                if image_hash not in hash_map:
                    hash_map[image_hash] = []
                hash_map[image_hash].append(image_path)

        # Filter to only duplicates
        duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}

        if duplicates:
            logger.warning(f"Found {len(duplicates)} sets of duplicate images")
        else:
            logger.info("No duplicate images found")

        return duplicates


def create_sample_ground_truth(receipt_id: str = "sample_001") -> ExtractedReceipt:
    """
    Create a sample ground truth receipt for testing purposes.

    Args:
        receipt_id: ID for the sample receipt

    Returns:
        Sample ExtractedReceipt with realistic data
    """
    # Create store location
    store_location = StoreLocation(
        store_street="Musterstraße 123",
        store_city="Musterstadt",
        store_zip_code="12345",
    )

    # Create line items using new schema
    line_items = [
        ReceiptLineItem(
            item_name="Bananen",
            item_subtotal=2.39,
            item_amount="1.2",
            item_price_per_unit="1.99",
            item_price_unit="EUR/KG",
            item_taxclass="A",
        ),
        ReceiptLineItem(
            item_name="Milch 1,5% H-Milch 1L",
            item_subtotal=1.19,
            item_amount="1",
            item_price_per_unit="1.19",
            item_taxclass="A",
        ),
        ReceiptLineItem(
            item_name="Vollkornbrot 500g",
            item_subtotal=2.49,
            item_amount="1",
            item_price_per_unit="2.49",
            item_taxclass="A",
        ),
    ]

    return ExtractedReceipt(
        currency="EUR",
        receipt_total=23.45,
        store_logo="REWE",
        line_item=line_items,
        payment_method="EC-Karte",
        receipt_date="2024-01-15",
        receipt_time="14:30:25",
        store_location=store_location,
    )


if __name__ == "__main__":
    # Test the data manager
    data_manager = TestDataManager("test_data")

    # Create and save sample ground truth
    sample_gt = create_sample_ground_truth()
    data_manager.save_ground_truth("sample_001", sample_gt)

    # Load it back
    loaded_gt = data_manager.load_ground_truth("sample_001")
    if loaded_gt is None:
        print("Failed to load ground truth for sample receipt")
    else:
        print(f"Successfully saved and loaded ground truth for sample receipt")
        print(
            f"Store: {loaded_gt.store_logo}, Total: {loaded_gt.receipt_total}, Items: {len(loaded_gt.line_item)}"
        )

    # Validate dataset
    validation_report = data_manager.validate_dataset()
    print(
        f"Validation complete. Found {validation_report['matched_pairs']} valid pairs"
    )

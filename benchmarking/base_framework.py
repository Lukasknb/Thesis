"""
OCR Benchmarking Framework - Base Classes and Interfaces

This module provides the foundational structure for benchmarking different OCR
and document processing approaches based on the thesis plan requirements.

The framework supports:
- Cloud APIs (Google Document AI, Amazon Textract, Microsoft Azure Form Recognizer)
- Self-hosted OCR (PaddleOCR, Tesseract)
- OCR-free models (Donut, LayoutLM variants)

Key principles:
- Uniform interface for drop-in replacement of approaches
- Standardized data structures for comparison
- Comprehensive evaluation metrics
- Cost analysis capabilities
"""

import os
import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, asdict, field
from pathlib import Path
import datetime

from config_manager import get_logger


logger = get_logger(__name__)


@dataclass
class ReceiptLineItem:
    """Standardized line item structure based on target schema."""

    item_name: str
    item_subtotal: float
    item_amount: Optional[str] = None
    item_price_per_unit: Optional[str] = None
    item_price_unit: Optional[str] = None
    item_taxclass: Optional[str] = None
    item_additional_info: Optional[str] = None
    item_internal_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        result = {"item_name": self.item_name, "item_subtotal": self.item_subtotal}

        # Add optional fields only if they have values
        if self.item_amount is not None:
            result["item_amount"] = self.item_amount
        if self.item_price_per_unit is not None:
            result["item_price_per_unit"] = self.item_price_per_unit
        if self.item_price_unit is not None:
            result["item_price_unit"] = self.item_price_unit
        if self.item_taxclass is not None:
            result["item_taxclass"] = self.item_taxclass
        if self.item_additional_info is not None:
            result["item_additional_info"] = self.item_additional_info
        if self.item_internal_id is not None:
            result["item_internal_id"] = self.item_internal_id

        return result


@dataclass
class StoreLocation:
    """Store location structure based on target schema."""

    store_street: Optional[str] = None
    store_city: Optional[str] = None
    store_zip_code: Optional[str] = None


@dataclass
class ExtractedReceipt:
    """Standardized receipt structure based on target schema."""

    currency: str = "EUR"
    receipt_total: Optional[float] = None
    store_logo: Optional[str] = None
    line_item: List[ReceiptLineItem] = field(default_factory=list)
    payment_method: Optional[str] = None
    receipt_date: Optional[str] = None
    receipt_time: Optional[str] = None
    store_location: Optional[StoreLocation] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization, ensuring proper schema compliance."""
        result = {
            "currency": self.currency,
            "receipt_total": self.receipt_total,
            "store_logo": self.store_logo,
            "line_item": [
                {
                    "item_name": item.item_name,
                    "item_subtotal": item.item_subtotal,
                    "item_amount": item.item_amount,
                    "item_price_per_unit": item.item_price_per_unit,
                    "item_price_unit": item.item_price_unit,
                    "item_taxclass": item.item_taxclass,
                    "item_additional_info": item.item_additional_info,
                    "item_internal_id": item.item_internal_id,
                }
                for item in self.line_item
            ],
        }

        # Add optional fields only if they have values
        if self.payment_method is not None:
            result["payment_method"] = self.payment_method
        if self.receipt_date is not None:
            result["receipt_date"] = self.receipt_date
        if self.receipt_time is not None:
            result["receipt_time"] = self.receipt_time
        if self.store_location is not None:
            result["store_location"] = {
                "store_street": self.store_location.store_street,
                "store_city": self.store_location.store_city,
                "store_zip_code": self.store_location.store_zip_code,
            }

        return result

    def validate_required_fields(self) -> bool:
        """Validate that required fields according to target schema are present."""
        required_fields = ["currency", "receipt_total", "store_logo"]

        for field in required_fields:
            value = getattr(self, field, None)
            if value is None or (isinstance(value, str) and not value.strip()):
                logger.warning(f"Required field '{field}' is missing or empty")
                return False

        # Validate line items have required fields
        for i, item in enumerate(self.line_item):
            if not item.item_name or not item.item_name.strip():
                logger.warning(f"Line item {i}: 'item_name' is required")
                return False
            if item.item_subtotal is None:
                logger.warning(f"Line item {i}: 'item_subtotal' is required")
                return False

        return True


@dataclass
class ProcessingResult:
    """Result container for OCR processing with metadata and performance data."""

    receipt_data: ExtractedReceipt
    processing_time_ms: float
    confidence_scores: Dict[str, float]
    raw_output: Optional[Any] = None
    error: Optional[str] = None
    approach_name: str = ""

    # OCR-specific timing and caching information
    ocr_time_ms: Optional[float] = (
        None  # Actual OCR time (None if not tracked separately)
    )
    cache_status: Optional[str] = None  # "hit", "miss", "disabled", or None
    cache_metadata: Optional[Dict] = None  # Additional cache information

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class EvaluationMetrics:
    """Comprehensive evaluation metrics for comparing OCR approaches."""

    # Field-level accuracy metrics
    field_accuracy: Dict[str, float]

    # Line item accuracy metrics
    line_item_accuracy: Dict[str, float]

    # Overall performance metrics
    overall_accuracy: float
    precision: float
    recall: float
    f1_score: float

    # Performance metrics
    processing_time_ms: float

    # Cost metrics
    cost_per_document: Optional[float] = None


class OCRApproach(ABC):
    """
    Abstract base class that defines the interface all OCR approaches must implement.

    This ensures uniform testing interface and drop-in replacement capability.
    Each approach (Google Document AI, PaddleOCR, Donut, etc.) must inherit from
    this class and implement all abstract methods.
    """

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the OCR approach.

        Args:
            name: Human-readable name of the approach (e.g., "Google Document AI")
            config: Configuration dictionary specific to the approach
        """
        self.name = name
        self.config = config or {}
        self.total_cost = 0.0
        self.total_processed = 0
        self._setup_complete = False

    @abstractmethod
    def setup(self) -> bool:
        """
        Initialize the OCR approach (authenticate APIs, load models, etc.).

        This method should handle all necessary setup steps:
        - API authentication and credential validation
        - Model loading and initialization
        - Dependency verification
        - Resource allocation

        Returns:
            bool: True if setup successful, False otherwise

        Raises:
            Exception: Should catch and log setup errors appropriately
        """
        pass

    @abstractmethod
    def process_receipt(self, image_path: str) -> ProcessingResult:
        """
        Process a receipt image and return standardized results.

        This is the core method that each approach must implement to:
        - Read and preprocess the image
        - Extract text and structured data
        - Convert results to standardized format
        - Measure processing time and confidence

        Args:
            image_path: Path to the receipt image file

        Returns:
            ProcessingResult: Standardized result with extracted data and metadata

        Raises:
            Exception: Should handle and log processing errors gracefully
        """
        pass

    @abstractmethod
    def cleanup(self):
        """
        Clean up resources (close connections, unload models, etc.).

        This method should:
        - Close API connections
        - Unload models from memory
        - Release GPU resources
        - Clean up temporary files
        """
        pass

    # Cost tracking methods (implemented in base class)
    def get_cost_per_document(self) -> float:
        """Calculate average cost per document processed."""
        if self.total_processed == 0:
            return 0.0
        return self.total_cost / self.total_processed

    def update_cost(self, cost: float):
        """Update total cost tracking."""
        self.total_cost += cost
        self.total_processed += 1

    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics for this approach."""
        return {
            "name": self.name,
            "total_processed": self.total_processed,
            "total_cost": self.total_cost,
            "average_cost_per_document": self.get_cost_per_document(),
            "setup_complete": self._setup_complete,
        }

    # Standardized data cleaning methods (implemented in base class)
    def _clean_price(self, price_str: Optional[str]) -> Optional[float]:
        """
        Clean price string to numeric format.

        Args:
            price_str: Price string from OCR

        Returns:
            Cleaned price as float or None
        """
        if not price_str:
            return None

        try:
            # Handle non-string input
            if not isinstance(price_str, str):
                return round(float(price_str), 2)

            # Remove currency symbols and whitespace
            cleaned = (
                price_str.replace("€", "").replace("$", "").replace("£", "").strip()
            )

            # Handle different decimal separators
            if "," in cleaned and "." not in cleaned:
                cleaned = cleaned.replace(",", ".")
            elif "," in cleaned and "." in cleaned:
                # European format (1.234,56)
                cleaned = cleaned.replace(".", "").replace(",", ".")

            return round(float(cleaned), 2)

        except (ValueError, TypeError):
            logger.warning(f"Failed to convert price: {price_str}")
            return None

    def _parse_date(self, date_str: Optional[str]) -> Optional[str]:
        """
        Parse and format date string to ISO format.

        Args:
            date_str: Date string from OCR

        Returns:
            ISO formatted date string or None
        """
        if not date_str:
            return None

        import re
        import datetime

        try:
            # Remove all spaces and normalize separators
            cleaned = date_str.strip()
            cleaned = re.sub(r"[\s]+", "", cleaned)
            cleaned = re.sub(r"[/-]", ".", cleaned)
            cleaned = re.sub(r"\.{2,}", ".", cleaned)
            cleaned = cleaned.strip(".")

            # Common date formats
            formats = [
                "%d.%m.%Y",
                "%d.%m.%y",
                "%Y.%m.%d",
                "%d/%m/%Y",
                "%d/%m/%y",
                "%Y/%m/%d",
                "%d-%m-%Y",
                "%d-%m-%y",
                "%Y-%m-%d",
            ]

            for fmt in formats:
                try:
                    parsed_date = datetime.datetime.strptime(cleaned, fmt)
                    return parsed_date.strftime("%Y-%m-%d")
                except ValueError:
                    continue

            # Handle 2-digit year ambiguity
            if len(cleaned.split(".")) == 3:
                parts = cleaned.split(".")
                if len(parts[2]) == 2:
                    year = int(parts[2])
                    if year > 50:  # Assume 1950-1999
                        year += 1900
                    else:  # Assume 2000-2049
                        year += 2000

                    try:
                        parsed_date = datetime.datetime(
                            year, int(parts[1]), int(parts[0])
                        )
                        return parsed_date.strftime("%Y-%m-%d")
                    except ValueError:
                        pass

            logger.warning(f"Could not parse date: {date_str}")
            return None

        except Exception as e:
            logger.warning(f"Error parsing date '{date_str}': {e}")
            return None

    def _parse_time(self, time_str: Optional[str]) -> Optional[str]:
        """
        Parse and format time string to HH:MM format.

        Args:
            time_str: Time string from OCR

        Returns:
            Formatted time string or None
        """
        if not time_str:
            return None

        import re

        try:
            # Remove spaces and normalize
            cleaned = time_str.strip()

            # Handle different time formats
            time_patterns = [
                r"(\d{1,2}):(\d{2}):(\d{2})",  # HH:MM:SS
                r"(\d{1,2}):(\d{2})",  # HH:MM
                r"(\d{1,2})\.(\d{2})",  # HH.MM
                r"(\d{2})(\d{2})",  # HHMM
            ]

            for pattern in time_patterns:
                match = re.search(pattern, cleaned)
                if match:
                    groups = match.groups()
                    hour = int(groups[0])
                    minute = int(groups[1])

                    # Validate time
                    if 0 <= hour <= 23 and 0 <= minute <= 59:
                        return f"{hour:02d}:{minute:02d}"

            logger.warning(f"Could not parse time: {time_str}")
            return None

        except Exception as e:
            logger.warning(f"Error parsing time '{time_str}': {e}")
            return None

    def _clean_text(self, text: Optional[str]) -> Optional[str]:
        """
        Clean text string by removing extra whitespace and normalizing.

        Args:
            text: Raw text string from OCR

        Returns:
            Cleaned text string or None
        """
        if not text:
            return None

        try:
            # Remove extra whitespace and normalize
            cleaned = " ".join(text.split())

            # Remove special characters that are often OCR artifacts
            import re

            cleaned = re.sub(r"[^\w\s\-.,&@()/]", "", cleaned)

            return cleaned.strip() if cleaned.strip() else None

        except Exception as e:
            logger.warning(f"Error cleaning text '{text}': {e}")
            return None


class TestDataManager:
    """
    Manages test datasets and ground truth data for benchmarking.

    Handles:
    - Loading and organizing receipt images
    - Managing ground truth annotations
    - Data validation and consistency checks
    - Dataset splitting for training/testing
    """

    def __init__(self, data_dir: str):
        """
        Initialize data manager.

        Args:
            data_dir: Root directory containing receipts and ground truth data
        """
        self.data_dir = Path(data_dir)
        self.receipts_dir = self.data_dir / "receipts"
        self.ground_truth_dir = self.data_dir / "ground_truth"

        # Create directories if they don't exist
        self.receipts_dir.mkdir(parents=True, exist_ok=True)
        self.ground_truth_dir.mkdir(parents=True, exist_ok=True)

    def load_ground_truth(self, receipt_id: str) -> Optional[ExtractedReceipt]:
        """
        Load ground truth data for a receipt.

        Args:
            receipt_id: Unique identifier for the receipt

        Returns:
            ExtractedReceipt or None if not found
        """
        # Implementation will be added later
        pass

    def save_ground_truth(self, receipt_id: str, ground_truth: ExtractedReceipt):
        """
        Save ground truth data for a receipt.

        Args:
            receipt_id: Unique identifier for the receipt
            ground_truth: Ground truth data to save
        """
        # Implementation will be added later
        pass

    def get_test_receipts(self) -> List[Tuple[str, str]]:
        """
        Get list of test receipts available for processing.

        Returns:
            List of (receipt_id, image_path) tuples
        """
        # Implementation will be added later
        pass

    def validate_dataset(self) -> Dict[str, Any]:
        """
        Validate dataset integrity and completeness.

        Returns:
            Validation report with statistics and issues found
        """
        # Implementation will be added later
        pass


class EvaluationFramework:
    """
    Framework for evaluating and comparing OCR approaches.

    Provides:
    - Standardized evaluation metrics
    - Statistical analysis
    - Performance comparison
    - Result visualization support
    """

    def __init__(self, data_manager: TestDataManager):
        """
        Initialize evaluation framework.

        Args:
            data_manager: Data manager instance for accessing test data
        """
        self.data_manager = data_manager
        self.results = {}

    def evaluate_approach(
        self, approach: OCRApproach, receipt_ids: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate an OCR approach against ground truth data.

        Args:
            approach: OCR approach to evaluate
            receipt_ids: Specific receipt IDs to test (None for all)

        Returns:
            Comprehensive evaluation results
        """
        # Implementation will be added later
        pass

    def compare_approaches(
        self, approach_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Compare multiple approaches and generate comparison report.

        Args:
            approach_names: List of approach names to compare (None for all)

        Returns:
            Comparison report with rankings and statistical analysis
        """
        # Implementation will be added later
        pass

    def calculate_statistical_significance(
        self, approach1: str, approach2: str
    ) -> Dict[str, Any]:
        """
        Calculate statistical significance between two approaches.

        Args:
            approach1: Name of first approach
            approach2: Name of second approach

        Returns:
            Statistical test results (t-test, p-values, etc.)
        """
        # Implementation will be added later
        pass

    def save_results(self, output_path: str):
        """
        Save evaluation results to file.

        Args:
            output_path: Path to save results JSON file
        """
        # Implementation will be added later
        pass


class CostAnalyzer:
    """
    Analyzes and compares costs of different OCR approaches.

    Supports:
    - Cloud API pricing models
    - Self-hosted infrastructure costs
    - Total Cost of Ownership (TCO) analysis
    - Break-even calculations
    - Volume pricing tiers
    """

    def __init__(self):
        """Initialize cost analyzer."""
        self.cost_models = {}

    def add_cloud_api_cost_model(
        self,
        name: str,
        cost_per_page: float,
        volume_tiers: Optional[Dict[int, float]] = None,
    ):
        """
        Add cost model for cloud API service.

        Args:
            name: Name of the approach
            cost_per_page: Base cost per page processed
            volume_tiers: Optional volume discount tiers {threshold: discounted_price}
        """
        # Implementation will be added later
        pass

    def add_self_hosted_cost_model(
        self,
        name: str,
        setup_cost: float,
        monthly_operational_cost: float,
        developer_hours: float,
        hourly_rate: float = 50.0,
    ):
        """
        Add cost model for self-hosted solution.

        Args:
            name: Name of the approach
            setup_cost: One-time setup and deployment cost
            monthly_operational_cost: Monthly infrastructure costs
            developer_hours: Development and maintenance time required
            hourly_rate: Developer hourly rate
        """
        # Implementation will be added later
        pass

    def calculate_tco(
        self, approach_name: str, monthly_volume: int, time_horizon_months: int = 12
    ) -> Dict[str, float]:
        """
        Calculate Total Cost of Ownership for an approach.

        Args:
            approach_name: Name of the approach
            monthly_volume: Documents processed per month
            time_horizon_months: Time period for TCO calculation

        Returns:
            TCO breakdown with setup, operational, and total costs
        """
        # Implementation will be added later
        pass

    def find_break_even_point(
        self, cloud_approach: str, self_hosted_approach: str, max_volume: int = 100000
    ) -> Optional[Dict[str, Any]]:
        """
        Find break-even point between cloud and self-hosted approaches.

        Args:
            cloud_approach: Name of cloud-based approach
            self_hosted_approach: Name of self-hosted approach
            max_volume: Maximum volume to analyze

        Returns:
            Break-even analysis results
        """
        # Implementation will be added later
        pass


class QualitativeAssessment:
    """
    Framework for assessing qualitative factors beyond accuracy and cost.

    Evaluates:
    - Ease of setup and maintenance
    - Customization capabilities
    - Data privacy and security
    - Vendor lock-in risks
    - Development complexity
    - Scalability characteristics
    """

    def __init__(self):
        """Initialize qualitative assessment framework."""
        self.assessment_criteria = {
            "ease_of_setup": "How difficult is initial setup and deployment?",
            "maintenance_burden": "Ongoing maintenance and update requirements?",
            "customization_flexibility": "Ability to customize for specific needs?",
            "data_privacy": "Data privacy and security considerations?",
            "vendor_lock_in": "Risk of vendor dependency and lock-in?",
            "development_complexity": "Complexity for developers to implement?",
            "scalability": "Ability to scale with growing volume?",
            "multilingual_support": "Support for multiple languages?",
            "document_format_support": "Range of supported document formats?",
        }

    def assess_approach(
        self, approach_name: str, criteria_scores: Dict[str, int]
    ) -> Dict[str, Any]:
        """
        Assess an approach on qualitative criteria.

        Args:
            approach_name: Name of the approach to assess
            criteria_scores: Scores (1-5) for each criterion

        Returns:
            Qualitative assessment results
        """
        # Implementation will be added later
        pass

    def compare_qualitative_factors(self, approaches: List[str]) -> Dict[str, Any]:
        """
        Compare approaches on qualitative factors.

        Args:
            approaches: List of approach names to compare

        Returns:
            Comparative qualitative analysis
        """
        # Implementation will be added later
        pass


# Factory and utility functions


def create_approach_factory() -> Dict[str, type]:
    """
    Return a mapping of approach names to their implementation classes.

    This will be populated as concrete implementations are added.

    Returns:
        Dictionary mapping approach names to class types
    """
    return {
        # Will be populated with concrete implementations:
        # 'google_document_ai': GoogleDocumentAIApproach,
        # 'amazon_textract': AmazonTextractApproach,
        # 'paddleocr': PaddleOCRApproach,
        # 'tesseract': TesseractApproach,
        # 'donut': DonutApproach,
        # etc.
    }


def validate_approach_implementation(approach_class: type) -> bool:
    """
    Validate that an approach class properly implements the OCRApproach interface.

    Args:
        approach_class: Class to validate

    Returns:
        True if implementation is valid
    """
    required_methods = ["setup", "process_receipt", "cleanup"]

    for method in required_methods:
        if not hasattr(approach_class, method):
            logger.error(f"Approach class missing required method: {method}")
            return False

        if not callable(getattr(approach_class, method)):
            logger.error(f"Approach class method {method} is not callable")
            return False

    return True


def create_sample_config_template() -> Dict[str, Dict[str, Any]]:
    """
    Create sample configuration templates for different approach types.

    Returns:
        Configuration templates organized by approach type
    """
    return {
        "cloud_api_template": {
            "api_key": "your-api-key",
            "endpoint": "api-endpoint-url",
            "region": "service-region",
            "timeout_seconds": 30,
            "retry_attempts": 3,
        },
        "self_hosted_template": {
            "model_path": "/path/to/model",
            "device": "cpu",  # or 'cuda'
            "batch_size": 1,
            "confidence_threshold": 0.5,
            "preprocessing_options": {},
        },
        "hybrid_template": {
            "primary_approach": "approach_name",
            "fallback_approach": "fallback_name",
            "confidence_threshold": 0.8,
            "cost_optimization": True,
        },
    }


if __name__ == "__main__":
    print("OCR Benchmarking Framework - Base Classes")
    print("=" * 50)

    print("\nFramework components:")
    print("✓ OCRApproach - Abstract base class for all implementations")
    print("✓ ExtractedReceipt - Standardized data structure")
    print("✓ ProcessingResult - Result container with metadata")
    print("✓ TestDataManager - Dataset and ground truth management")
    print("✓ EvaluationFramework - Performance evaluation and comparison")
    print("✓ CostAnalyzer - TCO and cost analysis")
    print("✓ QualitativeAssessment - Non-quantitative factor evaluation")

    print("\nNext steps:")
    print("1. Implement concrete OCR approach classes")
    print("2. Complete TestDataManager implementation")
    print("3. Build evaluation metrics calculation")
    print("4. Add cost analysis implementation")
    print("5. Create benchmarking notebook")

    print("\nFramework ready for implementation!")

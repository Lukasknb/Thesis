"""
Processor categorization system for scalable OCR benchmarking visualizations.

This module provides strategic categorization of 20+ processors into meaningful
groups for hierarchical visualization and analysis. It enables cloud vs self-hosted
comparisons, cost tier analysis, and processing approach comparisons.
"""

from typing import Dict, List, Any, Optional, Set
from dataclasses import dataclass, field
import re
import logging

from config_manager import get_logger


logger = get_logger(__name__)


@dataclass
class ProcessorCategory:
    """Represents a processor category with metadata."""

    name: str
    processors: List[str]
    color: str
    description: str
    cost_model_type: Optional[str] = None
    typical_cost_range: Optional[str] = None


@dataclass
class ProcessorCategories:
    """Complete categorization system for all processors."""

    deployment_model: Dict[str, ProcessorCategory] = field(default_factory=dict)
    cost_tier: Dict[str, ProcessorCategory] = field(default_factory=dict)
    processing_approach: Dict[str, ProcessorCategory] = field(default_factory=dict)
    model_generation: Dict[str, ProcessorCategory] = field(default_factory=dict)

    def get_category_for_processor(
        self, processor_name: str, category_type: str
    ) -> Optional[str]:
        """Get the category name for a processor in a specific category type."""
        category_dict = getattr(self, category_type, {})
        for category_name, category in category_dict.items():
            if processor_name in category.processors:
                return category_name
        return None


class ProcessorCategorizer:
    """Manages processor categorization based on configuration and naming patterns."""

    def __init__(self):
        """Initialize categorization rules and color schemes."""
        self.categories = ProcessorCategories()
        self._initialize_categories()

    def _initialize_categories(self):
        """Initialize all category definitions."""
        self._initialize_deployment_categories()
        self._initialize_cost_tier_categories()
        self._initialize_processing_approach_categories()
        self._initialize_model_generation_categories()

    def _initialize_deployment_categories(self):
        """Initialize deployment model categories."""
        self.categories.deployment_model = {
            "cloud_api": ProcessorCategory(
                name="Cloud APIs",
                processors=[],
                color="#1f77b4",  # Blue
                description="Enterprise cloud document processing APIs",
                cost_model_type="per_page",
                typical_cost_range="$0.01-0.05 per page",
            ),
            "openai_models": ProcessorCategory(
                name="OpenAI Models",
                processors=[],
                color="#ff7f0e",  # Orange
                description="OpenAI GPT and reasoning models",
                cost_model_type="per_token",
                typical_cost_range="$0.05-10.00 per 1M tokens",
            ),
            "self_hosted": ProcessorCategory(
                name="Self-hosted",
                processors=[],
                color="#2ca02c",  # Green
                description="Self-hosted OCR and processing solutions",
                cost_model_type="self_hosted",
                typical_cost_range="Setup + operational costs",
            ),
        }

    def _initialize_cost_tier_categories(self):
        """Initialize cost tier categories."""
        self.categories.cost_tier = {
            "ultra_budget": ProcessorCategory(
                name="Ultra Budget",
                processors=[],
                color="#d62728",  # Red
                description="Ultra-low cost solutions (≤$0.15 per 1M tokens)",
                typical_cost_range="$0.05-0.15 per 1M tokens",
            ),
            "mid_tier": ProcessorCategory(
                name="Mid-tier",
                processors=[],
                color="#ff7f0e",  # Orange
                description="Balanced cost-performance solutions ($0.25-1.10 per 1M tokens)",
                typical_cost_range="$0.25-1.10 per 1M tokens",
            ),
            "premium": ProcessorCategory(
                name="Premium",
                processors=[],
                color="#1f77b4",  # Blue
                description="High-performance, premium solutions (≥$1.25 per 1M tokens)",
                typical_cost_range="$1.25+ per 1M tokens",
            ),
            "self_hosted": ProcessorCategory(
                name="Self-hosted",
                processors=[],
                color="#2ca02c",  # Green
                description="One-time setup plus operational costs",
                typical_cost_range="Setup + monthly operational",
            ),
        }

    def _initialize_processing_approach_categories(self):
        """Initialize processing approach categories."""
        self.categories.processing_approach = {
            "text_based": ProcessorCategory(
                name="Text-based",
                processors=[],
                color="#9467bd",  # Purple
                description="OCR extraction → text → LLM processing",
                typical_cost_range="Lower image token costs",
            ),
            "vision_based": ProcessorCategory(
                name="Vision-based",
                processors=[],
                color="#8c564b",  # Brown
                description="Direct image → vision model processing",
                typical_cost_range="Higher image token costs",
            ),
            "hybrid": ProcessorCategory(
                name="Hybrid",
                processors=[],
                color="#e377c2",  # Pink
                description="Combined OCR + structured processing",
                typical_cost_range="Varies by approach",
            ),
            "api_based": ProcessorCategory(
                name="API-based",
                processors=[],
                color="#7f7f7f",  # Gray
                description="Cloud API document processing",
                typical_cost_range="Per-page pricing",
            ),
        }

    def _initialize_model_generation_categories(self):
        """Initialize model generation categories."""
        self.categories.model_generation = {
            "legacy": ProcessorCategory(
                name="Legacy",
                processors=[],
                color="#bcbd22",  # Olive
                description="GPT-4o series and earlier models",
                typical_cost_range="$0.15-2.50 per 1M tokens",
            ),
            "current_generation": ProcessorCategory(
                name="Current Generation",
                processors=[],
                color="#17becf",  # Cyan
                description="GPT-5 series models",
                typical_cost_range="$0.05-10.00 per 1M tokens",
            ),
            "reasoning_models": ProcessorCategory(
                name="Reasoning Models",
                processors=[],
                color="#ff7f0e",  # Orange
                description="O-series reasoning-focused models",
                typical_cost_range="$1.10-4.40 per 1M tokens",
            ),
            "self_hosted": ProcessorCategory(
                name="Self-hosted",
                processors=[],
                color="#2ca02c",  # Green
                description="Locally deployed processing solutions",
                typical_cost_range="Infrastructure costs",
            ),
        }

    def categorize_processors(
        self, processor_configs: Dict[str, Any]
    ) -> ProcessorCategories:
        """
        Categorize all processors based on configuration data.

        Args:
            processor_configs: Processor configurations from config.yaml

        Returns:
            Complete categorization of all processors
        """
        # Clear existing processor lists
        self._clear_processor_lists()

        # Extract enabled processors
        enabled_processors = []
        for processor_id, config in processor_configs.items():
            if config.get("enabled", False):
                processor_name = config.get("name", processor_id)
                enabled_processors.append((processor_id, processor_name, config))

        logger.info(f"Categorizing {len(enabled_processors)} enabled processors")

        # Categorize each processor
        for processor_id, processor_name, config in enabled_processors:
            self._categorize_single_processor(processor_id, processor_name, config)

        # Log categorization summary
        self._log_categorization_summary()

        return self.categories

    def _clear_processor_lists(self):
        """Clear all processor lists in categories."""
        for category_type in [
            "deployment_model",
            "cost_tier",
            "processing_approach",
            "model_generation",
        ]:
            category_dict = getattr(self.categories, category_type)
            for category in category_dict.values():
                category.processors = []

    def _categorize_single_processor(
        self, processor_id: str, processor_name: str, config: Dict[str, Any]
    ):
        """Categorize a single processor into all category types."""
        # Deployment model categorization
        deployment_category = self._determine_deployment_category(
            processor_id, processor_name, config
        )
        self.categories.deployment_model[deployment_category].processors.append(
            processor_name
        )

        # Cost tier categorization
        cost_category = self._determine_cost_category(
            processor_id, processor_name, config
        )
        self.categories.cost_tier[cost_category].processors.append(processor_name)

        # Processing approach categorization
        approach_category = self._determine_processing_approach(
            processor_id, processor_name, config
        )
        self.categories.processing_approach[approach_category].processors.append(
            processor_name
        )

        # Model generation categorization
        generation_category = self._determine_model_generation(
            processor_id, processor_name, config
        )
        self.categories.model_generation[generation_category].processors.append(
            processor_name
        )

    def _determine_deployment_category(
        self, processor_id: str, processor_name: str, config: Dict[str, Any]
    ) -> str:
        """Determine deployment model category for a processor."""
        if "google" in processor_id.lower() or "document_ai" in processor_id.lower():
            return "cloud_api"
        elif any(
            pattern in processor_id.lower()
            for pattern in ["openai", "gpt", "o1", "o3", "o4"]
        ):
            return "openai_models"
        else:
            return "self_hosted"

    def _determine_cost_category(
        self, processor_id: str, processor_name: str, config: Dict[str, Any]
    ) -> str:
        """Determine cost tier category for a processor."""
        cost_model = config.get("cost_model", {})
        cost_type = cost_model.get("type", "unknown")

        if cost_type == "self_hosted":
            return "self_hosted"
        elif cost_type == "per_token":
            input_cost = cost_model.get("input_cost_per_1m_tokens", 0)
            if input_cost <= 0.15:
                return "ultra_budget"
            elif input_cost <= 1.10:
                return "mid_tier"
            else:
                return "premium"
        elif cost_type == "per_page":
            # Cloud APIs typically fall into mid-tier equivalent
            return "mid_tier"
        else:
            # Default to mid-tier for unknown cost models
            return "mid_tier"

    def _determine_processing_approach(
        self, processor_id: str, processor_name: str, config: Dict[str, Any]
    ) -> str:
        """Determine processing approach category for a processor."""
        if "vision" in processor_id.lower():
            return "vision_based"
        elif any(
            pattern in processor_id.lower()
            for pattern in ["simple", "enhanced", "chunked"]
        ):
            return "text_based"
        elif "google" in processor_id.lower() or "document_ai" in processor_id.lower():
            return "api_based"
        else:
            return "hybrid"

    def _determine_model_generation(
        self, processor_id: str, processor_name: str, config: Dict[str, Any]
    ) -> str:
        """Determine model generation category for a processor."""
        if any(pattern in processor_id.lower() for pattern in ["o1", "o3", "o4"]):
            return "reasoning_models"
        elif "gpt5" in processor_id.lower() or "gpt-5" in processor_id.lower():
            return "current_generation"
        elif any(pattern in processor_id.lower() for pattern in ["gpt4", "gpt-4"]):
            return "legacy"
        elif any(
            pattern in processor_id.lower() for pattern in ["google", "document_ai"]
        ):
            return "legacy"  # Treat as legacy enterprise solution
        else:
            return "self_hosted"

    def _log_categorization_summary(self):
        """Log summary of categorization results."""
        logger.info("Processor categorization summary:")

        for category_type in [
            "deployment_model",
            "cost_tier",
            "processing_approach",
            "model_generation",
        ]:
            category_dict = getattr(self.categories, category_type)
            logger.info(f"\n{category_type.replace('_', ' ').title()}:")
            for category_name, category in category_dict.items():
                processor_count = len(category.processors)
                logger.info(f"  {category.name}: {processor_count} processors")
                if processor_count > 0:
                    logger.debug(f"    Processors: {category.processors}")

    def get_category_color_scheme(self, category_type: str) -> Dict[str, str]:
        """Get color scheme for a specific category type."""
        category_dict = getattr(self.categories, category_type, {})
        return {name: category.color for name, category in category_dict.items()}

    def get_processors_in_category(
        self, category_type: str, category_name: str
    ) -> List[str]:
        """Get list of processors in a specific category."""
        category_dict = getattr(self.categories, category_type, {})
        category = category_dict.get(category_name)
        return category.processors if category else []

    def filter_data_by_category(
        self, data: Dict[str, Any], category_type: str, category_names: List[str]
    ) -> Dict[str, Any]:
        """
        Filter benchmark data to include only processors in specified categories.

        Args:
            data: Benchmark results data
            category_type: Type of category ('deployment_model', 'cost_tier', etc.)
            category_names: List of category names to include

        Returns:
            Filtered data containing only processors in specified categories
        """
        # Get all processors in the specified categories
        included_processors = set()
        for category_name in category_names:
            processors = self.get_processors_in_category(category_type, category_name)
            included_processors.update(processors)

        # Filter the data
        filtered_data = {}
        for processor_id, processor_data in data.items():
            processor_name = processor_data.get("processor_name", processor_id)
            if processor_name in included_processors:
                filtered_data[processor_id] = processor_data

        logger.info(
            f"Filtered data: {len(filtered_data)} processors from categories {category_names}"
        )
        return filtered_data

    def get_top_n_by_category(
        self,
        data: Dict[str, Any],
        category_type: str,
        metric: str = "accuracy",
        n: int = 3,
    ) -> Dict[str, List[str]]:
        """
        Get top N processors in each category based on a metric.

        Args:
            data: Benchmark results data
            category_type: Type of category
            metric: Metric to sort by ('accuracy', 'processing_time', 'cost')
            n: Number of top processors to return per category

        Returns:
            Dictionary mapping category names to lists of top processor names
        """
        category_dict = getattr(self.categories, category_type, {})
        result = {}

        for category_name, category in category_dict.items():
            # Get performance data for processors in this category
            category_performance = []
            for processor_name in category.processors:
                # Find corresponding processor data
                processor_data = self._find_processor_data(data, processor_name)
                if processor_data:
                    performance_value = self._extract_metric_value(
                        processor_data, metric
                    )
                    if performance_value is not None:
                        category_performance.append((processor_name, performance_value))

            # Sort and get top N
            if metric == "processing_time":
                # For processing time, lower is better
                category_performance.sort(key=lambda x: x[1])
            else:
                # For accuracy and other metrics, higher is better
                category_performance.sort(key=lambda x: x[1], reverse=True)

            result[category_name] = [name for name, _ in category_performance[:n]]

        return result

    def _find_processor_data(
        self, data: Dict[str, Any], processor_name: str
    ) -> Optional[Dict[str, Any]]:
        """Find processor data by processor name."""
        for processor_data in data.values():
            if processor_data.get("processor_name") == processor_name:
                return processor_data
        return None

    def _extract_metric_value(
        self, processor_data: Dict[str, Any], metric: str
    ) -> Optional[float]:
        """Extract metric value from processor data."""
        if metric == "accuracy":
            # Extract average accuracy from results
            results = processor_data.get("results", [])
            successful_results = [r for r in results if r.get("success", False)]
            if successful_results:
                return len(successful_results) / len(results) * 100
        elif metric == "processing_time":
            # Extract average processing time
            results = processor_data.get("results", [])
            times = [
                r.get("processing_time_ms", 0)
                for r in results
                if r.get("processing_time_ms")
            ]
            if times:
                return sum(times) / len(times)
        elif metric == "cost":
            # Extract average cost
            results = processor_data.get("results", [])
            costs = [r.get("cost", 0) for r in results if r.get("cost")]
            if costs:
                return sum(costs) / len(costs)

        return None


def create_processor_categorizer(config_data: Dict[str, Any]) -> ProcessorCategorizer:
    """
    Factory function to create and initialize a processor categorizer.

    Args:
        config_data: Configuration data from config.yaml

    Returns:
        Initialized ProcessorCategorizer with categorized processors
    """
    categorizer = ProcessorCategorizer()

    # Extract processor configurations
    processors_config = config_data.get("processors", {})
    categorizer.categorize_processors(processors_config)

    return categorizer

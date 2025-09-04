"""
OCR Benchmarking Helper Modules

This package contains helper modules for OCR processor benchmarking, evaluation,
and visualization, including the new scalable visualization system for 20+ processors.

Main modules:
- enhanced_visualization_integration: Main entry point for scalable visualizations
- processor_categorization: Categorizes processors for organized analysis
- scalable_visualization: Hierarchical visualization framework
- strategic_deployment_analysis: Strategic business decision analysis
- visualization_helper: Original visualization functions
- thesis_visualization_helper: Advanced thesis-quality visualizations
- evaluation_helper: Ground truth evaluation functions
- export_helper: Result export and import utilities
"""

__version__ = "1.0.0"
__author__ = "Lukas Knoblauch"

# Import key functions for easy access
try:
    from .enhanced_visualization_integration import (
        create_enhanced_visualizations,
        create_strategic_business_analysis,
        create_cloud_vs_selfhosted_analysis,
        get_processor_categorization_summary,
    )

    from .processor_categorization import (
        ProcessorCategorizer,
        create_processor_categorizer,
    )

    __all__ = [
        "create_enhanced_visualizations",
        "create_strategic_business_analysis",
        "create_cloud_vs_selfhosted_analysis",
        "get_processor_categorization_summary",
        "ProcessorCategorizer",
        "create_processor_categorizer",
        "ScalableVisualizer",
        "create_scalable_visualizer",
    ]

except ImportError as e:
    # Handle missing dependencies gracefully
    from config_manager import get_logger

    logger = get_logger(__name__)
    logger.warning(f"Some helper modules could not be imported: {e}")
    __all__ = []

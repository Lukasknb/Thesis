"""
Standardized output schema for OCR benchmarking results.

This module defines TypedDict classes that enforce the structure of benchmark
output data, ensuring consistency across all processor results and enabling
type checking and validation.
"""

from typing import TypedDict, Optional, List, Dict, Any, Union


class StoreLocationSchema(TypedDict, total=False):
    """Schema for store location information."""
    store_street: Optional[str]
    store_city: Optional[str]
    store_zip_code: Optional[str]


class LineItemSchema(TypedDict, total=False):
    """Schema for receipt line items."""
    item_name: str
    item_subtotal: float
    item_amount: Optional[str]
    item_price_per_unit: Optional[str]
    item_price_unit: Optional[str]
    item_taxclass: Optional[str]
    item_additional_info: Optional[str]
    item_internal_id: Optional[int]


class ExtractedReceiptSchema(TypedDict, total=False):
    """Schema for extracted receipt data matching the standardized receipt structure."""
    currency: str
    receipt_total: Optional[float]
    store_logo: Optional[str]
    line_item: List[LineItemSchema]
    payment_method: Optional[str]
    receipt_date: Optional[str]
    receipt_time: Optional[str]
    store_location: Optional[StoreLocationSchema]


class ConfidenceScoresSchema(TypedDict, total=False):
    """Schema for confidence scores."""
    overall: float
    store_logo: Optional[float]
    receipt_total: Optional[float]
    line_items: Optional[float]
    receipt_date: Optional[float]


class ProcessingResultSchema(TypedDict, total=False):
    """Schema for the complete processing result from ProcessingResult.to_dict()."""
    receipt_data: ExtractedReceiptSchema
    processing_time_ms: float
    confidence_scores: ConfidenceScoresSchema
    raw_output: Optional[Any]
    error: Optional[str]
    approach_name: str


class BenchmarkResultSchema(TypedDict, total=False):
    """Schema for a single benchmark result (one image processed by one processor)."""
    processor_id: str
    processor_name: str
    image_name: str
    success: bool
    error: Optional[str]
    processing_time_ms: Optional[float]
    cost: Optional[float]
    
    # Extracted fields for quick access (copied from full_result.receipt_data)
    store_logo: Optional[str]
    receipt_total: Optional[float]
    item_count: Optional[int]
    confidence_overall: Optional[float]
    
    # Complete result structure
    full_result: Optional[ProcessingResultSchema]


class ProcessorResultsSchema(TypedDict):
    """Schema for all results from a single processor."""
    processor_name: str
    results: List[BenchmarkResultSchema]
    total_time: float


# Type alias for the complete benchmark output
AllResultsSchema = Dict[str, ProcessorResultsSchema]


class BenchmarkMetadataSchema(TypedDict, total=False):
    """Schema for benchmark metadata."""
    benchmark_timestamp: str
    total_processors: int
    total_images: int
    total_successful: int
    total_failed: int
    total_benchmark_time: float
    evaluation_mode: bool
    ground_truth_available: bool
    webapp_integration_available: bool


class CompleteBenchmarkSchema(TypedDict):
    """Schema for the complete benchmark output including metadata."""
    results: AllResultsSchema
    metadata: BenchmarkMetadataSchema


def validate_benchmark_result(result: Dict[str, Any]) -> bool:
    """
    Validate that a benchmark result conforms to the BenchmarkResultSchema.
    
    Args:
        result: Dictionary to validate
        
    Returns:
        True if valid, False otherwise
        
    Raises:
        ValueError: If required fields are missing or have wrong types
    """
    required_fields = {
        'processor_id': str,
        'processor_name': str,
        'image_name': str,
        'success': bool
    }
    
    # Check required fields
    for field, expected_type in required_fields.items():
        if field not in result:
            raise ValueError(f"Required field '{field}' missing from benchmark result")
        
        if not isinstance(result[field], expected_type):
            raise ValueError(f"Field '{field}' must be of type {expected_type.__name__}, got {type(result[field]).__name__}")
    
    # Validate optional fields have correct types when present
    optional_fields = {
        'error': str,
        'processing_time_ms': (int, float),
        'cost': (int, float),
        'store_logo': str,
        'receipt_total': (int, float),
        'item_count': int,
        'confidence_overall': (int, float)
    }
    
    for field, expected_type in optional_fields.items():
        if field in result and result[field] is not None:
            if not isinstance(result[field], expected_type):
                raise ValueError(f"Field '{field}' must be of type {expected_type}, got {type(result[field])}")
    
    # Success-specific validation
    if result['success']:
        # Successful results should not have an error
        if result.get('error') is not None:
            raise ValueError("Successful results should not have an error field set")
        
        # Should have processing time
        if result.get('processing_time_ms') is None:
            raise ValueError("Successful results must have processing_time_ms")
    else:
        # Failed results should have an error message
        if not result.get('error'):
            raise ValueError("Failed results must have an error message")
    
    return True


def validate_processor_results(processor_results: Dict[str, Any]) -> bool:
    """
    Validate that processor results conform to the ProcessorResultsSchema.
    
    Args:
        processor_results: Dictionary to validate
        
    Returns:
        True if valid, False otherwise
        
    Raises:
        ValueError: If schema validation fails
    """
    required_fields = {
        'processor_name': str,
        'results': list,
        'total_time': (int, float)
    }
    
    # Check required fields
    for field, expected_type in required_fields.items():
        if field not in processor_results:
            raise ValueError(f"Required field '{field}' missing from processor results")
        
        if not isinstance(processor_results[field], expected_type):
            raise ValueError(f"Field '{field}' must be of type {expected_type}, got {type(processor_results[field])}")
    
    # Validate each result in the results list
    for i, result in enumerate(processor_results['results']):
        try:
            validate_benchmark_result(result)
        except ValueError as e:
            raise ValueError(f"Invalid result at index {i}: {e}")
    
    return True


def validate_all_results(all_results: Dict[str, Any]) -> bool:
    """
    Validate that the complete benchmark results conform to AllResultsSchema.
    
    Args:
        all_results: Dictionary to validate
        
    Returns:
        True if valid, False otherwise
        
    Raises:
        ValueError: If schema validation fails
    """
    if not isinstance(all_results, dict):
        raise ValueError("all_results must be a dictionary")
    
    for processor_id, processor_results in all_results.items():
        if not isinstance(processor_id, str):
            raise ValueError(f"Processor ID must be string, got {type(processor_id)}")
        
        try:
            validate_processor_results(processor_results)
        except ValueError as e:
            raise ValueError(f"Invalid processor results for '{processor_id}': {e}")
    
    return True


def create_benchmark_result(processor_id: str, 
                          processor_name: str, 
                          image_name: str, 
                          success: bool,
                          **kwargs) -> BenchmarkResultSchema:
    """
    Create a properly structured benchmark result dictionary.
    
    Args:
        processor_id: Unique identifier for the processor
        processor_name: Human-readable processor name
        image_name: Name of the processed image
        success: Whether processing was successful
        **kwargs: Additional optional fields
        
    Returns:
        Properly structured benchmark result dictionary
    """
    result: BenchmarkResultSchema = {
        'processor_id': processor_id,
        'processor_name': processor_name,
        'image_name': image_name,
        'success': success,
        'error': kwargs.get('error'),
        'processing_time_ms': kwargs.get('processing_time_ms'),
        'cost': kwargs.get('cost'),
        'store_logo': kwargs.get('store_logo'),
        'receipt_total': kwargs.get('receipt_total'),
        'item_count': kwargs.get('item_count'),
        'confidence_overall': kwargs.get('confidence_overall'),
        'full_result': kwargs.get('full_result')
    }
    
    # Validate the created result
    validate_benchmark_result(result)
    
    return result


def create_processor_results(processor_name: str, 
                           results: List[BenchmarkResultSchema], 
                           total_time: float) -> ProcessorResultsSchema:
    """
    Create a properly structured processor results dictionary.
    
    Args:
        processor_name: Name of the processor
        results: List of benchmark results
        total_time: Total processing time
        
    Returns:
        Properly structured processor results dictionary
    """
    processor_results: ProcessorResultsSchema = {
        'processor_name': processor_name,
        'results': results,
        'total_time': total_time
    }
    
    # Validate the created processor results
    validate_processor_results(processor_results)
    
    return processor_results
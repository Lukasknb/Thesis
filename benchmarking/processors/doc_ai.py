"""
Google Document AI Processor for OCR Benchmarking Framework

This module implements a Google Document AI approach for the benchmarking framework,
extracted from the existing offline processor with database dependencies removed.
"""

import os
import time
import json
import logging
from config_manager import get_logger
from typing import Dict, List, Optional, Any
from pathlib import Path
from collections import deque
from threading import Lock

from google.api_core.client_options import ClientOptions
from google.cloud import documentai_v1 as documentai

from base_framework import (
    OCRApproach,
    ProcessingResult,
    ExtractedReceipt,
    ReceiptLineItem,
    StoreLocation,
)

logger = get_logger(__name__)


class GoogleDocumentAIApproach(OCRApproach):
    """
    Google Document AI implementation for OCR benchmarking.

    This approach uses Google Cloud Document AI to process receipt images
    and extract structured data for benchmarking against other OCR solutions.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Google Document AI approach.

        Args:
            config: Configuration dictionary containing:
                - project_id: Google Cloud project ID
                - location: Google Cloud location (default: 'eu')
                - processor_id: Document AI processor ID
                - credentials_path: Optional path to service account JSON
                - results_file: Optional path to save results JSON file
        """
        super().__init__("Google Document AI", config)

        # Extract configuration
        self.project_id = self.config.get("project_id") or os.environ.get(
            "GOOGLE_CLOUD_PROJECT_ID"
        )
        self.location = self.config.get("location") or os.environ.get(
            "GOOGLE_CLOUD_LOCATION", "eu"
        )
        self.processor_id = self.config.get("processor_id") or os.environ.get(
            "DOCUMENT_AI_PROCESSOR_ID"
        )
        self.credentials_path = self.config.get("credentials_path")
        self.results_file = self.config.get("results_file")  # Optional JSON results file

        # Document AI client components
        self.client = None
        self.processor_name = None
        
        # Results storage
        self.results_list = []  # Store all processing results

        # Pricing configuration (Google Document AI pricing tiers)
        # Custom extractor 1: $30 per 1,000 pages (1-1M pages), $20 per 1,000 pages (1M+ pages)
        self.cost_per_page = 0.03

        # Rate limiting configuration (Google Cloud Document AI limits)
        self.rate_limit_rpm = 1800  # Requests per minute
        self.rate_limit_per_user_rpm = 1800  # Requests per minute per user
        self.request_timestamps = deque()  # Track request timestamps for rate limiting
        self.rate_limit_lock = Lock()  # Thread-safe rate limiting

    def setup(self) -> bool:
        """
        Initialize Google Document AI client and validate configuration.

        Returns:
            True if setup successful, False otherwise
        """
        try:
            # Validate required configuration
            if not all([self.project_id, self.location, self.processor_id]):
                missing = []
                if not self.project_id:
                    missing.append("project_id")
                if not self.location:
                    missing.append("location")
                if not self.processor_id:
                    missing.append("processor_id")

                logger.error(f"Missing required configuration: {', '.join(missing)}")
                return False

            # Set up credentials if provided
            if self.credentials_path:
                os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_path

            # Initialize Document AI client
            opts = ClientOptions(
                api_endpoint=f"{self.location}-documentai.googleapis.com"
            )
            self.client = documentai.DocumentProcessorServiceClient(client_options=opts)

            # Set up processor name
            if not self.project_id or not self.location or not self.processor_id:
                raise ValueError("Missing required configuration for processor path")

            self.processor_name = self.client.processor_path(
                self.project_id, self.location, self.processor_id
            )

            logger.info(f"Google Document AI initialized successfully")
            logger.info(f"Project: {self.project_id}, Location: {self.location}")
            logger.info(f"Processor: {self.processor_id}")

            self._setup_complete = True
            return True

        except Exception as e:
            logger.error(f"Failed to initialize Google Document AI: {e}")
            return False

    def process_receipt(self, image_path: str) -> ProcessingResult:
        """
        Process a receipt image using Google Document AI.

        Args:
            image_path: Path to the receipt image file

        Returns:
            ProcessingResult with extracted receipt data and metadata
        """
        start_time = time.time()

        try:
            # Validate setup
            if not self._setup_complete or not self.client:
                raise RuntimeError("Google Document AI not properly initialized")

            # Enforce rate limiting before making API request
            self._enforce_rate_limit()

            # Check if file exists
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Receipt image not found: {image_path}")

            # Read image file
            with open(image_path, "rb") as f:
                image_content = f.read()

            # Determine MIME type based on file extension
            mime_type = self._get_mime_type(image_path)

            # Process with Document AI
            document = self._process_document_sync(image_content, mime_type)

            # Convert to standardized format
            receipt_data = self._convert_document_to_receipt(document)

            # Calculate processing time
            processing_time_ms = (time.time() - start_time) * 1000

            # Extract confidence scores
            confidence_scores = self._extract_confidence_scores(document)

            # Update cost tracking
            self.update_cost(self.cost_per_page)

            # Create processing result
            result = ProcessingResult(
                receipt_data=receipt_data,
                processing_time_ms=processing_time_ms,
                confidence_scores=confidence_scores,
                raw_output=self._convert_document_to_dict(document),
                approach_name=self.name,
            )
            
            # Save result to list for JSON export
            self._save_result_to_list(image_path, result)
            
            return result

        except Exception as e:
            processing_time_ms = (time.time() - start_time) * 1000
            logger.error(f"Error processing receipt {image_path}: {e}")

            # Create error result
            error_result = ProcessingResult(
                receipt_data=ExtractedReceipt(),
                processing_time_ms=processing_time_ms,
                confidence_scores={},
                error=str(e),
                approach_name=self.name,
            )
            
            # Save error result to list for JSON export
            self._save_result_to_list(image_path, error_result)
            
            return error_result

    def _enforce_rate_limit(self):
        """
        Enforce rate limiting for Google Document AI API requests.

        Implements sliding window rate limiting based on Google Cloud quotas:
        - 1,800 requests per minute
        - 1,800 requests per minute per user
        """
        with self.rate_limit_lock:
            current_time = time.time()
            window_start = current_time - 60  # 60-second window

            # Remove timestamps older than 1 minute
            while self.request_timestamps and self.request_timestamps[0] < window_start:
                self.request_timestamps.popleft()

            # Check if we're at the rate limit
            if len(self.request_timestamps) >= self.rate_limit_rpm:
                # Calculate wait time until oldest request expires
                oldest_request = self.request_timestamps[0]
                wait_time = oldest_request + 60 - current_time

                if wait_time > 0:
                    logger.info(
                        f"Rate limit reached. Waiting {wait_time:.2f} seconds..."
                    )
                    time.sleep(wait_time)
                    current_time = time.time()

            # Record this request
            self.request_timestamps.append(current_time)

    def _process_document_sync(self, image_content: bytes, mime_type: str):
        """
        Process document with Document AI synchronously.

        Args:
            image_content: Binary content of the image
            mime_type: MIME type of the document

        Returns:
            Document AI document result
        """
        try:
            # Create raw document
            raw_document = documentai.RawDocument(
                content=image_content, mime_type=mime_type
            )

            # Configure process options (first page only)
            process_options = documentai.ProcessOptions(
                individual_page_selector=documentai.ProcessOptions.IndividualPageSelector(
                    pages=[1]
                )
            )

            # Create request
            request = documentai.ProcessRequest(
                name=self.processor_name,
                raw_document=raw_document,
                process_options=process_options,
            )

            # Process document (using synchronous client like the Google example)
            if not self.client:
                raise RuntimeError("Document AI client not initialized")

            result = self.client.process_document(request=request)
            return result.document

        except Exception as e:
            logger.error(f"Error in Document AI processing: {e}")
            raise

    def _get_mime_type(self, image_path: str) -> str:
        """
        Determine MIME type based on file extension.

        Args:
            image_path: Path to the image file

        Returns:
            MIME type string
        """
        file_ext = Path(image_path).suffix.lower()

        mime_types = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".pdf": "application/pdf",
            ".tiff": "image/tiff",
            ".tif": "image/tiff",
            ".bmp": "image/bmp",
            ".webp": "image/webp",
        }

        return mime_types.get(file_ext, "image/jpeg")

    def _convert_document_to_receipt(self, document) -> ExtractedReceipt:
        """
        Convert Document AI result to target schema format.

        Args:
            document: Document AI document result

        Returns:
            ExtractedReceipt with data in target schema format
        """
        try:
            # Initialize with default values
            currency = "EUR"
            receipt_total = None
            store_logo = None
            payment_method = None
            receipt_date = None
            receipt_time = None
            store_location = None

            # Extract entities
            entities = self._extract_entities(document)

            # Extract store location parts
            store_street = None
            store_city = None
            store_zip_code = None

            # Process entities and map to target schema fields
            for entity in entities:
                entity_type = entity.get("type")
                mention_text = entity.get("mention_text", "")

                if entity_type == "receipt_date":
                    receipt_date = self._parse_date(mention_text)
                elif entity_type == "receipt_time":
                    receipt_time = mention_text
                elif entity_type == "receipt_total":
                    receipt_total = self._clean_price(mention_text)
                elif entity_type == "currency":
                    currency = mention_text or "EUR"
                elif entity_type == "payment_method":
                    payment_method = mention_text
                elif entity_type == "store_logo":
                    store_logo = mention_text
                elif entity_type == "store_location":
                    # Extract structured store location from properties
                    props = entity.get("properties", [])
                    for prop in props:
                        prop_type = prop.get("type", "")
                        prop_text = prop.get("mention_text", "")
                        
                        if prop_type == "store_street" or "street" in prop_type.lower():
                            store_street = prop_text
                        elif prop_type == "store_city" or "city" in prop_type.lower():
                            store_city = prop_text  
                        elif prop_type == "store_zip_code" or "zip" in prop_type.lower() or "postal" in prop_type.lower():
                            store_zip_code = prop_text

            # Create store location if we have any location data
            if store_street or store_city or store_zip_code:
                store_location = StoreLocation(
                    store_street=store_street,
                    store_city=store_city,
                    store_zip_code=store_zip_code
                )

            # Extract line items
            line_items = self._extract_line_items_from_document(document)

            # Create receipt with target schema
            receipt_data = ExtractedReceipt(
                currency=currency,
                receipt_total=receipt_total,
                store_logo=store_logo,
                line_item=line_items,
                payment_method=payment_method,
                receipt_date=receipt_date,
                receipt_time=receipt_time,
                store_location=store_location
            )

            # Validate the receipt has required fields
            if not receipt_data.validate_required_fields():
                logger.warning("Generated receipt does not meet required field validation")

            return receipt_data

        except Exception as e:
            logger.error(f"Error converting Document AI result: {e}")
            return ExtractedReceipt()

    def _extract_entities(self, document) -> List[Dict[str, Any]]:
        """
        Extract all entities from Document AI document.

        Args:
            document: Document AI document

        Returns:
            List of entity dictionaries
        """
        entities = []

        try:
            for entity in document.entities:
                entity_dict = {
                    "type": entity.type_,
                    "mention_text": entity.mention_text,
                    "confidence": float(entity.confidence),
                    "properties": [],
                }

                # Add normalized value if present
                if hasattr(entity, "normalized_value") and entity.normalized_value:
                    entity_dict["normalized_value"] = {
                        "text": entity.normalized_value.text,
                    }

                # Process properties recursively
                if entity.properties:
                    for prop in entity.properties:
                        prop_dict = {
                            "type": prop.type_,
                            "mention_text": prop.mention_text,
                            "confidence": float(prop.confidence),
                        }
                        entity_dict["properties"].append(prop_dict)

                entities.append(entity_dict)

        except Exception as e:
            logger.error(f"Error extracting entities: {e}")

        return entities

    def _extract_line_items_from_document(self, document) -> List[ReceiptLineItem]:
        """
        Extract line items from Document AI document using target schema.

        Args:
            document: Document AI document

        Returns:
            List of ReceiptLineItem objects in target schema format
        """
        line_items = []

        try:
            entities = self._extract_entities(document)

            for entity in entities:
                if entity.get("type") != "line_item":
                    continue

                # Initialize with required fields - will be set from properties
                item_name = ""
                item_subtotal = 0.0
                item_amount = None
                item_price_per_unit = None
                item_price_unit = None
                item_taxclass = None
                item_additional_info = None
                item_internal_id = None

                # Process properties
                props = entity.get("properties", [])
                for prop in props:
                    prop_type = prop.get("type")
                    prop_text = prop.get("mention_text", "")

                    if prop_type == "item_name":
                        item_name = prop_text
                    elif prop_type == "item_subtotal":
                        item_subtotal = self._clean_price(prop_text) or 0.0
                    elif prop_type == "item_price_per_unit":
                        # Keep as string in target schema
                        item_price_per_unit = prop_text
                    elif prop_type == "item_amount":
                        # Keep as string in target schema
                        item_amount = prop_text
                    elif prop_type == "item_taxclass":
                        item_taxclass = prop_text

                # Only add items with names and valid prices
                if item_name and item_subtotal > 0:
                    item = ReceiptLineItem(
                        item_name=item_name,
                        item_subtotal=item_subtotal,
                        item_amount=item_amount,
                        item_price_per_unit=item_price_per_unit,
                        item_price_unit=item_price_unit,
                        item_taxclass=item_taxclass,
                        item_additional_info=item_additional_info,
                        item_internal_id=item_internal_id
                    )
                    line_items.append(item)

        except Exception as e:
            logger.error(f"Error extracting line items: {e}")

        return line_items


    def _extract_confidence_scores(self, document) -> Dict[str, float]:
        """
        Extract confidence scores from Document AI result.

        Args:
            document: Document AI document

        Returns:
            Dictionary of confidence scores
        """
        confidence_scores = {}

        try:
            # Extract entity-level confidence scores
            entity_confidences = []
            for entity in document.entities:
                entity_confidences.append(float(entity.confidence))
                confidence_scores[entity.type_] = float(entity.confidence)

            # Calculate overall confidence
            if entity_confidences:
                confidence_scores["overall"] = sum(entity_confidences) / len(
                    entity_confidences
                )
            else:
                confidence_scores["overall"] = 0.0

        except Exception as e:
            logger.warning(f"Error extracting confidence scores: {e}")
            confidence_scores["overall"] = 0.0

        return confidence_scores

    def _convert_document_to_dict(self, document) -> Dict[str, Any]:
        """
        Convert Document AI document to serializable dictionary for raw output.

        Args:
            document: Document AI document

        Returns:
            Serializable dictionary representation
        """
        try:
            return {
                "text": document.text,
                "entities": self._extract_entities(document),
                "pages": len(document.pages) if hasattr(document, "pages") else 0,
                "uri": document.uri if hasattr(document, "uri") else "",
            }
        except Exception as e:
            logger.error(f"Error converting document to dict: {e}")
            return {"error": str(e)}

    def get_rate_limit_stats(self) -> Dict[str, Any]:
        """
        Get current rate limiting statistics.

        Returns:
            Dictionary with rate limiting information
        """
        with self.rate_limit_lock:
            current_time = time.time()
            window_start = current_time - 60

            # Count requests in current window
            recent_requests = [
                ts for ts in self.request_timestamps if ts >= window_start
            ]

            return {
                "rate_limit_rpm": self.rate_limit_rpm,
                "current_requests_in_window": len(recent_requests),
                "usage_percentage": (len(recent_requests) / self.rate_limit_rpm) * 100,
                "remaining_quota": self.rate_limit_rpm - len(recent_requests),
                "window_start": window_start,
                "current_time": current_time,
            }

    def _save_result_to_list(self, image_path: str, result: ProcessingResult):
        """
        Save processing result to internal list for JSON export.
        
        Args:
            image_path: Path to the processed image
            result: Processing result to save
        """
        try:
            result_dict = {
                'timestamp': time.time(),
                'image_path': image_path,
                'image_name': os.path.basename(image_path),
                'success': result.error is None,
                'processing_time_ms': result.processing_time_ms,
                'cost': self.cost_per_page if result.error is None else 0,
                'error': result.error,
                'receipt_data': self._serialize_receipt_data(result.receipt_data) if result.receipt_data else None,
                'confidence_scores': result.confidence_scores,
                'approach_name': result.approach_name
            }
            
            self.results_list.append(result_dict)
            
        except Exception as e:
            logger.warning(f"Failed to save result to list: {e}")

    def _serialize_receipt_data(self, receipt_data: ExtractedReceipt) -> Dict[str, Any]:
        """
        Serialize ExtractedReceipt to target schema format.
        
        Args:
            receipt_data: ExtractedReceipt object to serialize
            
        Returns:
            Dictionary in target schema format
        """
        try:
            # Use the built-in to_dict method which ensures target schema compliance
            return receipt_data.to_dict()
            
        except Exception as e:
            logger.warning(f"Error serializing receipt data: {e}")
            # Fallback to basic dict conversion
            return receipt_data.__dict__ if receipt_data else {}

    def export_results_to_json(self, file_path: Optional[str] = None) -> str:
        """
        Export all processing results to JSON file.
        
        Args:
            file_path: Optional custom file path. If None, uses configured results_file
            
        Returns:
            Path to the exported JSON file
            
        Raises:
            ValueError: If no file path provided and none configured
        """
        export_path = file_path or self.results_file
        
        if not export_path:
            raise ValueError("No results file path provided. Set results_file in config or provide file_path parameter.")
        
        try:
            # Create export data structure
            export_data = {
                'metadata': {
                    'processor': self.name,
                    'project_id': self.project_id,
                    'processor_id': self.processor_id,
                    'location': self.location,
                    'export_timestamp': time.time(),
                    'export_datetime': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'total_processed': len(self.results_list),
                    'successful_processed': len([r for r in self.results_list if r['success']]),
                    'failed_processed': len([r for r in self.results_list if not r['success']]),
                    'total_cost': sum(r['cost'] for r in self.results_list),
                    'average_processing_time_ms': sum(r['processing_time_ms'] for r in self.results_list) / len(self.results_list) if self.results_list else 0
                },
                'results': self.results_list
            }
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(export_path), exist_ok=True)
            
            # Write to JSON file
            with open(export_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=str)
            
            logger.info(f"Exported {len(self.results_list)} results to {export_path}")
            return export_path
            
        except Exception as e:
            logger.error(f"Failed to export results to JSON: {e}")
            raise

    def get_results_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics of all processed results.
        
        Returns:
            Dictionary with summary statistics
        """
        if not self.results_list:
            return {'total_processed': 0, 'message': 'No results available'}
        
        successful_results = [r for r in self.results_list if r['success']]
        failed_results = [r for r in self.results_list if not r['success']]
        
        summary = {
            'total_processed': len(self.results_list),
            'successful': len(successful_results),
            'failed': len(failed_results),
            'success_rate_percent': (len(successful_results) / len(self.results_list)) * 100,
            'total_cost': sum(r['cost'] for r in self.results_list),
            'average_cost_per_document': sum(r['cost'] for r in self.results_list) / len(self.results_list) if self.results_list else 0,
            'total_processing_time_ms': sum(r['processing_time_ms'] for r in self.results_list),
            'average_processing_time_ms': sum(r['processing_time_ms'] for r in self.results_list) / len(self.results_list),
            'min_processing_time_ms': min(r['processing_time_ms'] for r in self.results_list),
            'max_processing_time_ms': max(r['processing_time_ms'] for r in self.results_list)
        }
        
        return summary

    def clear_results(self):
        """Clear all stored results."""
        self.results_list.clear()
        logger.info("Cleared all stored results")

    def cleanup(self):
        """Clean up Google Document AI resources."""
        try:
            # Export results to JSON if configured and results exist
            if self.results_file and self.results_list:
                try:
                    self.export_results_to_json()
                    logger.info(f"Results exported to {self.results_file} during cleanup")
                except Exception as e:
                    logger.warning(f"Failed to export results during cleanup: {e}")
            
            if self.client:
                # Document AI client doesn't need explicit cleanup
                self.client = None
                self.processor_name = None
            
            # Clear rate limiting data
            with self.rate_limit_lock:
                self.request_timestamps.clear()
            
            logger.info("Google Document AI cleanup completed")
            
        except Exception as e:
            logger.warning(f"Error during cleanup: {e}")


# Configuration helper function
def create_google_doc_ai_config(
    project_id: str,
    processor_id: str,
    location: str = "eu",
    credentials_path: Optional[str] = None,
    results_file: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Create configuration dictionary for Google Document AI approach.

    Args:
        project_id: Google Cloud project ID
        processor_id: Document AI processor ID
        location: Google Cloud location (default: "eu")
        credentials_path: Optional path to service account JSON file
        results_file: Optional path to save results JSON file

    Returns:
        Configuration dictionary
    """
    config = {
        "project_id": project_id,
        "processor_id": processor_id,
        "location": location,
    }

    if credentials_path:
        config["credentials_path"] = credentials_path
    
    if results_file:
        config["results_file"] = results_file

    return config


if __name__ == "__main__":
    # Test the Google Document AI approach
    import asyncio
    from pathlib import Path

    # Example configuration (replace with your actual values)
    config = create_google_doc_ai_config(
        project_id="your-gcp-project", processor_id="your-processor-id", location="eu"
    )

    # Create approach instance
    approach = GoogleDocumentAIApproach(config)

    # Test setup
    if approach.setup():
        print("✓ Google Document AI setup successful")
        print(f"  Project: {approach.project_id}")
        print(f"  Location: {approach.location}")
        print(f"  Processor: {approach.processor_id}")
    else:
        print("✗ Google Document AI setup failed")

    # Cleanup
    approach.cleanup()

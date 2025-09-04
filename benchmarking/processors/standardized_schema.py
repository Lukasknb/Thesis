"""
Standardized schema for receipt data extraction.

This module defines the target schema format that all processors should output
to ensure compatibility and comparability between different OCR processors.
"""

def get_standardized_schema():
    """
    Returns the target standardized receipt extraction schema.
    This schema matches the structure expected by the evaluation framework.
    """
    return {
        "name": "extract_receipt_data",
        "description": "Extracts structured receipt data using the target standardized schema format.",
        "parameters": {
            "type": "object",
            "properties": {
                "currency": {
                    "type": "string",
                    "description": "Währung z.B. \"EUR\""
                },
                "line_item": {
                    "type": "array",
                    "description": "Artikel mit zugehörigen Informationen",
                    "items": {
                        "type": "object",
                        "properties": {
                            "item_name": {
                                "type": "string",
                                "description": "Artikelname"
                            },
                            "item_amount": {
                                "type": "string",
                                "description": "Menge eines Artikels, z.B. in Stückzahl oder Gewicht"
                            },
                            "item_price_per_unit": {
                                "type": "string",
                                "description": "Preis pro Artikel oder pro Gewichtseinheit"
                            },
                            "item_price_unit": {
                                "type": "string",
                                "description": "Preiseinheit, z.B. \"EUR/KG\""
                            },
                            "item_subtotal": {
                                "type": "number",
                                "description": "Zwischensumme eines Artikels"
                            },
                            "item_taxclass": {
                                "type": "string",
                                "description": "Steuerklasse, z.B. \"A\" oder \"B\""
                            },
                            "item_additional_info": {
                                "type": "string",
                                "description": "Rabatte oder zusätzliche Informationen eines Artikels"
                            },
                            "item_internal_id": {
                                "type": "number",
                                "description": "Firmeninterne Id für Artikel"
                            }
                        },
                        "required": ["item_name", "item_subtotal"]
                    }
                },
                "payment_method": {
                    "type": "string",
                    "description": "Zahlungsmethode, z.B. \"Karte\", \"Visa\", \"Bar\", \"Mastercard\"..."
                },
                "receipt_date": {
                    "type": "string",
                    "format": "date-time",
                    "description": "Ausstellungsdatum des Kassenzettels"
                },
                "receipt_time": {
                    "type": "string",
                    "format": "date-time",
                    "description": "Ausstellungszeit des Kassenzettels"
                },
                "receipt_total": {
                    "type": "number",
                    "description": "Gesamtsumme"
                },
                "store_location": {
                    "type": "object",
                    "description": "Adressblock",
                    "properties": {
                        "store_city": {
                            "type": "string",
                            "description": "Stadt des Supermarkts"
                        },
                        "store_street": {
                            "type": "string",
                            "description": "Straße des Supermarkts"
                        },
                        "store_zip_code": {
                            "type": "string",
                            "description": "Postleitzahl des Supermarkts"
                        }
                    }
                },
                "store_logo": {
                    "type": "string",
                    "description": "Logo des Supermarkts"
                }
            },
            "required": [
                "currency",
                "receipt_total",
                "store_logo"
            ]
        }
    }

def _safe_float_conversion(value, default=0.0):
    """
    Safely convert a value to float, handling various formats and types.
    
    Args:
        value: Value to convert (string, number, or None)
        default: Default value to return if conversion fails
        
    Returns:
        float: Converted value or default
    """
    if value is None:
        return default
        
    if isinstance(value, (int, float)):
        return float(value)
        
    if isinstance(value, str):
        # Remove common currency symbols and whitespace
        cleaned = value.strip().replace('€', '').replace('$', '').replace('£', '').replace(' ', '')
        
        # Handle European number format (comma as decimal separator)
        if ',' in cleaned and '.' not in cleaned:
            cleaned = cleaned.replace(',', '.')
        elif ',' in cleaned and '.' in cleaned:
            # Format like 1.234,56 (European) -> 1234.56
            if cleaned.rfind(',') > cleaned.rfind('.'):
                cleaned = cleaned.replace('.', '').replace(',', '.')
            # Format like 1,234.56 (US) -> 1234.56
            else:
                cleaned = cleaned.replace(',', '')
        
        try:
            return float(cleaned)
        except (ValueError, TypeError):
            return default
    
    return default


def convert_standardized_to_framework_format(standardized_data):
    """
    Convert standardized schema data directly to the new ExtractedReceipt format.
    Handles both nested standardized format and flat GPT-5 Vision format.
    
    Args:
        standardized_data: Data in target standardized schema format or flat format
        
    Returns:
        ExtractedReceipt object in target schema format
    """
    from base_framework import ExtractedReceipt, ReceiptLineItem, StoreLocation
    
    # Extract store location - handle both nested and flat formats
    store_location = None
    store_location_data = standardized_data.get("store_location")
    
    if store_location_data and isinstance(store_location_data, dict):
        # Nested format (standardized schema)
        store_location = StoreLocation(
            store_street=store_location_data.get("store_street"),
            store_city=store_location_data.get("store_city"),
            store_zip_code=store_location_data.get("store_zip_code")
        )
    else:
        # Flat format (GPT-5 Vision and similar models)
        # Check for flat store location fields
        store_street = standardized_data.get("store_street")
        store_city = standardized_data.get("store_city") 
        store_zip_code = (
            standardized_data.get("store_zip_code") or 
            standardized_data.get("store_postal_code")  # Handle both field names
        )
        
        if store_street or store_city or store_zip_code:
            store_location = StoreLocation(
                store_street=store_street,
                store_city=store_city,
                store_zip_code=store_zip_code
            )
    
    # Convert line items to new format - handle both nested and flat formats
    line_items = []
    line_items_data = standardized_data.get("line_item", []) or standardized_data.get("line_items", [])
    
    for item_data in line_items_data:
        # Handle both dict format and potential string/other formats
        if isinstance(item_data, dict):
            line_item = ReceiptLineItem(
                item_name=item_data.get("item_name", ""),
                item_subtotal=_safe_float_conversion(item_data.get("item_subtotal") or item_data.get("item_price"), 0.0),
                item_amount=item_data.get("item_amount") or item_data.get("item_quantity"),
                item_price_per_unit=item_data.get("item_price_per_unit") or item_data.get("item_price"),
                item_price_unit=item_data.get("item_price_unit"),
                item_taxclass=item_data.get("item_taxclass"),
                item_additional_info=item_data.get("item_additional_info"),
                item_internal_id=item_data.get("item_internal_id")
            )
            line_items.append(line_item)
    
    # Create the receipt using target schema - handle both field name variations
    receipt = ExtractedReceipt(
        currency=standardized_data.get("currency", "EUR"),
        receipt_total=_safe_float_conversion(standardized_data.get("receipt_total")),
        store_logo=standardized_data.get("store_logo") or standardized_data.get("store_name"),
        line_item=line_items,
        payment_method=standardized_data.get("payment_method"),
        receipt_date=standardized_data.get("receipt_date"),
        receipt_time=standardized_data.get("receipt_time"),
        store_location=store_location
    )
    
    return receipt

def get_extraction_prompt():
    """
    Returns the standardized prompt for receipt data extraction using target schema.
    """
    return """
Du bist ein Experte für die Extraktion von Kassenbelegdaten. Analysiere den bereitgestellten Text und extrahiere alle verfügbaren Informationen in das standardisierte Schema.

Wichtige Hinweise:
- Extrahiere nur Informationen, die tatsächlich im Text vorhanden sind
- Für nicht vorhandene Felder verwende null
- Bei Preisen verwende Zahlenformat (z.B. 2.49, nicht "2,49€")
- Datumsformat: YYYY-MM-DD
- Zeitformat: HH:MM
- store_logo sollte der Markenname/Store-Name sein (z.B. "EDEKA", "Kaufland")
- line_item ist ein Array mit allen gefundenen Artikeln
- receipt_total, receipt_date, receipt_time, payment_method sind einzelne Werte (nicht Arrays)
- item_amount und item_price_per_unit sollen als Strings extrahiert werden
- item_additional_info ist ein einzelner String (nicht Array)

Analysiere den folgenden Kassenbon-Text und extrahiere alle verfügbaren Daten:
"""
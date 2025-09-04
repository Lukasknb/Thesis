"""
Configuration Manager for OCR Benchmarking Framework

This module provides centralized configuration management for the benchmarking framework,
allowing easy configuration of different OCR processors through YAML files.
"""

import os
import re
import yaml
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class ProcessorConfig:
    """Configuration for a single OCR processor."""

    name: str
    enabled: bool
    class_name: str
    module: str
    config: Dict[str, Any]
    cost_model: Dict[str, Any]
    rate_limits: Optional[Dict[str, Any]] = None


@dataclass
class FrameworkConfig:
    """Complete framework configuration."""

    defaults: Dict[str, Any]
    processors: Dict[str, ProcessorConfig]
    evaluation: Dict[str, Any]
    logging_config: Dict[str, Any]


class ConfigManager:
    """
    Manages configuration loading and environment variable substitution.

    Features:
    - Load configuration from YAML files
    - Environment variable substitution with defaults
    - Validation of processor configurations
    - Dynamic processor discovery and loading
    """

    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize configuration manager.

        Args:
            config_path: Path to the YAML configuration file
        """
        self.config_path = Path(config_path)
        self.config: Optional[FrameworkConfig] = None
        self._env_var_pattern = re.compile(r"\$\{([^}:]+)(?::([^}]*))?\}")

    def load_config(self) -> FrameworkConfig:
        """
        Load configuration from YAML file with environment variable substitution.

        Returns:
            FrameworkConfig object with loaded configuration

        Raises:
            FileNotFoundError: If config file doesn't exist
            yaml.YAMLError: If YAML parsing fails
            ValueError: If configuration validation fails
        """
        if not self.config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw_config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise yaml.YAMLError(f"Failed to parse YAML configuration: {e}")

        # Substitute environment variables
        processed_config = self._substitute_env_vars(raw_config)

        # Validate and convert to structured format
        self.config = self._parse_config(processed_config)

        # Validate configuration
        self._validate_config()

        logger.info("Configuration loaded from %s", self.config_path)
        return self.config

    def _substitute_env_vars(self, obj: Any) -> Any:
        """
        Recursively substitute environment variables in configuration.

        Supports syntax: ${VAR_NAME:default_value}

        Args:
            obj: Configuration object (dict, list, str, etc.)

        Returns:
            Object with environment variables substituted
        """
        if isinstance(obj, dict):
            return {key: self._substitute_env_vars(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._substitute_env_vars(item) for item in obj]
        elif isinstance(obj, str):
            return self._substitute_env_var_string(obj)
        else:
            return obj

    def _substitute_env_var_string(self, text: str) -> str:
        """
        Substitute environment variables in a string.

        Args:
            text: String potentially containing environment variable references

        Returns:
            String with environment variables substituted
        """

        def replace_var(match):
            var_name = match.group(1)
            default_value = match.group(2) if match.group(2) is not None else ""

            env_value = os.getenv(var_name)
            if env_value is not None:
                return env_value
            elif default_value:
                return default_value
            else:
                logger.warning(
                    "Environment variable %s not set and no default provided", var_name
                )
                return f"${{{var_name}}}"  # Return original if not found

        return self._env_var_pattern.sub(replace_var, text)

    def _parse_config(self, config_dict: Dict[str, Any]) -> FrameworkConfig:
        """
        Parse raw configuration dictionary into structured format.

        Args:
            config_dict: Raw configuration dictionary from YAML

        Returns:
            FrameworkConfig object
        """
        # Parse defaults
        defaults = config_dict.get("defaults", {})

        # Parse processors
        processors = {}
        processor_configs = config_dict.get("processors", {})

        for processor_id, processor_data in processor_configs.items():
            processors[processor_id] = ProcessorConfig(
                name=processor_data.get("name", processor_id),
                enabled=processor_data.get("enabled", False),
                class_name=processor_data.get("class_name", ""),
                module=processor_data.get("module", ""),
                config=processor_data.get("config", {}),
                cost_model=processor_data.get("cost_model", {}),
                rate_limits=processor_data.get("rate_limits"),
            )

        # Parse evaluation settings
        evaluation = config_dict.get("evaluation", {})

        # Parse logging settings
        logging_config = config_dict.get("logging", {})

        return FrameworkConfig(
            defaults=defaults,
            processors=processors,
            evaluation=evaluation,
            logging_config=logging_config,
        )

    def _validate_config(self):
        """
        Validate the loaded configuration.

        Raises:
            ValueError: If configuration is invalid
        """
        if not self.config:
            raise ValueError("No configuration loaded")

        # Validate that at least one processor is enabled
        enabled_processors = [
            proc_id
            for proc_id, proc_config in self.config.processors.items()
            if proc_config.enabled
        ]

        if not enabled_processors:
            raise ValueError("No processors are enabled in the configuration")

        # Validate enabled processors have required fields
        for proc_id, proc_config in self.config.processors.items():
            if not proc_config.enabled:
                continue

            if not proc_config.class_name:
                raise ValueError(f"Processor '{proc_id}' is missing class_name")

            if not proc_config.module:
                raise ValueError(f"Processor '{proc_id}' is missing module")

        logger.debug(
            "Configuration validation passed. Enabled processors: %s",
            enabled_processors,
        )

    def get_enabled_processors(self) -> List[str]:
        """
        Get list of enabled processor IDs.

        Returns:
            List of processor IDs that are enabled
        """
        if not self.config:
            return []

        return [
            proc_id
            for proc_id, proc_config in self.config.processors.items()
            if proc_config.enabled
        ]

    def get_processor_config(self, processor_id: str) -> Optional[ProcessorConfig]:
        """
        Get configuration for a specific processor.

        Args:
            processor_id: ID of the processor

        Returns:
            ProcessorConfig if found, None otherwise
        """
        if not self.config:
            return None

        return self.config.processors.get(processor_id)

    def create_processor_instance(self, processor_id: str):
        """
        Create an instance of the specified processor.

        Args:
            processor_id: ID of the processor to create

        Returns:
            Processor instance

        Raises:
            ValueError: If processor not found or configuration invalid
            ImportError: If processor module cannot be imported
            AttributeError: If processor class not found in module
        """
        processor_config = self.get_processor_config(processor_id)

        if not processor_config:
            raise ValueError(f"Processor '{processor_id}' not found in configuration")

        if not processor_config.enabled:
            raise ValueError(f"Processor '{processor_id}' is not enabled")

        try:
            # Import the processor module
            module = __import__(
                processor_config.module, fromlist=[processor_config.class_name]
            )

            # Get the processor class
            processor_class = getattr(module, processor_config.class_name)

            # Create instance with configuration, including the processor name
            processor_config_with_name = processor_config.config.copy()
            processor_config_with_name["name"] = processor_config.name
            processor_instance = processor_class(config=processor_config_with_name)

            logger.info(
                "Created processor instance: %s (%s)",
                processor_id,
                processor_config.name,
            )
            return processor_instance

        except ImportError as e:
            raise ImportError(
                f"Failed to import processor module '{processor_config.module}': {e}"
            )
        except AttributeError as e:
            raise AttributeError(
                f"Processor class '{processor_config.class_name}' not found in module '{processor_config.module}': {e}"
            )

    def get_default_setting(self, setting_name: str, default_value: Any = None) -> Any:
        """
        Get a default setting value.

        Args:
            setting_name: Name of the setting
            default_value: Default value if setting not found

        Returns:
            Setting value or default
        """
        if not self.config:
            return default_value

        return self.config.defaults.get(setting_name, default_value)

    def get_evaluation_setting(
        self, setting_name: str, default_value: Any = None
    ) -> Any:
        """
        Get an evaluation setting value.

        Args:
            setting_name: Name of the setting
            default_value: Default value if setting not found

        Returns:
            Setting value or default
        """
        if not self.config:
            return default_value

        return self.config.evaluation.get(setting_name, default_value)

    def save_config(self, output_path: Optional[str] = None):
        """
        Save current configuration to YAML file.

        Args:
            output_path: Optional output path. If None, overwrites original file.
        """
        if not self.config:
            raise ValueError("No configuration loaded to save")

        output_file = Path(output_path) if output_path else self.config_path

        # Convert back to dictionary format
        config_dict = {
            "defaults": self.config.defaults,
            "processors": {},
            "evaluation": self.config.evaluation,
            "logging": self.config.logging_config,
        }

        # Convert processor configs back to dict format
        for proc_id, proc_config in self.config.processors.items():
            config_dict["processors"][proc_id] = {
                "enabled": proc_config.enabled,
                "name": proc_config.name,
                "class_name": proc_config.class_name,
                "module": proc_config.module,
                "config": proc_config.config,
                "cost_model": proc_config.cost_model,
            }

            if proc_config.rate_limits:
                config_dict["processors"][proc_id][
                    "rate_limits"
                ] = proc_config.rate_limits

        # Save to file
        with open(output_file, "w", encoding="utf-8") as f:
            yaml.safe_dump(config_dict, f, default_flow_style=False, indent=2)

        logger.info("Configuration saved to %s", output_file)

    def create_processor_factory(self) -> Dict[str, type]:
        """
        Create a factory dictionary mapping processor IDs to their classes.

        Returns:
            Dictionary mapping processor IDs to processor classes
        """
        factory = {}

        for proc_id, proc_config in self.config.processors.items():
            if not proc_config.enabled:
                continue

            try:
                module = __import__(
                    proc_config.module, fromlist=[proc_config.class_name]
                )
                processor_class = getattr(module, proc_config.class_name)
                factory[proc_id] = processor_class

            except (ImportError, AttributeError) as e:
                logger.warning(
                    "Failed to load processor class for '%s': %s", proc_id, e
                )

        return factory


def load_config(config_path: str = "config.yaml") -> FrameworkConfig:
    """
    Convenience function to load configuration.

    Args:
        config_path: Path to configuration file

    Returns:
        Loaded FrameworkConfig
    """
    manager = ConfigManager(config_path)
    return manager.load_config()


def get_logger(name: str = "", config: FrameworkConfig = None):
    """
    Get a logger with consistent formatting including line numbers.

    Args:
        name: Logger name (defaults to calling module name)
        config: Framework configuration (optional, uses default format if not provided)

    Returns:
        logging.Logger: Configured logger instance
    """
    import inspect

    # If no name provided, use the calling module's name
    if name is None:
        frame = inspect.currentframe().f_back
        name = frame.f_globals.get("__name__", "unknown")

    _logger = logging.getLogger(name)

    # Only configure if logger doesn't have handlers yet
    if not _logger.handlers:
        # Determine format
        if config and hasattr(config, "logging_config"):
            format_str = config.logging_config.get(
                "format",
                "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
            )
            level = getattr(logging, config.logging_config.get("level", "INFO").upper())
        else:
            format_str = "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s"
            level = logging.INFO

        # Create formatter with line numbers
        formatter = logging.Formatter(format_str)

        # Add console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        _logger.addHandler(console_handler)
        _logger.setLevel(level)

        # Prevent propagation to avoid duplicate messages
        _logger.propagate = False

    return _logger


def setup_logging_from_config(config: FrameworkConfig):
    """
    Setup logging based on configuration.

    Args:
        config: Framework configuration
    """
    logging_config = config.logging_config

    # Set logging level
    level = getattr(logging, logging_config.get("level", "INFO").upper())

    # Create formatter with line numbers
    formatter = logging.Formatter(
        logging_config.get(
            "format",
            "%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s",
        )
    )

    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers
    root_logger.handlers.clear()

    # Add console handler if enabled
    if logging_config.get("console", True):
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    # Add file handler if specified
    if "file" in logging_config:
        log_file = Path(logging_config["file"])
        log_file.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Silence noisy third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.INFO)
    logging.getLogger("paddleocr").setLevel(logging.WARNING)


if __name__ == "__main__":
    # Test configuration loading
    print("Testing Configuration Manager")
    print("=" * 40)

    try:
        # Load configuration
        manager = ConfigManager("config.yaml")
        config = manager.load_config()

        print(f"✓ Configuration loaded successfully")
        print(f"  Enabled processors: {manager.get_enabled_processors()}")

        # Test processor creation (if enabled)
        enabled_processors = manager.get_enabled_processors()
        if enabled_processors:
            first_processor = enabled_processors[0]
            print(f"  Testing processor creation: {first_processor}")

            try:
                processor = manager.create_processor_instance(first_processor)
                print(f"  ✓ Processor created: {processor.name}")
            except Exception as e:
                print(f"  ⚠ Processor creation failed: {e}")

        # Setup logging
        setup_logging_from_config(config)
        print("✓ Logging configured")

    except Exception as e:
        print(f"✗ Configuration loading failed: {e}")

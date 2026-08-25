"""
config_loader.py — Configuration loader for AeroTwin-AI Phase 2.

Loads simulation parameters from config/simulation.yaml.
Falls back to sensible defaults if the config file is missing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


# Default config path relative to project root
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "simulation.yaml"


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load simulation configuration from YAML file.

    Args:
        config_path: Path to YAML config file. If None, uses default location.

    Returns:
        Configuration dictionary.
    """
    path = Path(config_path) if config_path else _DEFAULT_CONFIG_PATH

    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        if config is None:
            config = {}
    else:
        config = {}

    return _apply_defaults(config)


def _apply_defaults(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply default values for any missing configuration keys."""
    defaults = _get_defaults()
    return _deep_merge(defaults, config)


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override into base, returning a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _get_defaults() -> Dict[str, Any]:
    """Return hardcoded default configuration."""
    return {
        "engine_variation": {
            "vibration_baseline_factor": [0.85, 1.15],
            "oil_pressure_baseline_factor": [0.92, 1.08],
            "thermal_response_factor": [0.90, 1.10],
            "fuel_efficiency_factor": [0.95, 1.05],
            "rpm_response_factor": [0.97, 1.03],
            "degradation_sensitivity": [0.85, 1.15],
        },
        "degradation": {
            "curve_type": "exponential",
            "categories": {
                "healthy": [0.00, 0.15],
                "early": [0.15, 0.35],
                "moderate": [0.35, 0.60],
                "severe": [0.60, 0.85],
                "critical": [0.85, 1.00],
            },
            "failure_threshold": 1.0,
        },
        "sensor_faults": {
            "occurrence_rate": 0.15,
        },
        "environment": {
            "ambient_temp_offset_range": [-15.0, 20.0],
            "wind_speed_range": [0.0, 15.0],
        },
        "dataset": {
            "healthy_ratio": 0.35,
            "fault_ratios": {
                "overheating": 0.12,
                "oil_pressure_loss": 0.12,
                "misfire": 0.10,
                "bearing_degradation": 0.13,
            },
            "compound_fault_ratio": 0.08,
            "sensor_fault_only_ratio": 0.10,
            "fault_injection_range": [0.15, 0.50],
            "sim_hz": 10.0,
            "output_hz": 1.0,
        },
        "features": {
            "rolling_windows": [10, 30, 60],
            "rate_of_change_window": 5,
            "baseline_reference_window": 120,
            "sensors_for_features": [
                "rpm", "cht", "egt", "oil_pressure",
                "oil_temperature", "fuel_flow", "vibration",
            ],
        },
        "failure_thresholds": {
            "degradation_index": 1.0,
            "max_cht": 200.0,
            "min_oil_pressure": 0.3,
            "max_vibration": 15.0,
            "max_oil_temperature": 160.0,
        },
        "data_split": {
            "train_ratio": 0.70,
            "validation_ratio": 0.15,
            "test_ratio": 0.15,
            "split_by": "engine_id",
        },
    }


def get_engine_variation_config(config: Dict[str, Any]) -> Dict[str, list]:
    """Extract engine variation ranges from config."""
    return config.get("engine_variation", _get_defaults()["engine_variation"])


def get_degradation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract degradation configuration from config."""
    return config.get("degradation", _get_defaults()["degradation"])


def get_fault_config(config: Dict[str, Any], fault_type: str) -> Dict[str, Any]:
    """Extract configuration for a specific fault type."""
    faults = config.get("faults", {})
    return faults.get(fault_type, {})


def get_sensor_fault_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract sensor fault configuration."""
    return config.get("sensor_faults", _get_defaults().get("sensor_faults", {}))


def get_dataset_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract dataset generation configuration."""
    return config.get("dataset", _get_defaults()["dataset"])


def get_feature_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract feature engineering configuration."""
    return config.get("features", _get_defaults()["features"])


def get_split_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract data split configuration."""
    return config.get("data_split", _get_defaults()["data_split"])

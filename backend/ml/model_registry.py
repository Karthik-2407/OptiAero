"""
model_registry.py -- Model persistence and versioning for AeroTwin-AI.

Saves and loads trained models with their preprocessing pipelines
and metadata. Supports simple versioning via directory structure.

Directory layout:
    models/v1/
    +-- anomaly/
    |   +-- model.joblib
    |   +-- pipeline.joblib
    |   +-- metadata.json
    +-- fault/
    +-- sensor_fault/
    +-- degradation/
    +-- rul/
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib


@dataclass
class ModelMetadata:
    """Metadata for a trained model."""
    model_name: str = ""
    model_type: str = ""
    model_version: str = "v1"
    training_date: str = ""
    dataset_version: str = "phase2"
    feature_list: List[str] = field(default_factory=list)
    feature_count: int = 0
    model_params: Dict[str, Any] = field(default_factory=dict)
    validation_metrics: Dict[str, float] = field(default_factory=dict)
    test_metrics: Dict[str, float] = field(default_factory=dict)
    train_engine_count: int = 0
    val_engine_count: int = 0
    test_engine_count: int = 0
    train_rows: int = 0
    training_time_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def get_model_dir(base_dir: str, model_name: str, version: str = "v1") -> str:
    """Get the directory path for a specific model."""
    return os.path.join(base_dir, version, model_name)


def save_model(
    model: Any,
    pipeline: Any,
    metadata: ModelMetadata,
    base_dir: str,
    model_name: str,
    version: str = "v1",
) -> str:
    """
    Save a trained model, its preprocessing pipeline, and metadata.

    Args:
        model: Trained sklearn model.
        pipeline: Preprocessing pipeline (scaler, encoder, etc.).
        metadata: Model metadata.
        base_dir: Base models directory.
        model_name: Name subdirectory (e.g., 'anomaly', 'fault').
        version: Version string.

    Returns:
        Path to saved model directory.
    """
    model_dir = get_model_dir(base_dir, model_name, version)
    os.makedirs(model_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(model_dir, "model.joblib")
    joblib.dump(model, model_path)

    # Save pipeline
    if pipeline is not None:
        pipeline_path = os.path.join(model_dir, "pipeline.joblib")
        joblib.dump(pipeline, pipeline_path)

    # Save metadata
    metadata.training_date = datetime.now().isoformat()
    metadata.model_version = version
    metadata_path = os.path.join(model_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata.to_dict(), f, indent=2, default=str)

    return model_dir


def load_model(
    base_dir: str,
    model_name: str,
    version: str = "v1",
) -> tuple:
    """
    Load a trained model, its pipeline, and metadata.

    Args:
        base_dir: Base models directory.
        model_name: Name subdirectory.
        version: Version string.

    Returns:
        Tuple of (model, pipeline, metadata_dict).
    """
    model_dir = get_model_dir(base_dir, model_name, version)

    model_path = os.path.join(model_dir, "model.joblib")
    model = joblib.load(model_path)

    pipeline_path = os.path.join(model_dir, "pipeline.joblib")
    pipeline = None
    if os.path.exists(pipeline_path):
        pipeline = joblib.load(pipeline_path)

    metadata_path = os.path.join(model_dir, "metadata.json")
    metadata = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

    return model, pipeline, metadata


def list_models(base_dir: str, version: str = "v1") -> List[str]:
    """List all saved model names for a version."""
    version_dir = os.path.join(base_dir, version)
    if not os.path.exists(version_dir):
        return []
    return [
        d for d in os.listdir(version_dir)
        if os.path.isdir(os.path.join(version_dir, d))
    ]


def get_model_size(base_dir: str, model_name: str, version: str = "v1") -> float:
    """Get total model directory size in MB."""
    model_dir = get_model_dir(base_dir, model_name, version)
    if not os.path.exists(model_dir):
        return 0.0
    total = 0
    for f in os.listdir(model_dir):
        fp = os.path.join(model_dir, f)
        if os.path.isfile(fp):
            total += os.path.getsize(fp)
    return total / (1024 * 1024)

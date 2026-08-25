"""
data_loader.py -- Data loading and splitting for AeroTwin-AI ML pipeline.

Loads Phase 2 feature datasets, enforces engine-level train/val/test splits,
and prevents data leakage by maintaining strict forbidden-column lists.

CRITICAL: The following columns must NEVER be used as model input features:
    degradation_index, health_score, degradation_category,
    failure_time, rul_seconds, rul_hours, is_failure,
    fault_type, fault_severity,
    sensor_fault, sensor_fault_type, sensor_fault_severity
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


# ── Forbidden columns (NEVER used as features) ──────────────────────────────

FORBIDDEN_FEATURES = {
    # Ground truth targets
    "degradation_index",
    "health_score",
    "degradation_category",
    "failure_time",
    "rul_seconds",
    "rul_hours",
    "is_failure",
    # Fault labels
    "fault_type",
    "fault_severity",
    # Sensor fault labels
    "sensor_fault",
    "sensor_fault_type",
    "sensor_fault_severity",
}

# ID / metadata columns (not features)
ID_COLUMNS = {
    "timestamp",
    "engine_id",
    "trajectory_id",
    "mission_id",
}

# Categorical columns that need encoding
CATEGORICAL_FEATURES = {
    "mission_phase",
}


def load_feature_dataset(path: str) -> pd.DataFrame:
    """
    Load Phase 2 feature dataset from Parquet or CSV.

    Args:
        path: Path to feature dataset file.

    Returns:
        DataFrame with all columns.
    """
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    return df


def load_splits(splits_path: str) -> Dict[str, List[str]]:
    """
    Load engine-level train/val/test split metadata.

    Args:
        splits_path: Path to splits.json.

    Returns:
        Dict with 'train', 'validation', 'test' engine ID lists.
    """
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    return splits


def verify_no_leakage(
    train_ids: List[str],
    val_ids: List[str],
    test_ids: List[str],
) -> None:
    """
    Verify no engine appears in multiple splits.

    Raises:
        ValueError: If any overlap is found.
    """
    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)

    tv_overlap = train_set & val_set
    tt_overlap = train_set & test_set
    vt_overlap = val_set & test_set

    if tv_overlap:
        raise ValueError(f"Train/validation engine overlap: {tv_overlap}")
    if tt_overlap:
        raise ValueError(f"Train/test engine overlap: {tt_overlap}")
    if vt_overlap:
        raise ValueError(f"Validation/test engine overlap: {vt_overlap}")


def split_by_engine(
    df: pd.DataFrame,
    splits: Dict[str, List[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset by engine_id using pre-defined splits.

    Args:
        df: Full feature dataset.
        splits: Dict from load_splits().

    Returns:
        Tuple of (train_df, val_df, test_df).
    """
    train_ids = splits["train"]
    val_ids = splits["validation"]
    test_ids = splits["test"]

    verify_no_leakage(train_ids, val_ids, test_ids)

    train_df = df[df["engine_id"].isin(train_ids)].copy()
    val_df = df[df["engine_id"].isin(val_ids)].copy()
    test_df = df[df["engine_id"].isin(test_ids)].copy()

    return train_df, val_df, test_df


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """
    Get list of valid ML feature columns.

    Excludes forbidden columns, ID columns, and target columns.
    Includes operating-condition context (throttle, altitude, etc.)
    and all engineered features.

    Args:
        df: DataFrame to inspect.

    Returns:
        List of feature column names.
    """
    exclude = FORBIDDEN_FEATURES | ID_COLUMNS
    features = []
    for col in df.columns:
        if col in exclude:
            continue
        if col.startswith("true_"):
            continue
        features.append(col)
    return features


def get_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    """Get only numeric feature columns (excludes mission_phase etc.)."""
    features = get_feature_columns(df)
    numeric = []
    for col in features:
        if col in CATEGORICAL_FEATURES:
            continue
        if df[col].dtype in [np.float64, np.float32, np.int64, np.int32, float, int]:
            numeric.append(col)
    return numeric


def prepare_features(
    df: pd.DataFrame,
    feature_columns: List[str],
    encode_categorical: bool = True,
) -> pd.DataFrame:
    """
    Prepare feature matrix from DataFrame.

    Handles:
    - Missing values (fill with 0)
    - Infinite values (replace with NaN then fill)
    - Categorical encoding (mission_phase → one-hot)

    Args:
        df: Source DataFrame.
        feature_columns: Columns to include.
        encode_categorical: Whether to one-hot encode categoricals.

    Returns:
        Clean feature DataFrame ready for model input.
    """
    result = df[feature_columns].copy()

    # Handle infinities and NaN
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.fillna(0.0)

    # One-hot encode categoricals
    if encode_categorical:
        cat_cols = [c for c in feature_columns if c in CATEGORICAL_FEATURES]
        if cat_cols:
            result = pd.get_dummies(result, columns=cat_cols, prefix=cat_cols,
                                     dtype=float)

    return result

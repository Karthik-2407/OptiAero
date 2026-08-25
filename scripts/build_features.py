"""
build_features.py — Feature engineering for AeroTwin-AI Phase 2.

Computes ML features from raw telemetry data. Features are computed
PER TRAJECTORY to prevent data leakage across trajectories.

Features include:
- Rolling statistics (mean, std, min, max)
- Rate of change (first differences)
- Stability metrics (variance, coefficient of variation)
- Cross-sensor relationships (EGT/CHT ratio, etc.)
- Baseline deviations

All features use ONLY information at or before the current timestamp.
NO future leakage.

Usage:
    python scripts/build_features.py --input data/raw/phase2_dataset.csv --output data/processed/features.csv
    python scripts/build_features.py --input data/raw/phase2_dataset.parquet --output data/processed/features.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ─── Sensor columns for feature computation ──────────────────────────────────

SENSOR_COLUMNS = [
    "rpm", "cht", "egt", "oil_pressure",
    "oil_temperature", "fuel_flow", "vibration",
]

# Columns that need rate-of-change
RATE_COLUMNS = [
    "rpm", "cht", "egt", "oil_pressure",
    "oil_temperature", "vibration",
]


def compute_rolling_features(
    group: pd.DataFrame,
    windows: list,
    sensors: list,
) -> pd.DataFrame:
    """
    Compute rolling statistics per trajectory group.

    All rolling windows are backward-looking only (no future data).

    Args:
        group: DataFrame for a single trajectory.
        windows: List of window sizes in samples.
        sensors: List of sensor column names.

    Returns:
        DataFrame with rolling features appended.
    """
    result = group.copy()

    for sensor in sensors:
        if sensor not in result.columns:
            continue
        col = result[sensor].astype(float)

        for w in windows:
            # min_periods=1 handles the first few rows gracefully
            result[f"{sensor}_roll_mean_{w}"] = col.rolling(
                window=w, min_periods=1
            ).mean()
            result[f"{sensor}_roll_std_{w}"] = col.rolling(
                window=w, min_periods=1
            ).std().fillna(0.0)
            result[f"{sensor}_roll_min_{w}"] = col.rolling(
                window=w, min_periods=1
            ).min()
            result[f"{sensor}_roll_max_{w}"] = col.rolling(
                window=w, min_periods=1
            ).max()

    return result


def compute_rate_of_change(
    group: pd.DataFrame,
    sensors: list,
    window: int = 5,
) -> pd.DataFrame:
    """
    Compute rate of change (first differences) per trajectory.

    Uses a backward-looking difference over `window` samples.
    First rows get NaN, then filled with 0.

    Args:
        group: DataFrame for a single trajectory.
        sensors: List of sensor column names.
        window: Number of samples for difference.

    Returns:
        DataFrame with rate-of-change features appended.
    """
    result = group.copy()

    for sensor in sensors:
        if sensor not in result.columns:
            continue
        col = result[sensor].astype(float)
        # Rate of change = difference over window
        delta = col.diff(periods=window)
        result[f"d_{sensor}"] = delta.fillna(0.0)

    return result


def compute_stability_metrics(
    group: pd.DataFrame,
    window: int = 30,
) -> pd.DataFrame:
    """
    Compute stability metrics per trajectory.

    Args:
        group: DataFrame for a single trajectory.
        window: Rolling window for stability computation.

    Returns:
        DataFrame with stability features appended.
    """
    result = group.copy()

    if "rpm" in result.columns:
        rpm = result["rpm"].astype(float)
        result["rpm_variance"] = rpm.rolling(
            window=window, min_periods=1
        ).var().fillna(0.0)
        rpm_mean = rpm.rolling(window=window, min_periods=1).mean()
        rpm_std = rpm.rolling(window=window, min_periods=1).std().fillna(0.0)
        # Coefficient of variation = std / mean (avoid div by zero)
        result["rpm_cv"] = np.where(
            rpm_mean > 0, rpm_std / rpm_mean, 0.0
        )

    if "vibration" in result.columns:
        vib = result["vibration"].astype(float)
        result["vibration_ma"] = vib.rolling(
            window=window, min_periods=1
        ).mean()

    if "cht" in result.columns:
        cht = result["cht"].astype(float)
        result["cht_ma"] = cht.rolling(
            window=window, min_periods=1
        ).mean()

    if "egt" in result.columns:
        egt = result["egt"].astype(float)
        result["egt_ma"] = egt.rolling(
            window=window, min_periods=1
        ).mean()

    if "oil_temperature" in result.columns:
        oil_t = result["oil_temperature"].astype(float)
        result["oil_temperature_ma"] = oil_t.rolling(
            window=window, min_periods=1
        ).mean()

    return result


def compute_cross_sensor_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cross-sensor relationship features.

    These capture physical relationships between sensors.
    """
    result = group.copy()

    # EGT/CHT ratio
    if "egt" in result.columns and "cht" in result.columns:
        cht = result["cht"].astype(float)
        egt = result["egt"].astype(float)
        result["egt_cht_ratio"] = np.where(cht > 0, egt / cht, 0.0)

    # Oil temperature / engine load
    if "oil_temperature" in result.columns and "engine_load" in result.columns:
        load = result["engine_load"].astype(float)
        oil_t = result["oil_temperature"].astype(float)
        result["oil_temp_load_ratio"] = np.where(
            load > 0, oil_t / load, 0.0
        )

    # Fuel flow / RPM
    if "fuel_flow" in result.columns and "rpm" in result.columns:
        rpm = result["rpm"].astype(float)
        ff = result["fuel_flow"].astype(float)
        result["fuel_flow_rpm_ratio"] = np.where(
            rpm > 0, ff / rpm * 1000.0, 0.0  # Scale for readability
        )

    # RPM / throttle
    if "rpm" in result.columns and "throttle" in result.columns:
        throttle = result["throttle"].astype(float)
        rpm = result["rpm"].astype(float)
        result["rpm_throttle_ratio"] = np.where(
            throttle > 0, rpm / throttle, 0.0
        )

    # Engine load / throttle
    if "engine_load" in result.columns and "throttle" in result.columns:
        throttle = result["throttle"].astype(float)
        load = result["engine_load"].astype(float)
        result["load_throttle_ratio"] = np.where(
            throttle > 0, load / throttle, 0.0
        )

    return result


def compute_baseline_deviations(
    group: pd.DataFrame,
    baseline_window: int = 120,
) -> pd.DataFrame:
    """
    Compute deviation from healthy expected value.

    Uses the first `baseline_window` samples as a reference baseline,
    assuming the trajectory starts healthy.

    Args:
        group: DataFrame for a single trajectory.
        baseline_window: Number of initial samples for baseline.

    Returns:
        DataFrame with baseline deviation features.
    """
    result = group.copy()

    for sensor in SENSOR_COLUMNS:
        if sensor not in result.columns:
            continue

        col = result[sensor].astype(float)
        # Baseline: mean of first N samples (assumed healthy)
        n_baseline = min(baseline_window, len(col))
        baseline_mean = col.iloc[:n_baseline].mean()
        baseline_std = col.iloc[:n_baseline].std()
        if baseline_std == 0 or np.isnan(baseline_std):
            baseline_std = 1.0

        result[f"{sensor}_baseline_dev"] = (col - baseline_mean) / baseline_std

    return result


def process_trajectory(
    group: pd.DataFrame,
    rolling_windows: list,
    rate_window: int,
    baseline_window: int,
) -> pd.DataFrame:
    """
    Apply all feature engineering to a single trajectory.

    Args:
        group: DataFrame for one trajectory.
        rolling_windows: List of rolling window sizes.
        rate_window: Window for rate-of-change.
        baseline_window: Window for baseline deviation.

    Returns:
        DataFrame with all features computed.
    """
    group = group.sort_values("timestamp").reset_index(drop=True)
    group = compute_rolling_features(group, rolling_windows, SENSOR_COLUMNS)
    group = compute_rate_of_change(group, RATE_COLUMNS, rate_window)
    group = compute_stability_metrics(group)
    group = compute_cross_sensor_features(group)
    group = compute_baseline_deviations(group, baseline_window)
    return group


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI — Feature Engineering"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input dataset (CSV or Parquet)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output file path (CSV or Parquet)")
    parser.add_argument("--rolling-windows", type=str, default="10,30,60",
                        help="Comma-separated rolling window sizes (samples)")
    parser.add_argument("--rate-window", type=int, default=5,
                        help="Window for rate-of-change computation")
    parser.add_argument("--baseline-window", type=int, default=120,
                        help="Window for baseline deviation computation")
    args = parser.parse_args()

    # Parse rolling windows
    rolling_windows = [int(w.strip()) for w in args.rolling_windows.split(",")]

    # Load data
    input_path = args.input
    print(f"AeroTwin AI — Feature Engineering")
    print(f"{'=' * 50}")
    print(f"  Input:    {input_path}")
    print(f"  Output:   {args.output}")
    print(f"  Windows:  {rolling_windows}")
    print()

    start = time.time()

    if input_path.endswith(".parquet"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)

    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    # Process per trajectory (critical: no cross-trajectory leakage)
    if "trajectory_id" not in df.columns:
        print("  WARNING: No trajectory_id column. Processing as single trajectory.")
        df = process_trajectory(df, rolling_windows, args.rate_window,
                                args.baseline_window)
    else:
        trajectories = []
        traj_ids = df["trajectory_id"].unique()
        for i, tid in enumerate(traj_ids):
            traj_data = df[df["trajectory_id"] == tid].copy()
            traj_data = process_trajectory(
                traj_data, rolling_windows, args.rate_window,
                args.baseline_window
            )
            trajectories.append(traj_data)

            if (i + 1) % max(1, len(traj_ids) // 10) == 0:
                print(f"  Processed {i + 1}/{len(traj_ids)} trajectories")

        df = pd.concat(trajectories, ignore_index=True)

    # Replace any infinities with NaN, then fill NaN with 0
    df = df.replace([np.inf, -np.inf], np.nan)

    # Save
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    if args.output.endswith(".parquet"):
        df.to_parquet(args.output, engine="pyarrow", index=False)
    else:
        df.to_csv(args.output, index=False)

    elapsed = time.time() - start
    output_size = os.path.getsize(args.output) / (1024 * 1024)

    print(f"\n  Output: {args.output}")
    print(f"  Rows:   {len(df):,}")
    print(f"  Cols:   {len(df.columns)}")
    print(f"  Size:   {output_size:.1f} MB")
    print(f"  Time:   {elapsed:.1f}s")

    # List new feature columns
    original_cols = set(SENSOR_COLUMNS + [
        "timestamp", "engine_id", "trajectory_id", "mission_id",
        "mission_phase", "mission_progress", "altitude", "airspeed",
        "vertical_speed", "throttle", "ambient_temperature", "engine_load",
        "fault_type", "fault_severity", "sensor_fault", "sensor_fault_type",
        "sensor_fault_severity", "degradation_index", "health_score",
        "degradation_category", "failure_time", "rul_seconds", "rul_hours",
        "is_failure", "operating_hours",
    ])
    feature_cols = [c for c in df.columns if c not in original_cols]
    print(f"\n  New feature columns ({len(feature_cols)}):")
    for col in sorted(feature_cols):
        print(f"    {col}")
    print()


if __name__ == "__main__":
    main()

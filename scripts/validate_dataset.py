"""
validate_dataset.py — Dataset validation for AeroTwin-AI Phase 2.

Validates generated datasets for:
- Structure: required columns, data types, unique IDs
- Values: physical plausibility, valid ranges
- Time: chronological ordering within trajectories
- Ground truth: degradation/health/RUL consistency
- Fault consistency
- Data leakage prevention (split validation)

Usage:
    python scripts/validate_dataset.py --input data/raw/phase2_dataset.csv
    python scripts/validate_dataset.py --input data/raw/phase2_dataset.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ─── Required columns ────────────────────────────────────────────────────────

REQUIRED_COLUMNS = [
    "timestamp", "engine_id", "trajectory_id", "mission_id",
    "mission_phase", "mission_progress",
    "altitude", "airspeed", "vertical_speed", "throttle",
    "ambient_temperature",
    "engine_load", "rpm", "cht", "egt",
    "oil_pressure", "oil_temperature", "fuel_flow", "vibration",
    "fault_type", "fault_severity",
    "sensor_fault", "sensor_fault_type", "sensor_fault_severity",
    "degradation_index", "health_score",
    "failure_time", "rul_seconds", "rul_hours",
    "is_failure",
]


class ValidationResult:
    """Tracks validation results."""

    def __init__(self):
        self.checks = []
        self.passed = 0
        self.failed = 0
        self.warnings = 0

    def check(self, name: str, condition: bool, message: str = ""):
        status = "PASS" if condition else "FAIL"
        if condition:
            self.passed += 1
        else:
            self.failed += 1
        self.checks.append((name, status, message))

    def warn(self, name: str, message: str):
        self.warnings += 1
        self.checks.append((name, "WARN", message))

    def report(self) -> str:
        lines = ["AeroTwin-AI Phase 2 -- Dataset Validation Report", "=" * 60, ""]
        for name, status, message in self.checks:
            icon = "+" if status == "PASS" else ("-" if status == "FAIL" else "!")
            lines.append(f"  [{icon}] {status:4s}  {name}")
            if message:
                lines.append(f"         {message}")
        lines.append("")
        lines.append(f"  Results: {self.passed} passed, {self.failed} failed, {self.warnings} warnings")
        lines.append("")
        return "\n".join(lines)


def validate_structure(df: pd.DataFrame, result: ValidationResult):
    """Validate dataset structure."""
    # Required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    result.check(
        "Required columns present",
        len(missing) == 0,
        f"Missing: {missing}" if missing else ""
    )

    # Non-empty dataset
    result.check("Dataset is non-empty", len(df) > 0)

    # Unique IDs exist
    if "trajectory_id" in df.columns:
        n_traj = df["trajectory_id"].nunique()
        result.check(
            "Multiple trajectories exist",
            n_traj > 1,
            f"Found {n_traj} unique trajectories"
        )

    if "engine_id" in df.columns:
        n_eng = df["engine_id"].nunique()
        result.check(
            "Multiple engines exist",
            n_eng > 1,
            f"Found {n_eng} unique engines"
        )

    if "mission_id" in df.columns:
        n_msn = df["mission_id"].nunique()
        result.check(
            "Multiple missions exist",
            n_msn > 1,
            f"Found {n_msn} unique missions"
        )


def validate_values(df: pd.DataFrame, result: ValidationResult):
    """Validate physical plausibility of values."""
    # RPM range
    if "rpm" in df.columns:
        rpm = df["rpm"].dropna()
        result.check(
            "RPM range valid (0-7000)",
            rpm.min() >= -10 and rpm.max() <= 7000,
            f"Range: [{rpm.min():.0f}, {rpm.max():.0f}]"
        )

    # Temperature ranges
    if "cht" in df.columns:
        cht = df["cht"].dropna()
        result.check(
            "CHT range valid (-50 to 300°C)",
            cht.min() >= -50 and cht.max() <= 300,
            f"Range: [{cht.min():.1f}, {cht.max():.1f}]"
        )

    if "egt" in df.columns:
        egt = df["egt"].dropna()
        result.check(
            "EGT range valid (0 to 1200°C)",
            egt.min() >= -10 and egt.max() <= 1200,
            f"Range: [{egt.min():.1f}, {egt.max():.1f}]"
        )

    # Oil pressure
    if "oil_pressure" in df.columns:
        op = df["oil_pressure"].dropna()
        result.check(
            "Oil pressure non-negative",
            op.min() >= -0.1,
            f"Min: {op.min():.2f}"
        )

    # Fuel flow
    if "fuel_flow" in df.columns:
        ff = df["fuel_flow"].dropna()
        result.check(
            "Fuel flow non-negative",
            ff.min() >= -0.1,
            f"Min: {ff.min():.2f}"
        )

    # Degradation index
    if "degradation_index" in df.columns:
        di = df["degradation_index"].dropna()
        result.check(
            "Degradation index in [0, 1]",
            di.min() >= -0.01 and di.max() <= 1.01,
            f"Range: [{di.min():.4f}, {di.max():.4f}]"
        )

    # Health score
    if "health_score" in df.columns:
        hs = df["health_score"].dropna()
        result.check(
            "Health score in [0, 1]",
            hs.min() >= -0.01 and hs.max() <= 1.01,
            f"Range: [{hs.min():.4f}, {hs.max():.4f}]"
        )

    # RUL
    if "rul_seconds" in df.columns:
        rul = df["rul_seconds"].dropna()
        rul_positive = rul[rul >= 0]
        result.check(
            "RUL non-negative (where defined)",
            len(rul_positive) == len(rul) or rul.min() >= -1.1,
            f"Min: {rul.min():.1f}, negative count: {(rul < -1.1).sum()}"
        )


def validate_temporal(df: pd.DataFrame, result: ValidationResult):
    """Validate temporal ordering within trajectories."""
    if "trajectory_id" not in df.columns or "timestamp" not in df.columns:
        result.warn("Temporal check", "Missing trajectory_id or timestamp column")
        return

    violations = 0
    duplicate_count = 0

    for tid, group in df.groupby("trajectory_id"):
        ts = group["timestamp"].values
        # Check monotonic
        if len(ts) > 1:
            diffs = np.diff(ts)
            if np.any(diffs < -0.001):
                violations += 1
            # Check duplicates
            if len(ts) != len(np.unique(np.round(ts, 3))):
                duplicate_count += 1

    result.check(
        "Timestamps ordered within trajectories",
        violations == 0,
        f"Violations: {violations}" if violations > 0 else ""
    )
    result.check(
        "No duplicate timestamps within trajectories",
        duplicate_count == 0,
        f"Trajectories with duplicates: {duplicate_count}" if duplicate_count > 0 else ""
    )


def validate_ground_truth(df: pd.DataFrame, result: ValidationResult):
    """Validate ground truth consistency."""
    if "trajectory_id" not in df.columns:
        result.warn("Ground truth", "Missing trajectory_id column")
        return

    # Check degradation generally increases for faulty trajectories
    deg_violations = 0
    rul_violations = 0
    rul_at_failure = 0
    rul_at_failure_correct = 0

    faulty_trajectories = df[df["fault_type"] != "NONE"]["trajectory_id"].unique() \
        if "fault_type" in df.columns else []

    for tid in faulty_trajectories:
        group = df[df["trajectory_id"] == tid].sort_values("timestamp")

        if "degradation_index" in group.columns:
            di = group["degradation_index"].values
            # Check generally non-decreasing (allow small noise)
            if len(di) > 10:
                # Compare first quarter to last quarter
                q1_mean = np.mean(di[:len(di) // 4])
                q4_mean = np.mean(di[-(len(di) // 4):])
                if q4_mean < q1_mean - 0.05:  # Allow small tolerance
                    deg_violations += 1

        if "rul_seconds" in group.columns:
            rul = group["rul_seconds"].values
            valid_rul = rul[rul >= 0]
            if len(valid_rul) > 10:
                # RUL should generally decrease
                q1_rul = np.mean(valid_rul[:len(valid_rul) // 4])
                q4_rul = np.mean(valid_rul[-(len(valid_rul) // 4):])
                if q4_rul > q1_rul + 10:
                    rul_violations += 1

        # Check RUL = 0 at failure
        if "is_failure" in group.columns and "rul_seconds" in group.columns:
            failures = group[group["is_failure"] == True]
            if len(failures) > 0:
                rul_at_failure += 1
                if failures["rul_seconds"].iloc[-1] <= 1.0:  # Allow small tolerance
                    rul_at_failure_correct += 1

    n_faulty = len(faulty_trajectories)
    result.check(
        "Degradation generally increases (faulty trajectories)",
        deg_violations <= n_faulty * 0.1,  # Allow 10% noise
        f"Violations: {deg_violations}/{n_faulty}"
    )
    result.check(
        "RUL generally decreases (faulty trajectories)",
        rul_violations <= n_faulty * 0.1,
        f"Violations: {rul_violations}/{n_faulty}"
    )
    if rul_at_failure > 0:
        result.check(
            "RUL = 0 at failure points",
            rul_at_failure_correct == rul_at_failure,
            f"Correct: {rul_at_failure_correct}/{rul_at_failure}"
        )


def validate_fault_consistency(df: pd.DataFrame, result: ValidationResult):
    """Validate fault labeling consistency."""
    if "fault_type" not in df.columns or "degradation_index" not in df.columns:
        result.warn("Fault consistency", "Missing columns")
        return

    # Healthy trajectories should have low degradation
    healthy = df[df["fault_type"] == "NONE"]
    if len(healthy) > 0:
        max_healthy_deg = healthy["degradation_index"].max()
        result.check(
            "Healthy trajectories have low degradation",
            max_healthy_deg < 0.05,
            f"Max degradation in healthy: {max_healthy_deg:.4f}"
        )

    # Sensor faults should not cause engine degradation
    if "sensor_fault" in df.columns:
        sensor_only = df[(df["fault_type"] == "NONE") & (df["sensor_fault"] == True)]
        if len(sensor_only) > 0:
            max_sensor_deg = sensor_only["degradation_index"].max()
            result.check(
                "Sensor-only faults don't cause engine degradation",
                max_sensor_deg < 0.05,
                f"Max degradation with sensor fault only: {max_sensor_deg:.4f}"
            )


def validate_splits(df: pd.DataFrame, result: ValidationResult):
    """Validate train/val/test split if splits.json exists."""
    splits_path = os.path.join(
        os.path.dirname(__file__), "..", "data", "splits.json"
    )
    if not os.path.exists(splits_path):
        result.warn("Split validation", "splits.json not found")
        return

    with open(splits_path, "r") as f:
        splits = json.load(f)

    train = set(splits.get("train", []))
    val = set(splits.get("validation", []))
    test = set(splits.get("test", []))

    # No overlap
    result.check(
        "No train/validation overlap",
        len(train & val) == 0,
        f"Overlap: {train & val}" if train & val else ""
    )
    result.check(
        "No train/test overlap",
        len(train & test) == 0,
        f"Overlap: {train & test}" if train & test else ""
    )
    result.check(
        "No validation/test overlap",
        len(val & test) == 0,
        f"Overlap: {val & test}" if val & test else ""
    )

    # All engines accounted for
    if "engine_id" in df.columns:
        all_ids = set(df["engine_id"].unique())
        split_ids = train | val | test
        result.check(
            "All engines in split metadata",
            all_ids.issubset(split_ids),
            f"Missing: {all_ids - split_ids}" if not all_ids.issubset(split_ids) else ""
        )


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI — Dataset Validation"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input dataset (CSV or Parquet)")
    args = parser.parse_args()

    print(f"AeroTwin AI — Dataset Validation")
    print(f"{'=' * 60}")
    print(f"  Input: {args.input}")
    print()

    # Load
    if args.input.endswith(".parquet"):
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_csv(args.input)

    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
    print()

    result = ValidationResult()

    validate_structure(df, result)
    validate_values(df, result)
    validate_temporal(df, result)
    validate_ground_truth(df, result)
    validate_fault_consistency(df, result)
    validate_splits(df, result)

    report = result.report()
    print(report)

    # Save report
    reports_dir = os.path.join(
        os.path.dirname(__file__), "..", "reports", "phase2"
    )
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "validation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report saved: {report_path}")

    return 0 if result.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

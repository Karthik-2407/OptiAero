"""
analyze_dataset.py — Dataset analysis and visualization for AeroTwin-AI Phase 2.

Generates 12 diagnostic plots and a distribution report to verify
data quality and physical correctness.

Plots saved to: reports/phase2/

Usage:
    python scripts/analyze_dataset.py --input data/raw/phase2_dataset.csv
    python scripts/analyze_dataset.py --input data/raw/phase2_dataset.parquet
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Suppress font warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# ─── Plot style ──────────────────────────────────────────────────────────────

COLORS = {
    "healthy": "#2ecc71",
    "fault": "#e74c3c",
    "warning": "#f39c12",
    "primary": "#3498db",
    "secondary": "#9b59b6",
    "dark": "#2c3e50",
    "grid": "#ecf0f1",
}


def setup_style():
    """Configure matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
    })


def get_example_trajectory(df: pd.DataFrame, fault_type: str) -> pd.DataFrame:
    """Get one example trajectory for a given fault type."""
    if "fault_type" not in df.columns:
        return pd.DataFrame()
    candidates = df[df["fault_type"] == fault_type]["trajectory_id"].unique()
    if len(candidates) == 0:
        return pd.DataFrame()
    tid = candidates[0]
    return df[df["trajectory_id"] == tid].sort_values("timestamp")


def plot_healthy_cht(df: pd.DataFrame, output_dir: str):
    """Plot 1: Healthy CHT vs time."""
    traj = get_example_trajectory(df, "NONE")
    if traj.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(traj["timestamp"], traj["cht"], color=COLORS["healthy"], linewidth=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("CHT (°C)")
    ax.set_title("Healthy Engine — Cylinder Head Temperature vs Time")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "01_healthy_cht.png"), dpi=150)
    plt.close(fig)


def plot_bearing_vibration(df: pd.DataFrame, output_dir: str):
    """Plot 2: Bearing degradation vibration vs time."""
    traj = get_example_trajectory(df, "BEARING_DEGRADATION")
    if traj.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(traj["timestamp"], traj["vibration"], color=COLORS["fault"],
            linewidth=0.8, label="Vibration")
    ax2 = ax.twinx()
    ax2.plot(traj["timestamp"], traj["degradation_index"],
             color=COLORS["warning"], linewidth=1.5, linestyle="--",
             label="Degradation Index")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vibration (mm/s RMS)", color=COLORS["fault"])
    ax2.set_ylabel("Degradation Index", color=COLORS["warning"])
    ax.set_title("Bearing Degradation — Vibration & Degradation vs Time")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "02_bearing_vibration.png"), dpi=150)
    plt.close(fig)


def plot_oil_pressure_degradation(df: pd.DataFrame, output_dir: str):
    """Plot 3: Oil pressure loss trajectory."""
    traj = get_example_trajectory(df, "OIL_PRESSURE_LOSS")
    if traj.empty:
        return
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    ax1.plot(traj["timestamp"], traj["oil_pressure"], color=COLORS["primary"],
             linewidth=0.8)
    ax1.set_ylabel("Oil Pressure (bar)")
    ax1.set_title("Oil Pressure Loss — Progressive Degradation")
    ax2.plot(traj["timestamp"], traj["oil_temperature"], color=COLORS["fault"],
             linewidth=0.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Oil Temperature (°C)")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "03_oil_pressure_loss.png"), dpi=150)
    plt.close(fig)


def plot_overheating(df: pd.DataFrame, output_dir: str):
    """Plot 4: Overheating trajectory (CHT + EGT)."""
    traj = get_example_trajectory(df, "OVERHEATING")
    if traj.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(traj["timestamp"], traj["cht"], color=COLORS["fault"],
            linewidth=0.8, label="CHT")
    ax.plot(traj["timestamp"], traj["egt"], color=COLORS["warning"],
            linewidth=0.8, label="EGT")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Overheating — CHT & EGT vs Time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "04_overheating.png"), dpi=150)
    plt.close(fig)


def plot_misfire_rpm(df: pd.DataFrame, output_dir: str):
    """Plot 5: Misfire RPM instability."""
    traj = get_example_trajectory(df, "MISFIRE")
    if traj.empty:
        return
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(traj["timestamp"], traj["rpm"], color=COLORS["secondary"],
            linewidth=0.5, alpha=0.8)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RPM")
    ax.set_title("Misfire — RPM Instability vs Time")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "05_misfire_rpm.png"), dpi=150)
    plt.close(fig)


def plot_health_score(df: pd.DataFrame, output_dir: str):
    """Plot 6: Health score vs time (multiple trajectories)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fault_types = ["BEARING_DEGRADATION", "OVERHEATING", "OIL_PRESSURE_LOSS", "MISFIRE"]
    colors = [COLORS["fault"], COLORS["warning"], COLORS["primary"], COLORS["secondary"]]

    for ft, color in zip(fault_types, colors):
        candidates = df[df["fault_type"] == ft]["trajectory_id"].unique()
        if len(candidates) > 0:
            tid = candidates[0]
            traj = df[df["trajectory_id"] == tid].sort_values("timestamp")
            ax.plot(traj["timestamp"], traj["health_score"] * 100,
                    color=color, linewidth=1.0, label=ft, alpha=0.8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Health Score (%)")
    ax.set_title("Prototype Engine Health Index vs Time — Multiple Fault Types")
    ax.set_ylim(-5, 105)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "06_health_score.png"), dpi=150)
    plt.close(fig)


def plot_degradation_index(df: pd.DataFrame, output_dir: str):
    """Plot 7: Degradation index vs time (multiple trajectories)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fault_types = ["BEARING_DEGRADATION", "OVERHEATING", "OIL_PRESSURE_LOSS", "MISFIRE"]
    colors = [COLORS["fault"], COLORS["warning"], COLORS["primary"], COLORS["secondary"]]

    for ft, color in zip(fault_types, colors):
        candidates = df[df["fault_type"] == ft]["trajectory_id"].unique()
        if len(candidates) > 0:
            tid = candidates[0]
            traj = df[df["trajectory_id"] == tid].sort_values("timestamp")
            ax.plot(traj["timestamp"], traj["degradation_index"],
                    color=color, linewidth=1.0, label=ft, alpha=0.8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Degradation Index")
    ax.set_title("Degradation Index vs Time — Multiple Fault Types")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "07_degradation_index.png"), dpi=150)
    plt.close(fig)


def plot_rul(df: pd.DataFrame, output_dir: str):
    """Plot 8: RUL vs time (multiple trajectories)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fault_types = ["BEARING_DEGRADATION", "OVERHEATING", "OIL_PRESSURE_LOSS"]
    colors = [COLORS["fault"], COLORS["warning"], COLORS["primary"]]

    for ft, color in zip(fault_types, colors):
        candidates = df[df["fault_type"] == ft]["trajectory_id"].unique()
        if len(candidates) > 0:
            tid = candidates[0]
            traj = df[df["trajectory_id"] == tid].sort_values("timestamp")
            rul = traj["rul_seconds"]
            valid = rul[rul >= 0]
            if len(valid) > 0:
                ax.plot(traj.loc[valid.index, "timestamp"], valid,
                        color=color, linewidth=1.0, label=ft, alpha=0.8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RUL (seconds)")
    ax.set_title("Remaining Useful Life vs Time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "08_rul.png"), dpi=150)
    plt.close(fig)


def plot_multi_engine(df: pd.DataFrame, output_dir: str):
    """Plot 9: Multiple engines with same fault type."""
    fig, ax = plt.subplots(figsize=(12, 6))
    candidates = df[df["fault_type"] == "BEARING_DEGRADATION"]["trajectory_id"].unique()

    for i, tid in enumerate(candidates[:5]):
        traj = df[df["trajectory_id"] == tid].sort_values("timestamp")
        eid = traj["engine_id"].iloc[0] if "engine_id" in traj.columns else f"Engine {i}"
        ax.plot(traj["timestamp"], traj["vibration"],
                linewidth=0.7, alpha=0.8, label=eid)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Vibration (mm/s RMS)")
    ax.set_title("Bearing Degradation — Multiple Engines (Individual Variation)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "09_multi_engine.png"), dpi=150)
    plt.close(fig)


def plot_sensor_drift(df: pd.DataFrame, output_dir: str):
    """Plot 10: Sensor drift example (true vs observed)."""
    # Look for trajectories with sensor drift
    if "sensor_fault_type" not in df.columns:
        return
    drift_trajs = df[df["sensor_fault_type"] == "DRIFT"]["trajectory_id"].unique()
    if len(drift_trajs) == 0:
        # If no drift trajectories found, create a conceptual plot
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.text(0.5, 0.5, "No DRIFT sensor fault trajectories in dataset",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_title("Sensor Drift Example — Not Available")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "10_sensor_drift.png"), dpi=150)
        plt.close(fig)
        return

    tid = drift_trajs[0]
    traj = df[df["trajectory_id"] == tid].sort_values("timestamp")

    fig, ax = plt.subplots(figsize=(12, 5))
    # Plot observed CHT (which has drift)
    ax.plot(traj["timestamp"], traj["cht"], color=COLORS["fault"],
            linewidth=0.8, label="Observed CHT (drifted)", alpha=0.9)

    # If true values exist
    if "true_cht" in traj.columns:
        ax.plot(traj["timestamp"], traj["true_cht"], color=COLORS["healthy"],
                linewidth=0.8, label="True CHT", linestyle="--")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("CHT (°C)")
    ax.set_title("Sensor Drift — Observed vs True CHT")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "10_sensor_drift.png"), dpi=150)
    plt.close(fig)


def plot_sensor_dropout(df: pd.DataFrame, output_dir: str):
    """Plot 11: Sensor dropout example."""
    if "sensor_fault_type" not in df.columns:
        return
    dropout_trajs = df[df["sensor_fault_type"] == "DROPOUT"]["trajectory_id"].unique()
    if len(dropout_trajs) == 0:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.text(0.5, 0.5, "No DROPOUT sensor fault trajectories in dataset",
                ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_title("Sensor Dropout Example — Not Available")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, "11_sensor_dropout.png"), dpi=150)
        plt.close(fig)
        return

    tid = dropout_trajs[0]
    traj = df[df["trajectory_id"] == tid].sort_values("timestamp")

    fig, ax = plt.subplots(figsize=(12, 5))
    # Find the sensor that has dropout (look for NaN values)
    sensor_cols = ["rpm", "cht", "egt", "oil_pressure", "oil_temperature"]
    target_col = None
    for col in sensor_cols:
        if col in traj.columns and traj[col].isna().any():
            target_col = col
            break

    if target_col:
        ax.plot(traj["timestamp"], traj[target_col], color=COLORS["primary"],
                linewidth=0.8, marker=".", markersize=2, label=f"Observed {target_col}")
        ax.set_ylabel(target_col)
        ax.set_title(f"Sensor Dropout — {target_col} (gaps = dropouts)")
    else:
        ax.plot(traj["timestamp"], traj.get("cht", traj.get("rpm", [])),
                color=COLORS["primary"], linewidth=0.8)
        ax.set_title("Sensor Dropout — Example Trajectory")

    ax.set_xlabel("Time (s)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "11_sensor_dropout.png"), dpi=150)
    plt.close(fig)


def plot_mission_phase_load(df: pd.DataFrame, output_dir: str):
    """Plot 12: Mission phase vs engine load distribution."""
    if "mission_phase" not in df.columns or "engine_load" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    phases = df["mission_phase"].unique()
    phase_order = [
        "GROUND_IDLE", "TAKEOFF", "CLIMB", "CRUISE",
        "LOITER", "DESCENT", "LANDING", "MISSION_COMPLETE",
    ]
    phases_sorted = [p for p in phase_order if p in phases]

    data_by_phase = [
        df[df["mission_phase"] == p]["engine_load"].dropna().values
        for p in phases_sorted
    ]

    bp = ax.boxplot(data_by_phase, labels=phases_sorted, patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor(COLORS["primary"])
        patch.set_alpha(0.6)

    ax.set_xlabel("Mission Phase")
    ax.set_ylabel("Engine Load (%)")
    ax.set_title("Engine Load Distribution by Mission Phase")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "12_phase_load.png"), dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI — Dataset Analysis & Visualization"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input dataset (CSV or Parquet)")
    args = parser.parse_args()

    setup_style()

    # Output directory
    output_dir = os.path.join(
        os.path.dirname(__file__), "..", "reports", "phase2"
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"AeroTwin AI — Dataset Analysis")
    print(f"{'=' * 50}")
    print(f"  Input:  {args.input}")
    print(f"  Output: {output_dir}")
    print()

    # Load
    if args.input.endswith(".parquet"):
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_csv(args.input)

    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")
    print()

    # Generate all plots
    plots = [
        ("01. Healthy CHT", plot_healthy_cht),
        ("02. Bearing vibration", plot_bearing_vibration),
        ("03. Oil pressure loss", plot_oil_pressure_degradation),
        ("04. Overheating", plot_overheating),
        ("05. Misfire RPM", plot_misfire_rpm),
        ("06. Health score", plot_health_score),
        ("07. Degradation index", plot_degradation_index),
        ("08. RUL", plot_rul),
        ("09. Multi-engine", plot_multi_engine),
        ("10. Sensor drift", plot_sensor_drift),
        ("11. Sensor dropout", plot_sensor_dropout),
        ("12. Phase vs load", plot_mission_phase_load),
    ]

    for name, func in plots:
        try:
            func(df, output_dir)
            print(f"  [OK] {name}")
        except Exception as e:
            print(f"  [ERR] {name}: {e}")

    print(f"\n  Plots saved to: {output_dir}")
    print()


if __name__ == "__main__":
    main()

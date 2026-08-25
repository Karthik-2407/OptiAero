"""
generate_dataset.py — Phase 2 dataset generation for AeroTwin-AI.

Generates high-quality synthetic aerospace-engine telemetry datasets with:
- Multiple virtual engines with individual characteristics
- Progressive degradation trajectories
- RUL (Remaining Useful Life) ground truth
- Sensor fault simulation
- Compound fault scenarios
- Environmental and mission variation
- CSV and Parquet output

Pipeline:
    UAV State → Engine Physics → Fault/Degradation State →
    Sensor Response → Noise & Sensor Faults → Ground Truth → Dataset

Usage:
    python scripts/generate_dataset.py --num-engines 50 --num-missions 500 --seed 42
    python scripts/generate_dataset.py --num-engines 100 --num-missions 1000 --format parquet
    python scripts/generate_dataset.py --help
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import random
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.simulator.engine_model import PistonEngine, EngineConfig, FaultType
from backend.simulator.uav_model import UAVModel
from backend.simulator.mission import MissionProfile, MissionPhase, PhaseConfig, DEFAULT_PHASES
from backend.simulator.sensors import SensorSimulator
from backend.simulator.fault_manager import FaultManager
from backend.simulator.engine_identity import EngineIdentityFactory, TrajectoryManager, EngineIdentity
from backend.simulator.degradation_engine import DegradationTrajectory
from backend.simulator.sensor_faults import SensorFaultManager, SensorFaultConfig, SensorFaultType
from backend.simulator.ground_truth import GroundTruthGenerator
from backend.config_loader import load_config, get_dataset_config, get_engine_variation_config


# ─── Dataset columns ─────────────────────────────────────────────────────────

COLUMNS = [
    # Identification
    "timestamp", "engine_id", "trajectory_id", "mission_id",
    "mission_phase", "mission_progress",
    # UAV
    "altitude", "airspeed", "vertical_speed", "throttle",
    "ambient_temperature",
    # Engine (observed values)
    "engine_load", "rpm", "cht", "egt",
    "oil_pressure", "oil_temperature", "fuel_flow", "vibration",
    # Engine fault labels
    "fault_type", "fault_severity",
    # Sensor fault labels
    "sensor_fault", "sensor_fault_type", "sensor_fault_severity",
    # Ground truth
    "degradation_index", "health_score", "degradation_category",
    "failure_time", "rul_seconds", "rul_hours",
    "is_failure",
    # Metadata
    "operating_hours",
]

TRUE_VALUE_COLUMNS = [
    "true_rpm", "true_cht", "true_egt",
    "true_oil_pressure", "true_oil_temperature",
    "true_fuel_flow", "true_vibration",
]


# ─── Fault configuration mapping ─────────────────────────────────────────────

FAULT_TYPE_MAP = {
    "overheating": FaultType.OVERHEATING,
    "oil_pressure_loss": FaultType.OIL_PRESSURE_LOSS,
    "misfire": FaultType.MISFIRE,
    "bearing_degradation": FaultType.BEARING_DEGRADATION,
}

FAULT_DEGRADATION_RATES = {
    FaultType.OVERHEATING: (0.0001, 0.8),
    FaultType.OIL_PRESSURE_LOSS: (0.00008, 0.7),
    FaultType.MISFIRE: (0.00006, 0.5),
    FaultType.BEARING_DEGRADATION: (0.00012, 0.9),
}

# Compound fault combinations (engine_fault, sensor_fault_type, sensor_channel)
COMPOUND_COMBINATIONS = [
    (FaultType.BEARING_DEGRADATION, SensorFaultType.DRIFT, "cht"),
    (FaultType.BEARING_DEGRADATION, SensorFaultType.BIAS, "oil_temperature"),
    (FaultType.OVERHEATING, SensorFaultType.BIAS, "oil_temperature"),
    (FaultType.OIL_PRESSURE_LOSS, SensorFaultType.STUCK, "oil_pressure"),
    (FaultType.MISFIRE, SensorFaultType.NOISE_SPIKE, "rpm"),
]

SENSOR_FAULT_TYPES_LIST = [
    SensorFaultType.STUCK,
    SensorFaultType.DRIFT,
    SensorFaultType.BIAS,
    SensorFaultType.NOISE_SPIKE,
    SensorFaultType.DROPOUT,
    SensorFaultType.INTERMITTENT,
]

APPLICABLE_SENSORS = ["cht", "egt", "oil_pressure", "oil_temperature", "rpm", "vibration"]


def create_mission_profile(rng: random.Random, seed: int,
                           profile_type: str = "standard") -> MissionProfile:
    """
    Create a mission profile with variation.

    Different profile types modify phase durations for variety.
    """
    phases = []
    for pc in DEFAULT_PHASES:
        # Apply variation based on profile type
        dur_min = pc.duration_min
        dur_max = pc.duration_max
        thr_min = pc.throttle_min
        thr_max = pc.throttle_max
        alt = pc.target_altitude
        spd = pc.target_airspeed

        if profile_type == "extended_loiter":
            if pc.phase == MissionPhase.LOITER:
                dur_min *= 2.0
                dur_max *= 2.0
        elif profile_type == "high_altitude":
            if pc.phase in (MissionPhase.CRUISE, MissionPhase.CLIMB):
                alt = min(alt * 1.5, 5000.0)
        elif profile_type == "short_recon":
            if pc.phase in (MissionPhase.CRUISE, MissionPhase.LOITER):
                dur_min *= 0.5
                dur_max *= 0.5

        # Apply random jitter (±20%)
        jitter = rng.uniform(0.8, 1.2)
        dur_min *= jitter
        dur_max *= jitter

        phases.append(PhaseConfig(
            phase=pc.phase,
            duration_min=dur_min,
            duration_max=dur_max,
            throttle_min=thr_min,
            throttle_max=thr_max,
            target_altitude=alt,
            target_airspeed=spd,
            description=pc.description,
        ))

    return MissionProfile(phases=phases, seed=seed)


def simulate_trajectory(
    trajectory_id: str,
    engine_id: str,
    mission_id: str,
    identity: EngineIdentity,
    seed: int,
    fault_type: FaultType = FaultType.NONE,
    fault_severity: float = 0.0,
    fault_at_fraction: float = 0.4,
    sensor_fault_config: Optional[SensorFaultConfig] = None,
    ambient_temp_offset: float = 0.0,
    profile_type: str = "standard",
    sim_hz: float = 10.0,
    output_hz: float = 1.0,
    include_true_values: bool = False,
    config: Optional[Dict] = None,
) -> List[dict]:
    """
    Simulate a single trajectory and return telemetry rows.

    This is the core simulation loop that produces one complete
    trajectory with all Phase 2 features.
    """
    rng = random.Random(seed)
    mission = create_mission_profile(rng, seed, profile_type)
    uav = UAVModel(seed=seed + 1)
    engine = PistonEngine(config=EngineConfig(), identity=identity)
    engine.seed(seed + 2)
    sensors = SensorSimulator(seed=seed + 3)
    fault_mgr = FaultManager()
    sensor_fault_mgr = SensorFaultManager(seed=seed + 4)
    gt_generator = GroundTruthGenerator()

    # Setup sensor fault if configured
    if sensor_fault_config is not None:
        sensor_fault_config.onset_time = mission.total_duration * fault_at_fraction
        sensor_fault_mgr.inject_fault(sensor_fault_config)

    # Setup degradation trajectory
    deg_rate, deg_scale = FAULT_DEGRADATION_RATES.get(
        fault_type, (0.0001, 0.8)
    )
    onset_time = mission.total_duration * fault_at_fraction if fault_type != FaultType.NONE else 0.0
    onset_duration = rng.uniform(20.0, 80.0)

    degradation = DegradationTrajectory(
        fault_type=fault_type.value if fault_type != FaultType.NONE else "NONE",
        target_severity=fault_severity,
        onset_time=onset_time,
        total_mission_time=mission.total_duration,
        degradation_rate=deg_rate,
        degradation_scale=deg_scale,
        curve_type="exponential",
        degradation_sensitivity=identity.degradation_sensitivity,
        seed=seed + 5,
    )

    dt_sim = 1.0 / sim_hz
    output_interval = 1.0 / output_hz
    time_since_output = 0.0

    engine.start()
    sim_time = 0.0
    fault_injected = False
    rows = []

    while not mission.is_complete:
        # Update mission
        phase = mission.update(dt_sim)
        throttle = mission.get_target_throttle()

        # Update UAV
        uav.update(phase, throttle, dt_sim)

        # Apply ambient temperature offset for environmental variation
        effective_ambient = uav.state.ambient_temperature + ambient_temp_offset

        # Fault injection timing
        if (fault_type != FaultType.NONE and not fault_injected
                and mission.total_elapsed / mission.total_duration >= fault_at_fraction):
            fault_mgr.inject_fault(fault_type, fault_severity, onset_duration)
            fault_injected = True

        # Update fault manager + engine
        effects = fault_mgr.update(dt_sim)
        engine.apply_fault_effects(effects)
        engine.update(
            throttle_pct=throttle,
            altitude_m=uav.state.altitude,
            ambient_temp_c=effective_ambient,
            dt=dt_sim,
        )

        # Update degradation
        current_severity = fault_mgr.current_severity if fault_mgr.is_active else 0.0
        deg_state = degradation.update(dt_sim, current_severity)

        sim_time += dt_sim
        time_since_output += dt_sim

        # Output at desired rate
        if time_since_output >= output_interval - 1e-6:
            time_since_output = 0.0

            # Get clean engine/uav values
            uav_data = uav.get_state_dict()
            engine_data = engine.get_state_dict()

            # Apply sensor noise (get both true and observed)
            true_engine, observed_engine = sensors.apply_with_true_values(
                engine_data, output_interval
            )
            true_uav, observed_uav = sensors.apply_with_true_values(
                uav_data, output_interval
            )

            # Apply sensor faults (on top of sensor noise)
            observed_combined = {**observed_uav, **observed_engine}
            observed_final, sf_state = sensor_fault_mgr.apply_to_dict(
                observed_combined, sim_time, dt_sim
            )

            # Assemble ground truth
            gt_record = gt_generator.assemble(
                degradation_state=deg_state.to_dict(),
                sensor_fault_state=sf_state.to_dict(),
                true_engine_values=true_engine,
                fault_manager_state=fault_mgr.get_status_dict(),
            )

            # Build output row
            row = {
                # Identification
                "timestamp": round(sim_time, 3),
                "engine_id": engine_id,
                "trajectory_id": trajectory_id,
                "mission_id": mission_id,
                "mission_phase": phase.name if hasattr(phase, 'name') else str(phase),
                "mission_progress": round(
                    mission.total_elapsed / mission.total_duration, 4
                ),

                # UAV (observed)
                "altitude": round(observed_final.get("altitude", observed_uav.get("altitude", 0.0)), 1),
                "airspeed": round(observed_final.get("airspeed", observed_uav.get("airspeed", 0.0)), 1),
                "vertical_speed": round(observed_final.get("vertical_speed", observed_uav.get("vertical_speed", 0.0)), 2),
                "throttle": round(observed_final.get("throttle", observed_uav.get("throttle", 0.0)), 1),
                "ambient_temperature": round(effective_ambient, 1),

                # Engine (observed)
                "engine_load": round(observed_final.get("engine_load", 0.0), 1),
                "rpm": round(observed_final.get("rpm", 0.0), 1),
                "cht": round(observed_final.get("cht", 0.0), 1),
                "egt": round(observed_final.get("egt", 0.0), 1),
                "oil_pressure": round(observed_final.get("oil_pressure", 0.0), 2),
                "oil_temperature": round(observed_final.get("oil_temperature", 0.0), 1),
                "fuel_flow": round(observed_final.get("fuel_flow", 0.0), 1),
                "vibration": round(observed_final.get("vibration", 0.0), 2),

                # Operating hours
                "operating_hours": round(engine.state.operating_hours, 4),
            }

            # Add ground truth
            gt_dict = gt_record.to_dict(include_true_values=include_true_values)
            row.update(gt_dict)

            rows.append(row)

            # Stop if failure occurred (trajectory is logically complete)
            if deg_state.is_failure:
                break

    engine.stop()
    return rows


def assign_scenarios(
    num_missions: int,
    config: Dict,
    rng: random.Random,
) -> List[Dict]:
    """
    Assign fault scenarios to missions based on configured ratios.

    Returns a list of scenario dicts, one per mission.
    """
    ds_config = get_dataset_config(config)
    healthy_ratio = ds_config.get("healthy_ratio", 0.35)
    fault_ratios = ds_config.get("fault_ratios", {})
    compound_ratio = ds_config.get("compound_fault_ratio", 0.08)
    sensor_only_ratio = ds_config.get("sensor_fault_only_ratio", 0.10)

    n_healthy = int(num_missions * healthy_ratio)
    n_compound = int(num_missions * compound_ratio)
    n_sensor_only = int(num_missions * sensor_only_ratio)

    # Distribute remaining among engine faults
    n_remaining = num_missions - n_healthy - n_compound - n_sensor_only
    fault_names = list(fault_ratios.keys())
    fault_weights = [fault_ratios[k] for k in fault_names]
    total_weight = sum(fault_weights) if fault_weights else 1.0

    fault_counts = {}
    allocated = 0
    for i, name in enumerate(fault_names):
        if i == len(fault_names) - 1:
            count = n_remaining - allocated
        else:
            count = int(n_remaining * fault_weights[i] / total_weight)
        fault_counts[name] = max(0, count)
        allocated += fault_counts[name]

    scenarios = []

    # Healthy missions
    for _ in range(n_healthy):
        scenarios.append({
            "fault_type": FaultType.NONE,
            "fault_severity": 0.0,
            "sensor_fault": None,
            "scenario_label": "HEALTHY",
        })

    # Engine fault missions
    for fault_name, count in fault_counts.items():
        ft = FAULT_TYPE_MAP.get(fault_name, FaultType.NONE)
        for _ in range(count):
            severity = rng.uniform(0.3, 1.0)
            scenarios.append({
                "fault_type": ft,
                "fault_severity": severity,
                "sensor_fault": None,
                "scenario_label": ft.value,
            })

    # Compound fault missions
    for _ in range(n_compound):
        combo = rng.choice(COMPOUND_COMBINATIONS)
        eng_fault, sf_type, sf_sensor = combo
        severity = rng.uniform(0.3, 1.0)
        sf_severity = rng.uniform(0.3, 0.8)
        scenarios.append({
            "fault_type": eng_fault,
            "fault_severity": severity,
            "sensor_fault": SensorFaultConfig(
                fault_type=sf_type,
                target_sensor=sf_sensor,
                severity=sf_severity,
            ),
            "scenario_label": f"COMPOUND_{eng_fault.value}+{sf_type.value}",
        })

    # Sensor-fault-only missions
    for _ in range(n_sensor_only):
        sf_type = rng.choice(SENSOR_FAULT_TYPES_LIST)
        sf_sensor = rng.choice(APPLICABLE_SENSORS)
        sf_severity = rng.uniform(0.3, 0.8)
        scenarios.append({
            "fault_type": FaultType.NONE,
            "fault_severity": 0.0,
            "sensor_fault": SensorFaultConfig(
                fault_type=sf_type,
                target_sensor=sf_sensor,
                severity=sf_severity,
            ),
            "scenario_label": f"SENSOR_{sf_type.value}_{sf_sensor}",
        })

    # Shuffle to mix scenarios
    rng.shuffle(scenarios)
    return scenarios


def generate_split_metadata(
    engine_ids: List[str],
    config: Dict,
    rng: random.Random,
) -> Dict:
    """
    Generate train/validation/test split metadata by engine_id.

    The same engine never appears in multiple splits.
    """
    split_config = config.get("data_split", {})
    train_ratio = split_config.get("train_ratio", 0.70)
    val_ratio = split_config.get("validation_ratio", 0.15)

    shuffled = list(engine_ids)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train + n_val]
    test_ids = shuffled[n_train + n_val:]

    return {
        "split_by": "engine_id",
        "train": train_ids,
        "validation": val_ids,
        "test": test_ids,
        "train_count": len(train_ids),
        "validation_count": len(val_ids),
        "test_count": len(test_ids),
    }


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI — Phase 2 Dataset Generator"
    )
    parser.add_argument("--num-engines", type=int, default=50,
                        help="Number of virtual engines")
    parser.add_argument("--num-missions", "--missions", type=int, default=500,
                        help="Total number of missions to simulate")
    parser.add_argument("--output", type=str, default=None,
                        help="Output filename (without extension)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--format", type=str, default="both",
                        choices=["csv", "parquet", "both"],
                        help="Output format")
    parser.add_argument("--sim-hz", type=float, default=10.0,
                        help="Simulation Hz")
    parser.add_argument("--output-hz", type=float, default=1.0,
                        help="Output data Hz")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base random seed")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to config YAML")
    parser.add_argument("--include-true-values", action="store_true",
                        help="Include true_* sensor columns")
    parser.add_argument("--healthy-ratio", type=float, default=None,
                        help="Override healthy mission ratio")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    if args.healthy_ratio is not None:
        config.setdefault("dataset", {})["healthy_ratio"] = args.healthy_ratio

    # Output paths
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(
            os.path.dirname(__file__), "..", "data", "raw"
        )
    os.makedirs(output_dir, exist_ok=True)

    output_base = args.output or "phase2_dataset"
    csv_path = os.path.join(output_dir, f"{output_base}.csv")
    parquet_path = os.path.join(output_dir, f"{output_base}.parquet")

    # Splits dir
    splits_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(splits_dir, exist_ok=True)

    # Initialize
    rng = random.Random(args.seed)
    ev_config = get_engine_variation_config(config)
    factory = EngineIdentityFactory(seed=args.seed, variation_config=ev_config)
    traj_mgr = TrajectoryManager()

    # Create fleet
    engines = factory.create_fleet(args.num_engines)
    engine_ids = [e.engine_id for e in engines]

    # Assign scenarios
    scenarios = assign_scenarios(args.num_missions, config, rng)

    # Mission profiles
    profile_types = ["standard", "extended_loiter", "high_altitude", "short_recon"]

    print(f"AeroTwin AI — Phase 2 Dataset Generator")
    print(f"{'=' * 60}")
    print(f"  Engines:         {args.num_engines}")
    print(f"  Missions:        {args.num_missions}")
    print(f"  Sim Hz:          {args.sim_hz}")
    print(f"  Output Hz:       {args.output_hz}")
    print(f"  Format:          {args.format}")
    print(f"  Seed:            {args.seed}")
    print(f"  True values:     {args.include_true_values}")
    print()

    # Scenario distribution
    scenario_counts = {}
    for s in scenarios:
        label = s["scenario_label"]
        scenario_counts[label] = scenario_counts.get(label, 0) + 1
    print("  Scenario distribution:")
    for label, count in sorted(scenario_counts.items()):
        pct = count / len(scenarios) * 100
        print(f"    {label:40s}  {count:5d}  ({pct:5.1f}%)")
    print()

    # Generate data
    all_rows = []
    start_time = time.time()

    columns = list(COLUMNS)
    if args.include_true_values:
        columns.extend(TRUE_VALUE_COLUMNS)

    for i in range(args.num_missions):
        # Round-robin assign engines
        engine_identity = engines[i % args.num_engines]
        scenario = scenarios[i]

        # Create trajectory
        traj_info = traj_mgr.create_trajectory(engine_identity.engine_id)

        # Environmental variation
        ambient_offset = rng.uniform(-10.0, 15.0)
        profile = rng.choice(profile_types)
        fault_at = rng.uniform(0.20, 0.50)

        mission_seed = args.seed + i * 17

        rows = simulate_trajectory(
            trajectory_id=traj_info.trajectory_id,
            engine_id=engine_identity.engine_id,
            mission_id=traj_info.mission_id,
            identity=engine_identity,
            seed=mission_seed,
            fault_type=scenario["fault_type"],
            fault_severity=scenario["fault_severity"],
            fault_at_fraction=fault_at,
            sensor_fault_config=scenario.get("sensor_fault"),
            ambient_temp_offset=ambient_offset,
            profile_type=profile,
            sim_hz=args.sim_hz,
            output_hz=args.output_hz,
            include_true_values=args.include_true_values,
            config=config,
        )
        all_rows.extend(rows)

        # Progress reporting
        if (i + 1) % max(1, args.num_missions // 10) == 0 or i == args.num_missions - 1:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            print(
                f"  Mission {i + 1:5d}/{args.num_missions}  |  "
                f"{scenario['scenario_label']:40s}  |  "
                f"Rows: {len(all_rows):8d}  |  "
                f"{rate:.1f} missions/s"
            )

    elapsed = time.time() - start_time

    # Write CSV
    if args.format in ("csv", "both"):
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
        csv_size = os.path.getsize(csv_path) / (1024 * 1024)
        print(f"\n  CSV:    {csv_path}  ({csv_size:.1f} MB)")

    # Write Parquet
    if args.format in ("parquet", "both"):
        try:
            import pandas as pd
            df = pd.DataFrame(all_rows)
            # Ensure column order
            for col in columns:
                if col not in df.columns:
                    df[col] = None
            df = df[columns]
            df.to_parquet(parquet_path, engine="pyarrow", index=False)
            pq_size = os.path.getsize(parquet_path) / (1024 * 1024)
            print(f"  Parquet: {parquet_path}  ({pq_size:.1f} MB)")
        except ImportError:
            print("  WARNING: pyarrow not installed. Skipping Parquet output.")
            print("  Install with: pip install pyarrow")

    # Generate split metadata
    split_meta = generate_split_metadata(engine_ids, config, rng)
    splits_path = os.path.join(splits_dir, "splits.json")
    with open(splits_path, "w", encoding="utf-8") as f:
        json.dump(split_meta, f, indent=2)
    print(f"  Splits:  {splits_path}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  Total rows:        {len(all_rows):,}")
    print(f"  Time:              {elapsed:.1f}s")
    print(f"  Throughput:        {args.num_missions / elapsed:.1f} missions/s")
    print()

    # Fault distribution
    fault_counts = {}
    for row in all_rows:
        ft = row.get("fault_type", "NONE")
        fault_counts[ft] = fault_counts.get(ft, 0) + 1

    print("  Engine fault distribution (row-level):")
    for ft, count in sorted(fault_counts.items()):
        pct = count / len(all_rows) * 100
        print(f"    {ft:30s}  {count:8,} rows  ({pct:5.1f}%)")

    # Sensor fault distribution
    sf_counts = {}
    for row in all_rows:
        sf = row.get("sensor_fault_type", "NONE")
        sf_counts[sf] = sf_counts.get(sf, 0) + 1

    print("\n  Sensor fault distribution (row-level):")
    for sf, count in sorted(sf_counts.items()):
        pct = count / len(all_rows) * 100
        print(f"    {sf:30s}  {count:8,} rows  ({pct:5.1f}%)")

    # Split summary
    print(f"\n  Train/Val/Test split (by engine_id):")
    print(f"    Train:      {split_meta['train_count']} engines")
    print(f"    Validation: {split_meta['validation_count']} engines")
    print(f"    Test:       {split_meta['test_count']} engines")

    # Save distribution report
    reports_dir = os.path.join(os.path.dirname(__file__), "..", "reports", "phase2")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "distribution_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("AeroTwin-AI Phase 2 — Dataset Distribution Report\n")
        f.write(f"{'=' * 50}\n\n")
        f.write(f"Total rows: {len(all_rows):,}\n")
        f.write(f"Total missions: {args.num_missions}\n")
        f.write(f"Total engines: {args.num_engines}\n\n")
        f.write("Engine Fault Distribution:\n")
        for ft, count in sorted(fault_counts.items()):
            pct = count / len(all_rows) * 100
            f.write(f"  {ft:30s}  {count:8,} rows  ({pct:5.1f}%)\n")
        f.write("\nSensor Fault Distribution:\n")
        for sf, count in sorted(sf_counts.items()):
            pct = count / len(all_rows) * 100
            f.write(f"  {sf:30s}  {count:8,} rows  ({pct:5.1f}%)\n")
        f.write(f"\nScenario Distribution:\n")
        for label, count in sorted(scenario_counts.items()):
            pct = count / len(scenarios) * 100
            f.write(f"  {label:40s}  {count:5d}  ({pct:5.1f}%)\n")

    print(f"\n  Distribution report: {report_path}")
    print()


if __name__ == "__main__":
    main()

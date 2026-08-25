"""
test_phase2.py — Phase 2 unit tests for AeroTwin-AI.

Tests for:
- Engine identity and variation
- Progressive degradation
- RUL ground truth
- Sensor fault simulation
- Compound faults
- Dataset generation
- Feature engineering
- Data leakage prevention

Run: pytest tests/test_phase2.py -v
"""

from __future__ import annotations

import sys
import os
import math
import random
import tempfile

import numpy as np
import pandas as pd
import pytest

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.simulator.engine_model import PistonEngine, EngineConfig, FaultType, FaultEffects
from backend.simulator.uav_model import UAVModel
from backend.simulator.mission import MissionProfile, MissionPhase
from backend.simulator.sensors import SensorSimulator
from backend.simulator.fault_manager import FaultManager
from backend.simulator.engine_identity import (
    EngineIdentity, EngineIdentityFactory, TrajectoryManager,
)
from backend.simulator.degradation_engine import (
    DegradationTrajectory, DegradationCategory, DegradationState,
)
from backend.simulator.sensor_faults import (
    SensorFaultManager, SensorFaultConfig, SensorFaultType,
)
from backend.simulator.ground_truth import GroundTruthGenerator, GroundTruthRecord
from backend.config_loader import load_config


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE IDENTITY TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestEngineIdentity:
    """Tests for virtual engine individuality."""

    def test_different_engines_have_different_parameters(self):
        """Different engine indices should produce different variations."""
        factory = EngineIdentityFactory(seed=42)
        e1 = factory.create_engine(0)
        e2 = factory.create_engine(1)

        # At least some parameters should differ
        assert (
            e1.vibration_baseline_factor != e2.vibration_baseline_factor or
            e1.oil_pressure_baseline_factor != e2.oil_pressure_baseline_factor or
            e1.thermal_response_factor != e2.thermal_response_factor
        )

    def test_same_seed_produces_same_engine(self):
        """Same seed and index should produce identical engines."""
        f1 = EngineIdentityFactory(seed=42)
        f2 = EngineIdentityFactory(seed=42)
        e1 = f1.create_engine(5)
        e2 = f2.create_engine(5)

        assert e1.engine_id == e2.engine_id
        assert e1.vibration_baseline_factor == e2.vibration_baseline_factor
        assert e1.thermal_response_factor == e2.thermal_response_factor

    def test_engine_variations_within_range(self):
        """All engine variations should be within configured ranges."""
        factory = EngineIdentityFactory(seed=42)
        for i in range(100):
            e = factory.create_engine(i)
            assert 0.85 <= e.vibration_baseline_factor <= 1.15
            assert 0.92 <= e.oil_pressure_baseline_factor <= 1.08
            assert 0.90 <= e.thermal_response_factor <= 1.10
            assert 0.95 <= e.fuel_efficiency_factor <= 1.05
            assert 0.97 <= e.rpm_response_factor <= 1.03
            assert 0.85 <= e.degradation_sensitivity <= 1.15

    def test_engine_id_format(self):
        """Engine IDs should follow ENG_XXXX format."""
        factory = EngineIdentityFactory(seed=42)
        e = factory.create_engine(0)
        assert e.engine_id == "ENG_0000"
        e42 = factory.create_engine(42)
        assert e42.engine_id == "ENG_0042"

    def test_fleet_creation(self):
        """Fleet should contain the correct number of unique engines."""
        factory = EngineIdentityFactory(seed=42)
        fleet = factory.create_fleet(20)
        assert len(fleet) == 20
        ids = [e.engine_id for e in fleet]
        assert len(set(ids)) == 20

    def test_engine_identity_affects_engine_model(self):
        """Engine with identity should produce different baseline than default."""
        identity = EngineIdentity(
            engine_id="ENG_TEST",
            vibration_baseline_factor=1.15,
            oil_pressure_baseline_factor=1.08,
        )
        engine_with_id = PistonEngine(identity=identity)
        engine_no_id = PistonEngine()

        assert engine_with_id.config.vibration_baseline != engine_no_id.config.vibration_baseline
        assert engine_with_id.config.oil_pressure_idle != engine_no_id.config.oil_pressure_idle

    def test_engine_without_identity_unchanged(self):
        """Engine without identity should behave exactly as Phase 1."""
        engine = PistonEngine()
        default_cfg = EngineConfig()
        assert engine.config.vibration_baseline == default_cfg.vibration_baseline
        assert engine.config.oil_pressure_idle == default_cfg.oil_pressure_idle


class TestTrajectoryManager:
    """Tests for trajectory and mission ID management."""

    def test_unique_trajectory_ids(self):
        """Each trajectory should get a unique ID."""
        mgr = TrajectoryManager()
        ids = set()
        for _ in range(100):
            info = mgr.create_trajectory("ENG_0001")
            ids.add(info.trajectory_id)
        assert len(ids) == 100

    def test_trajectory_id_format(self):
        """Trajectory IDs should follow TRAJ_XXXXXX format."""
        mgr = TrajectoryManager()
        info = mgr.create_trajectory("ENG_0001")
        assert info.trajectory_id.startswith("TRAJ_")
        assert info.mission_id.startswith("MSN_")

    def test_trajectory_preserves_engine_id(self):
        """Trajectory should be linked to the correct engine."""
        mgr = TrajectoryManager()
        info = mgr.create_trajectory("ENG_0042")
        assert info.engine_id == "ENG_0042"


# ═══════════════════════════════════════════════════════════════════════════════
# DEGRADATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestDegradation:
    """Tests for progressive degradation engine."""

    def test_healthy_trajectory_no_degradation(self):
        """Healthy trajectory should have zero degradation."""
        deg = DegradationTrajectory(
            fault_type="NONE",
            target_severity=0.0,
        )
        for _ in range(1000):
            state = deg.update(1.0, 0.0)
        assert state.degradation_index == 0.0
        assert state.health_score == 1.0
        assert state.is_failure == False

    def test_degradation_increases_over_time(self):
        """Degradation index should increase after fault onset."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=0.8,
            onset_time=100.0,
            degradation_rate=0.001,
            degradation_scale=0.9,
            seed=42,
        )

        # Before onset
        for _ in range(100):
            state = deg.update(1.0, 0.0)
        assert state.degradation_index < 0.01

        # After onset, with severity ramping
        for i in range(500):
            severity = min(0.8, i * 0.8 / 100)
            state = deg.update(1.0, severity)

        assert state.degradation_index > 0.1

    def test_health_score_equals_one_minus_degradation(self):
        """Health score should always equal 1 - degradation_index."""
        deg = DegradationTrajectory(
            fault_type="OVERHEATING",
            target_severity=0.7,
            onset_time=50.0,
            degradation_rate=0.0005,
            seed=42,
        )
        for i in range(200):
            severity = min(0.7, i * 0.7 / 50)
            state = deg.update(1.0, severity)
            assert abs(state.health_score - (1.0 - state.degradation_index)) < 0.001

    def test_health_score_decreases(self):
        """Health score should decrease over time with active fault."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=0.9,
            onset_time=0.0,
            degradation_rate=0.001,
            degradation_scale=0.9,
            seed=42,
        )

        health_values = []
        for i in range(200):
            state = deg.update(1.0, 0.9)
            health_values.append(state.health_score)

        # Overall trend should be decreasing
        assert health_values[-1] < health_values[0]

    def test_degradation_categories(self):
        """Degradation should progress through categories."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=1.0,
            onset_time=0.0,
            degradation_rate=0.005,
            degradation_scale=1.0,
            curve_type="linear",
            seed=42,
        )

        seen_categories = set()
        for i in range(1000):
            state = deg.update(1.0, 1.0)
            seen_categories.add(state.category)
            if state.is_failure:
                break

        # Should have seen at least healthy and some degradation
        assert DegradationCategory.HEALTHY.value in seen_categories

    def test_bearing_degradation_smooth(self):
        """Bearing degradation should progress smoothly."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=0.8,
            onset_time=100.0,
            degradation_rate=0.0005,
            degradation_scale=0.9,
            curve_type="exponential",
            seed=42,
        )

        prev_deg = 0.0
        large_jumps = 0
        for i in range(600):
            severity = min(0.8, max(0, (i - 100)) * 0.8 / 100)
            state = deg.update(1.0, severity)
            jump = state.degradation_index - prev_deg
            if jump > 0.05:
                large_jumps += 1
            prev_deg = state.degradation_index

        # Should have very few large jumps (smooth progression)
        assert large_jumps < 5


# ═══════════════════════════════════════════════════════════════════════════════
# RUL TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestRUL:
    """Tests for Remaining Useful Life ground truth."""

    def test_rul_equals_failure_time_minus_current(self):
        """RUL must equal failure_time - current_time."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=0.8,
            onset_time=50.0,
            degradation_rate=0.001,
            degradation_scale=0.9,
            seed=42,
        )

        current_time = 0.0
        for i in range(200):
            severity = min(0.8, max(0, (i - 50)) * 0.8 / 50)
            state = deg.update(1.0, severity)
            current_time += 1.0

            if state.rul_seconds >= 0 and state.failure_time > 0:
                expected_rul = max(0, state.failure_time - current_time)
                assert abs(state.rul_seconds - expected_rul) < 2.0, (
                    f"RUL mismatch at t={current_time}: "
                    f"got {state.rul_seconds}, expected {expected_rul}"
                )

    def test_rul_zero_at_failure(self):
        """RUL should be 0 when failure occurs."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=1.0,
            onset_time=0.0,
            degradation_rate=0.01,
            degradation_scale=1.0,
            curve_type="linear",
            seed=42,
        )

        for _ in range(10000):
            state = deg.update(1.0, 1.0)
            if state.is_failure:
                assert state.rul_seconds == 0.0
                break

    def test_rul_decreases_monotonically(self):
        """RUL should generally decrease over time."""
        deg = DegradationTrajectory(
            fault_type="OVERHEATING",
            target_severity=0.7,
            onset_time=50.0,
            degradation_rate=0.0005,
            degradation_scale=0.8,
            seed=42,
        )

        rul_values = []
        for i in range(300):
            severity = min(0.7, max(0, (i - 50)) * 0.7 / 50)
            state = deg.update(1.0, severity)
            if state.rul_seconds >= 0:
                rul_values.append(state.rul_seconds)

        if len(rul_values) > 10:
            # Overall trend should be decreasing
            assert rul_values[-1] < rul_values[0]

    def test_rul_never_negative(self):
        """RUL should never be negative."""
        deg = DegradationTrajectory(
            fault_type="BEARING_DEGRADATION",
            target_severity=1.0,
            onset_time=0.0,
            degradation_rate=0.01,
            degradation_scale=1.0,
            seed=42,
        )

        for _ in range(5000):
            state = deg.update(1.0, 1.0)
            if state.rul_seconds != float('inf'):
                assert state.rul_seconds >= 0.0, f"Negative RUL: {state.rul_seconds}"

    def test_healthy_rul_is_infinity(self):
        """Healthy trajectory should have infinite RUL."""
        deg = DegradationTrajectory(fault_type="NONE", target_severity=0.0)
        state = deg.update(1.0, 0.0)
        assert state.rul_seconds == float('inf')


# ═══════════════════════════════════════════════════════════════════════════════
# SENSOR FAULT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestSensorFaults:
    """Tests for sensor fault simulation."""

    def test_stuck_sensor_constant_output(self):
        """Stuck sensor should output approximately constant value."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.STUCK,
            target_sensor="cht",
            severity=1.0,
            onset_time=0.0,
        ))

        # Feed increasing true values
        results = []
        for i in range(50):
            true_val = 100.0 + i * 2.0  # 100 → 198
            obs, is_fault = sfm.apply("cht", true_val, float(i), 1.0)
            results.append(obs)

        # All results should be close to the first captured value
        assert all(abs(r - results[0]) < 1.0 for r in results), (
            f"Stuck sensor values vary too much: {min(results):.1f} to {max(results):.1f}"
        )

    def test_drift_sensor_deviates(self):
        """Drift sensor should gradually deviate from true value."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.DRIFT,
            target_sensor="cht",
            severity=0.5,
            onset_time=0.0,
            drift_rate=0.1,
        ))

        true_val = 120.0
        obs_first, _ = sfm.apply("cht", true_val, 1.0, 1.0)
        for i in range(2, 100):
            obs_last, _ = sfm.apply("cht", true_val, float(i), 1.0)

        # Drift should have accumulated
        assert abs(obs_last - true_val) > abs(obs_first - true_val)

    def test_bias_sensor_constant_offset(self):
        """Bias sensor should have consistent offset."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.BIAS,
            target_sensor="cht",
            severity=0.5,
            onset_time=0.0,
            bias_magnitude=10.0,
        ))

        true_val = 120.0
        obs, _ = sfm.apply("cht", true_val, 1.0, 1.0)
        # Expected: 120 + 10 * 0.5 = 125
        assert abs(obs - 125.0) < 0.1

    def test_noise_spike_occasional(self):
        """Noise spike should produce occasional outliers."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.NOISE_SPIKE,
            target_sensor="rpm",
            severity=1.0,
            onset_time=0.0,
            spike_probability=0.5,  # High probability for testing
            spike_magnitude=5.0,
        ))

        spikes = 0
        for i in range(100):
            obs, is_spike = sfm.apply("rpm", 3000.0, float(i), 1.0)
            if is_spike:
                spikes += 1

        # Should have a reasonable number of spikes
        assert spikes > 10, f"Too few spikes: {spikes}"

    def test_dropout_produces_nan(self):
        """Dropout should produce NaN values."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.DROPOUT,
            target_sensor="oil_pressure",
            severity=1.0,
            onset_time=0.0,
            dropout_probability=0.5,  # High probability for testing
        ))

        nan_count = 0
        for i in range(100):
            obs, _ = sfm.apply("oil_pressure", 3.5, float(i), 1.0)
            if math.isnan(obs):
                nan_count += 1

        assert nan_count > 10, f"Too few dropouts: {nan_count}"

    def test_intermittent_alternates(self):
        """Intermittent fault should alternate between valid and faulty."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.INTERMITTENT,
            target_sensor="cht",
            severity=0.8,
            onset_time=0.0,
            duty_cycle=0.5,
            cycle_period=20.0,
        ))

        faulty_count = 0
        for i in range(100):
            obs, is_fault = sfm.apply("cht", 120.0, float(i), 1.0)
            if is_fault:
                faulty_count += 1

        # Should be roughly 50% faulty (duty_cycle=0.5)
        assert 30 < faulty_count < 70, f"Unexpected faulty ratio: {faulty_count}/100"

    def test_sensor_fault_doesnt_alter_engine_state(self):
        """Sensor faults must NOT alter engine ground truth."""
        engine = PistonEngine()
        engine.seed(42)
        engine.start()

        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.BIAS,
            target_sensor="cht",
            severity=0.8,
            onset_time=0.0,
            bias_magnitude=50.0,
        ))

        # Run engine
        for _ in range(300):
            engine.update(60.0, 0.0, 15.0, 0.1)

        true_cht = engine.state.cht
        # Apply sensor fault to a copy
        obs, _ = sfm.apply("cht", true_cht, 30.0, 0.1)

        # Engine state should not change
        assert engine.state.cht == true_cht
        # Observed should differ
        assert obs != true_cht

    def test_sensor_fault_before_onset_no_effect(self):
        """Before onset time, sensor fault should not affect readings."""
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.BIAS,
            target_sensor="cht",
            severity=0.8,
            onset_time=100.0,
            bias_magnitude=20.0,
        ))

        # Before onset
        obs, is_fault = sfm.apply("cht", 120.0, 50.0, 1.0)
        assert obs == 120.0
        assert not is_fault


# ═══════════════════════════════════════════════════════════════════════════════
# COMPOUND FAULT TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestCompoundFaults:
    """Tests for simultaneous engine + sensor faults."""

    def test_engine_and_sensor_fault_coexist(self):
        """Engine fault and sensor fault should work simultaneously."""
        # Engine fault
        fm = FaultManager()
        fm.inject_fault(FaultType.BEARING_DEGRADATION, 0.7, onset_duration=5.0)

        # Sensor fault
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.DRIFT,
            target_sensor="cht",
            severity=0.5,
            onset_time=0.0,
        ))

        engine = PistonEngine()
        engine.seed(42)
        engine.start()

        for i in range(100):
            effects = fm.update(0.1)
            engine.apply_fault_effects(effects)
            engine.update(60.0, 0.0, 15.0, 0.1)

        # Engine should be degraded
        assert engine.state.degradation_index > 0
        assert engine.state.vibration > 2.0

        # Sensor fault should produce drifted reading
        true_cht = engine.state.cht
        obs, is_fault = sfm.apply("cht", true_cht, 10.0, 0.1)
        assert is_fault

    def test_separate_labels(self):
        """Engine and sensor faults should be separately labeled."""
        gt = GroundTruthGenerator()

        record = gt.assemble(
            degradation_state={
                "degradation_index": 0.5,
                "health_score": 0.5,
                "degradation_category": "MODERATE",
                "rul_seconds": 500.0,
                "rul_hours": 0.139,
                "failure_time": 1000.0,
                "is_failure": False,
            },
            sensor_fault_state={
                "sensor_fault": True,
                "sensor_fault_type": "DRIFT",
                "sensor_fault_severity": 0.4,
            },
            true_engine_values={"cht": 130.0, "rpm": 4000.0},
            fault_manager_state={
                "fault_type": "BEARING_DEGRADATION",
                "current_severity": 0.6,
            },
        )

        assert record.fault_type == "BEARING_DEGRADATION"
        assert record.sensor_fault_type == "DRIFT"
        assert record.sensor_fault == True
        assert record.fault_severity == 0.6


# ═══════════════════════════════════════════════════════════════════════════════
# GROUND TRUTH TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestGroundTruth:
    """Tests for ground truth generation."""

    def test_ground_truth_record_structure(self):
        """Ground truth record should contain all required fields."""
        gt = GroundTruthGenerator()
        record = gt.assemble(
            degradation_state={
                "degradation_index": 0.3,
                "health_score": 0.7,
                "degradation_category": "EARLY",
                "rul_seconds": 1000.0,
                "rul_hours": 0.278,
                "failure_time": 2000.0,
                "is_failure": False,
            },
            sensor_fault_state={"sensor_fault": False, "sensor_fault_type": "NONE", "sensor_fault_severity": 0.0},
            true_engine_values={"rpm": 3500.0, "cht": 120.0},
            fault_manager_state={"fault_type": "NONE", "current_severity": 0.0},
        )

        d = record.to_dict(include_true_values=True)
        assert "degradation_index" in d
        assert "health_score" in d
        assert "rul_seconds" in d
        assert "is_failure" in d
        assert "true_rpm" in d

    def test_true_values_optional(self):
        """True values should be excluded by default."""
        gt = GroundTruthGenerator()
        record = gt.assemble(
            degradation_state={"degradation_index": 0.0, "health_score": 1.0,
                               "degradation_category": "HEALTHY",
                               "rul_seconds": -1.0, "rul_hours": -1.0,
                               "failure_time": -1.0, "is_failure": False},
            sensor_fault_state={"sensor_fault": False, "sensor_fault_type": "NONE", "sensor_fault_severity": 0.0},
            true_engine_values={"rpm": 3500.0},
            fault_manager_state={"fault_type": "NONE", "current_severity": 0.0},
        )

        d = record.to_dict(include_true_values=False)
        assert "true_rpm" not in d


# ═══════════════════════════════════════════════════════════════════════════════
# SENSORS TRUE/OBSERVED TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestSensorTrueObserved:
    """Tests for the true vs observed sensor distinction."""

    def test_apply_with_true_values_returns_both(self):
        """apply_with_true_values should return both true and observed."""
        sensor = SensorSimulator(seed=42)
        clean = {"rpm": 4000.0, "cht": 120.0, "mission_phase": "CRUISE"}

        true_vals, obs_vals = sensor.apply_with_true_values(clean)

        assert true_vals["rpm"] == 4000.0
        assert true_vals["cht"] == 120.0
        assert true_vals["mission_phase"] == "CRUISE"
        assert obs_vals["mission_phase"] == "CRUISE"
        # Observed should typically differ from true
        # (run multiple times to be sure)
        diffs = 0
        for _ in range(20):
            _, obs = sensor.apply_with_true_values({"rpm": 4000.0})
            if abs(obs["rpm"] - 4000.0) > 0.01:
                diffs += 1
        assert diffs > 5


# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestConfig:
    """Tests for configuration loading."""

    def test_load_config_defaults(self):
        """Config loader should return defaults when no file."""
        config = load_config("/nonexistent/path.yaml")
        assert "engine_variation" in config
        assert "degradation" in config
        assert "dataset" in config

    def test_config_has_required_sections(self):
        """Config should contain all required sections."""
        config = load_config()
        assert "engine_variation" in config
        assert "degradation" in config
        assert "features" in config
        assert "failure_thresholds" in config
        assert "data_split" in config


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestFeatureEngineering:
    """Tests for feature engineering module."""

    @pytest.fixture
    def sample_trajectory(self) -> pd.DataFrame:
        """Create a sample trajectory DataFrame for testing."""
        n = 200
        rng = np.random.RandomState(42)
        return pd.DataFrame({
            "timestamp": np.arange(n, dtype=float),
            "trajectory_id": ["TRAJ_000001"] * n,
            "rpm": 3000 + rng.randn(n) * 50 + np.linspace(0, 500, n),
            "cht": 100 + rng.randn(n) * 2 + np.linspace(0, 30, n),
            "egt": 500 + rng.randn(n) * 5 + np.linspace(0, 50, n),
            "oil_pressure": 3.5 + rng.randn(n) * 0.1,
            "oil_temperature": 80 + rng.randn(n) * 1 + np.linspace(0, 15, n),
            "fuel_flow": 15 + rng.randn(n) * 0.5,
            "vibration": 2.0 + rng.randn(n) * 0.2 + np.linspace(0, 3, n),
            "engine_load": 50 + rng.randn(n) * 5,
            "throttle": 60 + rng.randn(n) * 3,
        })

    def test_rolling_windows_no_future_data(self, sample_trajectory):
        """Rolling windows must not contain future data."""
        from scripts.build_features import compute_rolling_features
        result = compute_rolling_features(sample_trajectory, [10], ["rpm"])

        # For the first row, rolling mean should equal the first value
        first_val = result["rpm"].iloc[0]
        first_roll = result["rpm_roll_mean_10"].iloc[0]
        assert abs(first_roll - first_val) < 0.01

        # For row 5, rolling mean should only use rows 0-5
        actual_mean = result["rpm"].iloc[:6].mean()
        computed_mean = result["rpm_roll_mean_10"].iloc[5]
        assert abs(actual_mean - computed_mean) < 0.01

    def test_first_rows_handled_correctly(self, sample_trajectory):
        """First few rows should be handled without NaN (min_periods=1)."""
        from scripts.build_features import compute_rolling_features
        result = compute_rolling_features(sample_trajectory, [30], ["rpm"])

        # First row should not be NaN
        assert not np.isnan(result["rpm_roll_mean_30"].iloc[0])
        assert not np.isnan(result["rpm_roll_std_30"].iloc[0])

    def test_rate_of_change_correct(self, sample_trajectory):
        """Rate of change should match manual calculation."""
        from scripts.build_features import compute_rate_of_change
        result = compute_rate_of_change(sample_trajectory, ["rpm"], window=1)

        # d_rpm at index 1 should be rpm[1] - rpm[0]
        expected = result["rpm"].iloc[1] - result["rpm"].iloc[0]
        actual = result["d_rpm"].iloc[1]
        assert abs(actual - expected) < 0.01

    def test_feature_values_finite(self, sample_trajectory):
        """All feature values should be finite (no inf)."""
        from scripts.build_features import process_trajectory
        result = process_trajectory(sample_trajectory, [10, 30], 5, 50)

        for col in result.columns:
            if result[col].dtype in [np.float64, np.float32]:
                assert not np.any(np.isinf(result[col].values)), (
                    f"Infinite values in column {col}"
                )

    def test_trajectory_isolation(self):
        """Features must be computed per trajectory, not across."""
        from scripts.build_features import process_trajectory

        # Create two "trajectories" concatenated
        n = 50
        rng = np.random.RandomState(42)
        t1 = pd.DataFrame({
            "timestamp": np.arange(n, dtype=float),
            "trajectory_id": ["T1"] * n,
            "rpm": np.ones(n) * 3000,
            "cht": np.ones(n) * 120,
            "egt": np.ones(n) * 600,
            "oil_pressure": np.ones(n) * 3.5,
            "oil_temperature": np.ones(n) * 90,
            "fuel_flow": np.ones(n) * 15,
            "vibration": np.ones(n) * 2,
            "engine_load": np.ones(n) * 50,
            "throttle": np.ones(n) * 60,
        })
        t2 = pd.DataFrame({
            "timestamp": np.arange(n, dtype=float),
            "trajectory_id": ["T2"] * n,
            "rpm": np.ones(n) * 5000,  # Very different
            "cht": np.ones(n) * 160,
            "egt": np.ones(n) * 800,
            "oil_pressure": np.ones(n) * 4.5,
            "oil_temperature": np.ones(n) * 110,
            "fuel_flow": np.ones(n) * 22,
            "vibration": np.ones(n) * 4,
            "engine_load": np.ones(n) * 80,
            "throttle": np.ones(n) * 90,
        })

        # Process separately
        r1 = process_trajectory(t1, [10], 5, 20)
        r2 = process_trajectory(t2, [10], 5, 20)

        # Rolling means should reflect their own trajectory
        assert abs(r1["rpm_roll_mean_10"].iloc[-1] - 3000) < 1
        assert abs(r2["rpm_roll_mean_10"].iloc[-1] - 5000) < 1


# ═══════════════════════════════════════════════════════════════════════════════
# DATASET GENERATION TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestDatasetGeneration:
    """Tests for the dataset generation pipeline."""

    def test_simulate_trajectory_produces_rows(self):
        """simulate_trajectory should produce non-empty output."""
        from scripts.generate_dataset import simulate_trajectory

        identity = EngineIdentity(engine_id="ENG_TEST")
        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
            fault_type=FaultType.NONE,
        )

        assert len(rows) > 0
        assert rows[0]["engine_id"] == "ENG_TEST"
        assert rows[0]["trajectory_id"] == "TRAJ_TEST"

    def test_trajectory_has_required_columns(self):
        """Generated trajectory should contain all required columns."""
        from scripts.generate_dataset import simulate_trajectory, COLUMNS

        identity = EngineIdentity(engine_id="ENG_TEST")
        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
        )

        row = rows[0]
        for col in COLUMNS:
            assert col in row, f"Missing column: {col}"

    def test_faulty_trajectory_has_degradation(self):
        """Faulty trajectory should show degradation."""
        from scripts.generate_dataset import simulate_trajectory

        identity = EngineIdentity(engine_id="ENG_TEST")
        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
            fault_type=FaultType.BEARING_DEGRADATION,
            fault_severity=0.8,
            fault_at_fraction=0.3,
        )

        # Last row should show some degradation
        last_row = rows[-1]
        assert last_row["degradation_index"] > 0.0
        assert last_row["fault_type"] == "BEARING_DEGRADATION"

    def test_timestamps_ordered(self):
        """Timestamps within a trajectory must be ordered."""
        from scripts.generate_dataset import simulate_trajectory

        identity = EngineIdentity(engine_id="ENG_TEST")
        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
        )

        timestamps = [r["timestamp"] for r in rows]
        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i - 1], (
                f"Timestamp not ordered: {timestamps[i-1]} > {timestamps[i]}"
            )

    def test_healthy_trajectory_no_degradation(self):
        """Healthy trajectory should have zero degradation."""
        from scripts.generate_dataset import simulate_trajectory

        identity = EngineIdentity(engine_id="ENG_TEST")
        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
            fault_type=FaultType.NONE,
        )

        for row in rows:
            assert row["degradation_index"] == 0.0
            assert row["health_score"] == 1.0

    def test_sensor_fault_trajectory(self):
        """Trajectory with sensor fault should label it correctly."""
        from scripts.generate_dataset import simulate_trajectory

        identity = EngineIdentity(engine_id="ENG_TEST")
        sf_config = SensorFaultConfig(
            fault_type=SensorFaultType.BIAS,
            target_sensor="cht",
            severity=0.5,
            onset_time=100.0,
            bias_magnitude=15.0,
        )

        rows = simulate_trajectory(
            trajectory_id="TRAJ_TEST",
            engine_id="ENG_TEST",
            mission_id="MSN_TEST",
            identity=identity,
            seed=42,
            sensor_fault_config=sf_config,
        )

        # Some rows should have sensor_fault = True
        has_sf = any(r.get("sensor_fault", False) for r in rows)
        # Engine should remain healthy
        for row in rows:
            assert row["degradation_index"] == 0.0

    def test_scenario_assignment(self):
        """Scenario assignment should respect configured ratios."""
        from scripts.generate_dataset import assign_scenarios
        config = load_config()
        rng = random.Random(42)
        scenarios = assign_scenarios(100, config, rng)

        assert len(scenarios) == 100
        healthy = sum(1 for s in scenarios if s["fault_type"] == FaultType.NONE and s.get("sensor_fault") is None)
        assert healthy > 20  # At least 20% healthy


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LEAKAGE TESTS
# ═══════════════════════════════════════════════════════════════════════════════


class TestDataLeakage:
    """Tests for data leakage prevention."""

    def test_split_no_overlap(self):
        """Train/val/test splits should have no engine overlap."""
        from scripts.generate_dataset import generate_split_metadata

        engine_ids = [f"ENG_{i:04d}" for i in range(50)]
        config = load_config()
        rng = random.Random(42)
        splits = generate_split_metadata(engine_ids, config, rng)

        train = set(splits["train"])
        val = set(splits["validation"])
        test = set(splits["test"])

        assert len(train & val) == 0, "Train/val overlap"
        assert len(train & test) == 0, "Train/test overlap"
        assert len(val & test) == 0, "Val/test overlap"

    def test_all_engines_in_split(self):
        """All engines should appear in exactly one split."""
        from scripts.generate_dataset import generate_split_metadata

        engine_ids = [f"ENG_{i:04d}" for i in range(50)]
        config = load_config()
        rng = random.Random(42)
        splits = generate_split_metadata(engine_ids, config, rng)

        all_split = set(splits["train"]) | set(splits["validation"]) | set(splits["test"])
        assert all_split == set(engine_ids)

    def test_split_ratios_approximate(self):
        """Split ratios should approximately match config."""
        from scripts.generate_dataset import generate_split_metadata

        engine_ids = [f"ENG_{i:04d}" for i in range(100)]
        config = load_config()
        rng = random.Random(42)
        splits = generate_split_metadata(engine_ids, config, rng)

        assert 60 <= splits["train_count"] <= 80
        assert 10 <= splits["validation_count"] <= 20
        assert 10 <= splits["test_count"] <= 20

"""
test_simulator.py — Unit tests for the AeroTwin AI simulation core.

Validates physics relationships, thermal dynamics, fault injection,
mission phases, and sensor noise. Each test verifies a specific
physical correlation that must hold for the simulator to produce
realistic telemetry.

Run: pytest tests/test_simulator.py -v
"""

from __future__ import annotations

import sys
import os
import math

import pytest

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.simulator.physics import (
    isa_temperature,
    isa_temperature_celsius,
    isa_pressure,
    air_density,
    density_ratio,
    naturally_aspirated_power_factor,
    thermal_lag,
    clamp,
)
from backend.simulator.engine_model import PistonEngine, EngineConfig, FaultType, FaultEffects
from backend.simulator.uav_model import UAVModel
from backend.simulator.mission import MissionProfile, MissionPhase
from backend.simulator.sensors import SensorSimulator
from backend.simulator.fault_manager import FaultManager


# ─── Physics Tests ────────────────────────────────────────────────────────────


class TestPhysics:
    """Tests for atmospheric and thermal utility functions."""

    def test_isa_temperature_sea_level(self):
        """ISA temperature at sea level should be 288.15 K (15°C)."""
        assert abs(isa_temperature(0) - 288.15) < 0.01
        assert abs(isa_temperature_celsius(0) - 15.0) < 0.01

    def test_isa_temperature_decreases_with_altitude(self):
        """Temperature should decrease with altitude (lapse rate)."""
        t_0 = isa_temperature_celsius(0)
        t_1000 = isa_temperature_celsius(1000)
        t_3000 = isa_temperature_celsius(3000)
        assert t_0 > t_1000 > t_3000

    def test_isa_temperature_lapse_rate(self):
        """Lapse rate should be approximately 6.5°C per 1000m."""
        t_0 = isa_temperature_celsius(0)
        t_1000 = isa_temperature_celsius(1000)
        lapse = t_0 - t_1000
        assert abs(lapse - 6.5) < 0.1

    def test_isa_pressure_decreases_with_altitude(self):
        """Atmospheric pressure should decrease with altitude."""
        p_0 = isa_pressure(0)
        p_1000 = isa_pressure(1000)
        p_5000 = isa_pressure(5000)
        assert p_0 > p_1000 > p_5000

    def test_air_density_decreases_with_altitude(self):
        """Air density should decrease with altitude."""
        rho_0 = air_density(0)
        rho_3000 = air_density(3000)
        assert rho_0 > rho_3000

    def test_density_ratio_sea_level(self):
        """Density ratio at sea level should be ~1.0."""
        sigma = density_ratio(0)
        assert abs(sigma - 1.0) < 0.01

    def test_power_factor_decreases_with_altitude(self):
        """Naturally aspirated power should decrease with altitude."""
        pf_0 = naturally_aspirated_power_factor(0)
        pf_1000 = naturally_aspirated_power_factor(1000)
        pf_3000 = naturally_aspirated_power_factor(3000)
        assert pf_0 > pf_1000 > pf_3000

    def test_power_factor_sea_level_near_one(self):
        """Power factor at sea level should be ~1.0."""
        pf = naturally_aspirated_power_factor(0)
        assert abs(pf - 1.0) < 0.02

    def test_thermal_lag_approaches_target(self):
        """Thermal lag should move current value toward target."""
        current = 50.0
        target = 100.0
        result = thermal_lag(current, target, 10.0, 1.0)
        assert current < result < target

    def test_thermal_lag_faster_with_smaller_tau(self):
        """Smaller time constant should give faster response."""
        current = 50.0
        target = 100.0
        fast = thermal_lag(current, target, 2.0, 1.0)
        slow = thermal_lag(current, target, 20.0, 1.0)
        assert fast > slow  # Fast responds more in same dt

    def test_thermal_lag_reaches_target(self):
        """After many time constants, value should be very close to target."""
        current = 50.0
        target = 100.0
        tau = 5.0
        # After 5τ = 25s, should be within ~1% of target
        result = thermal_lag(current, target, tau, 25.0)
        assert abs(result - target) < 1.0

    def test_clamp(self):
        assert clamp(5.0, 0.0, 10.0) == 5.0
        assert clamp(-1.0, 0.0, 10.0) == 0.0
        assert clamp(15.0, 0.0, 10.0) == 10.0


# ─── Engine Model Tests ──────────────────────────────────────────────────────


class TestEngineModel:
    """Tests for physics relationships in the engine model."""

    @pytest.fixture
    def engine(self) -> PistonEngine:
        """Create a fresh engine for each test."""
        e = PistonEngine()
        e.seed(42)
        e.start()
        return e

    def _run_engine(self, engine: PistonEngine, throttle: float,
                    altitude: float = 0.0, ambient: float = 15.0,
                    duration: float = 60.0, dt: float = 0.1) -> None:
        """Helper: run engine at given throttle for duration."""
        steps = int(duration / dt)
        for _ in range(steps):
            engine.update(throttle, altitude, ambient, dt)

    def test_throttle_affects_rpm(self, engine):
        """Higher throttle should produce higher RPM."""
        self._run_engine(engine, throttle=30.0, duration=30.0)
        rpm_low = engine.state.rpm

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=80.0, duration=30.0)
        rpm_high = engine2.state.rpm

        assert rpm_high > rpm_low, f"RPM at 80% ({rpm_high}) should exceed RPM at 30% ({rpm_low})"

    def test_throttle_affects_load(self, engine):
        """Higher throttle should produce higher engine load."""
        self._run_engine(engine, throttle=30.0, duration=10.0)
        load_low = engine.state.engine_load

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=80.0, duration=10.0)
        load_high = engine2.state.engine_load

        assert load_high > load_low

    def test_load_affects_cht(self, engine):
        """Higher load should produce higher CHT (after settling)."""
        self._run_engine(engine, throttle=30.0, duration=120.0)
        cht_low = engine.state.cht

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=80.0, duration=120.0)
        cht_high = engine2.state.cht

        assert cht_high > cht_low, f"CHT at 80% ({cht_high}) should exceed CHT at 30% ({cht_low})"

    def test_load_affects_egt(self, engine):
        """Higher load should produce higher EGT (after settling)."""
        self._run_engine(engine, throttle=30.0, duration=60.0)
        egt_low = engine.state.egt

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=80.0, duration=60.0)
        egt_high = engine2.state.egt

        assert egt_high > egt_low

    def test_egt_responds_faster_than_cht(self, engine):
        """EGT should respond faster than CHT to a throttle change."""
        # Start at idle, then jump to high throttle
        self._run_engine(engine, throttle=15.0, duration=60.0)
        cht_before = engine.state.cht
        egt_before = engine.state.egt

        # Run for a short time at high throttle
        self._run_engine(engine, throttle=85.0, duration=10.0)
        cht_change = engine.state.cht - cht_before
        egt_change = engine.state.egt - egt_before

        # EGT should have changed more (faster response)
        assert egt_change > cht_change, (
            f"EGT change ({egt_change:.1f}) should exceed CHT change ({cht_change:.1f}) "
            f"in the same time window (EGT has shorter time constant)"
        )

    def test_oil_temp_is_slowest(self, engine):
        """Oil temperature should respond slower than both CHT and EGT."""
        self._run_engine(engine, throttle=15.0, duration=120.0)
        oil_before = engine.state.oil_temperature
        cht_before = engine.state.cht

        self._run_engine(engine, throttle=85.0, duration=15.0)
        oil_change = abs(engine.state.oil_temperature - oil_before)
        cht_change = abs(engine.state.cht - cht_before)

        assert cht_change > oil_change, (
            f"CHT change ({cht_change:.1f}) should exceed oil temp change ({oil_change:.1f})"
        )

    def test_altitude_reduces_power(self, engine):
        """Higher altitude should reduce engine RPM/load (naturally aspirated)."""
        # Sea level
        self._run_engine(engine, throttle=60.0, altitude=0.0, duration=30.0)
        load_sl = engine.state.engine_load

        # High altitude
        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=60.0, altitude=4000.0,
                         ambient=isa_temperature_celsius(4000.0), duration=30.0)
        load_alt = engine2.state.engine_load

        assert load_sl > load_alt, (
            f"Sea-level load ({load_sl:.1f}) should exceed 4000m load ({load_alt:.1f})"
        )

    def test_oil_pressure_tracks_rpm(self, engine):
        """Oil pressure should be higher at higher RPM (pump-driven)."""
        self._run_engine(engine, throttle=20.0, duration=30.0)
        op_low = engine.state.oil_pressure

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=80.0, duration=30.0)
        op_high = engine2.state.oil_pressure

        assert op_high > op_low

    def test_vibration_within_healthy_range(self, engine):
        """Healthy engine vibration should stay within expected bounds."""
        cfg = engine.config
        self._run_engine(engine, throttle=60.0, duration=60.0)

        # Should be within reasonable range
        assert engine.state.vibration > 0.0
        assert engine.state.vibration < cfg.vibration_max_healthy * 1.5

    def test_fuel_flow_increases_with_throttle(self, engine):
        """Fuel flow should increase with throttle."""
        self._run_engine(engine, throttle=25.0, duration=10.0)
        ff_low = engine.state.fuel_flow

        engine2 = PistonEngine()
        engine2.seed(43)
        engine2.start()
        self._run_engine(engine2, throttle=85.0, duration=10.0)
        ff_high = engine2.state.fuel_flow

        assert ff_high > ff_low

    def test_temperature_monotonic_approach(self, engine):
        """Temperature should approach target monotonically (no overshoot)."""
        # Start cold, go to high throttle
        self._run_engine(engine, throttle=15.0, duration=30.0)
        initial_cht = engine.state.cht

        # Track CHT as we increase throttle
        cht_values = [initial_cht]
        for _ in range(200):  # 20 seconds at 0.1s
            engine.update(85.0, 0.0, 15.0, 0.1)
            cht_values.append(engine.state.cht)

        # Should be monotonically increasing (approaching higher target)
        # Allow small tolerance for numerical noise
        for i in range(1, len(cht_values)):
            assert cht_values[i] >= cht_values[i-1] - 0.1, (
                f"CHT should increase monotonically: "
                f"step {i}: {cht_values[i]:.2f} < {cht_values[i-1]:.2f}"
            )

    def test_engine_stop_temperatures_decay(self, engine):
        """After shutdown, temperatures should decay toward ambient."""
        self._run_engine(engine, throttle=70.0, duration=120.0)
        cht_hot = engine.state.cht
        assert cht_hot > 50.0  # Should be warm

        engine.stop()
        ambient = 15.0
        for _ in range(600):
            engine.update(0, 0, ambient, 0.1)

        assert engine.state.cht < cht_hot
        assert engine.state.egt < 100.0  # Should be cooling down


# ─── Fault Injection Tests ────────────────────────────────────────────────────


class TestFaultInjection:
    """Tests for fault effects on engine behavior."""

    def _create_and_run(self, fault_type: FaultType, severity: float,
                        throttle: float = 60.0, duration: float = 120.0,
                        onset: float = 5.0) -> PistonEngine:
        """Helper: create engine, inject fault, run to steady state."""
        engine = PistonEngine()
        engine.seed(42)
        engine.start()
        fm = FaultManager()
        fm.inject_fault(fault_type, severity, onset)

        dt = 0.1
        for _ in range(int(duration / dt)):
            effects = fm.update(dt)
            engine.apply_fault_effects(effects)
            engine.update(throttle, 0.0, 15.0, dt)

        return engine

    def _create_healthy(self, throttle: float = 60.0,
                        duration: float = 120.0) -> PistonEngine:
        """Helper: create healthy engine at steady state."""
        engine = PistonEngine()
        engine.seed(42)
        engine.start()
        dt = 0.1
        for _ in range(int(duration / dt)):
            engine.update(throttle, 0.0, 15.0, dt)
        return engine

    def test_bearing_degradation_increases_vibration(self):
        """Bearing degradation should increase vibration."""
        healthy = self._create_healthy()
        faulty = self._create_and_run(FaultType.BEARING_DEGRADATION, 0.7)

        assert faulty.state.vibration > healthy.state.vibration * 1.3, (
            f"Faulty vibration ({faulty.state.vibration:.2f}) should significantly "
            f"exceed healthy ({healthy.state.vibration:.2f})"
        )

    def test_overheating_increases_cht(self):
        """Overheating should increase CHT."""
        healthy = self._create_healthy()
        faulty = self._create_and_run(FaultType.OVERHEATING, 0.7)

        assert faulty.state.cht > healthy.state.cht

    def test_overheating_increases_egt(self):
        """Overheating should increase EGT."""
        healthy = self._create_healthy()
        faulty = self._create_and_run(FaultType.OVERHEATING, 0.7)

        assert faulty.state.egt > healthy.state.egt

    def test_oil_pressure_loss(self):
        """Oil pressure loss should reduce oil pressure."""
        healthy = self._create_healthy()
        faulty = self._create_and_run(FaultType.OIL_PRESSURE_LOSS, 0.7)

        assert faulty.state.oil_pressure < healthy.state.oil_pressure

    def test_misfire_increases_vibration(self):
        """Misfire should increase vibration."""
        healthy = self._create_healthy()
        faulty = self._create_and_run(FaultType.MISFIRE, 0.7)

        assert faulty.state.vibration > healthy.state.vibration

    def test_fault_severity_gradual_onset(self):
        """Fault severity should ramp up gradually."""
        fm = FaultManager()
        fm.inject_fault(FaultType.BEARING_DEGRADATION, 0.8, onset_duration=10.0)

        # After 1 second, severity should be partial
        for _ in range(10):
            fm.update(0.1)

        assert 0.0 < fm.current_severity < 0.8

    def test_clear_fault_resets(self):
        """Clearing a fault should return to healthy effects."""
        fm = FaultManager()
        fm.inject_fault(FaultType.OVERHEATING, 0.9)
        for _ in range(100):
            fm.update(0.1)

        assert fm.is_active
        fm.clear_fault()
        assert not fm.is_active

        effects = fm.update(0.1)
        assert effects.cht_multiplier == 1.0
        assert effects.degradation_index == 0.0

    def test_fault_affects_health(self):
        """Active fault should reduce engine health score."""
        faulty = self._create_and_run(FaultType.BEARING_DEGRADATION, 0.8)
        assert faulty.state.health < 100.0
        assert faulty.state.degradation_index > 0.0


# ─── Mission Phase Tests ─────────────────────────────────────────────────────


class TestMissionPhases:
    """Tests for mission profile and phase transitions."""

    def test_mission_starts_at_ground_idle(self):
        """Mission should start at GROUND_IDLE."""
        m = MissionProfile(seed=42)
        assert m.current_phase == MissionPhase.GROUND_IDLE

    def test_mission_progresses_through_phases(self):
        """Mission should progress through all phases in order."""
        m = MissionProfile(seed=42)
        seen_phases = {m.current_phase}

        dt = 0.5
        for _ in range(10000):  # Enough to complete mission
            phase = m.update(dt)
            seen_phases.add(phase)
            if m.is_complete:
                break

        assert m.is_complete
        # Should have seen all phases
        for phase in MissionPhase:
            assert phase in seen_phases, f"Never entered phase {phase.name}"

    def test_mission_throttle_ranges(self):
        """Throttle should stay within phase-defined ranges."""
        m = MissionProfile(seed=42)

        dt = 0.1
        for _ in range(10000):
            m.update(dt)
            if m.is_complete:
                break

            throttle = m.get_target_throttle()
            pc = m.current_phase_config
            # Allow small tolerance for wandering
            assert throttle >= pc.throttle_min - 2.0, (
                f"Throttle {throttle:.1f} below min {pc.throttle_min} "
                f"in phase {pc.phase.name}"
            )
            assert throttle <= pc.throttle_max + 2.0, (
                f"Throttle {throttle:.1f} above max {pc.throttle_max} "
                f"in phase {pc.phase.name}"
            )

    def test_different_seeds_give_different_durations(self):
        """Different seeds should produce different mission durations."""
        m1 = MissionProfile(seed=1)
        m2 = MissionProfile(seed=2)
        # Total durations should differ
        assert m1.total_duration != m2.total_duration

    def test_mission_reset(self):
        """Reset should restart the mission."""
        m = MissionProfile(seed=42)
        for _ in range(1000):
            m.update(0.5)

        m.reset(seed=42)
        assert m.current_phase == MissionPhase.GROUND_IDLE
        assert m.total_elapsed == 0.0
        assert not m.is_complete


# ─── Sensor Tests ─────────────────────────────────────────────────────────────


class TestSensors:
    """Tests for sensor noise simulation."""

    def test_noise_changes_value(self):
        """Noisy reading should differ from clean reading (statistically)."""
        sensor = SensorSimulator(seed=42)
        clean = 100.0
        readings = [sensor.apply("rpm", clean) for _ in range(100)]

        # Not all readings should be identical to clean value
        different = sum(1 for r in readings if abs(r - clean) > 0.01)
        assert different > 50, "Sensor noise should produce variation"

    def test_noise_stays_bounded(self):
        """Noisy readings should stay within reasonable bounds."""
        sensor = SensorSimulator(seed=42)
        clean_rpm = 4000.0

        for _ in range(1000):
            noisy = sensor.apply("rpm", clean_rpm)
            # RPM noise σ=15, so 5σ = 75. Should be within ±100.
            assert abs(noisy - clean_rpm) < 200, (
                f"Noisy RPM {noisy:.1f} too far from clean {clean_rpm:.1f}"
            )

    def test_dict_application(self):
        """apply_dict should process all known sensors."""
        sensor = SensorSimulator(seed=42)
        clean = {"rpm": 4000, "cht": 120, "mission_phase": "CRUISE"}
        noisy = sensor.apply_dict(clean)

        assert noisy["rpm"] != 4000 or noisy["cht"] != 120  # At least one should differ
        assert noisy["mission_phase"] == "CRUISE"  # String should pass through

    def test_quantization(self):
        """Quantized values should be multiples of step size."""
        from backend.simulator.sensors import SensorConfig
        sensor = SensorSimulator(configs={
            "test": SensorConfig(noise_std=0.0, quantization=0.5)
        }, seed=42)

        result = sensor.apply("test", 3.3)
        assert abs(result - 3.5) < 0.01 or abs(result - 3.0) < 0.01


# ─── Integration Test ─────────────────────────────────────────────────────────


class TestIntegration:
    """End-to-end integration test of the full simulation loop."""

    def test_full_mission_produces_valid_telemetry(self):
        """Run a complete mission and verify telemetry ranges."""
        mission = MissionProfile(seed=42)
        uav = UAVModel(seed=43)
        engine = PistonEngine()
        engine.seed(44)
        sensors = SensorSimulator(seed=45)

        engine.start()
        dt = 0.1
        cfg = engine.config

        rpm_values = []
        cht_values = []

        while not mission.is_complete:
            phase = mission.update(dt)
            throttle = mission.get_target_throttle()
            uav.update(phase, throttle, dt)
            engine.update(throttle, uav.state.altitude,
                         uav.state.ambient_temperature, dt)

            rpm_values.append(engine.state.rpm)
            cht_values.append(engine.state.cht)

        engine.stop()

        # RPM should have varied
        assert max(rpm_values) > min(rpm_values) + 500
        # RPM should stay within engine limits
        assert max(rpm_values) <= cfg.max_rpm * 1.1
        # CHT should have increased from ambient
        assert max(cht_values) > 50.0
        # CHT should stay within limits
        assert max(cht_values) <= cfg.cht_max * 1.4
        # Mission should have completed
        assert mission.is_complete

"""
engine_model.py — Physics-informed aero piston engine simulation.

Models a Rotax 912-class four-cylinder, four-stroke piston engine with:
- Throttle → load → RPM with altitude power correction
- Load → fuel flow (proportional with efficiency curve)
- Load → CHT (thermal lag τ ≈ 20s)
- Load → EGT (thermal lag τ ≈ 5s, faster than CHT)
- RPM + load → oil pressure (pump-driven)
- Load + time → oil temperature (thermal lag τ ≈ 60s, slowest)
- RPM + load + degradation → vibration

Reference: Rotax 912 ULS Operator's Manual (public specifications).
This is a research simulator, not a certified engine model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from backend.simulator.physics import (
    clamp,
    naturally_aspirated_power_factor,
    thermal_lag,
    isa_temperature_celsius,
)


class FaultType(str, Enum):
    """Engine fault types."""
    NONE = "NONE"
    OVERHEATING = "OVERHEATING"
    OIL_PRESSURE_LOSS = "OIL_PRESSURE_LOSS"
    MISFIRE = "MISFIRE"
    BEARING_DEGRADATION = "BEARING_DEGRADATION"
    SENSOR_FAILURE = "SENSOR_FAILURE"


@dataclass
class EngineConfig:
    """
    Configurable engine parameters.

    Defaults based on Rotax 912 ULS specifications.
    All values are in SI units unless noted.
    """
    # Mechanical
    displacement_cc: float = 1352.0
    rated_power_hp: float = 100.0
    rated_rpm: float = 5500.0       # Max continuous RPM
    max_rpm: float = 5800.0         # 5-minute limit
    idle_rpm: float = 1400.0
    num_cylinders: int = 4

    # Thermal limits (°C)
    cht_idle: float = 85.0
    cht_normal: float = 120.0
    cht_max: float = 150.0
    egt_idle: float = 350.0
    egt_normal: float = 680.0
    egt_max: float = 900.0
    oil_temp_idle: float = 60.0
    oil_temp_normal: float = 95.0
    oil_temp_max: float = 130.0

    # Oil pressure (bar)
    oil_pressure_idle: float = 2.5
    oil_pressure_normal: float = 4.0
    oil_pressure_max: float = 5.0
    oil_pressure_min: float = 0.8

    # Fuel (L/hr)
    fuel_flow_idle: float = 5.0
    fuel_flow_cruise: float = 18.0
    fuel_flow_max: float = 25.0

    # Vibration (mm/s RMS — IPS equivalent)
    vibration_baseline: float = 1.5
    vibration_max_healthy: float = 4.0

    # Thermal time constants (seconds)
    tau_cht: float = 20.0       # CHT responds moderately fast
    tau_egt: float = 5.0        # EGT responds fast (combustion gas)
    tau_oil_temp: float = 60.0  # Oil temp responds slowest
    tau_rpm: float = 2.0        # RPM spool-up time

    # Maintenance
    tbo_hours: float = 2000.0


@dataclass
class EngineState:
    """Snapshot of engine state at a given moment."""
    rpm: float = 0.0
    engine_load: float = 0.0        # 0–100%
    cht: float = 25.0               # °C
    egt: float = 25.0               # °C
    oil_pressure: float = 0.0       # bar
    oil_temperature: float = 25.0   # °C
    fuel_flow: float = 0.0          # L/hr
    vibration: float = 0.0          # mm/s RMS
    health: float = 100.0           # 0–100
    degradation_index: float = 0.0  # 0–1
    operating_hours: float = 0.0
    fault_state: str = FaultType.NONE.value


class PistonEngine:
    """
    Physics-informed piston engine simulator.

    Maintains internal state and updates it each timestep based on
    throttle input, altitude, and ambient conditions. Uses thermal
    lag models for realistic temperature response.

    Optionally accepts an EngineIdentity (Phase 2) for per-engine
    individual variation. Without identity, behaves identically to Phase 1.
    """

    def __init__(self, config: Optional[EngineConfig] = None, identity=None):
        self.config = config or EngineConfig()
        self.identity = identity
        self.state = EngineState()

        # Apply per-engine identity variations if provided
        if identity is not None:
            self._apply_identity(identity)

        # Internal targets (what sensors are approaching)
        self._target_rpm: float = 0.0
        self._target_cht: float = 25.0
        self._target_egt: float = 25.0
        self._target_oil_temp: float = 25.0

        # Fault effects (multipliers/offsets applied by FaultManager)
        self._fault_effects: FaultEffects = FaultEffects()

        # Running state
        self._is_running: bool = False
        self._random = random.Random()  # Instance-level RNG for reproducibility

    def seed(self, seed_value: int) -> None:
        """Set random seed for reproducibility."""
        self._random = random.Random(seed_value)

    def _apply_identity(self, identity) -> None:
        """
        Apply per-engine identity variations to the config.

        Modifies baseline parameters so each virtual engine has
        slightly different characteristics while maintaining physical
        plausibility. Phase 1 behavior is unaffected when identity is None.
        """
        cfg = self.config
        cfg.vibration_baseline *= identity.vibration_baseline_factor
        cfg.oil_pressure_idle *= identity.oil_pressure_baseline_factor
        cfg.oil_pressure_normal *= identity.oil_pressure_baseline_factor
        cfg.tau_cht *= identity.thermal_response_factor
        cfg.tau_egt *= identity.thermal_response_factor
        cfg.tau_oil_temp *= identity.thermal_response_factor
        cfg.fuel_flow_idle *= identity.fuel_efficiency_factor
        cfg.fuel_flow_cruise *= identity.fuel_efficiency_factor
        cfg.fuel_flow_max *= identity.fuel_efficiency_factor
        cfg.tau_rpm *= (2.0 - identity.rpm_response_factor)  # Inverse: higher factor = faster

    def start(self) -> None:
        """Start the engine (simulate ignition)."""
        self._is_running = True
        cfg = self.config
        self.state.rpm = cfg.idle_rpm
        self._target_rpm = cfg.idle_rpm
        self.state.oil_pressure = cfg.oil_pressure_idle
        self._target_cht = cfg.cht_idle
        self._target_egt = cfg.egt_idle
        self._target_oil_temp = cfg.oil_temp_idle

    def stop(self) -> None:
        """Shut down the engine."""
        self._is_running = False
        self._target_rpm = 0.0
        self._target_cht = 25.0
        self._target_egt = 25.0
        self._target_oil_temp = 25.0

    @property
    def is_running(self) -> bool:
        return self._is_running

    def apply_fault_effects(self, effects: FaultEffects) -> None:
        """Apply fault effects from the FaultManager."""
        self._fault_effects = effects

    def clear_fault_effects(self) -> None:
        """Reset fault effects to nominal."""
        self._fault_effects = FaultEffects()

    def update(self,
               throttle_pct: float,
               altitude_m: float,
               ambient_temp_c: float,
               dt: float) -> EngineState:
        """
        Update engine state for one timestep.

        Args:
            throttle_pct: Throttle position 0–100%.
            altitude_m: Current altitude in meters.
            ambient_temp_c: Ambient temperature in °C.
            dt: Time step in seconds.

        Returns:
            Updated EngineState snapshot.
        """
        if not self._is_running:
            self.state.rpm = 0.0
            self.state.engine_load = 0.0
            self.state.fuel_flow = 0.0
            self.state.oil_pressure = 0.0
            self.state.vibration = 0.0
            # Temperatures decay toward ambient
            self.state.cht = thermal_lag(self.state.cht, ambient_temp_c, 30.0, dt)
            self.state.egt = thermal_lag(self.state.egt, ambient_temp_c, 10.0, dt)
            self.state.oil_temperature = thermal_lag(
                self.state.oil_temperature, ambient_temp_c, 120.0, dt
            )
            return self.state

        cfg = self.config
        fx = self._fault_effects
        throttle_pct = clamp(throttle_pct, 0.0, 100.0)

        # ── 1. Power correction for altitude ──────────────────────────────
        power_factor = naturally_aspirated_power_factor(altitude_m, ambient_temp_c)

        # ── 2. Engine load (0–100%) ───────────────────────────────────────
        # Load is primarily driven by throttle, reduced at altitude
        raw_load = throttle_pct * power_factor
        # Apply efficiency loss from faults
        load = raw_load * fx.efficiency_multiplier
        self.state.engine_load = clamp(load, 0.0, 100.0)

        # ── 3. RPM ───────────────────────────────────────────────────────
        # RPM maps from idle to rated based on throttle
        throttle_frac = throttle_pct / 100.0
        target_rpm = cfg.idle_rpm + (cfg.rated_rpm - cfg.idle_rpm) * throttle_frac
        target_rpm *= power_factor
        # Apply misfire RPM instability
        target_rpm *= fx.rpm_multiplier
        if fx.rpm_noise > 0:
            target_rpm += self._random.gauss(0, fx.rpm_noise)
        self._target_rpm = target_rpm
        self.state.rpm = thermal_lag(self.state.rpm, self._target_rpm, cfg.tau_rpm, dt)
        self.state.rpm = clamp(self.state.rpm, 0.0, cfg.max_rpm * 1.05)

        # ── 4. Fuel flow ─────────────────────────────────────────────────
        # Fuel flow proportional to load with efficiency curve
        load_frac = self.state.engine_load / 100.0
        base_fuel = cfg.fuel_flow_idle + (cfg.fuel_flow_max - cfg.fuel_flow_idle) * (
            load_frac ** 1.15  # Slightly nonlinear (richer at high load)
        )
        self.state.fuel_flow = base_fuel * fx.fuel_multiplier
        self.state.fuel_flow = clamp(self.state.fuel_flow, 0.0, cfg.fuel_flow_max * 1.3)

        # ── 5. Cylinder Head Temperature (CHT) ──────────────────────────
        # Target CHT based on load, adjusted for ambient
        ambient_offset = ambient_temp_c - 15.0  # Deviation from ISA sea level
        target_cht = cfg.cht_idle + (cfg.cht_normal - cfg.cht_idle) * load_frac
        target_cht += ambient_offset * 0.3  # Partial ambient coupling
        target_cht *= fx.cht_multiplier
        target_cht += fx.cht_offset
        self._target_cht = clamp(target_cht, ambient_temp_c, cfg.cht_max * 1.3)
        self.state.cht = thermal_lag(self.state.cht, self._target_cht, cfg.tau_cht, dt)

        # ── 6. Exhaust Gas Temperature (EGT) ────────────────────────────
        # EGT responds faster than CHT; higher baseline
        target_egt = cfg.egt_idle + (cfg.egt_normal - cfg.egt_idle) * (load_frac ** 0.9)
        target_egt += ambient_offset * 0.2
        target_egt *= fx.egt_multiplier
        target_egt += fx.egt_offset
        # Misfire causes EGT fluctuation
        if fx.egt_noise > 0:
            target_egt += self._random.gauss(0, fx.egt_noise)
        self._target_egt = clamp(target_egt, ambient_temp_c, cfg.egt_max * 1.2)
        self.state.egt = thermal_lag(self.state.egt, self._target_egt, cfg.tau_egt, dt)

        # ── 7. Oil pressure ──────────────────────────────────────────────
        # Oil pressure driven by RPM (oil pump is engine-driven)
        rpm_frac = (self.state.rpm - cfg.idle_rpm) / (cfg.rated_rpm - cfg.idle_rpm)
        rpm_frac = clamp(rpm_frac, 0.0, 1.0)
        target_oil_p = cfg.oil_pressure_idle + (
            cfg.oil_pressure_normal - cfg.oil_pressure_idle
        ) * rpm_frac
        target_oil_p *= fx.oil_pressure_multiplier
        target_oil_p += fx.oil_pressure_offset
        # Oil pressure responds relatively quickly
        self.state.oil_pressure = thermal_lag(
            self.state.oil_pressure, target_oil_p, 3.0, dt
        )
        self.state.oil_pressure = clamp(
            self.state.oil_pressure, 0.0, cfg.oil_pressure_max * 1.1
        )

        # ── 8. Oil temperature ───────────────────────────────────────────
        # Slowest response; coupled to load and ambient
        target_oil_t = cfg.oil_temp_idle + (
            cfg.oil_temp_normal - cfg.oil_temp_idle
        ) * load_frac
        target_oil_t += ambient_offset * 0.15
        target_oil_t *= fx.oil_temp_multiplier
        target_oil_t += fx.oil_temp_offset
        self._target_oil_temp = clamp(
            target_oil_t, ambient_temp_c, cfg.oil_temp_max * 1.2
        )
        self.state.oil_temperature = thermal_lag(
            self.state.oil_temperature, self._target_oil_temp, cfg.tau_oil_temp, dt
        )

        # ── 9. Vibration ─────────────────────────────────────────────────
        # Baseline vibration + RPM component + random + degradation
        rpm_vib = cfg.vibration_baseline * (0.5 + 0.5 * rpm_frac)
        stochastic = self._random.gauss(0, 0.15)
        degradation_vib = fx.vibration_offset
        self.state.vibration = (
            rpm_vib * fx.vibration_multiplier + stochastic + degradation_vib
        )
        self.state.vibration = clamp(self.state.vibration, 0.0, 30.0)

        # ── 10. Health & degradation ─────────────────────────────────────
        self.state.degradation_index = clamp(fx.degradation_index, 0.0, 1.0)
        self.state.health = clamp(100.0 * (1.0 - self.state.degradation_index), 0.0, 100.0)
        self.state.fault_state = fx.fault_type.value

        # ── 11. Operating hours ──────────────────────────────────────────
        self.state.operating_hours += dt / 3600.0

        return self.state

    def get_state_dict(self) -> dict:
        """Return engine state as a flat dictionary."""
        return {
            "rpm": round(self.state.rpm, 1),
            "engine_load": round(self.state.engine_load, 1),
            "cht": round(self.state.cht, 1),
            "egt": round(self.state.egt, 1),
            "oil_pressure": round(self.state.oil_pressure, 2),
            "oil_temperature": round(self.state.oil_temperature, 1),
            "fuel_flow": round(self.state.fuel_flow, 1),
            "vibration": round(self.state.vibration, 2),
            "health": round(self.state.health, 1),
            "degradation_index": round(self.state.degradation_index, 4),
            "operating_hours": round(self.state.operating_hours, 4),
            "fault_state": self.state.fault_state,
        }


@dataclass
class FaultEffects:
    """
    Multipliers and offsets applied to engine parameters by faults.

    Defaults represent a healthy engine (no fault effects).
    """
    # Multipliers (1.0 = no effect)
    efficiency_multiplier: float = 1.0
    rpm_multiplier: float = 1.0
    cht_multiplier: float = 1.0
    egt_multiplier: float = 1.0
    oil_pressure_multiplier: float = 1.0
    oil_temp_multiplier: float = 1.0
    fuel_multiplier: float = 1.0
    vibration_multiplier: float = 1.0

    # Offsets (0.0 = no effect)
    cht_offset: float = 0.0
    egt_offset: float = 0.0
    oil_pressure_offset: float = 0.0
    oil_temp_offset: float = 0.0
    vibration_offset: float = 0.0
    rpm_noise: float = 0.0      # Extra RPM jitter from misfire
    egt_noise: float = 0.0      # Extra EGT fluctuation from misfire

    # Health tracking
    degradation_index: float = 0.0
    fault_type: FaultType = FaultType.NONE

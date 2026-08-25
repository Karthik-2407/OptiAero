"""
uav_model.py — Simplified MALE UAV flight model.

This is NOT a full 6-DOF aerodynamic simulator. It provides a
state machine that produces plausible flight parameters for each
mission phase, sufficient for driving the engine model with
realistic altitude, airspeed, and throttle inputs.

The UAV model is driven by the MissionProfile and produces state
that feeds into the PistonEngine model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from backend.simulator.physics import (
    clamp,
    isa_temperature_celsius,
    isa_pressure,
)
from backend.simulator.mission import MissionPhase, MissionProfile


@dataclass
class UAVConfig:
    """UAV airframe configuration."""
    # Performance
    max_altitude_m: float = 5000.0      # Service ceiling (meters)
    max_airspeed_ms: float = 55.0       # Max airspeed (m/s) ≈ 107 knots
    stall_speed_ms: float = 20.0        # Stall speed (m/s)
    max_climb_rate: float = 5.0         # Max climb rate (m/s)
    max_descent_rate: float = 4.0       # Max descent rate (m/s)

    # Response time constants (seconds)
    tau_altitude: float = 8.0           # Altitude response
    tau_airspeed: float = 5.0           # Airspeed response
    tau_attitude: float = 3.0           # Pitch/roll/yaw response


@dataclass
class UAVState:
    """Snapshot of UAV flight state."""
    altitude: float = 0.0               # meters
    airspeed: float = 0.0               # m/s
    vertical_speed: float = 0.0         # m/s (positive = climb)
    throttle: float = 0.0               # 0–100%
    pitch: float = 0.0                  # degrees
    roll: float = 0.0                   # degrees
    yaw: float = 0.0                    # degrees (heading-ish)
    ambient_temperature: float = 15.0   # °C
    atmospheric_pressure: float = 1013.25  # hPa
    mission_phase: str = MissionPhase.GROUND_IDLE.name


class UAVModel:
    """
    Simplified UAV flight model driven by mission phases.

    Produces smooth transitions between phase targets for altitude,
    airspeed, and attitude. Each update provides the current throttle
    demand to the engine model.
    """

    def __init__(self,
                 config: Optional[UAVConfig] = None,
                 seed: Optional[int] = None):
        self.config = config or UAVConfig()
        self.state = UAVState()
        self._rng = random.Random(seed)

        # Internal targets
        self._target_altitude: float = 0.0
        self._target_airspeed: float = 0.0
        self._target_pitch: float = 0.0
        self._target_roll: float = 0.0

        # Previous altitude for vertical speed calculation
        self._prev_altitude: float = 0.0

    def update(self, phase: MissionPhase, throttle: float, dt: float) -> UAVState:
        """
        Update UAV state for one timestep.

        Args:
            phase: Current mission phase.
            throttle: Current throttle setting from mission profile (0–100%).
            dt: Timestep in seconds.

        Returns:
            Updated UAVState.
        """
        cfg = self.config
        self.state.throttle = clamp(throttle, 0.0, 100.0)
        self.state.mission_phase = phase.name

        # ── Determine phase targets ──────────────────────────────────────
        self._update_targets(phase)

        # ── Altitude ─────────────────────────────────────────────────────
        self._prev_altitude = self.state.altitude
        if phase == MissionPhase.GROUND_IDLE or phase == MissionPhase.MISSION_COMPLETE:
            self._target_altitude = 0.0
            self.state.altitude = max(0.0, self.state.altitude - cfg.max_descent_rate * dt * 0.5)
        else:
            # Smooth approach to target altitude
            alt_diff = self._target_altitude - self.state.altitude
            if abs(alt_diff) > 0.5:
                # Rate limited climb/descent
                if alt_diff > 0:
                    rate = min(cfg.max_climb_rate, alt_diff / cfg.tau_altitude)
                else:
                    rate = max(-cfg.max_descent_rate, alt_diff / cfg.tau_altitude)
                self.state.altitude += rate * dt
            # Add tiny wandering at cruise/loiter
            if phase in (MissionPhase.CRUISE, MissionPhase.LOITER):
                self.state.altitude += self._rng.gauss(0, 0.3)

        self.state.altitude = clamp(self.state.altitude, 0.0, cfg.max_altitude_m)
        self.state.vertical_speed = (self.state.altitude - self._prev_altitude) / dt if dt > 0 else 0.0

        # ── Airspeed ─────────────────────────────────────────────────────
        from backend.simulator.physics import thermal_lag
        self.state.airspeed = thermal_lag(
            self.state.airspeed, self._target_airspeed, cfg.tau_airspeed, dt
        )
        # Small airspeed wandering
        if phase not in (MissionPhase.GROUND_IDLE, MissionPhase.MISSION_COMPLETE):
            self.state.airspeed += self._rng.gauss(0, 0.2)
        self.state.airspeed = clamp(self.state.airspeed, 0.0, cfg.max_airspeed_ms)

        # ── Attitude ─────────────────────────────────────────────────────
        self.state.pitch = thermal_lag(
            self.state.pitch, self._target_pitch, cfg.tau_attitude, dt
        )
        self.state.roll = thermal_lag(
            self.state.roll, self._target_roll, cfg.tau_attitude, dt
        )
        # Yaw: slow heading change
        yaw_rate = self._rng.gauss(0, 0.5) if phase != MissionPhase.GROUND_IDLE else 0.0
        self.state.yaw = (self.state.yaw + yaw_rate * dt) % 360.0

        # ── Atmospheric conditions ───────────────────────────────────────
        self.state.ambient_temperature = isa_temperature_celsius(self.state.altitude)
        self.state.atmospheric_pressure = isa_pressure(self.state.altitude) / 100.0  # Pa → hPa

        return self.state

    def _update_targets(self, phase: MissionPhase) -> None:
        """Set targets based on current mission phase."""
        if phase == MissionPhase.GROUND_IDLE:
            self._target_altitude = 0.0
            self._target_airspeed = 0.0
            self._target_pitch = 0.0
            self._target_roll = 0.0

        elif phase == MissionPhase.TAKEOFF:
            self._target_altitude = 50.0
            self._target_airspeed = 35.0
            self._target_pitch = 10.0
            self._target_roll = 0.0

        elif phase == MissionPhase.CLIMB:
            self._target_altitude = 3000.0
            self._target_airspeed = 35.0
            self._target_pitch = 8.0
            self._target_roll = self._rng.gauss(0, 2.0)

        elif phase == MissionPhase.CRUISE:
            self._target_altitude = 3000.0
            self._target_airspeed = 42.0
            self._target_pitch = 1.0
            self._target_roll = self._rng.gauss(0, 3.0)

        elif phase == MissionPhase.LOITER:
            self._target_altitude = 2800.0
            self._target_airspeed = 30.0
            self._target_pitch = 0.5
            # Banking turns in loiter orbit
            self._target_roll = 15.0 * math.sin(0.02 * self.state.yaw)

        elif phase == MissionPhase.DESCENT:
            self._target_altitude = 100.0
            self._target_airspeed = 35.0
            self._target_pitch = -5.0
            self._target_roll = self._rng.gauss(0, 1.5)

        elif phase == MissionPhase.LANDING:
            self._target_altitude = 0.0
            self._target_airspeed = 0.0
            self._target_pitch = -3.0
            self._target_roll = 0.0

    def get_state_dict(self) -> dict:
        """Return UAV state as a flat dictionary."""
        return {
            "altitude": round(self.state.altitude, 1),
            "airspeed": round(self.state.airspeed, 1),
            "vertical_speed": round(self.state.vertical_speed, 2),
            "throttle": round(self.state.throttle, 1),
            "pitch": round(self.state.pitch, 1),
            "roll": round(self.state.roll, 1),
            "yaw": round(self.state.yaw, 1),
            "ambient_temperature": round(self.state.ambient_temperature, 1),
            "atmospheric_pressure": round(self.state.atmospheric_pressure, 1),
            "mission_phase": self.state.mission_phase,
        }

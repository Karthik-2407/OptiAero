"""
mission.py — Mission profile manager for MALE UAV operations.

Defines the ordered sequence of mission phases with realistic operating
parameters. Supports customizable mission profiles and generates
controlled variation per run.

Phase operating ranges are based on typical MALE UAV surveillance missions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional


class MissionPhase(IntEnum):
    """Mission phases in order of a typical MALE UAV sortie."""
    GROUND_IDLE = 0
    TAKEOFF = 1
    CLIMB = 2
    CRUISE = 3
    LOITER = 4
    DESCENT = 5
    LANDING = 6
    MISSION_COMPLETE = 7


@dataclass
class PhaseConfig:
    """Configuration for a single mission phase."""
    phase: MissionPhase
    duration_min: float     # Minimum duration (seconds)
    duration_max: float     # Maximum duration (seconds)
    throttle_min: float     # Min throttle %
    throttle_max: float     # Max throttle %
    target_altitude: float  # Target altitude for this phase (meters)
    target_airspeed: float  # Target airspeed (m/s)
    description: str = ""


# ─── Default Phase Configurations ─────────────────────────────────────────────

DEFAULT_PHASES: List[PhaseConfig] = [
    PhaseConfig(
        phase=MissionPhase.GROUND_IDLE,
        duration_min=30, duration_max=60,
        throttle_min=10, throttle_max=20,
        target_altitude=0, target_airspeed=0,
        description="Engine warm-up and pre-flight checks",
    ),
    PhaseConfig(
        phase=MissionPhase.TAKEOFF,
        duration_min=30, duration_max=60,
        throttle_min=85, throttle_max=100,
        target_altitude=50, target_airspeed=35,
        description="Full power takeoff roll and initial climb",
    ),
    PhaseConfig(
        phase=MissionPhase.CLIMB,
        duration_min=180, duration_max=300,
        throttle_min=70, throttle_max=90,
        target_altitude=3000, target_airspeed=35,
        description="Climb to mission altitude",
    ),
    PhaseConfig(
        phase=MissionPhase.CRUISE,
        duration_min=300, duration_max=600,
        throttle_min=45, throttle_max=70,
        target_altitude=3000, target_airspeed=42,
        description="Transit to surveillance area",
    ),
    PhaseConfig(
        phase=MissionPhase.LOITER,
        duration_min=300, duration_max=600,
        throttle_min=35, throttle_max=55,
        target_altitude=2800, target_airspeed=30,
        description="Surveillance pattern / loiter orbit",
    ),
    PhaseConfig(
        phase=MissionPhase.DESCENT,
        duration_min=180, duration_max=300,
        throttle_min=20, throttle_max=40,
        target_altitude=100, target_airspeed=35,
        description="Controlled descent to approach altitude",
    ),
    PhaseConfig(
        phase=MissionPhase.LANDING,
        duration_min=30, duration_max=60,
        throttle_min=15, throttle_max=30,
        target_altitude=0, target_airspeed=0,
        description="Final approach and landing",
    ),
]


class MissionProfile:
    """
    Manages the progression through mission phases.

    Generates randomized durations within configured bounds for each
    phase, and provides the current phase parameters to the UAV model.
    """

    def __init__(self,
                 phases: Optional[List[PhaseConfig]] = None,
                 seed: Optional[int] = None):
        """
        Args:
            phases: Custom phase configurations. Uses defaults if None.
            seed: Random seed for reproducible missions.
        """
        self.phases = phases or list(DEFAULT_PHASES)
        self._rng = random.Random(seed)

        # Generate randomized durations for this specific mission
        self._phase_durations: List[float] = []
        for pc in self.phases:
            duration = self._rng.uniform(pc.duration_min, pc.duration_max)
            self._phase_durations.append(duration)

        self._current_phase_index: int = 0
        self._phase_elapsed: float = 0.0
        self._total_elapsed: float = 0.0
        self._is_complete: bool = False

    @property
    def current_phase(self) -> MissionPhase:
        """Current mission phase."""
        if self._is_complete:
            return MissionPhase.MISSION_COMPLETE
        return self.phases[self._current_phase_index].phase

    @property
    def current_phase_config(self) -> PhaseConfig:
        """Configuration for the current phase."""
        idx = min(self._current_phase_index, len(self.phases) - 1)
        return self.phases[idx]

    @property
    def phase_progress(self) -> float:
        """Progress through current phase (0–1)."""
        if self._is_complete:
            return 1.0
        duration = self._phase_durations[self._current_phase_index]
        return min(self._phase_elapsed / duration, 1.0) if duration > 0 else 1.0

    @property
    def total_elapsed(self) -> float:
        """Total mission elapsed time in seconds."""
        return self._total_elapsed

    @property
    def is_complete(self) -> bool:
        return self._is_complete

    @property
    def total_duration(self) -> float:
        """Total expected mission duration in seconds."""
        return sum(self._phase_durations)

    def get_target_throttle(self) -> float:
        """
        Get target throttle for the current phase.

        Returns a value that smoothly varies within the phase's
        throttle range, with slight random wandering.
        """
        if self._is_complete:
            return 0.0
        pc = self.current_phase_config
        mid = (pc.throttle_min + pc.throttle_max) / 2.0
        spread = (pc.throttle_max - pc.throttle_min) / 2.0
        # Sinusoidal wandering within the throttle band
        import math
        wander = math.sin(self._total_elapsed * 0.05) * spread * 0.3
        jitter = self._rng.gauss(0, spread * 0.1)
        throttle = mid + wander + jitter
        return max(pc.throttle_min, min(pc.throttle_max, throttle))

    def update(self, dt: float) -> MissionPhase:
        """
        Advance mission time by dt seconds.

        Returns the current (possibly new) mission phase.
        """
        if self._is_complete:
            return MissionPhase.MISSION_COMPLETE

        self._phase_elapsed += dt
        self._total_elapsed += dt

        # Check for phase transition
        current_duration = self._phase_durations[self._current_phase_index]
        if self._phase_elapsed >= current_duration:
            self._current_phase_index += 1
            self._phase_elapsed = 0.0

            if self._current_phase_index >= len(self.phases):
                self._is_complete = True
                return MissionPhase.MISSION_COMPLETE

        return self.current_phase

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset mission to start. Optionally re-seed for new variation."""
        if seed is not None:
            self._rng = random.Random(seed)
        # Re-generate durations
        self._phase_durations = []
        for pc in self.phases:
            duration = self._rng.uniform(pc.duration_min, pc.duration_max)
            self._phase_durations.append(duration)
        self._current_phase_index = 0
        self._phase_elapsed = 0.0
        self._total_elapsed = 0.0
        self._is_complete = False

    def get_status_dict(self) -> dict:
        """Return mission status as a dictionary."""
        return {
            "phase": self.current_phase.name,
            "phase_index": self._current_phase_index,
            "phase_progress": round(self.phase_progress, 2),
            "total_elapsed": round(self._total_elapsed, 1),
            "total_duration": round(self.total_duration, 1),
            "is_complete": self._is_complete,
        }

"""
engine_identity.py — Virtual engine individuality and trajectory tracking.

Each virtual engine has persistent individual differences that remain
consistent across all its trajectories. This prevents ML models from
memorizing a single generic engine.

Example variations per engine:
- Baseline vibration level
- Oil pressure baseline
- Thermal response speed
- Fuel efficiency
- RPM response
- Degradation sensitivity
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class EngineIdentity:
    """
    Persistent identity of a virtual engine.

    All factors are multipliers around 1.0. A factor of 1.05 means
    that engine parameter is 5% higher than the nominal value.
    """
    engine_id: str
    vibration_baseline_factor: float = 1.0
    oil_pressure_baseline_factor: float = 1.0
    thermal_response_factor: float = 1.0
    fuel_efficiency_factor: float = 1.0
    rpm_response_factor: float = 1.0
    degradation_sensitivity: float = 1.0

    def to_dict(self) -> dict:
        """Return identity as a dictionary."""
        return {
            "engine_id": self.engine_id,
            "vibration_baseline_factor": round(self.vibration_baseline_factor, 4),
            "oil_pressure_baseline_factor": round(self.oil_pressure_baseline_factor, 4),
            "thermal_response_factor": round(self.thermal_response_factor, 4),
            "fuel_efficiency_factor": round(self.fuel_efficiency_factor, 4),
            "rpm_response_factor": round(self.rpm_response_factor, 4),
            "degradation_sensitivity": round(self.degradation_sensitivity, 4),
        }


class EngineIdentityFactory:
    """
    Deterministic factory for generating virtual engine identities.

    The same (engine_index, seed) always produces the same engine identity,
    ensuring reproducibility across runs.
    """

    def __init__(self,
                 seed: int = 42,
                 variation_config: Optional[Dict[str, list]] = None):
        """
        Args:
            seed: Base random seed for reproducibility.
            variation_config: Dict of parameter_name → [min, max] ranges.
                Defaults to reasonable ranges if not provided.
        """
        self._base_seed = seed
        self._variation_config = variation_config or {
            "vibration_baseline_factor": [0.85, 1.15],
            "oil_pressure_baseline_factor": [0.92, 1.08],
            "thermal_response_factor": [0.90, 1.10],
            "fuel_efficiency_factor": [0.95, 1.05],
            "rpm_response_factor": [0.97, 1.03],
            "degradation_sensitivity": [0.85, 1.15],
        }

    def create_engine(self, engine_index: int) -> EngineIdentity:
        """
        Create a unique engine identity for the given index.

        Args:
            engine_index: Zero-based engine index.

        Returns:
            EngineIdentity with deterministic, persistent variations.
        """
        # Each engine gets its own deterministic RNG
        rng = random.Random(self._base_seed + engine_index * 7919)

        engine_id = f"ENG_{engine_index:04d}"

        def _sample(param_name: str) -> float:
            bounds = self._variation_config.get(param_name, [1.0, 1.0])
            return rng.uniform(bounds[0], bounds[1])

        return EngineIdentity(
            engine_id=engine_id,
            vibration_baseline_factor=_sample("vibration_baseline_factor"),
            oil_pressure_baseline_factor=_sample("oil_pressure_baseline_factor"),
            thermal_response_factor=_sample("thermal_response_factor"),
            fuel_efficiency_factor=_sample("fuel_efficiency_factor"),
            rpm_response_factor=_sample("rpm_response_factor"),
            degradation_sensitivity=_sample("degradation_sensitivity"),
        )

    def create_fleet(self, num_engines: int) -> List[EngineIdentity]:
        """
        Create a fleet of virtual engines.

        Args:
            num_engines: Number of engines to create.

        Returns:
            List of EngineIdentity objects.
        """
        return [self.create_engine(i) for i in range(num_engines)]


@dataclass
class TrajectoryInfo:
    """
    Tracking information for a single simulation trajectory.

    A trajectory is one complete simulated engine life or mission,
    with chronological ordering preserved.
    """
    trajectory_id: str
    engine_id: str
    mission_id: str
    total_time: float = 0.0

    def to_dict(self) -> dict:
        return {
            "trajectory_id": self.trajectory_id,
            "engine_id": self.engine_id,
            "mission_id": self.mission_id,
        }


class TrajectoryManager:
    """
    Assigns unique trajectory and mission IDs.

    Maintains counters to ensure globally unique identifiers.
    """

    def __init__(self):
        self._trajectory_counter: int = 0
        self._mission_counter: int = 0

    def create_trajectory(self, engine_id: str) -> TrajectoryInfo:
        """
        Create a new trajectory for the given engine.

        Args:
            engine_id: Engine ID this trajectory belongs to.

        Returns:
            TrajectoryInfo with unique IDs.
        """
        traj_id = f"TRAJ_{self._trajectory_counter:06d}"
        mission_id = f"MSN_{self._mission_counter:06d}"
        self._trajectory_counter += 1
        self._mission_counter += 1

        return TrajectoryInfo(
            trajectory_id=traj_id,
            engine_id=engine_id,
            mission_id=mission_id,
        )

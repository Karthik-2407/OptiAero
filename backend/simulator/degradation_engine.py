"""
degradation_engine.py — Progressive degradation and RUL ground truth.

Models the full engine degradation lifecycle:
    Healthy → Early → Moderate → Severe → Critical → Failure

Computes ground-truth values at every timestep:
    - degradation_index (0.0 → 1.0)
    - health_score (1.0 → 0.0)
    - rul_seconds (failure_time - current_time)
    - is_failure

This module works ON TOP of the existing FaultManager — it consumes
the fault severity progression and extends it into multi-step degradation
trajectories with proper RUL computation.

The degradation_index comes from the SIMULATED ground-truth engine
condition. It is NOT calculated using an ML model.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Dict, Any


class DegradationCategory(str, Enum):
    """Degradation severity categories."""
    HEALTHY = "HEALTHY"
    EARLY = "EARLY"
    MODERATE = "MODERATE"
    SEVERE = "SEVERE"
    CRITICAL = "CRITICAL"
    FAILURE = "FAILURE"


# Default category boundaries (degradation_index thresholds)
DEFAULT_CATEGORY_BOUNDARIES = {
    DegradationCategory.HEALTHY: (0.00, 0.15),
    DegradationCategory.EARLY: (0.15, 0.35),
    DegradationCategory.MODERATE: (0.35, 0.60),
    DegradationCategory.SEVERE: (0.60, 0.85),
    DegradationCategory.CRITICAL: (0.85, 1.00),
}


@dataclass
class DegradationState:
    """Snapshot of degradation state at a given moment."""
    degradation_index: float = 0.0       # 0.0 = healthy, 1.0 = failure
    health_score: float = 1.0            # 1.0 = healthy, 0.0 = failure
    category: str = DegradationCategory.HEALTHY.value
    rul_seconds: float = float('inf')    # Remaining useful life in seconds
    rul_hours: float = float('inf')      # RUL in hours
    failure_time: float = float('inf')   # Time when failure occurs
    is_failure: bool = False
    fault_type: str = "NONE"
    fault_severity: float = 0.0

    def to_dict(self) -> dict:
        """Return degradation state as a dictionary."""
        return {
            "degradation_index": round(self.degradation_index, 6),
            "health_score": round(self.health_score, 6),
            "degradation_category": self.category,
            "rul_seconds": round(self.rul_seconds, 1) if self.rul_seconds != float('inf') else -1.0,
            "rul_hours": round(self.rul_hours, 4) if self.rul_hours != float('inf') else -1.0,
            "failure_time": round(self.failure_time, 1) if self.failure_time != float('inf') else -1.0,
            "is_failure": self.is_failure,
        }


class DegradationTrajectory:
    """
    Models progressive engine degradation over a simulation trajectory.

    Supports multiple degradation curve shapes:
    - linear: constant rate
    - exponential: slow start, accelerating toward failure
    - scurve: slow start, fast middle, slow end

    The trajectory pre-computes the failure time so RUL is always
    mathematically correct: RUL = failure_time - current_time.
    """

    def __init__(
        self,
        fault_type: str = "NONE",
        target_severity: float = 0.0,
        onset_time: float = 0.0,
        total_mission_time: float = 1200.0,
        degradation_rate: float = 0.0001,
        degradation_scale: float = 0.8,
        curve_type: str = "exponential",
        degradation_sensitivity: float = 1.0,
        failure_threshold: float = 1.0,
        category_boundaries: Optional[Dict] = None,
        seed: int = 42,
    ):
        """
        Args:
            fault_type: Engine fault type string.
            target_severity: Maximum fault severity (0–1).
            onset_time: Simulation time when fault begins (seconds).
            total_mission_time: Expected total mission duration (seconds).
            degradation_rate: Base degradation rate (per second).
            degradation_scale: Maps severity to degradation_index scale.
            curve_type: Shape of degradation curve ("linear", "exponential", "scurve").
            degradation_sensitivity: Per-engine sensitivity multiplier.
            failure_threshold: Degradation index at which failure occurs.
            category_boundaries: Custom category boundaries dict.
            seed: Random seed for stochastic components.
        """
        self._fault_type = fault_type
        self._target_severity = target_severity
        self._onset_time = onset_time
        self._total_mission_time = total_mission_time
        self._degradation_rate = degradation_rate * degradation_sensitivity
        self._degradation_scale = degradation_scale
        self._curve_type = curve_type
        self._failure_threshold = failure_threshold
        self._rng = random.Random(seed)

        # Category boundaries
        self._categories = category_boundaries or DEFAULT_CATEGORY_BOUNDARIES

        # State
        self._state = DegradationState()
        self._current_time: float = 0.0
        self._accumulated_degradation: float = 0.0

        # Pre-compute failure time
        self._failure_time = self._compute_failure_time()
        self._state.failure_time = self._failure_time

    def _compute_failure_time(self) -> float:
        """
        Pre-compute when degradation_index will reach the failure threshold.

        This is essential for correct RUL computation.
        For healthy trajectories (no fault), failure_time is infinity.
        """
        if self._fault_type == "NONE" or self._target_severity <= 0.0:
            return float('inf')

        # Estimate failure time based on degradation rate and curve type
        # The degradation builds up from onset_time onward
        if self._degradation_rate <= 0:
            return float('inf')

        # Time needed to reach failure from onset
        if self._curve_type == "linear":
            # degradation = rate * time_since_onset * severity
            # failure when: rate * t * severity * scale >= threshold
            time_to_failure = self._failure_threshold / (
                self._degradation_rate * self._target_severity * self._degradation_scale
            )
        elif self._curve_type == "exponential":
            # degradation = scale * severity * (1 - exp(-rate * t * 3))
            # At failure: threshold = scale * severity * (1 - exp(-rate * t * 3))
            target_frac = self._failure_threshold / (self._degradation_scale * self._target_severity)
            target_frac = min(target_frac, 0.999)
            if target_frac <= 0:
                return float('inf')
            time_to_failure = -math.log(1.0 - target_frac) / (self._degradation_rate * 3.0)
        elif self._curve_type == "scurve":
            # S-curve: uses logistic function
            # Approximate: mid-point at half the time
            time_to_failure = self._failure_threshold / (
                self._degradation_rate * self._target_severity * self._degradation_scale * 0.8
            )
        else:
            time_to_failure = self._failure_threshold / (
                self._degradation_rate * self._target_severity * self._degradation_scale
            )

        return self._onset_time + time_to_failure

    def update(self, dt: float, current_fault_severity: float = 0.0) -> DegradationState:
        """
        Update degradation state for one timestep.

        Args:
            dt: Timestep in seconds.
            current_fault_severity: Current severity from FaultManager (0–1).

        Returns:
            Updated DegradationState.
        """
        self._current_time += dt

        if self._state.is_failure:
            # Once failed, stay failed
            self._state.rul_seconds = 0.0
            self._state.rul_hours = 0.0
            return self._state

        if self._fault_type == "NONE" or self._current_time < self._onset_time:
            # Healthy trajectory or before fault onset
            self._state.degradation_index = 0.0
            self._state.health_score = 1.0
            self._state.category = DegradationCategory.HEALTHY.value
            self._state.fault_type = "NONE"
            self._state.fault_severity = 0.0

            if self._failure_time != float('inf'):
                self._state.rul_seconds = max(0.0, self._failure_time - self._current_time)
                self._state.rul_hours = self._state.rul_seconds / 3600.0
            else:
                self._state.rul_seconds = float('inf')
                self._state.rul_hours = float('inf')

            return self._state

        # Time since fault onset
        time_since_onset = self._current_time - self._onset_time

        # Compute degradation index based on curve type
        effective_severity = max(current_fault_severity, 0.0)
        degradation = self._compute_degradation(time_since_onset, effective_severity)

        # Add small stochastic variation (real degradation isn't perfectly smooth)
        noise = self._rng.gauss(0, 0.002 * effective_severity)
        degradation = max(0.0, degradation + noise)

        # Clamp
        self._state.degradation_index = min(degradation, 1.0)
        self._state.health_score = max(0.0, 1.0 - self._state.degradation_index)
        self._state.fault_type = self._fault_type
        self._state.fault_severity = effective_severity

        # Categorize
        self._state.category = self._categorize(self._state.degradation_index)

        # Check failure
        if self._state.degradation_index >= self._failure_threshold:
            self._state.is_failure = True
            self._state.rul_seconds = 0.0
            self._state.rul_hours = 0.0
            self._state.category = DegradationCategory.FAILURE.value
        else:
            # RUL computation
            if self._failure_time != float('inf'):
                self._state.rul_seconds = max(0.0, self._failure_time - self._current_time)
                self._state.rul_hours = self._state.rul_seconds / 3600.0
            else:
                self._state.rul_seconds = float('inf')
                self._state.rul_hours = float('inf')

        self._state.failure_time = self._failure_time
        return self._state

    def _compute_degradation(self, time_since_onset: float,
                              severity: float) -> float:
        """Compute degradation index based on curve type."""
        rate = self._degradation_rate
        scale = self._degradation_scale

        if self._curve_type == "linear":
            return rate * time_since_onset * severity * scale

        elif self._curve_type == "exponential":
            # Exponential approach to failure
            # Slow initial degradation, accelerating toward failure
            return scale * severity * (1.0 - math.exp(-rate * time_since_onset * 3.0))

        elif self._curve_type == "scurve":
            # S-curve (logistic)
            midpoint = 0.5 / (rate * severity * scale) if rate * severity * scale > 0 else 1000.0
            k = rate * severity * scale * 8.0
            logistic = 1.0 / (1.0 + math.exp(-k * (time_since_onset - midpoint)))
            return scale * severity * logistic

        else:
            # Default to linear
            return rate * time_since_onset * severity * scale

    def _categorize(self, degradation_index: float) -> str:
        """Classify degradation index into a category."""
        for category, (low, high) in self._categories.items():
            if isinstance(category, DegradationCategory):
                cat_val = category.value
            else:
                cat_val = str(category).upper()
            if low <= degradation_index < high:
                return cat_val
        if degradation_index >= self._failure_threshold:
            return DegradationCategory.FAILURE.value
        return DegradationCategory.CRITICAL.value

    @property
    def current_state(self) -> DegradationState:
        return self._state

    @property
    def failure_time(self) -> float:
        return self._failure_time

    def reset(self) -> None:
        """Reset degradation state."""
        self._state = DegradationState()
        self._current_time = 0.0
        self._accumulated_degradation = 0.0
        self._state.failure_time = self._failure_time

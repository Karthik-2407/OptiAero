"""
sensor_faults.py — Sensor-level fault simulation.

Simulates sensor failures INDEPENDENTLY from engine faults.
This distinction is critical:
    Actual engine state ≠ sensor observation

Supported sensor fault types:
    A. STUCK — sensor output remains approximately constant
    B. DRIFT — sensor gradually deviates from true value
    C. BIAS — sensor consistently reports true_value + bias
    D. NOISE_SPIKE — occasional abnormal measurements
    E. DROPOUT — missing sensor readings
    F. INTERMITTENT — sensor alternates between valid and faulty states

Sensor faults must NOT alter the underlying engine ground truth.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple


class SensorFaultType(str, Enum):
    """Types of sensor faults."""
    NONE = "NONE"
    STUCK = "STUCK"
    DRIFT = "DRIFT"
    BIAS = "BIAS"
    NOISE_SPIKE = "NOISE_SPIKE"
    DROPOUT = "DROPOUT"
    INTERMITTENT = "INTERMITTENT"


@dataclass
class SensorFaultConfig:
    """Configuration for a single sensor fault."""
    fault_type: SensorFaultType = SensorFaultType.NONE
    target_sensor: str = ""             # Which sensor channel to affect
    severity: float = 0.0               # 0–1
    onset_time: float = 0.0             # When the fault begins (sim seconds)

    # Type-specific parameters
    drift_rate: float = 0.02            # Units per second for DRIFT
    bias_magnitude: float = 10.0        # Fixed offset for BIAS
    spike_probability: float = 0.02     # Per-timestep probability for NOISE_SPIKE
    spike_magnitude: float = 5.0        # Multiplier of noise_std for spikes
    dropout_probability: float = 0.05   # Per-timestep probability for DROPOUT
    duty_cycle: float = 0.5            # Fraction of time faulty for INTERMITTENT
    cycle_period: float = 30.0          # Seconds per on/off cycle for INTERMITTENT


@dataclass
class SensorFaultState:
    """Current state of sensor fault tracking."""
    is_active: bool = False
    sensor_fault: bool = False
    sensor_fault_type: str = SensorFaultType.NONE.value
    sensor_fault_severity: float = 0.0
    affected_sensor: str = ""

    def to_dict(self) -> dict:
        return {
            "sensor_fault": self.sensor_fault,
            "sensor_fault_type": self.sensor_fault_type,
            "sensor_fault_severity": round(self.sensor_fault_severity, 4),
        }


class SensorFaultManager:
    """
    Manages sensor-level fault injection.

    Applied AFTER the physics layer and AFTER normal sensor noise.
    Does not modify the underlying engine ground truth — only the
    sensor observation.

    Usage:
        sfm = SensorFaultManager()
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.DRIFT,
            target_sensor="cht",
            severity=0.5,
            onset_time=200.0,
        ))

        # In the simulation loop:
        observed = sfm.apply(sensor_name, true_value, current_time, dt)
    """

    def __init__(self, seed: int = 42):
        self._faults: List[SensorFaultConfig] = []
        self._rng = random.Random(seed)
        self._current_time: float = 0.0

        # Internal state for stateful fault types
        self._stuck_values: Dict[str, float] = {}
        self._drift_offsets: Dict[str, float] = {}
        self._intermittent_state: Dict[str, bool] = {}

    def inject_fault(self, config: SensorFaultConfig) -> None:
        """Add a sensor fault configuration."""
        self._faults.append(config)

    def clear_faults(self) -> None:
        """Clear all sensor faults."""
        self._faults.clear()
        self._stuck_values.clear()
        self._drift_offsets.clear()
        self._intermittent_state.clear()

    def set_time(self, current_time: float) -> None:
        """Set the current simulation time."""
        self._current_time = current_time

    def get_active_fault_for_sensor(self, sensor_name: str) -> Optional[SensorFaultConfig]:
        """Get the active fault config affecting a given sensor, if any."""
        for fc in self._faults:
            if (fc.target_sensor == sensor_name
                    and fc.fault_type != SensorFaultType.NONE
                    and self._current_time >= fc.onset_time):
                return fc
        return None

    def apply(self, sensor_name: str, true_value: float,
              current_time: float, dt: float) -> Tuple[float, bool]:
        """
        Apply sensor fault to a true value.

        Args:
            sensor_name: Name of the sensor channel.
            true_value: The true (post-noise) sensor reading.
            current_time: Current simulation time in seconds.
            dt: Timestep in seconds.

        Returns:
            Tuple of (observed_value, is_sensor_fault_active).
        """
        self._current_time = current_time

        fc = self.get_active_fault_for_sensor(sensor_name)
        if fc is None:
            return true_value, False

        fault_type = fc.fault_type
        severity = fc.severity

        if fault_type == SensorFaultType.STUCK:
            return self._apply_stuck(sensor_name, true_value, severity), True

        elif fault_type == SensorFaultType.DRIFT:
            return self._apply_drift(sensor_name, true_value, current_time,
                                     fc.onset_time, fc.drift_rate, severity, dt), True

        elif fault_type == SensorFaultType.BIAS:
            return self._apply_bias(true_value, fc.bias_magnitude, severity), True

        elif fault_type == SensorFaultType.NOISE_SPIKE:
            val, is_spike = self._apply_noise_spike(
                true_value, fc.spike_probability, fc.spike_magnitude, severity
            )
            return val, is_spike

        elif fault_type == SensorFaultType.DROPOUT:
            return self._apply_dropout(sensor_name, true_value,
                                       fc.dropout_probability, severity)

        elif fault_type == SensorFaultType.INTERMITTENT:
            return self._apply_intermittent(
                sensor_name, true_value, current_time,
                fc.onset_time, fc.duty_cycle, fc.cycle_period, severity
            )

        return true_value, False

    def apply_to_dict(self, sensor_values: Dict[str, float],
                      current_time: float, dt: float) -> Tuple[Dict[str, float], SensorFaultState]:
        """
        Apply sensor faults to all values in a dictionary.

        Args:
            sensor_values: Dict of sensor_name → true_value.
            current_time: Current simulation time.
            dt: Timestep in seconds.

        Returns:
            Tuple of (observed_values_dict, SensorFaultState).
        """
        observed = {}
        any_fault_active = False
        active_fault_type = SensorFaultType.NONE.value
        active_severity = 0.0
        affected_sensor = ""

        for key, value in sensor_values.items():
            if isinstance(value, (int, float)):
                obs_val, is_fault = self.apply(key, float(value), current_time, dt)
                observed[key] = obs_val
                if is_fault:
                    any_fault_active = True
                    fc = self.get_active_fault_for_sensor(key)
                    if fc is not None:
                        active_fault_type = fc.fault_type.value
                        active_severity = fc.severity
                        affected_sensor = key
            else:
                observed[key] = value

        state = SensorFaultState(
            is_active=any_fault_active,
            sensor_fault=any_fault_active,
            sensor_fault_type=active_fault_type if any_fault_active else SensorFaultType.NONE.value,
            sensor_fault_severity=active_severity if any_fault_active else 0.0,
            affected_sensor=affected_sensor,
        )

        return observed, state

    # ── Fault Implementations ────────────────────────────────────────────

    def _apply_stuck(self, sensor_name: str, true_value: float,
                     severity: float) -> float:
        """Stuck sensor: output remains at captured value."""
        if sensor_name not in self._stuck_values:
            # Capture the value at the moment the fault becomes active
            self._stuck_values[sensor_name] = true_value

        stuck_val = self._stuck_values[sensor_name]
        # Blend between true and stuck based on severity
        return stuck_val * severity + true_value * (1.0 - severity)

    def _apply_drift(self, sensor_name: str, true_value: float,
                     current_time: float, onset_time: float,
                     drift_rate: float, severity: float,
                     dt: float) -> float:
        """Drift sensor: gradually deviates from true value."""
        if sensor_name not in self._drift_offsets:
            self._drift_offsets[sensor_name] = 0.0

        # Accumulate drift
        time_since_onset = max(0.0, current_time - onset_time)
        drift_direction = 1.0  # Always drift positive (could be made configurable)
        drift_step = drift_rate * severity * dt * drift_direction
        self._drift_offsets[sensor_name] += drift_step

        return true_value + self._drift_offsets[sensor_name]

    def _apply_bias(self, true_value: float, bias_magnitude: float,
                    severity: float) -> float:
        """Bias sensor: constant offset."""
        return true_value + bias_magnitude * severity

    def _apply_noise_spike(self, true_value: float, spike_probability: float,
                           spike_magnitude: float,
                           severity: float) -> Tuple[float, bool]:
        """Noise spike: occasional abnormal measurements."""
        if self._rng.random() < spike_probability * severity:
            # Generate a spike
            direction = self._rng.choice([-1.0, 1.0])
            spike = direction * spike_magnitude * severity * abs(true_value) * 0.1
            return true_value + spike, True
        return true_value, False

    def _apply_dropout(self, sensor_name: str, true_value: float,
                       dropout_probability: float,
                       severity: float) -> Tuple[float, bool]:
        """Dropout: missing sensor readings (returns NaN)."""
        if self._rng.random() < dropout_probability * severity:
            return float('nan'), True
        return true_value, False

    def _apply_intermittent(self, sensor_name: str, true_value: float,
                            current_time: float, onset_time: float,
                            duty_cycle: float, cycle_period: float,
                            severity: float) -> Tuple[float, bool]:
        """Intermittent: alternates between valid and faulty states."""
        time_since_onset = current_time - onset_time
        # Determine if we're in the faulty portion of the cycle
        cycle_position = (time_since_onset % cycle_period) / cycle_period
        is_faulty = cycle_position < duty_cycle

        if is_faulty:
            # During faulty period, add a significant offset
            offset = severity * abs(true_value) * 0.15
            return true_value + offset, True
        return true_value, False

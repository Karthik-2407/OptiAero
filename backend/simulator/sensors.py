"""
sensors.py — Sensor noise and realism layer.

Wraps clean engine and UAV values and adds:
- Gaussian noise (configurable σ per sensor)
- Quantization (sensor ADC resolution)
- Sensor drift (slow offset accumulation)

This layer sits between the physics model and the data output,
simulating realistic sensor behavior.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class SensorConfig:
    """Noise configuration for a single sensor channel."""
    noise_std: float = 0.0       # Gaussian noise standard deviation
    quantization: float = 0.0    # Quantization step (0 = no quantization)
    drift_rate: float = 0.0      # Drift rate per second (accumulated offset)
    drift_max: float = 0.0       # Maximum drift magnitude
    min_value: float = float('-inf')
    max_value: float = float('inf')


# ─── Default Sensor Noise Configurations ──────────────────────────────────────

DEFAULT_SENSOR_CONFIGS: Dict[str, SensorConfig] = {
    # Engine sensors
    "rpm": SensorConfig(noise_std=15.0, quantization=1.0, min_value=0),
    "cht": SensorConfig(noise_std=0.5, quantization=0.1, min_value=0),
    "egt": SensorConfig(noise_std=3.0, quantization=1.0, min_value=0),
    "oil_pressure": SensorConfig(noise_std=0.05, quantization=0.01, min_value=0),
    "oil_temperature": SensorConfig(noise_std=0.3, quantization=0.1, min_value=0),
    "fuel_flow": SensorConfig(noise_std=0.2, quantization=0.1, min_value=0),
    "vibration": SensorConfig(noise_std=0.1, quantization=0.01, min_value=0),
    "engine_load": SensorConfig(noise_std=0.5, quantization=0.1, min_value=0, max_value=100),

    # UAV sensors
    "altitude": SensorConfig(noise_std=2.0, quantization=0.5, min_value=0),
    "airspeed": SensorConfig(noise_std=0.5, quantization=0.1, min_value=0),
    "vertical_speed": SensorConfig(noise_std=0.1, quantization=0.01),
    "pitch": SensorConfig(noise_std=0.2, quantization=0.1),
    "roll": SensorConfig(noise_std=0.2, quantization=0.1),
    "yaw": SensorConfig(noise_std=0.3, quantization=0.1),
    "ambient_temperature": SensorConfig(noise_std=0.2, quantization=0.1),
    "atmospheric_pressure": SensorConfig(noise_std=0.5, quantization=0.1, min_value=0),
}


class SensorSimulator:
    """
    Adds realistic sensor noise and artifacts to clean simulation values.

    Maintains per-sensor drift state so that drift accumulates across
    timesteps (simulating real sensor calibration shift).
    """

    def __init__(self,
                 configs: Optional[Dict[str, SensorConfig]] = None,
                 seed: Optional[int] = None):
        """
        Args:
            configs: Per-sensor noise configurations. Uses defaults if None.
            seed: Random seed for reproducibility.
        """
        self.configs = configs or dict(DEFAULT_SENSOR_CONFIGS)
        self._rng = random.Random(seed)
        self._drift_state: Dict[str, float] = {k: 0.0 for k in self.configs}

    def apply(self, sensor_name: str, clean_value: float, dt: float = 0.1) -> float:
        """
        Apply sensor noise to a clean value.

        Args:
            sensor_name: Name of the sensor (must match a key in configs).
            clean_value: The true (noiseless) value from the simulation.
            dt: Timestep in seconds (for drift accumulation).

        Returns:
            Noisy sensor reading.
        """
        cfg = self.configs.get(sensor_name)
        if cfg is None:
            return clean_value

        value = clean_value

        # 1. Apply drift
        if cfg.drift_rate > 0:
            drift_step = self._rng.gauss(0, cfg.drift_rate * dt)
            current_drift = self._drift_state.get(sensor_name, 0.0) + drift_step
            current_drift = max(-cfg.drift_max, min(cfg.drift_max, current_drift))
            self._drift_state[sensor_name] = current_drift
            value += current_drift

        # 2. Apply Gaussian noise
        if cfg.noise_std > 0:
            value += self._rng.gauss(0, cfg.noise_std)

        # 3. Apply quantization
        if cfg.quantization > 0:
            value = round(value / cfg.quantization) * cfg.quantization

        # 4. Clamp
        value = max(cfg.min_value, min(cfg.max_value, value))

        return value

    def apply_dict(self, clean_values: Dict[str, float], dt: float = 0.1) -> Dict[str, float]:
        """
        Apply sensor noise to all values in a dictionary.

        Keys that don't have a sensor config are passed through unchanged.
        Non-numeric values (e.g., strings) are passed through unchanged.

        Args:
            clean_values: Dictionary of sensor_name → clean_value.
            dt: Timestep in seconds.

        Returns:
            Dictionary with noisy values.
        """
        noisy = {}
        for key, value in clean_values.items():
            if isinstance(value, (int, float)) and key in self.configs:
                noisy[key] = self.apply(key, float(value), dt)
            else:
                noisy[key] = value
        return noisy

    def apply_with_true_values(self, clean_values: Dict[str, float],
                                dt: float = 0.1) -> tuple:
        """
        Apply sensor noise and return both true and observed values.

        Phase 2 addition: provides the true/observed distinction needed
        for ground truth tracking.

        Args:
            clean_values: Dictionary of sensor_name → clean_value.
            dt: Timestep in seconds.

        Returns:
            Tuple of (true_values_dict, observed_values_dict).
            True values are the clean input values.
            Observed values have sensor noise applied.
        """
        true_values = {}
        observed_values = {}
        for key, value in clean_values.items():
            if isinstance(value, (int, float)) and key in self.configs:
                true_values[key] = float(value)
                observed_values[key] = self.apply(key, float(value), dt)
            else:
                true_values[key] = value
                observed_values[key] = value
        return true_values, observed_values

    def reset_drift(self) -> None:
        """Reset all accumulated drift to zero."""
        self._drift_state = {k: 0.0 for k in self.configs}

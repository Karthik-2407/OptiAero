"""
fault_manager.py — Fault injection system for engine simulation.

Supports gradual fault onset with configurable severity.
Faults modify engine behavior through the FaultEffects multiplier/offset system
rather than directly overwriting sensor values.

Supported faults:
- OVERHEATING: CHT↑, EGT↑, oil_temp↑, efficiency↓
- OIL_PRESSURE_LOSS: oil_pressure↓, oil_temp↑, vibration↑
- MISFIRE: RPM instability, EGT fluctuation, vibration↑, fuel_efficiency↓
- BEARING_DEGRADATION: vibration↑↑, oil_temp↑, RPM stability↓, efficiency↓
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from backend.simulator.engine_model import FaultEffects, FaultType


@dataclass
class FaultConfig:
    """Configuration for a fault injection."""
    fault_type: FaultType = FaultType.NONE
    target_severity: float = 0.0       # 0–1 (0 = no fault, 1 = maximum)
    onset_duration: float = 30.0       # Seconds to ramp from 0 to target severity
    current_severity: float = 0.0      # Current severity (internal tracking)


class FaultManager:
    """
    Manages fault injection and produces FaultEffects for the engine model.

    Usage:
        fm = FaultManager()
        fm.inject_fault(FaultType.BEARING_DEGRADATION, severity=0.6, onset_duration=60)
        ...
        effects = fm.update(dt)
        engine.apply_fault_effects(effects)
    """

    def __init__(self):
        self._active_fault: FaultConfig = FaultConfig()
        self._is_active: bool = False

    @property
    def is_active(self) -> bool:
        """Whether a fault is currently being simulated."""
        return self._is_active

    @property
    def fault_type(self) -> FaultType:
        return self._active_fault.fault_type

    @property
    def current_severity(self) -> float:
        return self._active_fault.current_severity

    def inject_fault(self,
                     fault_type: FaultType,
                     severity: float = 0.5,
                     onset_duration: float = 30.0) -> None:
        """
        Start a fault injection.

        Args:
            fault_type: Type of fault to inject.
            severity: Target severity (0–1).
            onset_duration: Seconds to ramp up to full severity.
        """
        if fault_type == FaultType.NONE:
            self.clear_fault()
            return

        self._active_fault = FaultConfig(
            fault_type=fault_type,
            target_severity=max(0.0, min(1.0, severity)),
            onset_duration=max(1.0, onset_duration),
            current_severity=0.0,
        )
        self._is_active = True

    def set_severity(self, severity: float) -> None:
        """Update the target severity of the active fault."""
        if self._is_active:
            self._active_fault.target_severity = max(0.0, min(1.0, severity))

    def clear_fault(self) -> None:
        """Clear the active fault, returning to healthy state."""
        self._active_fault = FaultConfig()
        self._is_active = False

    def update(self, dt: float) -> FaultEffects:
        """
        Update fault severity and compute engine fault effects.

        Args:
            dt: Timestep in seconds.

        Returns:
            FaultEffects to apply to the engine model.
        """
        if not self._is_active:
            return FaultEffects()

        fc = self._active_fault

        # Ramp severity toward target
        if fc.current_severity < fc.target_severity:
            ramp_rate = fc.target_severity / fc.onset_duration
            fc.current_severity = min(
                fc.target_severity,
                fc.current_severity + ramp_rate * dt
            )

        severity = fc.current_severity

        # Compute effects based on fault type
        if fc.fault_type == FaultType.OVERHEATING:
            return self._overheating_effects(severity)
        elif fc.fault_type == FaultType.OIL_PRESSURE_LOSS:
            return self._oil_pressure_loss_effects(severity)
        elif fc.fault_type == FaultType.MISFIRE:
            return self._misfire_effects(severity)
        elif fc.fault_type == FaultType.BEARING_DEGRADATION:
            return self._bearing_degradation_effects(severity)
        else:
            return FaultEffects()

    def _overheating_effects(self, severity: float) -> FaultEffects:
        """
        Overheating: cooling system degradation.

        - CHT increases significantly
        - EGT increases
        - Oil temperature increases
        - Engine efficiency decreases
        """
        return FaultEffects(
            cht_multiplier=1.0 + 0.25 * severity,       # Up to +25% CHT
            cht_offset=15.0 * severity,                   # Up to +15°C
            egt_multiplier=1.0 + 0.15 * severity,        # Up to +15% EGT
            egt_offset=30.0 * severity,                   # Up to +30°C
            oil_temp_multiplier=1.0 + 0.10 * severity,   # Up to +10% oil temp
            oil_temp_offset=8.0 * severity,               # Up to +8°C
            efficiency_multiplier=1.0 - 0.15 * severity,  # Up to -15% efficiency
            degradation_index=severity * 0.8,
            fault_type=FaultType.OVERHEATING,
        )

    def _oil_pressure_loss_effects(self, severity: float) -> FaultEffects:
        """
        Oil pressure loss: pump degradation or leak.

        - Oil pressure gradually decreases
        - Oil temperature increases (less cooling/lubrication)
        - Vibration increases (bearing friction)
        - Engine health decreases
        """
        return FaultEffects(
            oil_pressure_multiplier=1.0 - 0.60 * severity,  # Up to -60% pressure
            oil_pressure_offset=-0.5 * severity,              # Up to -0.5 bar
            oil_temp_multiplier=1.0 + 0.20 * severity,       # Up to +20% oil temp
            oil_temp_offset=12.0 * severity,                   # Up to +12°C
            vibration_multiplier=1.0 + 0.40 * severity,       # Up to +40% vibration
            vibration_offset=1.5 * severity,                   # Up to +1.5 mm/s
            efficiency_multiplier=1.0 - 0.10 * severity,
            degradation_index=severity * 0.7,
            fault_type=FaultType.OIL_PRESSURE_LOSS,
        )

    def _misfire_effects(self, severity: float) -> FaultEffects:
        """
        Misfire: intermittent combustion failure.

        - RPM instability (jitter)
        - EGT fluctuation
        - Vibration increases
        - Fuel efficiency decreases
        """
        return FaultEffects(
            rpm_multiplier=1.0 - 0.05 * severity,        # Slight RPM drop
            rpm_noise=80.0 * severity,                     # Up to ±80 RPM jitter
            egt_noise=40.0 * severity,                     # Up to ±40°C EGT noise
            vibration_multiplier=1.0 + 0.50 * severity,   # Up to +50% vibration
            vibration_offset=1.0 * severity,               # Up to +1.0 mm/s
            fuel_multiplier=1.0 + 0.20 * severity,        # Up to +20% fuel waste
            efficiency_multiplier=1.0 - 0.20 * severity,
            degradation_index=severity * 0.5,
            fault_type=FaultType.MISFIRE,
        )

    def _bearing_degradation_effects(self, severity: float) -> FaultEffects:
        """
        Bearing degradation: progressive mechanical wear.

        - Vibration increases significantly (primary indicator)
        - Oil temperature increases
        - RPM stability decreases
        - Engine efficiency decreases
        """
        return FaultEffects(
            vibration_multiplier=1.0 + 1.0 * severity,    # Up to 2x vibration
            vibration_offset=3.0 * severity,                # Up to +3.0 mm/s
            oil_temp_multiplier=1.0 + 0.15 * severity,    # Up to +15% oil temp
            oil_temp_offset=10.0 * severity,                # Up to +10°C
            rpm_noise=40.0 * severity,                      # Up to ±40 RPM jitter
            efficiency_multiplier=1.0 - 0.12 * severity,
            degradation_index=severity * 0.9,
            fault_type=FaultType.BEARING_DEGRADATION,
        )

    def get_status_dict(self) -> dict:
        """Return fault status as a dictionary."""
        return {
            "is_active": self._is_active,
            "fault_type": self._active_fault.fault_type.value,
            "target_severity": round(self._active_fault.target_severity, 2),
            "current_severity": round(self._active_fault.current_severity, 4),
        }

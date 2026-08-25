"""
ground_truth.py — Ground truth assembly for dataset generation.

Combines degradation state, sensor fault state, and true engine values
into a single ground-truth record for each timestep.

The ground truth is the simulation's internal knowledge — it represents
what is actually happening to the engine, not what the sensors report.

Label appropriately as: Prototype Engine Health Index
Do not claim it is a certified aerospace health metric.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class GroundTruthRecord:
    """
    Complete ground-truth record for a single timestep.

    Contains the simulation's internal state that the ML model
    will use as supervised targets.
    """
    # Degradation / Health
    degradation_index: float = 0.0
    health_score: float = 1.0
    degradation_category: str = "HEALTHY"

    # RUL
    rul_seconds: float = -1.0
    rul_hours: float = -1.0
    failure_time: float = -1.0
    is_failure: bool = False

    # Engine fault
    fault_type: str = "NONE"
    fault_severity: float = 0.0

    # Sensor fault
    sensor_fault: bool = False
    sensor_fault_type: str = "NONE"
    sensor_fault_severity: float = 0.0

    # True engine values (before any sensor corruption)
    true_rpm: float = 0.0
    true_cht: float = 0.0
    true_egt: float = 0.0
    true_oil_pressure: float = 0.0
    true_oil_temperature: float = 0.0
    true_fuel_flow: float = 0.0
    true_vibration: float = 0.0

    def to_dict(self, include_true_values: bool = False) -> dict:
        """
        Convert to flat dictionary for dataset row.

        Args:
            include_true_values: If True, include true_* sensor values.
        """
        d = {
            "degradation_index": round(self.degradation_index, 6),
            "health_score": round(self.health_score, 6),
            "degradation_category": self.degradation_category,
            "rul_seconds": round(self.rul_seconds, 1),
            "rul_hours": round(self.rul_hours, 4),
            "failure_time": round(self.failure_time, 1),
            "is_failure": self.is_failure,
            "fault_type": self.fault_type,
            "fault_severity": round(self.fault_severity, 4),
            "sensor_fault": self.sensor_fault,
            "sensor_fault_type": self.sensor_fault_type,
            "sensor_fault_severity": round(self.sensor_fault_severity, 4),
        }
        if include_true_values:
            d.update({
                "true_rpm": round(self.true_rpm, 1),
                "true_cht": round(self.true_cht, 1),
                "true_egt": round(self.true_egt, 1),
                "true_oil_pressure": round(self.true_oil_pressure, 2),
                "true_oil_temperature": round(self.true_oil_temperature, 1),
                "true_fuel_flow": round(self.true_fuel_flow, 1),
                "true_vibration": round(self.true_vibration, 2),
            })
        return d


class GroundTruthGenerator:
    """
    Assembles ground truth from simulation components.

    Combines data from:
    - DegradationTrajectory (health, degradation, RUL)
    - SensorFaultManager (sensor fault state)
    - Engine model (true sensor values)
    """

    def assemble(
        self,
        degradation_state: dict,
        sensor_fault_state: dict,
        true_engine_values: dict,
        fault_manager_state: dict,
    ) -> GroundTruthRecord:
        """
        Assemble a complete ground-truth record from component states.

        Args:
            degradation_state: From DegradationTrajectory.current_state.to_dict()
            sensor_fault_state: From SensorFaultManager state
            true_engine_values: True (pre-noise) engine sensor values
            fault_manager_state: From FaultManager.get_status_dict()

        Returns:
            Complete GroundTruthRecord.
        """
        record = GroundTruthRecord(
            # Degradation
            degradation_index=degradation_state.get("degradation_index", 0.0),
            health_score=degradation_state.get("health_score", 1.0),
            degradation_category=degradation_state.get("degradation_category", "HEALTHY"),
            rul_seconds=degradation_state.get("rul_seconds", -1.0),
            rul_hours=degradation_state.get("rul_hours", -1.0),
            failure_time=degradation_state.get("failure_time", -1.0),
            is_failure=degradation_state.get("is_failure", False),

            # Engine fault
            fault_type=fault_manager_state.get("fault_type", "NONE"),
            fault_severity=fault_manager_state.get("current_severity", 0.0),

            # Sensor fault
            sensor_fault=sensor_fault_state.get("sensor_fault", False),
            sensor_fault_type=sensor_fault_state.get("sensor_fault_type", "NONE"),
            sensor_fault_severity=sensor_fault_state.get("sensor_fault_severity", 0.0),

            # True values
            true_rpm=true_engine_values.get("rpm", 0.0),
            true_cht=true_engine_values.get("cht", 0.0),
            true_egt=true_engine_values.get("egt", 0.0),
            true_oil_pressure=true_engine_values.get("oil_pressure", 0.0),
            true_oil_temperature=true_engine_values.get("oil_temperature", 0.0),
            true_fuel_flow=true_engine_values.get("fuel_flow", 0.0),
            true_vibration=true_engine_values.get("vibration", 0.0),
        )

        return record

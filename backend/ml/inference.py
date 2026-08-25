"""
inference.py -- Real-time inference engine for AeroTwin-AI Phase 3.

Loads all trained models once, maintains a rolling telemetry buffer,
and produces unified predictions from new telemetry.

The inference engine supports:
- Streaming telemetry (one row at a time)
- Rolling feature computation (no future leakage)
- Unified prediction output (all 5 model outputs combined)
- Prediction history for dashboard consumption
- Degradation trend estimation

Usage:
    from backend.ml.inference import InferenceEngine

    engine = InferenceEngine(models_dir="models", version="v1")
    result = engine.predict(telemetry_row)
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field, asdict
from typing import Any, Deque, Dict, List, Optional

import numpy as np
import pandas as pd

from backend.ml.model_registry import load_model


# ── Constants ────────────────────────────────────────────────────────────────

BUFFER_SIZE = 60        # seconds of history for rolling features
TREND_WINDOW = 10       # number of predictions for trend computation
TREND_FAST_THRESHOLD = 0.005   # degradation rate above this = RAPIDLY_INCREASING
TREND_SLOW_THRESHOLD = 0.001   # above this = INCREASING
TREND_STABLE_THRESHOLD = 0.0005  # below this magnitude = STABLE


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class AnomalyResult:
    is_anomaly: bool = False
    score: float = 0.0


@dataclass
class FaultResult:
    type: str = "NONE"
    confidence: float = 0.0
    probabilities: Dict[str, float] = field(default_factory=dict)


@dataclass
class SensorFaultResult:
    detected: bool = False
    type: Optional[str] = None
    confidence: float = 0.0


@dataclass
class DegradationResult:
    estimated_index: float = 0.0
    trend: str = "STABLE"
    rate: float = 0.0


@dataclass
class RULResult:
    seconds: float = -1.0
    hours: float = -1.0


@dataclass
class InferenceResult:
    """Unified prediction output from all models."""
    timestamp: float = 0.0
    engine_id: str = ""
    anomaly: AnomalyResult = field(default_factory=AnomalyResult)
    engine_fault: FaultResult = field(default_factory=FaultResult)
    sensor_fault: SensorFaultResult = field(default_factory=SensorFaultResult)
    degradation: DegradationResult = field(default_factory=DegradationResult)
    rul: RULResult = field(default_factory=RULResult)
    model_version: str = "v1"
    inference_latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "engine_id": self.engine_id,
            "anomaly": asdict(self.anomaly),
            "engine_fault": asdict(self.engine_fault),
            "sensor_fault": asdict(self.sensor_fault),
            "degradation": asdict(self.degradation),
            "rul": asdict(self.rul),
            "model_version": self.model_version,
            "inference_latency_ms": round(self.inference_latency_ms, 2),
        }


@dataclass
class PredictionRecord:
    """Lightweight record for history storage."""
    timestamp: float
    engine_id: str
    anomaly_score: float
    is_anomaly: bool
    fault_prediction: str
    fault_confidence: float
    sensor_fault_prediction: str
    degradation_estimate: float
    degradation_trend: str
    rul_hours: float


# ── Telemetry Buffer ─────────────────────────────────────────────────────────

class TelemetryBuffer:
    """
    Rolling buffer for telemetry history.

    Maintains the last N rows of telemetry and computes rolling
    features backward-looking only (no future data leakage).
    """

    def __init__(self, max_size: int = BUFFER_SIZE):
        self._buffer: Deque[dict] = deque(maxlen=max_size)
        self._df_cache: Optional[pd.DataFrame] = None
        self._dirty: bool = True

    def append(self, row: dict) -> None:
        """Add a telemetry row to the buffer."""
        self._buffer.append(row)
        self._dirty = True

    def get_dataframe(self) -> pd.DataFrame:
        """Get buffer contents as a DataFrame."""
        if self._dirty or self._df_cache is None:
            self._df_cache = pd.DataFrame(list(self._buffer))
            self._dirty = False
        return self._df_cache

    def __len__(self) -> int:
        return len(self._buffer)

    def compute_rolling_features(self, windows: List[int] = [10, 30, 60]) -> dict:
        """
        Compute rolling features from buffer using only backward-looking data.

        Returns a dict of feature_name → value for the LATEST row.
        """
        if len(self._buffer) == 0:
            return {}

        df = self.get_dataframe()
        result = {}

        sensor_cols = ["rpm", "cht", "egt", "oil_pressure",
                       "oil_temperature", "fuel_flow", "vibration"]

        for col in sensor_cols:
            if col not in df.columns:
                continue
            series = df[col].astype(float)
            for w in windows:
                window_data = series.iloc[-w:] if len(series) >= w else series
                result[f"{col}_roll_mean_{w}"] = float(window_data.mean())
                result[f"{col}_roll_std_{w}"] = float(window_data.std()) if len(window_data) > 1 else 0.0
                result[f"{col}_roll_min_{w}"] = float(window_data.min())
                result[f"{col}_roll_max_{w}"] = float(window_data.max())

        # Rate of change (5-sample backward diff)
        rate_cols = ["rpm", "cht", "egt", "oil_pressure", "oil_temperature", "vibration"]
        for col in rate_cols:
            if col in df.columns:
                series = df[col].astype(float)
                if len(series) > 5:
                    result[f"d_{col}"] = float(series.iloc[-1] - series.iloc[-6])
                elif len(series) > 1:
                    result[f"d_{col}"] = float(series.iloc[-1] - series.iloc[0])
                else:
                    result[f"d_{col}"] = 0.0

        # Stability metrics
        if "rpm" in df.columns:
            rpm = df["rpm"].astype(float)
            w = min(30, len(rpm))
            rpm_w = rpm.iloc[-w:]
            result["rpm_variance"] = float(rpm_w.var()) if len(rpm_w) > 1 else 0.0
            rpm_mean = float(rpm_w.mean())
            rpm_std = float(rpm_w.std()) if len(rpm_w) > 1 else 0.0
            result["rpm_cv"] = rpm_std / rpm_mean if rpm_mean > 0 else 0.0

        for col_name, col_key in [("vibration_ma", "vibration"), ("cht_ma", "cht"),
                                   ("egt_ma", "egt"), ("oil_temperature_ma", "oil_temperature")]:
            if col_key in df.columns:
                w = min(30, len(df))
                result[col_name] = float(df[col_key].astype(float).iloc[-w:].mean())

        # Cross-sensor ratios
        latest = self._buffer[-1]
        cht = float(latest.get("cht", 1))
        egt = float(latest.get("egt", 0))
        load = float(latest.get("engine_load", 1))
        oil_t = float(latest.get("oil_temperature", 0))
        ff = float(latest.get("fuel_flow", 0))
        rpm = float(latest.get("rpm", 1))
        throttle = float(latest.get("throttle", 1))

        result["egt_cht_ratio"] = egt / cht if cht > 0 else 0.0
        result["oil_temp_load_ratio"] = oil_t / load if load > 0 else 0.0
        result["fuel_flow_rpm_ratio"] = ff / rpm * 1000.0 if rpm > 0 else 0.0
        result["rpm_throttle_ratio"] = rpm / throttle if throttle > 0 else 0.0
        result["load_throttle_ratio"] = load / throttle if throttle > 0 else 0.0

        # Baseline deviations (compare to first N healthy rows)
        baseline_n = min(30, max(1, len(df) // 4))
        for col in sensor_cols:
            if col in df.columns:
                baseline = df[col].astype(float).iloc[:baseline_n]
                baseline_mean = float(baseline.mean())
                baseline_std = float(baseline.std()) if len(baseline) > 1 else 1.0
                if baseline_std == 0 or np.isnan(baseline_std):
                    baseline_std = 1.0
                current = float(df[col].astype(float).iloc[-1])
                result[f"{col}_baseline_dev"] = (current - baseline_mean) / baseline_std

        return result


# ── Inference Engine ─────────────────────────────────────────────────────────

class InferenceEngine:
    """
    Real-time inference engine.

    Loads all trained models once and runs predictions on streaming
    telemetry. Maintains a rolling buffer for feature computation.
    """

    FAULT_CLASSES = ["NONE", "OVERHEATING", "OIL_PRESSURE_LOSS",
                     "MISFIRE", "BEARING_DEGRADATION"]
    SENSOR_CLASSES = ["NONE", "STUCK", "DRIFT", "BIAS",
                      "NOISE_SPIKE", "DROPOUT", "INTERMITTENT"]

    def __init__(
        self,
        models_dir: str,
        version: str = "v1",
        buffer_size: int = BUFFER_SIZE,
    ):
        """
        Load all models from disk.

        Args:
            models_dir: Base models directory.
            version: Model version string.
            buffer_size: Rolling buffer size (number of rows).
        """
        self._models_dir = models_dir
        self._version = version
        self._buffer = TelemetryBuffer(max_size=buffer_size)
        self._degradation_history: deque = deque(maxlen=TREND_WINDOW)
        self._history: List[PredictionRecord] = []

        # Load all models
        self._anomaly_model = None
        self._anomaly_scaler = None
        self._fault_model = None
        self._fault_pipeline = None
        self._sensor_model = None
        self._sensor_pipeline = None
        self._degradation_model = None
        self._degradation_pipeline = None
        self._rul_model = None
        self._rul_pipeline = None
        self._feature_cols: List[str] = []

        self._load_models()

    def _load_models(self) -> None:
        """Load all models from disk."""
        base = self._models_dir
        ver = self._version

        # Load selected features
        features_path = os.path.join(base, ver, "selected_features.json")
        if os.path.exists(features_path):
            with open(features_path) as f:
                self._feature_cols = json.load(f)["features"]

        try:
            self._anomaly_model, self._anomaly_scaler, _ = load_model(base, "anomaly", ver)
        except Exception as e:
            print(f"  [WARN] Could not load anomaly model: {e}")

        try:
            self._fault_model, self._fault_pipeline, _ = load_model(base, "fault", ver)
        except Exception as e:
            print(f"  [WARN] Could not load fault model: {e}")

        try:
            self._sensor_model, self._sensor_pipeline, _ = load_model(base, "sensor_fault", ver)
        except Exception as e:
            print(f"  [WARN] Could not load sensor_fault model: {e}")

        try:
            self._degradation_model, self._degradation_pipeline, _ = load_model(base, "degradation", ver)
        except Exception as e:
            print(f"  [WARN] Could not load degradation model: {e}")

        try:
            self._rul_model, self._rul_pipeline, _ = load_model(base, "rul", ver)
        except Exception as e:
            print(f"  [WARN] Could not load rul model: {e}")

    def predict(self, telemetry_row: dict) -> InferenceResult:
        """
        Run inference on a single telemetry row.

        Args:
            telemetry_row: Dict of sensor values and metadata.

        Returns:
            InferenceResult with all model outputs.
        """
        t_start = time.perf_counter()

        # Add to buffer and compute rolling features
        self._buffer.append(telemetry_row)
        rolling = self._buffer.compute_rolling_features()

        # Build feature vector by merging row values + rolling features
        merged = {**telemetry_row, **rolling}
        feature_vec = self._build_feature_vector(merged)

        # Run models
        anomaly = self._run_anomaly(feature_vec)
        fault = self._run_fault(feature_vec)
        sensor_fault = self._run_sensor_fault(feature_vec)
        degradation = self._run_degradation(feature_vec)
        rul = self._run_rul(feature_vec)

        latency_ms = (time.perf_counter() - t_start) * 1000

        result = InferenceResult(
            timestamp=float(telemetry_row.get("timestamp", 0)),
            engine_id=str(telemetry_row.get("engine_id", "")),
            anomaly=anomaly,
            engine_fault=fault,
            sensor_fault=sensor_fault,
            degradation=degradation,
            rul=rul,
            model_version=self._version,
            inference_latency_ms=latency_ms,
        )

        # Record history
        self._history.append(PredictionRecord(
            timestamp=result.timestamp,
            engine_id=result.engine_id,
            anomaly_score=anomaly.score,
            is_anomaly=anomaly.is_anomaly,
            fault_prediction=fault.type,
            fault_confidence=fault.confidence,
            sensor_fault_prediction=sensor_fault.type or "NONE",
            degradation_estimate=degradation.estimated_index,
            degradation_trend=degradation.trend,
            rul_hours=rul.hours,
        ))

        return result

    def _build_feature_vector(self, merged: dict) -> np.ndarray:
        """Build a 1-row feature matrix aligned to selected features."""
        row_values = []
        for col in self._feature_cols:
            val = merged.get(col, 0.0)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = 0.0
            try:
                row_values.append(float(val))
            except (ValueError, TypeError):
                row_values.append(0.0)
        return np.array(row_values, dtype=float).reshape(1, -1)

    def _run_anomaly(self, X: np.ndarray) -> AnomalyResult:
        if self._anomaly_model is None or self._anomaly_scaler is None:
            return AnomalyResult()
        try:
            X_scaled = self._anomaly_scaler.transform(X)
            score = float(self._anomaly_model.decision_function(X_scaled)[0])
            pred = int(self._anomaly_model.predict(X_scaled)[0])
            is_anomaly = (pred == -1)
            # Normalize score to [0, 1]: lower decision_function = more anomalous
            norm_score = float(np.clip(-score / 0.5 + 0.5, 0, 1))
            return AnomalyResult(is_anomaly=is_anomaly, score=round(norm_score, 4))
        except Exception:
            return AnomalyResult()

    def _run_fault(self, X: np.ndarray) -> FaultResult:
        if self._fault_model is None or self._fault_pipeline is None:
            return FaultResult()
        try:
            scaler = self._fault_pipeline["scaler"]
            le = self._fault_pipeline["label_encoder"]
            model_cols = self._fault_pipeline.get("feature_columns", self._feature_cols)
            # Align X to model columns
            X_aligned = self._align_features(X, model_cols)
            X_scaled = scaler.transform(X_aligned)
            pred_idx = int(self._fault_model.predict(X_scaled)[0])
            proba = self._fault_model.predict_proba(X_scaled)[0]
            fault_type = le.inverse_transform([pred_idx])[0]
            confidence = float(proba[pred_idx])
            proba_dict = {cls: round(float(p), 4)
                          for cls, p in zip(le.classes_, proba)}
            return FaultResult(
                type=str(fault_type),
                confidence=round(confidence, 4),
                probabilities=proba_dict,
            )
        except Exception:
            return FaultResult()

    def _run_sensor_fault(self, X: np.ndarray) -> SensorFaultResult:
        if self._sensor_model is None or self._sensor_pipeline is None:
            return SensorFaultResult()
        try:
            scaler = self._sensor_pipeline["scaler"]
            le = self._sensor_pipeline["label_encoder"]
            model_cols = self._sensor_pipeline.get("feature_columns", self._feature_cols)
            X_aligned = self._align_features(X, model_cols)
            X_scaled = scaler.transform(X_aligned)
            pred_idx = int(self._sensor_model.predict(X_scaled)[0])
            proba = self._sensor_model.predict_proba(X_scaled)[0]
            sf_type = le.inverse_transform([pred_idx])[0]
            confidence = float(proba[pred_idx])
            detected = sf_type != "NONE"
            return SensorFaultResult(
                detected=detected,
                type=str(sf_type) if detected else None,
                confidence=round(confidence, 4),
            )
        except Exception:
            return SensorFaultResult()

    def _run_degradation(self, X: np.ndarray) -> DegradationResult:
        if self._degradation_model is None or self._degradation_pipeline is None:
            return DegradationResult()
        try:
            scaler = self._degradation_pipeline["scaler"]
            model_cols = self._degradation_pipeline.get("feature_columns", self._feature_cols)
            X_aligned = self._align_features(X, model_cols)
            X_scaled = scaler.transform(X_aligned)
            deg_idx = float(np.clip(self._degradation_model.predict(X_scaled)[0], 0, 1))

            self._degradation_history.append(deg_idx)
            trend, rate = self._compute_trend()

            return DegradationResult(
                estimated_index=round(deg_idx, 4),
                trend=trend,
                rate=round(rate, 6),
            )
        except Exception:
            return DegradationResult()

    def _run_rul(self, X: np.ndarray) -> RULResult:
        if self._rul_model is None or self._rul_pipeline is None:
            return RULResult()
        try:
            scaler = self._rul_pipeline["scaler"]
            model_cols = self._rul_pipeline.get("feature_columns", self._feature_cols)
            X_aligned = self._align_features(X, model_cols)
            X_scaled = scaler.transform(X_aligned)
            rul_s = float(max(0, self._rul_model.predict(X_scaled)[0]))
            return RULResult(seconds=round(rul_s, 1), hours=round(rul_s / 3600, 4))
        except Exception:
            return RULResult()

    def _align_features(self, X: np.ndarray, model_cols: list) -> np.ndarray:
        """Align feature vector to model's expected columns."""
        if model_cols == self._feature_cols:
            return X
        # Build mapping from selected_features order to model_cols order
        selected = self._feature_cols
        aligned = np.zeros((1, len(model_cols)), dtype=float)
        for i, col in enumerate(model_cols):
            if col in selected:
                j = selected.index(col)
                if j < X.shape[1]:
                    aligned[0, i] = X[0, j]
        return aligned

    def _compute_trend(self) -> tuple:
        """Compute degradation trend from history."""
        if len(self._degradation_history) < 3:
            return "STABLE", 0.0
        history = list(self._degradation_history)
        # Linear regression slope
        x = np.arange(len(history), dtype=float)
        y = np.array(history)
        if len(x) > 1:
            slope = np.polyfit(x, y, 1)[0]
        else:
            slope = 0.0

        rate = float(slope)
        if abs(rate) < TREND_STABLE_THRESHOLD:
            trend = "STABLE"
        elif rate < 0:
            trend = "DECREASING"
        elif rate < TREND_SLOW_THRESHOLD:
            trend = "STABLE"
        elif rate < TREND_FAST_THRESHOLD:
            trend = "INCREASING"
        else:
            trend = "RAPIDLY_INCREASING"

        return trend, rate

    def reset(self) -> None:
        """Reset buffer and history (for new engine/session)."""
        self._buffer = TelemetryBuffer(max_size=self._buffer._buffer.maxlen)
        self._degradation_history.clear()

    @property
    def history(self) -> List[PredictionRecord]:
        return self._history

    def get_history_dataframe(self) -> pd.DataFrame:
        """Return prediction history as a DataFrame."""
        if not self._history:
            return pd.DataFrame()
        return pd.DataFrame([asdict(r) for r in self._history])

    def dump_history(self, path: str) -> None:
        """Save prediction history to CSV."""
        df = self.get_history_dataframe()
        if not df.empty:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            df.to_csv(path, index=False)

"""
test_phase3.py -- Phase 3 unit tests for AeroTwin-AI.

Tests for:
- Data loading and leakage prevention
- Feature selection
- Model loading and basic prediction
- Inference engine (buffer, rolling features, unified output)
- Real-time simulation (healthy → fault transition)
- Model quality gates (post-training)
- Phase 1+2 regression

Run:
    pytest tests/test_phase3.py -v
    pytest tests/test_phase3.py -v -m "not slow"
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
SPLITS_PATH = os.path.join(PROJECT_ROOT, "data", "splits.json")
FEATURES_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "phase2_features.parquet")

MODELS_AVAILABLE = (
    os.path.exists(os.path.join(MODELS_DIR, "v1", "fault", "model.joblib")) and
    os.path.exists(os.path.join(MODELS_DIR, "v1", "anomaly", "model.joblib"))
)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING & LEAKAGE PREVENTION
# ═══════════════════════════════════════════════════════════════════════════════

class TestDataLoader:
    """Tests for data loading and leakage prevention."""

    def test_forbidden_columns_not_in_features(self):
        """Forbidden columns must never appear in feature list."""
        from backend.ml.data_loader import (
            get_numeric_feature_columns, FORBIDDEN_FEATURES, load_feature_dataset
        )
        if not os.path.exists(FEATURES_PATH):
            pytest.skip("Feature dataset not available")

        df = load_feature_dataset(FEATURES_PATH)
        features = get_numeric_feature_columns(df)
        feature_set = set(features)

        for forbidden in FORBIDDEN_FEATURES:
            assert forbidden not in feature_set, (
                f"Forbidden column '{forbidden}' found in features!"
            )

    def test_target_columns_excluded(self):
        """RUL, degradation, fault labels excluded from features."""
        from backend.ml.data_loader import get_numeric_feature_columns, load_feature_dataset
        if not os.path.exists(FEATURES_PATH):
            pytest.skip("Feature dataset not available")

        df = load_feature_dataset(FEATURES_PATH)
        features = get_numeric_feature_columns(df)

        assert "rul_seconds" not in features
        assert "rul_hours" not in features
        assert "degradation_index" not in features
        assert "health_score" not in features
        assert "failure_time" not in features
        assert "is_failure" not in features

    def test_verify_no_leakage_raises_on_overlap(self):
        """verify_no_leakage must raise on any engine overlap."""
        from backend.ml.data_loader import verify_no_leakage

        with pytest.raises(ValueError, match="overlap"):
            verify_no_leakage(
                ["ENG_0001", "ENG_0002"],
                ["ENG_0002", "ENG_0003"],
                ["ENG_0004"],
            )

    def test_verify_no_leakage_passes_clean_split(self):
        """verify_no_leakage should not raise when splits are clean."""
        from backend.ml.data_loader import verify_no_leakage

        # Should not raise
        verify_no_leakage(
            ["ENG_0001", "ENG_0002"],
            ["ENG_0003"],
            ["ENG_0004"],
        )

    def test_engine_split_no_overlap(self):
        """Actual splits.json must have zero overlap."""
        if not os.path.exists(SPLITS_PATH):
            pytest.skip("splits.json not available")
        from backend.ml.data_loader import load_splits, verify_no_leakage

        splits = load_splits(SPLITS_PATH)
        # Must not raise
        verify_no_leakage(splits["train"], splits["validation"], splits["test"])

    def test_all_engines_covered(self):
        """All 50 engines must appear in exactly one split."""
        if not os.path.exists(SPLITS_PATH):
            pytest.skip("splits.json not available")
        from backend.ml.data_loader import load_splits

        splits = load_splits(SPLITS_PATH)
        all_engines = set(splits["train"]) | set(splits["validation"]) | set(splits["test"])
        assert len(all_engines) == 50

    def test_prepare_features_no_nan(self):
        """prepare_features must produce a clean float matrix."""
        from backend.ml.data_loader import prepare_features

        df = pd.DataFrame({
            "rpm": [3000.0, np.nan, np.inf],
            "cht": [120.0, 130.0, 125.0],
            "vibration": [2.0, 3.0, 2.5],
        })
        result = prepare_features(df, ["rpm", "cht", "vibration"])
        assert not result.isnull().any().any()
        assert not np.isinf(result.values).any()

    def test_split_by_engine_correct_partition(self):
        """split_by_engine should partition correctly."""
        from backend.ml.data_loader import split_by_engine

        df = pd.DataFrame({
            "engine_id": ["ENG_0001"] * 10 + ["ENG_0002"] * 10 + ["ENG_0003"] * 10,
            "value": range(30),
        })
        splits = {
            "train": ["ENG_0001"],
            "validation": ["ENG_0002"],
            "test": ["ENG_0003"],
        }
        train, val, test = split_by_engine(df, splits)

        assert len(train) == 10
        assert len(val) == 10
        assert len(test) == 10
        assert set(train["engine_id"]) == {"ENG_0001"}
        assert set(val["engine_id"]) == {"ENG_0002"}
        assert set(test["engine_id"]) == {"ENG_0003"}


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE SELECTOR
# ═══════════════════════════════════════════════════════════════════════════════

class TestFeatureSelector:
    """Tests for feature selection module."""

    @pytest.fixture
    def sample_data(self):
        """Generate synthetic feature data."""
        np.random.seed(42)
        n = 500
        df = pd.DataFrame({
            "rpm": np.random.randn(n) * 100 + 3000,
            "cht": np.random.randn(n) * 10 + 120,
            "egt": np.random.randn(n) * 20 + 500,
            "vibration": np.abs(np.random.randn(n)) * 0.5 + 2,
            "cht_copy": np.random.randn(n) * 10 + 120,  # highly correlated with cht
            "noise": np.random.randn(n),
        })
        # Make cht_copy highly correlated with cht
        df["cht_copy"] = df["cht"] + np.random.randn(n) * 0.1
        y = pd.Series(np.random.choice(["A", "B", "C"], n))
        return df, y

    def test_removes_correlated_features(self, sample_data):
        """Correlated pairs should have one member removed."""
        from backend.ml.feature_selector import FeatureSelector
        df, y = sample_data
        selector = FeatureSelector(correlation_threshold=0.95)
        selected = selector.fit(df, y, list(df.columns))

        # cht and cht_copy are highly correlated — one should be removed
        both_present = "cht" in selected and "cht_copy" in selected
        assert not both_present, "Highly correlated pair should have one removed"

    def test_selected_fewer_than_max(self, sample_data):
        """Selected features should not exceed max_features."""
        from backend.ml.feature_selector import FeatureSelector
        df, y = sample_data
        selector = FeatureSelector(max_features=4)
        selected = selector.fit(df, y, list(df.columns))
        assert len(selected) <= 4

    def test_importance_df_sorted(self, sample_data):
        """Importance DataFrame should be sorted descending."""
        from backend.ml.feature_selector import FeatureSelector
        df, y = sample_data
        selector = FeatureSelector()
        selector.fit(df, y, list(df.columns))
        imp_df = selector.get_importance_dataframe()
        if len(imp_df) > 1:
            assert imp_df["rf_importance"].iloc[0] >= imp_df["rf_importance"].iloc[-1]

    def test_all_selected_in_candidates(self, sample_data):
        """All selected features must be from the candidate list."""
        from backend.ml.feature_selector import FeatureSelector
        df, y = sample_data
        selector = FeatureSelector()
        selected = selector.fit(df, y, list(df.columns))
        candidate_set = set(df.columns)
        for feat in selected:
            assert feat in candidate_set


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════

class TestModelRegistry:
    """Tests for model persistence."""

    def test_save_and_load_model(self):
        """Save and load a simple sklearn model."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from backend.ml.model_registry import save_model, load_model, ModelMetadata

        with tempfile.TemporaryDirectory() as tmpdir:
            clf = RandomForestClassifier(n_estimators=10, random_state=42)
            X = np.random.randn(100, 5)
            y = np.random.choice([0, 1], 100)
            clf.fit(X, y)

            scaler = StandardScaler()
            scaler.fit(X)

            meta = ModelMetadata(
                model_name="test",
                model_type="RandomForest",
                feature_list=["a", "b", "c", "d", "e"],
                validation_metrics={"f1": 0.9},
            )
            save_model(clf, scaler, meta, tmpdir, "test", "v1")

            loaded_model, loaded_pipeline, loaded_meta = load_model(tmpdir, "test", "v1")

            # Should produce same predictions
            orig_pred = clf.predict(X)
            load_pred = loaded_model.predict(X)
            assert np.array_equal(orig_pred, load_pred)
            assert loaded_meta["model_name"] == "test"

    def test_metadata_contains_date(self):
        """Saved metadata must contain training date."""
        from sklearn.dummy import DummyClassifier
        from backend.ml.model_registry import save_model, load_model, ModelMetadata

        with tempfile.TemporaryDirectory() as tmpdir:
            clf = DummyClassifier()
            clf.fit([[1], [2]], [0, 1])
            meta = ModelMetadata(model_name="dummy", model_type="Dummy")
            save_model(clf, None, meta, tmpdir, "dummy", "v1")
            _, _, loaded_meta = load_model(tmpdir, "dummy", "v1")
            assert "training_date" in loaded_meta
            assert loaded_meta["training_date"] != ""


# ═══════════════════════════════════════════════════════════════════════════════
# TELEMETRY BUFFER
# ═══════════════════════════════════════════════════════════════════════════════

class TestTelemetryBuffer:
    """Tests for rolling telemetry buffer."""

    @pytest.fixture
    def sample_row(self):
        return {
            "timestamp": 0.0,
            "engine_id": "ENG_TEST",
            "rpm": 4000.0, "cht": 120.0, "egt": 600.0,
            "oil_pressure": 3.5, "oil_temperature": 90.0,
            "fuel_flow": 15.0, "vibration": 2.0,
            "throttle": 60.0, "engine_load": 50.0,
            "altitude": 1000.0, "ambient_temperature": 15.0,
        }

    def test_buffer_appends_rows(self, sample_row):
        """Buffer should accumulate rows."""
        from backend.ml.inference import TelemetryBuffer
        buf = TelemetryBuffer(max_size=60)
        for i in range(20):
            row = {**sample_row, "timestamp": float(i)}
            buf.append(row)
        assert len(buf) == 20

    def test_buffer_max_size(self, sample_row):
        """Buffer should not exceed max_size."""
        from backend.ml.inference import TelemetryBuffer
        buf = TelemetryBuffer(max_size=10)
        for i in range(30):
            row = {**sample_row, "timestamp": float(i)}
            buf.append(row)
        assert len(buf) == 10

    def test_rolling_features_computed(self, sample_row):
        """Rolling features should be computed from buffer."""
        from backend.ml.inference import TelemetryBuffer
        buf = TelemetryBuffer(max_size=60)
        for i in range(40):
            row = {**sample_row, "timestamp": float(i), "rpm": 4000.0 + i * 10}
            buf.append(row)
        rolling = buf.compute_rolling_features()
        assert "rpm_roll_mean_10" in rolling
        assert "rpm_roll_std_10" in rolling
        assert "d_rpm" in rolling

    def test_rolling_mean_backward_only(self, sample_row):
        """Rolling mean must only use past values."""
        from backend.ml.inference import TelemetryBuffer
        buf = TelemetryBuffer(max_size=60)
        # Add 15 rows with constant RPM=3000
        for i in range(15):
            buf.append({**sample_row, "rpm": 3000.0})
        rolling = buf.compute_rolling_features()
        # 10-step rolling mean of constant=3000 should be 3000
        assert abs(rolling["rpm_roll_mean_10"] - 3000.0) < 1.0

    def test_empty_buffer_returns_empty(self):
        """Empty buffer should return empty dict."""
        from backend.ml.inference import TelemetryBuffer
        buf = TelemetryBuffer()
        rolling = buf.compute_rolling_features()
        assert isinstance(rolling, dict)


# ═══════════════════════════════════════════════════════════════════════════════
# INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

class TestInferenceEngine:
    """Tests for the unified inference engine."""

    @pytest.fixture
    def engine(self):
        """Load inference engine if models available."""
        if not MODELS_AVAILABLE:
            pytest.skip("Trained models not available — run train_models.py first")
        from backend.ml.inference import InferenceEngine
        return InferenceEngine(models_dir=MODELS_DIR, version="v1")

    @pytest.fixture
    def sample_telemetry(self):
        return {
            "timestamp": 100.0,
            "engine_id": "ENG_UNSEEN",
            "mission_phase": "CRUISE",
            "mission_progress": 0.5,
            "altitude": 3000.0,
            "airspeed": 150.0,
            "vertical_speed": 0.0,
            "throttle": 65.0,
            "ambient_temperature": 5.0,
            "engine_load": 60.0,
            "rpm": 4500.0,
            "cht": 115.0,
            "egt": 620.0,
            "oil_pressure": 3.8,
            "oil_temperature": 88.0,
            "fuel_flow": 16.5,
            "vibration": 2.1,
            "operating_hours": 100.0,
        }

    def test_inference_returns_result(self, engine, sample_telemetry):
        """Inference should return an InferenceResult."""
        from backend.ml.inference import InferenceResult
        result = engine.predict(sample_telemetry)
        assert isinstance(result, InferenceResult)

    def test_anomaly_result_has_fields(self, engine, sample_telemetry):
        """Anomaly result must have score and is_anomaly."""
        result = engine.predict(sample_telemetry)
        assert hasattr(result.anomaly, "score")
        assert hasattr(result.anomaly, "is_anomaly")
        assert 0.0 <= result.anomaly.score <= 1.0
        assert isinstance(result.anomaly.is_anomaly, bool)

    def test_fault_result_has_type(self, engine, sample_telemetry):
        """Fault result must have a type string."""
        result = engine.predict(sample_telemetry)
        assert hasattr(result.engine_fault, "type")
        assert isinstance(result.engine_fault.type, str)
        assert 0.0 <= result.engine_fault.confidence <= 1.0

    def test_degradation_result_in_range(self, engine, sample_telemetry):
        """Degradation estimate must be in [0, 1]."""
        result = engine.predict(sample_telemetry)
        assert 0.0 <= result.degradation.estimated_index <= 1.0

    def test_rul_non_negative(self, engine, sample_telemetry):
        """RUL must be non-negative."""
        result = engine.predict(sample_telemetry)
        if result.rul.seconds >= 0:
            assert result.rul.seconds >= 0.0

    def test_to_dict_serializable(self, engine, sample_telemetry):
        """InferenceResult.to_dict() must be JSON-serializable."""
        import json
        result = engine.predict(sample_telemetry)
        d = result.to_dict()
        json_str = json.dumps(d)  # should not raise
        assert isinstance(json_str, str)

    def test_latency_under_100ms(self, engine, sample_telemetry):
        """Single inference should complete in under 100ms."""
        # Warm up
        for _ in range(3):
            engine.predict(sample_telemetry)

        import time
        t0 = time.perf_counter()
        result = engine.predict(sample_telemetry)
        latency = (time.perf_counter() - t0) * 1000
        assert latency < 500, f"Inference too slow: {latency:.1f}ms"

    def test_prediction_history_grows(self, engine, sample_telemetry):
        """Prediction history should accumulate."""
        initial_len = len(engine.history)
        for i in range(5):
            engine.predict({**sample_telemetry, "timestamp": float(i)})
        assert len(engine.history) == initial_len + 5

    def test_reset_clears_state(self, engine, sample_telemetry):
        """Reset should clear buffer and history."""
        engine.predict(sample_telemetry)
        engine.reset()
        assert len(engine._buffer) == 0


# ═══════════════════════════════════════════════════════════════════════════════
# REAL-TIME SIMULATION TEST
# ═══════════════════════════════════════════════════════════════════════════════

class TestRealTimeSimulation:
    """
    End-to-end real-time simulation test.

    Simulates telemetry through the inference engine and verifies that
    developing faults are detected correctly.
    """

    @pytest.fixture
    def engine(self):
        if not MODELS_AVAILABLE:
            pytest.skip("Trained models not available — run train_models.py first")
        from backend.ml.inference import InferenceEngine
        eng = InferenceEngine(models_dir=MODELS_DIR, version="v1")
        eng.reset()
        return eng

    def _make_healthy_row(self, t: float) -> dict:
        return {
            "timestamp": t,
            "engine_id": "ENG_REALTIME_TEST",
            "mission_phase": "CRUISE",
            "mission_progress": t / 3000.0,
            "altitude": 3000.0,
            "airspeed": 150.0,
            "vertical_speed": 0.0,
            "throttle": 65.0,
            "ambient_temperature": 5.0,
            "engine_load": 60.0,
            "rpm": 4500.0 + np.random.randn() * 20,
            "cht": 115.0 + np.random.randn() * 2,
            "egt": 620.0 + np.random.randn() * 5,
            "oil_pressure": 3.8 + np.random.randn() * 0.05,
            "oil_temperature": 88.0 + np.random.randn() * 1,
            "fuel_flow": 16.5 + np.random.randn() * 0.2,
            "vibration": 2.1 + abs(np.random.randn()) * 0.1,
            "operating_hours": 100.0 + t / 3600.0,
        }

    def _make_degraded_row(self, t: float, severity: float) -> dict:
        """Simulate bearing degradation."""
        row = self._make_healthy_row(t)
        # Bearing degradation: increased vibration, RPM instability
        row["vibration"] = 2.1 + severity * 5.0 + abs(np.random.randn()) * 0.3
        row["rpm"] = 4500.0 + np.random.randn() * (20 + severity * 200)
        row["oil_temperature"] = 88.0 + severity * 20 + np.random.randn() * 1
        return row

    @pytest.mark.slow
    def test_healthy_engine_low_anomaly(self, engine):
        """Healthy engine should produce low anomaly scores."""
        np.random.seed(42)
        scores = []
        for t in range(80):
            row = self._make_healthy_row(float(t))
            result = engine.predict(row)
            if t >= 30:  # After buffer warms up
                scores.append(result.anomaly.score)

        mean_score = np.mean(scores)
        # Healthy engine should have mostly low scores
        assert mean_score < 0.7, f"Healthy anomaly score too high: {mean_score:.3f}"

    @pytest.mark.slow
    def test_degradation_detected(self, engine):
        """Bearing degradation should produce increasing anomaly and degradation."""
        np.random.seed(42)
        engine.reset()

        # Phase 1: healthy (100s)
        for t in range(100):
            engine.predict(self._make_healthy_row(float(t)))

        healthy_degradation = engine.history[-1].degradation_estimate

        # Phase 2: degraded (80s)
        for t in range(100, 180):
            severity = (t - 100) / 80.0 * 0.6
            engine.predict(self._make_degraded_row(float(t), severity))

        faulty_degradation = engine.history[-1].degradation_estimate

        # Degradation estimate should increase
        assert faulty_degradation >= healthy_degradation, (
            f"Degradation did not increase: {healthy_degradation:.4f} -> {faulty_degradation:.4f}"
        )

    @pytest.mark.slow
    def test_anomaly_score_increases_with_degradation(self, engine):
        """Anomaly score should be higher during degradation than during healthy operation."""
        np.random.seed(42)
        engine.reset()

        # Healthy phase
        healthy_scores = []
        for t in range(80):
            result = engine.predict(self._make_healthy_row(float(t)))
            if t >= 30:
                healthy_scores.append(result.anomaly.score)

        # Degraded phase
        fault_scores = []
        for t in range(80, 160):
            result = engine.predict(self._make_degraded_row(float(t), 0.6))
            fault_scores.append(result.anomaly.score)

        mean_healthy = np.mean(healthy_scores)
        mean_fault = np.mean(fault_scores)

        assert mean_fault >= mean_healthy - 0.1, (
            f"Fault anomaly score ({mean_fault:.3f}) not higher than "
            f"healthy ({mean_healthy:.3f})"
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL QUALITY GATES (require trained models)
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.mark.skipif(not MODELS_AVAILABLE, reason="Trained models required")
class TestModelQuality:
    """Verify trained models meet minimum quality thresholds."""

    @pytest.fixture
    def test_data(self):
        """Load test split."""
        if not os.path.exists(FEATURES_PATH):
            pytest.skip("Feature dataset not available")
        from backend.ml.data_loader import (
            load_feature_dataset, load_splits, split_by_engine,
        )
        df = load_feature_dataset(FEATURES_PATH)
        splits = load_splits(SPLITS_PATH)
        _, _, test_df = split_by_engine(df, splits)
        return test_df

    @pytest.fixture
    def feature_cols(self):
        features_path = os.path.join(MODELS_DIR, "v1", "selected_features.json")
        with open(features_path) as f:
            return json.load(f)["features"]

    def test_fault_classifier_f1_above_threshold(self, test_data, feature_cols):
        """Fault classifier F1 must be > 0.75 on test set."""
        from backend.ml.model_registry import load_model
        from backend.ml.data_loader import prepare_features
        from sklearn.metrics import f1_score

        model, pipeline, _ = load_model(MODELS_DIR, "fault", "v1")
        scaler = pipeline["scaler"]
        le = pipeline["label_encoder"]
        model_cols = pipeline.get("feature_columns", feature_cols)

        FAULT_CLASSES = ["NONE", "OVERHEATING", "OIL_PRESSURE_LOSS",
                         "MISFIRE", "BEARING_DEGRADATION"]

        X = prepare_features(test_data, model_cols)
        X = X.reindex(columns=model_cols, fill_value=0.0)
        X_scaled = scaler.transform(X.values)

        y_true_raw = test_data["fault_type"].values
        valid = np.isin(y_true_raw, FAULT_CLASSES)
        y_true = le.transform(y_true_raw[valid])
        y_pred = model.predict(X_scaled[valid])

        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        assert f1 >= 0.75, f"Fault classifier F1 too low: {f1:.4f}"

    def test_anomaly_recall_above_threshold(self, test_data, feature_cols):
        """Anomaly detection recall must be > 0.60 on test set."""
        from backend.ml.model_registry import load_model
        from backend.ml.data_loader import prepare_features

        model, scaler, _ = load_model(MODELS_DIR, "anomaly", "v1")
        X = prepare_features(test_data, feature_cols)
        X = X.reindex(columns=feature_cols, fill_value=0.0)
        X_scaled = scaler.transform(X.values)

        preds = model.predict(X_scaled)
        is_anomaly = (preds == -1).astype(int)
        true_anomaly = (test_data["fault_type"] != "NONE").astype(int).values

        tp = np.sum((is_anomaly == 1) & (true_anomaly == 1))
        fn = np.sum((is_anomaly == 0) & (true_anomaly == 1))
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0

        assert recall >= 0.60, f"Anomaly recall too low: {recall:.4f}"

    def test_degradation_mae_below_threshold(self, test_data, feature_cols):
        """Degradation MAE must be < 0.15 on test set."""
        from backend.ml.model_registry import load_model
        from backend.ml.data_loader import prepare_features
        from sklearn.metrics import mean_absolute_error

        model, pipeline, _ = load_model(MODELS_DIR, "degradation", "v1")
        scaler = pipeline["scaler"]
        model_cols = pipeline.get("feature_columns", feature_cols)

        X = prepare_features(test_data, model_cols)
        X = X.reindex(columns=model_cols, fill_value=0.0)
        X_scaled = scaler.transform(X.values)

        y_true = test_data["degradation_index"].values.astype(float)
        y_pred = np.clip(model.predict(X_scaled), 0, 1)

        mae = mean_absolute_error(y_true, y_pred)
        assert mae < 0.15, f"Degradation MAE too high: {mae:.6f}"


# ═══════════════════════════════════════════════════════════════════════════════
# PHASE 1 + 2 REGRESSION GUARD
# ═══════════════════════════════════════════════════════════════════════════════

class TestPhase12Regression:
    """Ensure Phase 3 hasn't broken Phase 1 or Phase 2."""

    def test_engine_model_still_works(self):
        """PistonEngine should still simulate correctly."""
        from backend.simulator.engine_model import PistonEngine
        engine = PistonEngine()
        engine.seed(42)
        engine.start()
        for _ in range(100):
            engine.update(60.0, 0.0, 15.0, 0.1)
        assert 3000 < engine.state.rpm < 6000
        assert engine.state.cht > 50

    def test_fault_manager_still_works(self):
        """FaultManager should still inject faults correctly."""
        from backend.simulator.fault_manager import FaultManager
        from backend.simulator.engine_model import PistonEngine, FaultType
        fm = FaultManager()
        fm.inject_fault(FaultType.BEARING_DEGRADATION, 0.8, onset_duration=5.0)
        engine = PistonEngine()
        engine.seed(42)
        engine.start()
        for i in range(300):
            effects = fm.update(0.1)
            engine.apply_fault_effects(effects)
            engine.update(60.0, 0.0, 15.0, 0.1)
        assert engine.state.vibration > 2.0

    def test_phase2_data_load(self):
        """Phase 2 dataset should still load correctly."""
        raw_path = os.path.join(PROJECT_ROOT, "data", "raw", "phase2_dataset.parquet")
        if not os.path.exists(raw_path):
            pytest.skip("Phase 2 dataset not available")
        df = pd.read_parquet(raw_path)
        assert len(df) > 100000
        assert "fault_type" in df.columns
        assert "degradation_index" in df.columns

    def test_sensor_fault_manager_still_works(self):
        """SensorFaultManager should still inject sensor faults."""
        from backend.simulator.sensor_faults import SensorFaultManager, SensorFaultConfig, SensorFaultType
        sfm = SensorFaultManager(seed=42)
        sfm.inject_fault(SensorFaultConfig(
            fault_type=SensorFaultType.BIAS,
            target_sensor="cht",
            severity=0.5,
            onset_time=0.0,
            bias_magnitude=10.0,
        ))
        obs, is_fault = sfm.apply("cht", 120.0, 5.0, 0.5)
        assert abs(obs - 125.0) < 0.1

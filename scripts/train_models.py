"""
train_models.py -- Unified training script for AeroTwin-AI Phase 3.

Trains 5 models:
1. Anomaly Detection (Isolation Forest)
2. Engine Fault Classifier (RF vs HistGradientBoosting comparison)
3. Sensor Fault Classifier (RF vs HistGradientBoosting comparison)
4. Degradation Estimator (RF vs HistGradientBoosting comparison)
5. RUL Predictor (RF vs HistGradientBoosting comparison)

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --data data/processed/phase2_features.parquet
    python scripts/train_models.py --models-dir models --version v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

# Ensure unbuffered output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.ml.data_loader import (
    load_feature_dataset, load_splits, split_by_engine,
    verify_no_leakage, get_numeric_feature_columns,
    prepare_features, FORBIDDEN_FEATURES,
)
from backend.ml.feature_selector import FeatureSelector
from backend.ml.model_registry import (
    save_model, ModelMetadata, get_model_size,
)

# Try XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


# ── Paths ────────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "processed", "phase2_features.parquet")
DEFAULT_SPLITS = os.path.join(PROJECT_ROOT, "data", "splits.json")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports", "phase3")


def print_section(title: str):
    print(f"\n{'=' * 70}", flush=True)
    print(f"  {title}", flush=True)
    print(f"{'=' * 70}\n", flush=True)


def train_anomaly_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    models_dir: str,
    version: str,
) -> dict:
    """Train anomaly detection model (Isolation Forest)."""
    print_section("MODEL 1: ANOMALY DETECTION (Isolation Forest)")

    # Train on HEALTHY only
    healthy_train = train_df[train_df["fault_type"] == "NONE"].copy()
    print(f"  Training samples (HEALTHY only): {len(healthy_train):,}", flush=True)

    X_train = prepare_features(healthy_train, feature_cols)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train.values)

    t0 = time.time()
    model = IsolationForest(
        n_estimators=150,
        max_samples=min(15000, len(X_scaled)),
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    train_time = time.time() - t0

    # Evaluate on validation set
    X_val = prepare_features(val_df, feature_cols)
    for col in X_train.columns:
        if col not in X_val.columns:
            X_val[col] = 0.0
    X_val = X_val[X_train.columns]
    X_val_scaled = scaler.transform(X_val.values)

    val_scores = model.decision_function(X_val_scaled)
    val_preds = model.predict(X_val_scaled)  # 1 = normal, -1 = anomaly
    val_is_anomaly = (val_preds == -1).astype(int)

    # Ground truth: anything not NONE is anomalous
    val_true_anomaly = (val_df["fault_type"] != "NONE").astype(int).values

    # Metrics
    tp = np.sum((val_is_anomaly == 1) & (val_true_anomaly == 1))
    fp = np.sum((val_is_anomaly == 1) & (val_true_anomaly == 0))
    fn = np.sum((val_is_anomaly == 0) & (val_true_anomaly == 1))
    tn = np.sum((val_is_anomaly == 0) & (val_true_anomaly == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }

    print(f"  Precision:  {precision:.4f}", flush=True)
    print(f"  Recall:     {recall:.4f}", flush=True)
    print(f"  F1:         {f1:.4f}", flush=True)
    print(f"  FPR:        {fpr:.4f}", flush=True)
    print(f"  Train time: {train_time:.1f}s", flush=True)

    # Save
    meta = ModelMetadata(
        model_name="anomaly",
        model_type="IsolationForest",
        feature_list=list(X_train.columns),
        feature_count=len(X_train.columns),
        model_params={"n_estimators": 150, "contamination": 0.05},
        validation_metrics=metrics,
        train_rows=len(X_scaled),
        training_time_seconds=train_time,
    )
    save_model(model, scaler, meta, models_dir, "anomaly", version)

    return metrics


def train_fault_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    models_dir: str,
    version: str,
    reports_dir: str,
) -> dict:
    """Train engine fault classifier with model comparison."""
    print_section("MODEL 2: ENGINE FAULT CLASSIFIER")

    target = "fault_type"
    classes = ["NONE", "OVERHEATING", "OIL_PRESSURE_LOSS", "MISFIRE", "BEARING_DEGRADATION"]

    le = LabelEncoder()
    le.fit(classes)

    X_train = prepare_features(train_df, feature_cols)
    y_train = le.transform(train_df[target].values)

    X_val = prepare_features(val_df, feature_cols)
    for col in X_train.columns:
        if col not in X_val.columns:
            X_val[col] = 0.0
    X_val = X_val[X_train.columns]
    y_val = le.transform(val_df[target].values)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)

    print(f"  Training samples: {len(X_train_scaled):,}", flush=True)
    print(f"  Validation samples: {len(X_val_scaled):,}", flush=True)
    print(f"  Classes: {classes}", flush=True)
    print(flush=True)

    # Model comparison (RandomForest vs HistGradientBoosting)
    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1,
            class_weight="balanced",
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100, max_depth=8, learning_rate=0.1, random_state=42,
            class_weight="balanced",
        ),
    }
    if HAS_XGBOOST:
        candidates["XGBoost"] = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, eval_metric="mlogloss", verbosity=0,
        )

    results = {}
    best_model = None
    best_name = ""
    best_f1 = -1

    for name, clf in candidates.items():
        print(f"  Training {name}...", end="", flush=True)
        t0 = time.time()
        clf.fit(X_train_scaled, y_train)
        t_train = time.time() - t0

        y_pred = clf.predict(X_val_scaled)
        f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
        acc = accuracy_score(y_val, y_pred)
        prec = precision_score(y_val, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_val, y_pred, average="macro", zero_division=0)

        results[name] = {
            "f1_macro": round(f1, 4),
            "accuracy": round(acc, 4),
            "precision_macro": round(prec, 4),
            "recall_macro": round(rec, 4),
            "training_time": round(t_train, 1),
        }

        print(f" done! F1={f1:.4f}  Acc={acc:.4f}  Time={t_train:.1f}s", flush=True)

        if f1 > best_f1:
            best_f1 = f1
            best_model = clf
            best_name = name

    print(f"\n  Best model: {best_name} (F1={best_f1:.4f})", flush=True)

    # Detailed report for best model
    y_pred_best = best_model.predict(X_val_scaled)
    report = classification_report(
        y_val, y_pred_best, target_names=classes, zero_division=0
    )
    print(f"\n{report}", flush=True)

    # Save report
    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "classification_report.txt"), "w") as f:
        f.write(f"Engine Fault Classification Report\n")
        f.write(f"Best model: {best_name}\n\n")
        f.write(report)

    # Save comparison
    comp_df = pd.DataFrame(results).T
    comp_df.to_csv(os.path.join(reports_dir, "model_comparison.csv"))

    # Save confusion matrix data
    cm = confusion_matrix(y_val, y_pred_best)
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    cm_df.to_csv(os.path.join(reports_dir, "confusion_matrix_fault.csv"))

    # Save model
    meta = ModelMetadata(
        model_name="fault",
        model_type=best_name,
        feature_list=list(X_train.columns),
        feature_count=len(X_train.columns),
        model_params={"selected_from": list(results.keys())},
        validation_metrics=results[best_name],
        train_rows=len(X_train_scaled),
        training_time_seconds=results[best_name]["training_time"],
    )

    pipeline_data = {"scaler": scaler, "label_encoder": le, "feature_columns": list(X_train.columns)}
    save_model(best_model, pipeline_data, meta, models_dir, "fault", version)

    return {"best_model": best_name, "comparison": results, "best_metrics": results[best_name]}


def train_sensor_fault_classifier(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    models_dir: str,
    version: str,
    reports_dir: str,
) -> dict:
    """Train sensor fault classifier."""
    print_section("MODEL 3: SENSOR FAULT CLASSIFIER")

    target = "sensor_fault_type"
    classes = ["NONE", "STUCK", "DRIFT", "BIAS", "NOISE_SPIKE", "DROPOUT", "INTERMITTENT"]

    le = LabelEncoder()
    le.fit(classes)

    # Handle class imbalance: undersample NONE
    train_none = train_df[train_df[target] == "NONE"]
    train_fault = train_df[train_df[target] != "NONE"]
    max_none = min(len(train_none), len(train_fault) * 3)
    train_balanced = pd.concat([
        train_none.sample(n=max_none, random_state=42),
        train_fault,
    ], ignore_index=True)

    print(f"  Original NONE: {len(train_none):,}, After balance: {max_none:,}", flush=True)
    print(f"  Fault samples: {len(train_fault):,}", flush=True)
    print(f"  Total balanced: {len(train_balanced):,}", flush=True)

    X_train = prepare_features(train_balanced, feature_cols)
    y_train_raw = train_balanced[target].values
    valid_mask = np.isin(y_train_raw, classes)
    X_train = X_train[valid_mask]
    y_train = le.transform(y_train_raw[valid_mask])

    X_val = prepare_features(val_df, feature_cols)
    for col in X_train.columns:
        if col not in X_val.columns:
            X_val[col] = 0.0
    X_val = X_val[X_train.columns]
    y_val_raw = val_df[target].values
    valid_mask_val = np.isin(y_val_raw, classes)
    X_val_f = X_val[valid_mask_val]
    y_val = le.transform(y_val_raw[valid_mask_val])

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val_f.values)

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42,
            n_jobs=-1, class_weight="balanced",
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100, max_depth=8, learning_rate=0.1, random_state=42,
            class_weight="balanced",
        ),
    }

    results = {}
    best_model = None
    best_name = ""
    best_f1 = -1

    for name, clf in candidates.items():
        print(f"  Training {name}...", end="", flush=True)
        t0 = time.time()
        clf.fit(X_train_scaled, y_train)
        train_time = time.time() - t0

        y_pred = clf.predict(X_val_scaled)
        f1 = f1_score(y_val, y_pred, average="weighted", zero_division=0)
        acc = accuracy_score(y_val, y_pred)

        results[name] = {
            "f1_weighted": round(f1, 4),
            "accuracy": round(acc, 4),
            "training_time": round(train_time, 1),
        }
        print(f" done! F1={f1:.4f}  Acc={acc:.4f}  Time={train_time:.1f}s", flush=True)

        if f1 > best_f1:
            best_f1 = f1
            best_model = clf
            best_name = name

    print(f"\n  Best model: {best_name} (F1={best_f1:.4f})", flush=True)

    y_pred = best_model.predict(X_val_scaled)
    report = classification_report(
        y_val, y_pred,
        target_names=[c for c in classes if c in le.classes_],
        zero_division=0, labels=range(len(le.classes_)),
    )
    print(f"\n{report}", flush=True)

    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "sensor_fault_report.txt"), "w") as f:
        f.write(f"Sensor Fault Classification Report\n\n{report}")

    cm = confusion_matrix(y_val, y_pred)
    cm_labels = list(le.classes_)
    cm_df = pd.DataFrame(cm, index=cm_labels, columns=cm_labels)
    cm_df.to_csv(os.path.join(reports_dir, "confusion_matrix_sensor.csv"))

    meta = ModelMetadata(
        model_name="sensor_fault",
        model_type=best_name,
        feature_list=list(X_train.columns),
        feature_count=len(X_train.columns),
        validation_metrics=results[best_name],
        train_rows=len(X_train_scaled),
        training_time_seconds=results[best_name]["training_time"],
    )
    pipeline_data = {"scaler": scaler, "label_encoder": le, "feature_columns": list(X_train.columns)}
    save_model(best_model, pipeline_data, meta, models_dir, "sensor_fault", version)

    return results[best_name]


def train_degradation_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    models_dir: str,
    version: str,
    reports_dir: str,
) -> dict:
    """Train degradation estimation model."""
    print_section("MODEL 4: DEGRADATION ESTIMATOR")

    target = "degradation_index"

    X_train = prepare_features(train_df, feature_cols)
    y_train = train_df[target].values.astype(float)

    X_val = prepare_features(val_df, feature_cols)
    for col in X_train.columns:
        if col not in X_val.columns:
            X_val[col] = 0.0
    X_val = X_val[X_train.columns]
    y_val = val_df[target].values.astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)

    print(f"  Training samples: {len(X_train_scaled):,}", flush=True)
    print(f"  Target range: [{y_train.min():.4f}, {y_train.max():.4f}]", flush=True)
    print(flush=True)

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=100, max_depth=8, learning_rate=0.1, random_state=42,
        ),
    }
    if HAS_XGBOOST:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbosity=0,
        )

    results = {}
    best_model = None
    best_name = ""
    best_rmse = float("inf")

    for name, reg in candidates.items():
        print(f"  Training {name}...", end="", flush=True)
        t0 = time.time()
        reg.fit(X_train_scaled, y_train)
        t_train = time.time() - t0

        y_pred = reg.predict(X_val_scaled)
        y_pred = np.clip(y_pred, 0, 1)

        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)

        results[name] = {
            "mae": round(mae, 6),
            "rmse": round(rmse, 6),
            "r2": round(r2, 4),
            "training_time": round(t_train, 1),
        }

        print(f" done! MAE={mae:.6f}  RMSE={rmse:.6f}  R2={r2:.4f}  Time={t_train:.1f}s", flush=True)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = reg
            best_name = name

    print(f"\n  Best model: {best_name} (RMSE={best_rmse:.6f})", flush=True)

    # Save comparison
    os.makedirs(reports_dir, exist_ok=True)
    comp_df = pd.DataFrame(results).T
    comp_df.to_csv(os.path.join(reports_dir, "degradation_comparison.csv"))

    meta = ModelMetadata(
        model_name="degradation",
        model_type=best_name,
        feature_list=list(X_train.columns),
        feature_count=len(X_train.columns),
        model_params={"selected_from": list(results.keys())},
        validation_metrics=results[best_name],
        train_rows=len(X_train_scaled),
        training_time_seconds=results[best_name]["training_time"],
    )
    pipeline_data = {"scaler": scaler, "feature_columns": list(X_train.columns)}
    save_model(best_model, pipeline_data, meta, models_dir, "degradation", version)

    return {"best_model": best_name, "comparison": results, "best_metrics": results[best_name]}


def train_rul_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list,
    models_dir: str,
    version: str,
    reports_dir: str,
) -> dict:
    """Train RUL prediction model."""
    print_section("MODEL 5: RUL PREDICTOR")

    target = "rul_seconds"

    # Only use faulty trajectories with valid RUL
    train_rul = train_df[
        (train_df["fault_type"] != "NONE") &
        (train_df[target] >= 0)
    ].copy()
    val_rul = val_df[
        (val_df["fault_type"] != "NONE") &
        (val_df[target] >= 0)
    ].copy()

    if len(train_rul) == 0:
        print("  WARNING: No faulty trajectories with valid RUL in training set.", flush=True)
        return {}

    X_train = prepare_features(train_rul, feature_cols)
    y_train = train_rul[target].values.astype(float)

    X_val = prepare_features(val_rul, feature_cols)
    for col in X_train.columns:
        if col not in X_val.columns:
            X_val[col] = 0.0
    X_val = X_val[X_train.columns]
    y_val = val_rul[target].values.astype(float)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_val_scaled = scaler.transform(X_val.values)

    print(f"  Training samples (faulty, RUL>=0): {len(X_train_scaled):,}", flush=True)
    print(f"  Validation samples: {len(X_val_scaled):,}", flush=True)
    print(f"  RUL range: [{y_train.min():.0f}, {y_train.max():.0f}] seconds", flush=True)
    print(flush=True)

    candidates = {
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=42, n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=100, max_depth=8, learning_rate=0.1, random_state=42,
        ),
    }
    if HAS_XGBOOST:
        candidates["XGBoost"] = XGBRegressor(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbosity=0,
        )

    results = {}
    best_model = None
    best_name = ""
    best_rmse = float("inf")

    for name, reg in candidates.items():
        print(f"  Training {name}...", end="", flush=True)
        t0 = time.time()
        reg.fit(X_train_scaled, y_train)
        t_train = time.time() - t0

        y_pred = reg.predict(X_val_scaled)
        y_pred = np.maximum(y_pred, 0)

        mae = mean_absolute_error(y_val, y_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        r2 = r2_score(y_val, y_pred)

        results[name] = {
            "mae": round(mae, 1),
            "rmse": round(rmse, 1),
            "r2": round(r2, 4),
            "training_time": round(t_train, 1),
        }

        print(f" done! MAE={mae:.1f}s  RMSE={rmse:.1f}s  R2={r2:.4f}  Time={t_train:.1f}s", flush=True)

        if rmse < best_rmse:
            best_rmse = rmse
            best_model = reg
            best_name = name

    print(f"\n  Best model: {best_name} (RMSE={best_rmse:.1f}s)", flush=True)

    # Evaluate by degradation stage
    print("\n  RUL error by degradation stage:", flush=True)
    for cat in ["EARLY", "MODERATE", "SEVERE", "CRITICAL"]:
        mask = val_rul["degradation_category"].values == cat
        if mask.sum() > 0:
            y_cat = y_val[mask]
            X_cat = X_val_scaled[mask]
            if len(X_cat) > 0:
                pred_cat = np.maximum(best_model.predict(X_cat), 0)
                mae_cat = mean_absolute_error(y_cat, pred_cat)
                print(f"    {cat:12s}  MAE={mae_cat:.1f}s  n={mask.sum()}", flush=True)

    # Save
    os.makedirs(reports_dir, exist_ok=True)
    comp_df = pd.DataFrame(results).T
    comp_df.to_csv(os.path.join(reports_dir, "rul_comparison.csv"))

    rul_metrics = {
        "best_model": best_name,
        "comparison": results,
        "best_metrics": results[best_name],
    }
    with open(os.path.join(reports_dir, "rul_metrics.json"), "w") as f:
        json.dump(rul_metrics, f, indent=2)

    meta = ModelMetadata(
        model_name="rul",
        model_type=best_name,
        feature_list=list(X_train.columns),
        feature_count=len(X_train.columns),
        model_params={"selected_from": list(results.keys())},
        validation_metrics=results[best_name],
        train_rows=len(X_train_scaled),
        training_time_seconds=results[best_name]["training_time"],
    )
    pipeline_data = {"scaler": scaler, "feature_columns": list(X_train.columns)}
    save_model(best_model, pipeline_data, meta, models_dir, "rul", version)

    return rul_metrics


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI -- Phase 3 Model Training"
    )
    parser.add_argument("--data", type=str, default=DEFAULT_DATA,
                        help="Path to feature dataset")
    parser.add_argument("--splits", type=str, default=DEFAULT_SPLITS,
                        help="Path to splits.json")
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR,
                        help="Models output directory")
    parser.add_argument("--reports-dir", type=str, default=DEFAULT_REPORTS_DIR,
                        help="Reports output directory")
    parser.add_argument("--version", type=str, default="v1",
                        help="Model version string")
    args = parser.parse_args()

    print_section("AeroTwin AI -- Phase 3 Model Training")
    total_start = time.time()

    # ── Step 1: Load data ────────────────────────────────────────────────
    print("  Loading feature dataset...", flush=True)
    df = load_feature_dataset(args.data)
    print(f"  Loaded: {len(df):,} rows, {len(df.columns)} columns", flush=True)

    # ── Step 2: Load & verify splits ─────────────────────────────────────
    print("\n  Loading splits...", flush=True)
    splits = load_splits(args.splits)
    verify_no_leakage(splits["train"], splits["validation"], splits["test"])
    print(f"  Train engines:      {len(splits['train'])}", flush=True)
    print(f"  Validation engines: {len(splits['validation'])}", flush=True)
    print(f"  Test engines:       {len(splits['test'])}", flush=True)
    print(f"  Overlap:            0  (verified)", flush=True)

    train_df, val_df, test_df = split_by_engine(df, splits)
    print(f"\n  Train rows:      {len(train_df):,}", flush=True)
    print(f"  Validation rows: {len(val_df):,}", flush=True)
    print(f"  Test rows:       {len(test_df):,}", flush=True)

    # ── Step 3: Feature selection ────────────────────────────────────────
    print_section("FEATURE SELECTION")
    all_feature_cols = get_numeric_feature_columns(df)
    print(f"  Candidate features: {len(all_feature_cols)}", flush=True)

    selector = FeatureSelector(
        correlation_threshold=0.95,
        min_importance=0.005,
        max_features=45,
    )

    y_select = train_df["fault_type"].copy()
    X_select = prepare_features(train_df, all_feature_cols)
    selected_features = selector.fit(X_select, y_select, all_feature_cols)

    print(f"  Removed (high correlation): {len(selector.removed_correlated)}", flush=True)
    print(f"  Selected features: {len(selected_features)}", flush=True)
    print(f"\n  Top 15 features by importance:", flush=True)
    imp_df = selector.get_importance_dataframe()
    for _, row in imp_df.head(15).iterrows():
        print(f"    {row['feature']:40s}  importance={row['rf_importance']:.4f}", flush=True)

    os.makedirs(args.reports_dir, exist_ok=True)
    selector.save_report(os.path.join(args.reports_dir, "feature_importance.csv"))

    # ── Step 4: Train all models ─────────────────────────────────────────
    anomaly_metrics = train_anomaly_model(
        train_df, val_df, selected_features,
        args.models_dir, args.version,
    )

    fault_metrics = train_fault_classifier(
        train_df, val_df, selected_features,
        args.models_dir, args.version, args.reports_dir,
    )

    sensor_metrics = train_sensor_fault_classifier(
        train_df, val_df, selected_features,
        args.models_dir, args.version, args.reports_dir,
    )

    deg_metrics = train_degradation_model(
        train_df, val_df, selected_features,
        args.models_dir, args.version, args.reports_dir,
    )

    rul_metrics = train_rul_model(
        train_df, val_df, selected_features,
        args.models_dir, args.version, args.reports_dir,
    )

    # ── Step 5: Summary ──────────────────────────────────────────────────
    total_time = time.time() - total_start
    print_section("TRAINING SUMMARY")

    print(f"  Total training time: {total_time:.1f}s", flush=True)
    print(f"  Model version:       {args.version}", flush=True)
    print(f"  Models saved to:     {args.models_dir}", flush=True)
    print(f"  Reports saved to:    {args.reports_dir}", flush=True)
    print(flush=True)

    # Model sizes
    model_names = ["anomaly", "fault", "sensor_fault", "degradation", "rul"]
    for mn in model_names:
        size = get_model_size(args.models_dir, mn, args.version)
        print(f"    {mn:15s}  {size:.1f} MB", flush=True)

    print(f"\n  XGBoost available: {HAS_XGBOOST}", flush=True)

    # Save selected features list for inference
    features_path = os.path.join(args.models_dir, args.version, "selected_features.json")
    os.makedirs(os.path.dirname(features_path), exist_ok=True)
    with open(features_path, "w") as f:
        json.dump({"features": selected_features, "count": len(selected_features)}, f, indent=2)

    print(f"\n  Selected features saved to: {features_path}", flush=True)
    print(flush=True)


if __name__ == "__main__":
    main()

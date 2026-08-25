"""
evaluate_models.py -- Comprehensive evaluation for AeroTwin-AI Phase 3.

Evaluates all 5 trained models on the HELD-OUT TEST SET (unseen engines).
Generates all required plots, metrics, and early-warning analysis.

Usage:
    python scripts/evaluate_models.py
    python scripts/evaluate_models.py --models-dir models --version v1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score,
    mean_absolute_error, mean_squared_error, r2_score,
    roc_curve, auc,
)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.ml.data_loader import (
    load_feature_dataset, load_splits, split_by_engine,
    verify_no_leakage, prepare_features,
)
from backend.ml.model_registry import load_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DATA = os.path.join(PROJECT_ROOT, "data", "processed", "phase2_features.parquet")
DEFAULT_SPLITS = os.path.join(PROJECT_ROOT, "data", "splits.json")
DEFAULT_MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DEFAULT_REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports", "phase3")

FAULT_CLASSES = ["NONE", "OVERHEATING", "OIL_PRESSURE_LOSS", "MISFIRE", "BEARING_DEGRADATION"]
SENSOR_CLASSES = ["NONE", "STUCK", "DRIFT", "BIAS", "NOISE_SPIKE", "DROPOUT", "INTERMITTENT"]


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 10,
    })


def load_selected_features(models_dir: str, version: str) -> list:
    path = os.path.join(models_dir, version, "selected_features.json")
    with open(path, "r") as f:
        data = json.load(f)
    return data["features"]


def evaluate_anomaly(model, scaler, test_df, feature_cols, reports_dir):
    """Evaluate anomaly detection on test set."""
    print("\n  -- Anomaly Detection --")

    X_test = prepare_features(test_df, feature_cols)
    X_test = X_test.reindex(columns=feature_cols, fill_value=0.0)
    X_scaled = scaler.transform(X_test.values)

    scores = model.decision_function(X_scaled)
    preds = model.predict(X_scaled)
    is_anomaly = (preds == -1).astype(int)
    true_anomaly = (test_df["fault_type"] != "NONE").astype(int).values

    tp = np.sum((is_anomaly == 1) & (true_anomaly == 1))
    fp = np.sum((is_anomaly == 1) & (true_anomaly == 0))
    fn = np.sum((is_anomaly == 0) & (true_anomaly == 1))
    tn = np.sum((is_anomaly == 0) & (true_anomaly == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

    print(f"    Precision:  {precision:.4f}")
    print(f"    Recall:     {recall:.4f}")
    print(f"    F1:         {f1:.4f}")
    print(f"    FPR:        {fpr:.4f}")

    # Early-warning analysis
    print("\n    Early-Warning Analysis:")
    early_warnings = []
    for tid in test_df["trajectory_id"].unique():
        traj = test_df[test_df["trajectory_id"] == tid].sort_values("timestamp")
        if traj["fault_type"].iloc[-1] == "NONE":
            continue
        X_t = prepare_features(traj, feature_cols)
        X_t = X_t.reindex(columns=feature_cols, fill_value=0.0)
        X_t_scaled = scaler.transform(X_t.values)
        preds_t = model.predict(X_t_scaled)
        is_anom = (preds_t == -1)

        failure_time = traj["failure_time"].values[-1]
        if failure_time <= 0:
            continue

        first_anom_idx = np.where(is_anom)[0]
        if len(first_anom_idx) > 0:
            first_anom_time = traj["timestamp"].values[first_anom_idx[0]]
            warning_lead = failure_time - first_anom_time
            if warning_lead > 0:
                early_warnings.append(warning_lead)

    if early_warnings:
        print(f"    Mean early-warning time:   {np.mean(early_warnings):.0f}s  ({np.mean(early_warnings)/60:.1f} min)")
        print(f"    Median early-warning time: {np.median(early_warnings):.0f}s  ({np.median(early_warnings)/60:.1f} min)")
        print(f"    Min early-warning time:    {np.min(early_warnings):.0f}s  ({np.min(early_warnings)/60:.1f} min)")
        print(f"    Trajectories detected:     {len(early_warnings)}")

    # Save early-warning plot
    if early_warnings:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(np.array(early_warnings)/60, bins=20, color="#3498db", edgecolor="white")
        ax.axvline(np.mean(early_warnings)/60, color="#e74c3c", linestyle="--",
                   label=f"Mean: {np.mean(early_warnings)/60:.1f} min")
        ax.axvline(np.median(early_warnings)/60, color="#f39c12", linestyle="--",
                   label=f"Median: {np.median(early_warnings)/60:.1f} min")
        ax.set_xlabel("Early Warning Lead Time (minutes)")
        ax.set_ylabel("Count")
        ax.set_title("Anomaly Detection -- Early Warning Lead Time Distribution")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(reports_dir, "early_warning.png"), dpi=150)
        plt.close()

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positive_rate": round(fpr, 4),
        "mean_early_warning_s": round(np.mean(early_warnings), 1) if early_warnings else None,
        "median_early_warning_s": round(np.median(early_warnings), 1) if early_warnings else None,
    }


def evaluate_fault_classifier(model, pipeline, test_df, feature_cols, reports_dir):
    """Evaluate fault classifier on test set."""
    print("\n  -- Fault Classifier --")

    scaler = pipeline["scaler"]
    le = pipeline["label_encoder"]
    model_feature_cols = pipeline.get("feature_columns", feature_cols)

    X_test = prepare_features(test_df, model_feature_cols)
    X_test = X_test.reindex(columns=model_feature_cols, fill_value=0.0)
    X_scaled = scaler.transform(X_test.values)

    y_true_raw = test_df["fault_type"].values
    valid_mask = np.isin(y_true_raw, FAULT_CLASSES)
    X_valid = X_scaled[valid_mask]
    y_true = le.transform(y_true_raw[valid_mask])

    y_pred = model.predict(X_valid)
    y_prob = model.predict_proba(X_valid)

    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    print(f"    F1 (macro): {f1:.4f}")
    print(f"    Accuracy:   {acc:.4f}")

    report = classification_report(y_true, y_pred,
                                    target_names=FAULT_CLASSES,
                                    zero_division=0)
    print(f"\n{report}")

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(FAULT_CLASSES)))
    ax.set_yticks(range(len(FAULT_CLASSES)))
    ax.set_xticklabels(FAULT_CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(FAULT_CLASSES, fontsize=8)
    for i in range(len(FAULT_CLASSES)):
        for j in range(len(FAULT_CLASSES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Fault Classification -- Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "confusion_matrix_fault.png"), dpi=150)
    plt.close()

    # ROC curves
    y_bin = label_binarize(y_true, classes=range(len(FAULT_CLASSES)))
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    for i, (cls, color) in enumerate(zip(FAULT_CLASSES, colors)):
        if y_bin.shape[1] > i:
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, lw=1.5,
                    label=f"{cls} (AUC={roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Fault Classifier -- ROC Curves (Test Set)")
    ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "roc_curve.png"), dpi=150)
    plt.close()

    return {"f1_macro": round(f1, 4), "accuracy": round(acc, 4)}


def evaluate_sensor_fault(model, pipeline, test_df, feature_cols, reports_dir):
    """Evaluate sensor fault classifier."""
    print("\n  -- Sensor Fault Classifier --")

    scaler = pipeline["scaler"]
    le = pipeline["label_encoder"]
    model_feature_cols = pipeline.get("feature_columns", feature_cols)

    X_test = prepare_features(test_df, model_feature_cols)
    X_test = X_test.reindex(columns=model_feature_cols, fill_value=0.0)
    X_scaled = scaler.transform(X_test.values)

    y_true_raw = test_df["sensor_fault_type"].values
    valid_mask = np.isin(y_true_raw, SENSOR_CLASSES)
    X_valid = X_scaled[valid_mask]
    y_true = le.transform(y_true_raw[valid_mask])

    y_pred = model.predict(X_valid)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    print(f"    F1 (weighted): {f1:.4f}")
    print(f"    Accuracy:      {acc:.4f}")

    report = classification_report(y_true, y_pred,
                                    target_names=list(le.classes_),
                                    zero_division=0)
    print(f"\n{report}")

    # Confusion matrix plot
    cm = confusion_matrix(y_true, y_pred)
    labels = list(le.classes_)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Purples")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i < cm.shape[0] and j < cm.shape[1]:
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Sensor Fault Classifier -- Confusion Matrix (Test Set)")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "confusion_matrix_sensor.png"), dpi=150)
    plt.close()

    return {"f1_weighted": round(f1, 4), "accuracy": round(acc, 4)}


def evaluate_degradation(model, pipeline, test_df, feature_cols, reports_dir):
    """Evaluate degradation estimator."""
    print("\n  -- Degradation Estimator --")

    scaler = pipeline["scaler"]
    model_feature_cols = pipeline.get("feature_columns", feature_cols)

    X_test = prepare_features(test_df, model_feature_cols)
    X_test = X_test.reindex(columns=model_feature_cols, fill_value=0.0)
    X_scaled = scaler.transform(X_test.values)
    y_true = test_df["degradation_index"].values.astype(float)

    y_pred = np.clip(model.predict(X_scaled), 0, 1)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"    MAE:  {mae:.6f}")
    print(f"    RMSE: {rmse:.6f}")
    print(f"    R2:   {r2:.4f}")

    # Actual vs predicted scatter
    fig, ax = plt.subplots(figsize=(8, 7))
    sample_idx = np.random.RandomState(42).choice(len(y_true), min(5000, len(y_true)), replace=False)
    ax.scatter(y_true[sample_idx], y_pred[sample_idx], alpha=0.3, s=5, color="#3498db")
    lims = [0, max(y_true.max(), y_pred.max()) * 1.05]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("True Degradation Index")
    ax.set_ylabel("Predicted Degradation Index")
    ax.set_title(f"Degradation Estimation (Test Set)\nMAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "degradation_actual_vs_predicted.png"), dpi=150)
    plt.close()

    return {"mae": round(mae, 6), "rmse": round(rmse, 6), "r2": round(r2, 4)}


def evaluate_rul(model, pipeline, test_df, feature_cols, reports_dir):
    """Evaluate RUL predictor."""
    print("\n  -- RUL Predictor --")

    scaler = pipeline["scaler"]
    model_feature_cols = pipeline.get("feature_columns", feature_cols)

    rul_df = test_df[
        (test_df["fault_type"] != "NONE") &
        (test_df["rul_seconds"] >= 0)
    ].copy()

    if len(rul_df) == 0:
        print("    No faulty test rows with valid RUL.")
        return {}

    X_test = prepare_features(rul_df, model_feature_cols)
    X_test = X_test.reindex(columns=model_feature_cols, fill_value=0.0)
    X_scaled = scaler.transform(X_test.values)
    y_true = rul_df["rul_seconds"].values.astype(float)

    y_pred = np.maximum(model.predict(X_scaled), 0)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    print(f"    MAE:  {mae:.1f}s ({mae/3600:.2f} hrs)")
    print(f"    RMSE: {rmse:.1f}s ({rmse/3600:.2f} hrs)")
    print(f"    R2:   {r2:.4f}")

    # By degradation category
    print("\n    RUL error by degradation stage:")
    for cat in ["EARLY", "MODERATE", "SEVERE", "CRITICAL"]:
        mask = rul_df["degradation_category"].values == cat
        if mask.sum() > 0:
            mae_cat = mean_absolute_error(y_true[mask], y_pred[mask])
            print(f"      {cat:12s}  MAE={mae_cat:.1f}s  n={mask.sum()}")

    # Actual vs predicted scatter
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    sample_idx = np.random.RandomState(42).choice(len(y_true), min(5000, len(y_true)), replace=False)
    axes[0].scatter(y_true[sample_idx]/3600, y_pred[sample_idx]/3600,
                    alpha=0.3, s=5, color="#e74c3c")
    lims = [0, max(y_true.max(), y_pred.max()) / 3600 * 1.05]
    axes[0].plot(lims, lims, "b--", lw=1.5, label="Perfect")
    axes[0].set_xlabel("True RUL (hours)")
    axes[0].set_ylabel("Predicted RUL (hours)")
    axes[0].set_title(f"RUL Prediction (Test Set)\nMAE={mae/3600:.2f}h  R2={r2:.4f}")
    axes[0].legend()

    residuals = y_pred - y_true
    axes[1].scatter(y_true[sample_idx]/3600, residuals[sample_idx]/3600,
                    alpha=0.3, s=5, color="#9b59b6")
    axes[1].axhline(0, color="red", linestyle="--", lw=1)
    axes[1].set_xlabel("True RUL (hours)")
    axes[1].set_ylabel("Residual (hours)")
    axes[1].set_title("RUL Prediction -- Residuals")

    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "rul_actual_vs_predicted.png"), dpi=150)
    plt.close()

    return {"mae": round(mae, 1), "rmse": round(rmse, 1), "r2": round(r2, 4),
            "mae_hours": round(mae/3600, 4), "rmse_hours": round(rmse/3600, 4)}


def generate_feature_importance_plot(reports_dir):
    """Plot feature importance from CSV."""
    path = os.path.join(reports_dir, "feature_importance.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path).head(20)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#3498db"] * len(df)
    ax.barh(df["feature"], df["rf_importance"], color=colors, edgecolor="white")
    ax.set_xlabel("Feature Importance (RF)")
    ax.set_title("Top 20 Features by Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "feature_importance.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="AeroTwin AI -- Phase 3 Model Evaluation"
    )
    parser.add_argument("--data", type=str, default=DEFAULT_DATA)
    parser.add_argument("--splits", type=str, default=DEFAULT_SPLITS)
    parser.add_argument("--models-dir", type=str, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--reports-dir", type=str, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--version", type=str, default="v1")
    args = parser.parse_args()

    setup_style()
    os.makedirs(args.reports_dir, exist_ok=True)

    print("AeroTwin AI -- Phase 3 Model Evaluation (Test Set)")
    print("=" * 60)

    # Load data and split
    df = load_feature_dataset(args.data)
    splits = load_splits(args.splits)
    verify_no_leakage(splits["train"], splits["validation"], splits["test"])

    # Print engine split verification
    print(f"\n  Training engines:   {splits['train']}")
    print(f"  Validation engines: {splits['validation']}")
    print(f"  Test engines:       {splits['test']}")
    train_set = set(splits["train"])
    test_set = set(splits["test"])
    overlap = train_set & test_set
    print(f"  Overlap:            {len(overlap)}")
    if overlap:
        raise ValueError(f"Engine overlap detected: {overlap}")

    _, _, test_df = split_by_engine(df, splits)
    print(f"\n  Test rows: {len(test_df):,} (from {len(test_set)} unseen engines)")

    # Load selected features
    feature_cols = load_selected_features(args.models_dir, args.version)
    print(f"  Feature count: {len(feature_cols)}")

    # Evaluate all models
    all_results = {}

    try:
        model, scaler, meta = load_model(args.models_dir, "anomaly", args.version)
        all_results["anomaly"] = evaluate_anomaly(model, scaler, test_df, feature_cols, args.reports_dir)
    except Exception as e:
        print(f"  [ERR] Anomaly: {e}")

    try:
        model, pipeline, meta = load_model(args.models_dir, "fault", args.version)
        all_results["fault"] = evaluate_fault_classifier(model, pipeline, test_df, feature_cols, args.reports_dir)
    except Exception as e:
        print(f"  [ERR] Fault: {e}")

    try:
        model, pipeline, meta = load_model(args.models_dir, "sensor_fault", args.version)
        all_results["sensor_fault"] = evaluate_sensor_fault(model, pipeline, test_df, feature_cols, args.reports_dir)
    except Exception as e:
        print(f"  [ERR] Sensor fault: {e}")

    try:
        model, pipeline, meta = load_model(args.models_dir, "degradation", args.version)
        all_results["degradation"] = evaluate_degradation(model, pipeline, test_df, feature_cols, args.reports_dir)
    except Exception as e:
        print(f"  [ERR] Degradation: {e}")

    try:
        model, pipeline, meta = load_model(args.models_dir, "rul", args.version)
        all_results["rul"] = evaluate_rul(model, pipeline, test_df, feature_cols, args.reports_dir)
    except Exception as e:
        print(f"  [ERR] RUL: {e}")

    # Feature importance plot
    generate_feature_importance_plot(args.reports_dir)

    # Save all results
    results_path = os.path.join(args.reports_dir, "evaluation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n\n  All results saved to: {args.reports_dir}")
    print(f"  Results JSON: {results_path}")
    print()


if __name__ == "__main__":
    main()

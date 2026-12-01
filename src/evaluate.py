"""Evaluation utilities for the fraud-detection models.

The evaluation protocol is: choose thresholds on validation predictions,
freeze them, then report metrics and curves on the untouched test set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)

try:
    from models import find_youden_threshold
except ImportError:
    from src.models import find_youden_threshold


def evaluate_one(y_true, y_pred_proba, threshold: float) -> Dict[str, Any]:
    """Calculate classification metrics using a frozen threshold."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(y_pred_proba).astype(float)
    y_pred = (proba >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "Threshold": round(float(threshold), 6),
        "PR-AUC": round(float(average_precision_score(y_true, proba)), 6),
        "ROC-AUC": round(float(roc_auc_score(y_true, proba)), 6),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "F1-score": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def evaluate_from_validation(
    y_val, validation_predictions: Mapping[str, np.ndarray],
    y_test, test_predictions: Mapping[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Learn one Youden threshold per model on validation, then score test."""
    rows, thresholds = [], {}
    for model_name, test_proba in test_predictions.items():
        if model_name not in validation_predictions:
            raise KeyError(f"Missing validation predictions for model: {model_name}")
        threshold, _ = find_youden_threshold(y_val, validation_predictions[model_name])
        thresholds[model_name] = threshold
        row = evaluate_one(y_test, test_proba, threshold)
        row["Model"] = model_name
        rows.append(row)
    result = pd.DataFrame(rows)
    return result.sort_values("PR-AUC", ascending=False).reset_index(drop=True), thresholds


def evaluate_test_file(predictions_path, thresholds: Optional[Mapping[str, float]] = None) -> pd.DataFrame:
    """Evaluate a test prediction CSV created by ``models.py``."""
    df = pd.read_csv(predictions_path)
    if "isFraud_true" not in df.columns:
        raise ValueError("Prediction file must contain `isFraud_true`")
    model_columns = [c for c in df.columns if c.startswith("pred_proba_")]
    if not model_columns:
        raise ValueError("Prediction file contains no `pred_proba_*` columns")
    if thresholds is None:
        print("[evaluate] WARNING: no validation thresholds supplied; using 0.5")
        thresholds = {}
    rows = []
    for column in model_columns:
        row = evaluate_one(df["isFraud_true"], df[column], thresholds.get(column, 0.5))
        row["Model"] = column.removeprefix("pred_proba_")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)


def plot_curves(predictions_path, output_dir) -> Dict[str, Path]:
    """Save test-set Precision-Recall and ROC curves."""
    df = pd.read_csv(predictions_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_columns = [c for c in df.columns if c.startswith("pred_proba_")]

    pr_path = output / "precision_recall_curves.png"
    plt.figure(figsize=(9, 6))
    for column in model_columns:
        precision, recall, _ = precision_recall_curve(df["isFraud_true"], df[column])
        score = average_precision_score(df["isFraud_true"], df[column])
        plt.plot(recall, precision, label=f"{column.removeprefix('pred_proba_')} (AP={score:.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall curves")
    plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(pr_path, dpi=150); plt.close()

    roc_path = output / "roc_curves.png"
    plt.figure(figsize=(9, 6))
    for column in model_columns:
        fpr, tpr, _ = roc_curve(df["isFraud_true"], df[column])
        score = roc_auc_score(df["isFraud_true"], df[column])
        plt.plot(fpr, tpr, label=f"{column.removeprefix('pred_proba_')} (AUC={score:.4f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC curves")
    plt.legend(); plt.grid(alpha=0.25); plt.tight_layout(); plt.savefig(roc_path, dpi=150); plt.close()
    return {"precision_recall": pr_path, "roc": roc_path}


def load_thresholds(metadata_path) -> Dict[str, float]:
    """Load validation thresholds saved by the modeling notebook."""
    metadata = joblib.load(metadata_path)
    raw = metadata.get("youden_thresholds", metadata.get("thresholds", {}))
    mapping = {
        "Logistic Regression": "pred_proba_logistic_regression",
        "Random Forest": "pred_proba_random_forest",
        "LightGBM": "pred_proba_lightgbm",
        "Isolation Forest": "pred_proba_isolation_forest",
    }
    return {mapping.get(name, name): float(value) for name, value in raw.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved fraud predictions")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--metadata")
    parser.add_argument("--output-dir", default="reports/figures")
    parser.add_argument("--metrics-output", default="reports/evaluation_metrics.csv")
    args = parser.parse_args()
    thresholds = load_thresholds(args.metadata) if args.metadata else None
    metrics = evaluate_test_file(args.predictions, thresholds)
    Path(args.metrics_output).parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.metrics_output, index=False)
    paths = plot_curves(args.predictions, args.output_dir)
    print(metrics.to_string(index=False))
    print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))


if __name__ == "__main__":
    main()

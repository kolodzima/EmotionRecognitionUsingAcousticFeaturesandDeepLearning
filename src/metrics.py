from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score

from .dataset import ID_TO_CLASS


def compute_metrics(y_true, y_pred) -> dict:
    """Return the three headline metrics used in the manuscript."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def save_evaluation_outputs(out_dir: str | Path, manifest: pd.DataFrame, predictions: pd.DataFrame, fold_metrics: pd.DataFrame):
    """Save fold-wise, global, per-class, and per-file outputs in a compact reproducible form."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [0, 1, 2]
    class_names = [ID_TO_CLASS[i] for i in labels]

    y_true = predictions["label"].to_numpy(dtype=int)
    y_pred = predictions["pred_label"].to_numpy(dtype=int)

    manifest.to_csv(out_dir / "manifest.csv", index=False)
    predictions.to_csv(out_dir / "predictions.csv", index=False)
    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)

    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(out_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=[f"true_{c}" for c in class_names], columns=[f"pred_{c}" for c in class_names]).to_csv(out_dir / "confusion_matrix.csv")

    summary = compute_metrics(y_true, y_pred)
    summary["n_total"] = int(len(predictions))
    summary["n_speakers"] = int(manifest["speaker"].nunique())
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


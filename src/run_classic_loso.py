from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .classic_features import extract_107_features
from .dataset import ID_TO_CLASS, build_manifest
from .metrics import compute_metrics, save_evaluation_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="LOSO evaluation with 107 acoustic features.")
    parser.add_argument("--audio-dir", default="data/nemo_wav")
    parser.add_argument("--output-dir", default="results/classic")
    parser.add_argument("--classifier", choices=["logistic", "svm"], default="logistic")
    return parser.parse_args()


def make_model(kind: str):
    """Create the classical classifier used after feature extraction."""
    if kind == "logistic":
        clf = LogisticRegression(solver="lbfgs", C=1.0, max_iter=4000, random_state=1234)
    else:
        clf = SVC(kernel="linear", C=1.0, decision_function_shape="ovr", random_state=1234)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = build_manifest(args.audio_dir)

    # Extract features once, then reuse the matrix in all LOSO folds.
    feature_rows = []
    for row in manifest.itertuples(index=False):
        feature_rows.append(extract_107_features(row.path))
    x = np.vstack(feature_rows)
    y = manifest["label"].to_numpy(dtype=int)

    fold_metrics = []
    prediction_parts = []
    for speaker in sorted(manifest["speaker"].unique()):
        test_mask = manifest["speaker"].to_numpy() == speaker
        train_mask = ~test_mask
        model = make_model(args.classifier)
        model.fit(x[train_mask], y[train_mask])
        pred = model.predict(x[test_mask])

        metrics = compute_metrics(y[test_mask], pred)
        metrics.update({"speaker_out": speaker, "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum())})
        fold_metrics.append(metrics)

        pred_df = manifest.loc[test_mask, ["path", "file", "speaker", "emotion", "label"]].copy()
        pred_df["pred_label"] = pred
        pred_df["pred_emotion"] = [ID_TO_CLASS[int(p)] for p in pred]
        prediction_parts.append(pred_df)

    save_evaluation_outputs(
        out_dir,
        manifest,
        pd.concat(prediction_parts, ignore_index=True),
        pd.DataFrame(fold_metrics),
    )
    print(f"Saved classical {args.classifier} results to: {out_dir}")


if __name__ == "__main__":
    main()


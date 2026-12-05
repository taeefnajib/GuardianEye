"""Train the learned pose-branch classifier on pose window features.

Window features are produced by replaying cached per-frame pose features
through the *runtime* ``PoseWindow`` class, so training and inference share
feature code. Missing features stay NaN; HistGradientBoosting handles NaN
natively. Probabilities are calibrated on the validation split (sigmoid).

Usage:
    python -m ml.training.train_pose_classifier
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from ml.datasets.cache import cached_frame_features, load_cache
from services.inference.config import get_config, resolve_path
from services.inference.features import WINDOW_FEATURE_NAMES, PoseWindow, features_to_vector


def window_dataset(video_ids: list[str], window_seconds: float) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, groups = [], [], []
    for vid in video_ids:
        cache = load_cache(vid)
        window = PoseWindow(window_seconds)
        for ff, label in zip(cached_frame_features(cache), cache["labels"]):
            window.push(ff)
            feats = window.features()
            if feats is None:
                continue
            xs.append(features_to_vector(feats))
            ys.append(int(label))
            groups.append(vid)
    return np.asarray(xs), np.asarray(ys), groups


def summarise(probs: np.ndarray, y: np.ndarray) -> dict:
    out = {"n": int(len(y)), "positives": int(y.sum()), "f1@0.5": float(f1_score(y, probs >= 0.5, zero_division=0))}
    if 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, probs))
        out["average_precision"] = float(average_precision_score(y, probs))
    return out


def split_ids(name: str) -> list[str]:
    return pd.read_csv(resolve_path(f"data/splits/{name}.csv"))["video_id"].tolist()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = get_config()
    xtr, ytr, _ = window_dataset(split_ids("train"), cfg.pose.window_seconds)
    xva, yva, _ = window_dataset(split_ids("validation"), cfg.pose.window_seconds)
    print(f"train windows {len(ytr)} (pos {ytr.sum()}), val windows {len(yva)} (pos {yva.sum()})")

    base = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
        class_weight="balanced", random_state=args.seed,
    )
    base.fit(xtr, ytr)
    raw_val = base.predict_proba(xva)[:, 1]
    calibrated = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    calibrated.fit(xva, yva)
    cal_val = calibrated.predict_proba(xva)[:, 1]

    version = f"pose_hgb-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    out = resolve_path(cfg.pose.classifier_path or "artifacts/checkpoints/pose_classifier.joblib")
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": calibrated, "feature_names": list(WINDOW_FEATURE_NAMES), "version": version}, out)

    report = {
        "version": version,
        "config_fingerprint": cfg.fingerprint(),
        "train": {"windows": int(len(ytr)), "positives": int(ytr.sum())},
        "validation_raw": summarise(raw_val, yva),
        "validation_calibrated": summarise(cal_val, yva),
        "note": "Calibration fitted on the validation split; report test metrics via ml.evaluation.evaluate.",
    }
    path = resolve_path("artifacts/metrics/pose_classifier_training.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

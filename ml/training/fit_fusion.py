"""Fit a logistic meta-classifier fusing pose and video branch scores.

Fitted on validation-split branch outputs (frames where both branches are
available). Writes JSON coefficients consumed by ``ScoreFusion``.

Usage:
    python -m ml.training.fit_fusion
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.evaluation.replay import branch_scores
from services.inference.config import get_config, resolve_device, resolve_path
from services.inference.pose_branch import PoseScorerFactory
from services.inference.video_branch import TemporalVideoClassifier


def main() -> int:
    cfg = get_config()
    factory = PoseScorerFactory(
        resolve_path(cfg.pose.sequence_model_path) if cfg.pose.sequence_model_path else None,
        resolve_path(cfg.pose.classifier_path) if cfg.pose.classifier_path else None,
        resolve_device(cfg.pose.device),
    )
    scorer = factory.create()
    clf = TemporalVideoClassifier(
        resolve_path(cfg.video_classifier.checkpoint), resolve_device(cfg.video_classifier.device),
        cfg.video_classifier.stride_frames,
    )
    ids = pd.read_csv(resolve_path("data/splits/validation.csv"))["video_id"].tolist()
    xs, ys = [], []
    for vid in ids:
        _, labels, pose, video, _ = branch_scores(vid, scorer, clf, cfg.pose.window_seconds)
        ok = ~np.isnan(pose) & ~np.isnan(video)
        xs.append(np.column_stack([pose[ok], video[ok]]))
        ys.append(labels[ok])
    x, y = np.vstack(xs), np.concatenate(ys)
    lr = LogisticRegression(class_weight=None, C=1.0).fit(x, y)
    probs = lr.predict_proba(x)[:, 1]
    meta = {
        "intercept": float(lr.intercept_[0]),
        "coef_pose": float(lr.coef_[0, 0]),
        "coef_video": float(lr.coef_[0, 1]),
        "pose_scorer": scorer.kind,
        "video_classifier": clf.version,
        "fitted_on": "validation split",
        "n": int(len(y)),
        "positives": int(y.sum()),
        "validation_roc_auc": float(roc_auc_score(y, probs)) if 0 < y.sum() < len(y) else None,
        "validation_average_precision": float(average_precision_score(y, probs)) if y.sum() else None,
    }
    out = resolve_path(cfg.fusion.meta_model_path or "artifacts/checkpoints/fusion_meta.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

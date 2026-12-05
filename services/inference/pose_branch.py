"""Branch A scoring: turn pose window features into a fall-likelihood score.

Two scorers share one interface:

* ``LearnedPoseScorer`` - a scikit-learn classifier trained on window features
  (``ml/training/train_pose_classifier.py``). Preferred when available.
* ``HeuristicPoseScorer`` - a transparent rule-based score combining posture
  (torso angle, box aspect) with a recent transition (hip drop / downward
  speed). It is *uncalibrated* and labelled as heuristic in the UI.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .features import WINDOW_FEATURE_NAMES, features_to_vector

log = logging.getLogger(__name__)


@dataclass
class PoseScore:
    score: float
    kind: str                    # "learned" | "heuristic"
    evidence: dict[str, float]   # named components for explanation


class PoseScorer(Protocol):
    kind: str

    def score(self, features: dict[str, float]) -> PoseScore: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _soft(value: float, centre: float, width: float) -> float:
    """Soft threshold in [0,1]; NaN (unobservable) contributes 0."""
    if not np.isfinite(value):
        return 0.0
    return _sigmoid((value - centre) / width)


class HeuristicPoseScorer:
    kind = "heuristic"

    def score(self, features: dict[str, float]) -> PoseScore:
        orientation = _soft(features["torso_angle_deg"], 55.0, 8.0)
        aspect = _soft(features["bbox_aspect"], 1.0, 0.15)
        posture = 0.6 * orientation + 0.4 * aspect

        drop = _soft(features["hip_drop"], 0.35, 0.08)
        velocity = _soft(features["max_down_velocity"], 1.2, 0.3)
        rotation = _soft(features["torso_angle_change_deg"], 40.0, 8.0)
        transition = max(drop, velocity, rotation)

        score = posture * (0.3 + 0.7 * transition)
        return PoseScore(
            score=float(np.clip(score, 0.0, 1.0)),
            kind=self.kind,
            evidence={
                "lying_posture": round(posture, 3),
                "rapid_transition": round(transition, 3),
                "torso_angle_deg": _round(features["torso_angle_deg"]),
                "hip_drop_body_heights": _round(features["hip_drop"]),
            },
        )


class LearnedPoseScorer:
    kind = "learned"

    def __init__(self, path: Path) -> None:
        import joblib

        bundle = joblib.load(path)
        if tuple(bundle["feature_names"]) != WINDOW_FEATURE_NAMES:
            raise ValueError("Pose classifier was trained on a different feature set")
        self.model = bundle["model"]
        self.version = bundle.get("version", path.name)
        self._fallback = HeuristicPoseScorer()

    def score(self, features: dict[str, float]) -> PoseScore:
        vec = features_to_vector(features).reshape(1, -1)
        prob = float(self.model.predict_proba(vec)[0, 1])
        heuristic = self._fallback.score(features)
        return PoseScore(score=prob, kind=self.kind, evidence=heuristic.evidence)


def _round(v: float) -> float | None:  # type: ignore[return]
    return round(float(v), 3) if np.isfinite(v) else None


def build_pose_scorer(classifier_path: Path | None) -> PoseScorer:
    if classifier_path is not None and classifier_path.exists():
        try:
            scorer = LearnedPoseScorer(classifier_path)
            log.info("Using learned pose classifier %s", classifier_path.name)
            return scorer
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not load pose classifier %s (%s); using heuristic", classifier_path, exc)
    return HeuristicPoseScorer()

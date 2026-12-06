"""Branch C: fusion of branch scores into one hybrid event score.

Two strategies:

* ``weighted`` - a configurable weighted mean of the branch scores that are
  available for the current frame, renormalised over those branches. This is
  a *score*, not a probability.
* ``meta`` - a logistic meta-classifier fitted on held-out branch outputs
  (out-of-fold, ``ml/training/cross_validate.py``), stored as JSON
  coefficients, optionally with a pose x video interaction term.

The result always records which branches contributed so the UI can say e.g.
"pose only" when the video classifier is unavailable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class FusionResult:
    hybrid_score: float | None
    method: str                       # "weighted" | "meta" | "none"
    contributing: tuple[str, ...]     # e.g. ("pose", "video")


class ScoreFusion:
    def __init__(self, pose_weight: float, video_weight: float, meta_model_path: Path | None = None) -> None:
        self.pose_weight = pose_weight
        self.video_weight = video_weight
        self.meta: dict | None = None
        if meta_model_path is not None and meta_model_path.exists():
            with meta_model_path.open("r", encoding="utf-8") as fh:
                self.meta = json.load(fh)

    @property
    def method(self) -> str:
        return "meta" if self.meta else "weighted"

    def fuse(self, pose_score: float | None, video_score: float | None) -> FusionResult:
        available = {k: v for k, v in (("pose", pose_score), ("video", video_score)) if v is not None}
        if not available:
            return FusionResult(None, "none", ())

        if self.meta and len(available) == 2:
            p, v = float(pose_score), float(video_score)  # type: ignore[arg-type]
            z = (
                self.meta["intercept"]
                + self.meta["coef_pose"] * p
                + self.meta["coef_video"] * v
                # Optional interaction term: lets the model require agreement.
                + self.meta.get("coef_interaction", 0.0) * p * v
            )
            return FusionResult(1.0 / (1.0 + math.exp(-z)), "meta", ("pose", "video"))

        weights = {"pose": self.pose_weight, "video": self.video_weight}
        total = sum(weights[k] for k in available)
        if total <= 0:  # e.g. only a zero-weighted branch is present
            return FusionResult(None, "none", ())
        score = sum(weights[k] * v for k, v in available.items()) / total
        return FusionResult(float(score), "weighted", tuple(sorted(available)))

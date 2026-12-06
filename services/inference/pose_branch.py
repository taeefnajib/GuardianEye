"""Branch A scoring: turn pose evidence into a fall-likelihood score.

All scorers share one stateful interface, called once per sampled frame:

    scorer.reset()
    scorer.update(pose_frame, window_features) -> PoseScore | None

``None`` means no pose evidence for this frame (no person detected, or the
sequence buffer is not full yet). Implementations:

* ``SequencePoseScorer`` - GRU over the last T skeleton frames
  (``ml/models/skeleton_gru.py``), temperature-calibrated. Preferred.
* ``LearnedPoseScorer`` - scikit-learn classifier on window summary features.
* ``HeuristicPoseScorer`` - transparent rule-based score; *uncalibrated* and
  labelled as heuristic in the UI.

Scorers hold per-video state, so every analysis gets its own instance from
``PoseScorerFactory.create()``; heavy models are loaded once and shared.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .features import WINDOW_FEATURE_NAMES, features_to_vector
from .pose import PoseFrame
from .skeleton import SkeletonWindow

log = logging.getLogger(__name__)


@dataclass
class PoseScore:
    score: float
    kind: str                    # "sequence" | "learned" | "heuristic"
    evidence: dict[str, float]   # named components for explanation


class PoseScorer(Protocol):
    kind: str

    def reset(self) -> None: ...

    def update(self, pose: PoseFrame, features: dict[str, float] | None) -> PoseScore | None: ...


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _soft(value: float, centre: float, width: float) -> float:
    """Soft threshold in [0,1]; NaN (unobservable) contributes 0."""
    if not np.isfinite(value):
        return 0.0
    return _sigmoid((value - centre) / width)


def _round(v: float) -> float | None:
    return round(float(v), 3) if np.isfinite(v) else None


def heuristic_evidence(features: dict[str, float]) -> tuple[float, dict[str, float | None]]:
    orientation = _soft(features["torso_angle_deg"], 55.0, 8.0)
    aspect = _soft(features["bbox_aspect"], 1.0, 0.15)
    posture = 0.6 * orientation + 0.4 * aspect
    drop = _soft(features["hip_drop"], 0.35, 0.08)
    velocity = _soft(features["max_down_velocity"], 1.2, 0.3)
    rotation = _soft(features["torso_angle_change_deg"], 40.0, 8.0)
    transition = max(drop, velocity, rotation)
    score = float(np.clip(posture * (0.3 + 0.7 * transition), 0.0, 1.0))
    return score, {
        "lying_posture": round(posture, 3),
        "rapid_transition": round(transition, 3),
        "torso_angle_deg": _round(features["torso_angle_deg"]),
        "hip_drop_body_heights": _round(features["hip_drop"]),
    }


class HeuristicPoseScorer:
    kind = "heuristic"

    def reset(self) -> None:
        pass

    def score(self, features: dict[str, float]) -> PoseScore:
        s, evidence = heuristic_evidence(features)
        return PoseScore(s, self.kind, evidence)  # type: ignore[arg-type]

    def update(self, pose: PoseFrame, features: dict[str, float] | None) -> PoseScore | None:
        return self.score(features) if features is not None else None


class LearnedPoseScorer:
    kind = "learned"

    def __init__(self, path: Path) -> None:
        import joblib

        bundle = joblib.load(path)
        if tuple(bundle["feature_names"]) != WINDOW_FEATURE_NAMES:
            raise ValueError("Pose classifier was trained on a different feature set")
        self.model = bundle["model"]
        self.version = bundle.get("version", path.name)

    def reset(self) -> None:
        pass

    def score(self, features: dict[str, float]) -> PoseScore:
        prob = float(self.model.predict_proba(features_to_vector(features).reshape(1, -1))[0, 1])
        return PoseScore(prob, self.kind, heuristic_evidence(features)[1])  # type: ignore[arg-type]

    def update(self, pose: PoseFrame, features: dict[str, float] | None) -> PoseScore | None:
        return self.score(features) if features is not None else None


class SequenceModel:
    """Loaded skeleton-GRU checkpoint, shared between scorer instances."""

    def __init__(self, path: Path, device: str) -> None:
        import torch

        from ml.models.skeleton_gru import SkeletonGRU

        bundle = torch.load(path, map_location="cpu", weights_only=False)
        self.model = SkeletonGRU(**bundle["model_config"])
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.length = int(bundle["sequence_length"])
        self.min_frames = int(bundle.get("min_frames", self.length))
        self.smoothing = bundle.get("smoothing")          # None -> module default
        self.sample_fps = bundle.get("sample_fps")
        self.temperature = float(bundle.get("temperature", 1.0))
        self.version = bundle.get("version", path.name)
        self._torch = torch

    def predict(self, seq: np.ndarray) -> float:
        torch = self._torch
        with torch.inference_mode():
            logit = float(self.model(torch.from_numpy(seq).unsqueeze(0).to(self.device))[0])
        return 1.0 / (1.0 + math.exp(-logit / self.temperature))


class SequencePoseScorer:
    kind = "sequence"

    def __init__(self, model: SequenceModel) -> None:
        self.model = model
        self.window = SkeletonWindow(model.length, model.min_frames, model.smoothing)

    def reset(self) -> None:
        self.window.reset()

    def update(self, pose: PoseFrame, features: dict[str, float] | None) -> PoseScore | None:
        seq = self.window.push(pose)
        if seq is None or pose.person is None:
            return None
        evidence = heuristic_evidence(features)[1] if features is not None else {}
        return PoseScore(self.model.predict(seq), self.kind, evidence)  # type: ignore[arg-type]


class PoseScorerFactory:
    """Chooses the best available scorer once and creates per-video instances."""

    def __init__(self, sequence_path: Path | None, classifier_path: Path | None, device: str = "cpu") -> None:
        self._sequence: SequenceModel | None = None
        self._learned: LearnedPoseScorer | None = None
        if sequence_path is not None and sequence_path.exists():
            try:
                self._sequence = SequenceModel(sequence_path, device)
                log.info("Using skeleton-sequence pose model %s", sequence_path.name)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not load sequence pose model %s (%s)", sequence_path, exc)
        if self._sequence is None and classifier_path is not None and classifier_path.exists():
            try:
                self._learned = LearnedPoseScorer(classifier_path)
                log.info("Using learned pose classifier %s", classifier_path.name)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not load pose classifier %s (%s); using heuristic", classifier_path, exc)

    @property
    def kind(self) -> str:
        return "sequence" if self._sequence else "learned" if self._learned else "heuristic"

    @property
    def version(self) -> str | None:
        if self._sequence:
            return self._sequence.version
        return self._learned.version if self._learned else None

    def create(self) -> PoseScorer:
        if self._sequence is not None:
            return SequencePoseScorer(self._sequence)
        if self._learned is not None:
            return self._learned       # stateless, safe to share
        return HeuristicPoseScorer()

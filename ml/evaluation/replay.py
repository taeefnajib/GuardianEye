"""Replay cached videos through the runtime scoring, fusion and event code.

Uses the same classes as the live pipeline (PoseWindow, pose scorers,
TemporalVideoClassifier, ScoreFusion, TemporalEventEngine); only the YOLO
step is replaced by the cache, which was produced by the same adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.datasets.cache import cached_frame_features, load_cache
from services.inference.config import EventConfig
from services.inference.events import TemporalEventEngine
from services.inference.features import PoseWindow
from services.inference.fusion import ScoreFusion
from services.inference.pose_branch import PoseScorer
from services.inference.video_branch import TemporalVideoClassifier


@dataclass
class ReplayResult:
    video_id: str
    timestamps: np.ndarray
    labels: np.ndarray
    pose: np.ndarray            # NaN where unavailable
    video: np.ndarray
    hybrid: np.ndarray
    alerts: list[float] = field(default_factory=list)
    duration: float = 0.0


def branch_scores(
    video_id: str, pose_scorer: PoseScorer, video_clf: TemporalVideoClassifier | None, window_seconds: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    cache = load_cache(video_id)
    window = PoseWindow(window_seconds)
    if video_clf is not None:
        video_clf.reset()
    pose, video = [], []
    frames = cache["frames"]
    for i, ff in enumerate(cached_frame_features(cache)):
        window.push(ff)
        feats = window.features()
        pose.append(pose_scorer.score(feats).score if feats is not None else np.nan)
        if video_clf is not None:
            vs = video_clf.push_preprocessed(frames[i].astype(np.float32) / 255.0, ff.media_timestamp)
            video.append(vs.score if vs is not None else np.nan)
        else:
            video.append(np.nan)
    ts = cache["timestamps"]
    duration = float(ts[-1]) if len(ts) else 0.0
    return ts, cache["labels"], np.asarray(pose), np.asarray(video), duration


def fuse_and_detect(
    video_id: str,
    ts: np.ndarray,
    labels: np.ndarray,
    pose: np.ndarray,
    video: np.ndarray,
    fusion: ScoreFusion,
    events: EventConfig,
    duration: float,
) -> ReplayResult:
    engine = TemporalEventEngine(events)
    hybrid, alerts = [], []
    for t, p, v in zip(ts, pose, video):
        r = fusion.fuse(None if np.isnan(p) else float(p), None if np.isnan(v) else float(v))
        hybrid.append(np.nan if r.hybrid_score is None else r.hybrid_score)
        if engine.update(r.hybrid_score, float(t)).alert:
            alerts.append(float(t))
    return ReplayResult(video_id, ts, labels, pose, video, np.asarray(hybrid), alerts, duration)

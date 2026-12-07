"""Replay cached videos through the runtime scoring, fusion and event code.

Uses the same classes as the live pipeline (PoseWindow, pose scorers,
TemporalVideoClassifier, ScoreFusion, TemporalEventEngine); only the YOLO
step is replaced by the cache, which was produced by the same adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.datasets.cache import cached_frame_features, load_cache
from services.inference.config import EventConfig, RepetitionConfig
from services.inference.events import TemporalEventEngine
from services.inference.features import PoseWindow
from services.inference.fusion import ScoreFusion
from services.inference.pose import PersonPose, PoseFrame
from services.inference.pose_branch import PoseScorer
from services.inference.repetition import RepetitionDetector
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


def cached_pose_frames(cache: dict) -> list[PoseFrame]:
    """Rebuild the adapter's PoseFrame objects from the cache."""
    w, h = int(cache["frame_width"]), int(cache["frame_height"])
    out = []
    for t, box, kp, conf in zip(cache["timestamps"], cache["bboxes"], cache["keypoints"],
                                cache["keypoint_confidence"]):
        person = None
        if np.all(np.isfinite(box)):
            person = PersonPose(tuple(float(b) for b in box), 1.0, kp.astype(float), conf.astype(float))
        out.append(PoseFrame(float(t), w, h, person, int(person is not None)))
    return out


def branch_scores(
    video_id: str, pose_scorer: PoseScorer, video_clf: TemporalVideoClassifier | None, window_seconds: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    cache = load_cache(video_id)
    window = PoseWindow(window_seconds)
    pose_scorer.reset()
    if video_clf is not None:
        video_clf.reset()
    pose, video = [], []
    frames = cache["crop_frames"] if video_clf is not None and video_clf.input_mode == "person_crop" else cache["frames"]
    poses = cached_pose_frames(cache)
    for i, ff in enumerate(cached_frame_features(cache)):
        window.push(ff)
        ps = pose_scorer.update(poses[i], window.features())
        pose.append(ps.score if ps is not None else np.nan)
        if video_clf is not None:
            vs = video_clf.push_preprocessed(frames[i].astype(np.float32) / 255.0, ff.media_timestamp)
            video.append(vs.score if vs is not None else np.nan)
        else:
            video.append(np.nan)
    ts = cache["timestamps"]
    duration = float(ts[-1]) if len(ts) else 0.0
    return ts, cache["labels"], np.asarray(pose), np.asarray(video), duration


def repetition_hold(video_id: str, config: RepetitionConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (reversal count, hold flag) from the cached pose, as the live pipeline computes them."""
    det = RepetitionDetector(config)
    counts, hold = [], []
    for pf in cached_pose_frames(load_cache(video_id)):
        counts.append(det.update(pf))
        hold.append(det.repetitive)
    return np.asarray(counts), np.asarray(hold, dtype=bool)


def fuse_and_detect(
    video_id: str,
    ts: np.ndarray,
    labels: np.ndarray,
    pose: np.ndarray,
    video: np.ndarray,
    fusion: ScoreFusion,
    events: EventConfig,
    duration: float,
    hold: np.ndarray | None = None,
) -> ReplayResult:
    """Replay fusion + event engine. ``hold`` (bool per frame) is the exercise guard."""
    engine = TemporalEventEngine(events)
    hybrid, alerts = [], []
    for i, (t, p, v) in enumerate(zip(ts, pose, video)):
        r = fusion.fuse(None if np.isnan(p) else float(p), None if np.isnan(v) else float(v))
        hybrid.append(np.nan if r.hybrid_score is None else r.hybrid_score)
        if engine.update(r.hybrid_score, float(t), hold=bool(hold[i]) if hold is not None else False).alert:
            alerts.append(float(t))
    return ReplayResult(video_id, ts, labels, pose, video, np.asarray(hybrid), alerts, duration)

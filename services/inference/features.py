"""Pose-derived movement features.

Per-frame features are computed in pixel-aspect-correct space (normalised
coordinates are rescaled by frame width/height before computing angles).
Missing keypoints stay NaN; a feature that cannot be computed is NaN, and the
window aggregator reports how much of the window was observable.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .pose import PoseFrame

WINDOW_FEATURE_NAMES: tuple[str, ...] = (
    "torso_angle_deg",          # current torso angle from vertical (0 upright, 90 horizontal)
    "torso_angle_change_deg",   # current angle minus the minimum angle in the window
    "bbox_aspect",              # current bbox width / height (pixels)
    "bbox_aspect_change",       # current aspect minus the minimum aspect in the window
    "hip_drop",                 # hip-centre downward displacement in body heights
    "max_down_velocity",        # max downward hip-centre speed, body heights / second
    "center_speed",             # mean body-centre speed, body heights / second
    "keypoint_visibility",      # mean keypoint confidence over the window
    "observed_fraction",        # fraction of window frames with a detected person
)


@dataclass
class FrameFeatures:
    media_timestamp: float
    observed: bool
    torso_angle_deg: float = math.nan
    bbox_aspect: float = math.nan
    hip_y: float = math.nan          # normalised (0 top .. 1 bottom)
    center_x: float = math.nan
    center_y: float = math.nan
    body_height: float = math.nan    # normalised bbox height
    visibility: float = math.nan


def _midpoint(kp: np.ndarray, names: tuple[str, ...], a: str, b: str) -> np.ndarray:
    pa, pb = kp[names.index(a)], kp[names.index(b)]
    pts = [p for p in (pa, pb) if not np.isnan(p).any()]
    if not pts:
        return np.array([math.nan, math.nan])
    return np.mean(pts, axis=0)


def frame_features(frame: PoseFrame) -> FrameFeatures:
    person = frame.person
    if person is None:
        return FrameFeatures(frame.media_timestamp, observed=False)
    names = frame.keypoint_names
    kp = person.keypoints
    x1, y1, x2, y2 = person.bbox
    w_px = (x2 - x1) * frame.frame_width
    h_px = (y2 - y1) * frame.frame_height

    shoulders = _midpoint(kp, names, "left_shoulder", "right_shoulder")
    hips = _midpoint(kp, names, "left_hip", "right_hip")
    angle = math.nan
    if not (np.isnan(shoulders).any() or np.isnan(hips).any()):
        dx = (shoulders[0] - hips[0]) * frame.frame_width
        dy = (hips[1] - shoulders[1]) * frame.frame_height  # positive when shoulders above hips
        if abs(dx) + abs(dy) > 1e-6:
            angle = math.degrees(math.atan2(abs(dx), dy))   # 0 upright, 90 horizontal, >90 inverted
            angle = min(angle, 180.0)

    return FrameFeatures(
        media_timestamp=frame.media_timestamp,
        observed=True,
        torso_angle_deg=angle,
        bbox_aspect=(w_px / h_px) if h_px > 1 else math.nan,
        hip_y=float(hips[1]) if not np.isnan(hips[1]) else (y1 + y2) / 2,
        center_x=(x1 + x2) / 2,
        center_y=(y1 + y2) / 2,
        body_height=y2 - y1,
        visibility=float(np.mean(person.keypoint_confidence)),
    )


def _nanmin(values: list[float]) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.nanmin(arr)) if np.isfinite(arr).any() else math.nan


class PoseWindow:
    """Rolling window of per-frame features producing window-level features."""

    def __init__(self, window_seconds: float) -> None:
        self.window_seconds = window_seconds
        self._frames: deque[FrameFeatures] = deque()

    def reset(self) -> None:
        self._frames.clear()

    def push(self, ff: FrameFeatures) -> None:
        self._frames.append(ff)
        while self._frames and ff.media_timestamp - self._frames[0].media_timestamp > self.window_seconds:
            self._frames.popleft()

    def features(self) -> dict[str, float] | None:
        """Window features, or None when the current frame has no person."""
        if not self._frames or not self._frames[-1].observed:
            return None
        frames = list(self._frames)
        obs = [f for f in frames if f.observed]
        cur = frames[-1]
        heights = [f.body_height for f in obs if np.isfinite(f.body_height)]
        # Use the tallest observed height as the scale: it is the upright body size.
        scale = max(heights) if heights else math.nan

        hip_drop = math.nan
        max_down_v = math.nan
        center_speed = math.nan
        if np.isfinite(scale) and scale > 1e-3 and len(obs) >= 2:
            hip_drop = (cur.hip_y - _nanmin([f.hip_y for f in obs])) / scale
            down_v, speeds = [], []
            for a, b in zip(obs, obs[1:]):
                dt = b.media_timestamp - a.media_timestamp
                if dt <= 0:
                    continue
                if np.isfinite(a.hip_y) and np.isfinite(b.hip_y):
                    down_v.append((b.hip_y - a.hip_y) / scale / dt)
                speeds.append(math.hypot(b.center_x - a.center_x, b.center_y - a.center_y) / scale / dt)
            max_down_v = max(down_v) if down_v else math.nan
            center_speed = float(np.mean(speeds)) if speeds else math.nan

        return {
            "torso_angle_deg": cur.torso_angle_deg,
            "torso_angle_change_deg": cur.torso_angle_deg - _nanmin([f.torso_angle_deg for f in obs]),
            "bbox_aspect": cur.bbox_aspect,
            "bbox_aspect_change": cur.bbox_aspect - _nanmin([f.bbox_aspect for f in obs]),
            "hip_drop": hip_drop,
            "max_down_velocity": max_down_v,
            "center_speed": center_speed,
            "keypoint_visibility": float(np.nanmean([f.visibility for f in obs])),
            "observed_fraction": len(obs) / len(frames),
        }


def features_to_vector(features: dict[str, float]) -> np.ndarray:
    return np.array([features[name] for name in WINDOW_FEATURE_NAMES], dtype=float)

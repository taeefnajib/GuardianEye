"""Skeleton-sequence representation shared by training and live inference.

Per sampled frame the pose adapter gives keypoints (pixels, NaN if not
visible), keypoint confidences and a person box. This module turns a window
of frames into a ``(T, F)`` array for the skeleton GRU:

1. **Smoothing.** A causal One-Euro filter per keypoint coordinate
   (``KeypointSmoother``). It smooths strongly when a joint moves slowly
   (removing detector jitter) and weakly when it moves fast, so a real fall
   keeps its speed. A joint that disappears is reset, not extrapolated.
2. **Normalisation.** Coordinates relative to the window's reference hip
   centre, divided by the window's reference (tallest observed) body height,
   so a fall appears as a vertical drop and a shrinking box.
3. **Per-frame features.** Per keypoint x, y, confidence (0 when invisible),
   then: observed flag, box aspect (w/h), box height relative to the
   reference, and velocities in reference heights per second of the hip
   centre (vertical, horizontal) and shoulder centre (vertical).
4. **Early start.** A window can be scored once ``min_frames`` frames exist;
   it is left-padded with all-zero rows (observed flag 0), identically in
   training and live.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .pose import COCO_KEYPOINTS, PoseFrame

N_KP = len(COCO_KEYPOINTS)
EXTRA_FEATURES = ("observed", "box_aspect", "box_rel_height", "hip_vy", "hip_vx", "shoulder_vy")
FRAME_FEATURES = N_KP * 3 + len(EXTRA_FEATURES)
LEFT_RIGHT = [COCO_KEYPOINTS.index(n.replace("left", "right") if "left" in n else n.replace("right", "left"))
              for n in COCO_KEYPOINTS]
_LHIP, _RHIP = COCO_KEYPOINTS.index("left_hip"), COCO_KEYPOINTS.index("right_hip")
_LSH, _RSH = COCO_KEYPOINTS.index("left_shoulder"), COCO_KEYPOINTS.index("right_shoulder")
_HIP_VX = N_KP * 3 + EXTRA_FEATURES.index("hip_vx")

DEFAULT_SMOOTHING = {"min_cutoff": 1.5, "beta": 0.02, "d_cutoff": 1.0}   # pixels, Hz


def frame_arrays(pose: PoseFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(keypoints_px (K,2) NaN if invisible, confidence (K,), bbox_px (4,) or None)."""
    if pose.person is None:
        return np.full((N_KP, 2), np.nan), np.zeros(N_KP), None
    w, h = pose.frame_width, pose.frame_height
    kp = pose.person.keypoints * np.array([w, h])
    x1, y1, x2, y2 = pose.person.bbox
    return kp, pose.person.keypoint_confidence.astype(float), np.array([x1 * w, y1 * h, x2 * w, y2 * h])


class KeypointSmoother:
    """Causal One-Euro filter over (K,2) keypoints in pixels."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, kp: np.ndarray, t: float) -> np.ndarray:
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._dx, self._t = kp.copy(), np.zeros_like(kp), t
            return kp.copy()
        dt = t - self._t
        prev_ok = ~np.isnan(self._x)
        now_ok = ~np.isnan(kp)
        both = prev_ok & now_ok
        dx = np.zeros_like(kp)
        dx[both] = (kp[both] - self._x[both]) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = np.where(both, a_d * dx + (1 - a_d) * self._dx, 0.0)
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        out = np.where(both, a * kp + (1 - a) * self._x, kp)   # new or lost joints: raw value / NaN
        self._x, self._dx, self._t = out, dx_hat, t
        return out.copy()


def _centre(kp: np.ndarray, a: int, b: int) -> np.ndarray | None:
    pts = kp[[a, b]]
    pts = pts[~np.isnan(pts).any(axis=1)]
    return pts.mean(axis=0) if len(pts) else None


def build_sequence(
    kps: list[np.ndarray],
    confs: list[np.ndarray],
    boxes: list[np.ndarray | None],
    ts: list[float],
    length: int | None = None,
) -> np.ndarray:
    """Encode one window; left-padded with zero rows to ``length``."""
    t_n = len(kps)
    length = length or t_n
    out = np.zeros((length, FRAME_FEATURES), dtype=np.float32)
    off = length - t_n
    heights = [b[3] - b[1] for b in boxes if b is not None]
    if not heights:
        return out
    ref_h = max(max(heights), 1.0)
    ref_c = None
    for kp, box in zip(kps, boxes):
        if box is not None:
            ref_c = _centre(kp, _LHIP, _RHIP)
            if ref_c is None:
                ref_c = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
            break
    assert ref_c is not None
    prev_hip = prev_sh = prev_t = None
    for i, (kp, conf, box, t) in enumerate(zip(kps, confs, boxes, ts)):
        if box is None:
            prev_hip = prev_sh = prev_t = None
            continue
        rel = (kp - ref_c) / ref_h
        vis = ~np.isnan(rel).any(axis=1)
        feats = np.zeros((N_KP, 3), dtype=np.float32)
        feats[vis, :2] = rel[vis]
        feats[vis, 2] = conf[vis]
        bw, bh = box[2] - box[0], box[3] - box[1]
        hip, sh = _centre(kp, _LHIP, _RHIP), _centre(kp, _LSH, _RSH)
        hip_vy = hip_vx = sh_vy = 0.0
        if prev_t is not None and t > prev_t:
            dt = t - prev_t
            if hip is not None and prev_hip is not None:
                hip_vy, hip_vx = (hip[1] - prev_hip[1]) / ref_h / dt, (hip[0] - prev_hip[0]) / ref_h / dt
            if sh is not None and prev_sh is not None:
                sh_vy = (sh[1] - prev_sh[1]) / ref_h / dt
        row = out[off + i]
        row[: N_KP * 3] = feats.reshape(-1)
        row[N_KP * 3 :] = (1.0, bw / max(bh, 1.0), bh / ref_h, hip_vy, hip_vx, sh_vy)
        prev_hip, prev_sh, prev_t = hip, sh, t
    return out


def mirror(seq: np.ndarray) -> np.ndarray:
    """Horizontal flip augmentation: negate x (and horizontal velocity), swap left/right."""
    kp = seq[:, : N_KP * 3].reshape(len(seq), N_KP, 3).copy()
    kp[:, :, 0] *= -1
    kp = kp[:, LEFT_RIGHT]
    out = seq.copy()
    out[:, : N_KP * 3] = kp.reshape(len(seq), -1)
    out[:, _HIP_VX] *= -1
    return out


def smoothed_stream(
    kps: list[np.ndarray], ts: list[float], smoothing: dict | None = None
) -> list[np.ndarray]:
    """Smooth a whole video's keypoints exactly as ``SkeletonWindow`` does live."""
    sm = KeypointSmoother(**(smoothing or DEFAULT_SMOOTHING))
    return [sm(k, float(t)) for k, t in zip(kps, ts)]


class SkeletonWindow:
    """Rolling buffer of the last ``length`` frames for live inference."""

    def __init__(self, length: int, min_frames: int | None = None, smoothing: dict | None = None) -> None:
        self.length = length
        self.min_frames = min_frames or length
        self._smoother = KeypointSmoother(**(smoothing or DEFAULT_SMOOTHING))
        self._frames: deque = deque(maxlen=length)

    def reset(self) -> None:
        self._frames.clear()
        self._smoother.reset()

    def push(self, pose: PoseFrame) -> np.ndarray | None:
        kp, conf, box = frame_arrays(pose)
        self._frames.append((self._smoother(kp, pose.media_timestamp), conf, box, pose.media_timestamp))
        if len(self._frames) < self.min_frames:
            return None
        kps, confs, boxes, ts = zip(*self._frames)
        return build_sequence(list(kps), list(confs), list(boxes), list(ts), self.length)

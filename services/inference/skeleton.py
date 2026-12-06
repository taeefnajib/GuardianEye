"""Skeleton-sequence representation shared by training and live inference.

A window of ``T`` consecutive sampled pose frames becomes a ``(T, F)`` array:

* per keypoint: x, y (relative to the window's reference hip centre, divided
  by the window's reference body height, in pixel-aspect-correct units) and
  the keypoint confidence; invisible keypoints are 0 with confidence 0,
* per frame: an ``observed`` flag, the box aspect ratio (w/h), and the box
  height relative to the reference height.

The reference body height is the tallest observed box in the window (the
upright size), so a fall shows up as a vertical drop and a shrinking box
rather than being normalised away.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .pose import COCO_KEYPOINTS, PoseFrame

N_KP = len(COCO_KEYPOINTS)
FRAME_FEATURES = N_KP * 3 + 3
LEFT_RIGHT = [COCO_KEYPOINTS.index(n.replace("left", "right") if "left" in n else n.replace("right", "left"))
              for n in COCO_KEYPOINTS]
_LHIP, _RHIP = COCO_KEYPOINTS.index("left_hip"), COCO_KEYPOINTS.index("right_hip")


def frame_arrays(pose: PoseFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(keypoints_px (K,2) NaN if invisible, confidence (K,), bbox_px (4,) or None)."""
    if pose.person is None:
        return np.full((N_KP, 2), np.nan), np.zeros(N_KP), None
    w, h = pose.frame_width, pose.frame_height
    kp = pose.person.keypoints * np.array([w, h])
    x1, y1, x2, y2 = pose.person.bbox
    return kp, pose.person.keypoint_confidence.astype(float), np.array([x1 * w, y1 * h, x2 * w, y2 * h])


def build_sequence(
    kps: list[np.ndarray], confs: list[np.ndarray], boxes: list[np.ndarray | None]
) -> np.ndarray:
    """Encode one window (lists of per-frame arrays from ``frame_arrays``)."""
    t = len(kps)
    out = np.zeros((t, FRAME_FEATURES), dtype=np.float32)
    heights = [b[3] - b[1] for b in boxes if b is not None]
    if not heights:
        return out
    ref_h = max(max(heights), 1.0)
    ref_c = None
    for kp, box in zip(kps, boxes):
        if box is None:
            continue
        hips = kp[[_LHIP, _RHIP]]
        hips = hips[~np.isnan(hips).any(axis=1)]
        ref_c = hips.mean(axis=0) if len(hips) else np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
        break
    assert ref_c is not None
    for i, (kp, conf, box) in enumerate(zip(kps, confs, boxes)):
        if box is None:
            continue
        rel = (kp - ref_c) / ref_h
        vis = ~np.isnan(rel).any(axis=1)
        feats = np.zeros((N_KP, 3), dtype=np.float32)
        feats[vis, :2] = rel[vis]
        feats[vis, 2] = conf[vis]
        bw, bh = box[2] - box[0], box[3] - box[1]
        out[i, : N_KP * 3] = feats.reshape(-1)
        out[i, N_KP * 3 :] = (1.0, bw / max(bh, 1.0), bh / ref_h)
    return out


def mirror(seq: np.ndarray) -> np.ndarray:
    """Horizontal flip augmentation: negate x and swap left/right keypoints."""
    kp = seq[:, : N_KP * 3].reshape(len(seq), N_KP, 3).copy()
    kp[:, :, 0] *= -1
    kp = kp[:, LEFT_RIGHT]
    out = seq.copy()
    out[:, : N_KP * 3] = kp.reshape(len(seq), -1)
    return out


class SkeletonWindow:
    """Rolling buffer of the last ``length`` frames for live inference."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._frames: deque = deque(maxlen=length)

    def reset(self) -> None:
        self._frames.clear()

    def push(self, pose: PoseFrame) -> np.ndarray | None:
        self._frames.append(frame_arrays(pose))
        if len(self._frames) < self.length:
            return None
        kps, confs, boxes = zip(*self._frames)
        return build_sequence(list(kps), list(confs), list(boxes))

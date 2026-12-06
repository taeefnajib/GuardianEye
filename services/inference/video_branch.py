"""Branch B: temporal video classifier over short frame sequences.

The classifier consumes the most recent ``clip_length`` sampled frames
(spanning ``clip_seconds`` at the configured sampling rate) and returns a
calibrated score with the time window it represents. If no trained checkpoint
exists the branch reports itself unavailable; it never fabricates scores.

Input modes (recorded in the checkpoint, so inference always matches training):

* ``full`` - the whole frame resized to ``image_size``.
* ``person_crop`` - a square crop around the tracked person (``CropTracker``),
  so the body is seen at much higher resolution than in a whole-room view.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEFAULT_CROP = {"scale": 1.6, "min_fraction": 0.35, "smoothing": 0.5}


def preprocess_frame(image_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR uint8 frame -> RGB float32 (size, size, 3) in [0,1].

    Shared by training and inference so both see identical inputs.
    """
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


class CropTracker:
    """Temporally smoothed square crop around the tracked person.

    * square side = max(box w, box h) * scale, at least min_fraction of the
      shorter image side; centred on the box centre;
    * exponential smoothing of centre and side (``smoothing`` = weight of the
      previous crop) avoids jitter;
    * when the person is not detected the previous crop is kept; before any
      detection the full frame is used.
    """

    def __init__(self, scale: float, min_fraction: float, smoothing: float) -> None:
        self.scale = scale
        self.min_fraction = min_fraction
        self.smoothing = smoothing
        self._state: np.ndarray | None = None   # cx, cy, side (pixels)

    def reset(self) -> None:
        self._state = None

    def crop(self, image: np.ndarray, bbox_norm: tuple[float, float, float, float] | None) -> np.ndarray:
        h, w = image.shape[:2]
        if bbox_norm is not None and np.all(np.isfinite(bbox_norm)):
            x1, y1, x2, y2 = bbox_norm[0] * w, bbox_norm[1] * h, bbox_norm[2] * w, bbox_norm[3] * h
            side = max(x2 - x1, y2 - y1) * self.scale
            side = max(side, self.min_fraction * min(h, w))
            target = np.array([(x1 + x2) / 2, (y1 + y2) / 2, side])
            self._state = target if self._state is None else (
                self.smoothing * self._state + (1 - self.smoothing) * target)
        if self._state is None:
            return image
        cx, cy, side = self._state
        half = side / 2
        x0, y0 = int(round(cx - half)), int(round(cy - half))
        x1i, y1i = int(round(cx + half)), int(round(cy + half))
        pad = max(0, -x0, -y0, x1i - w, y1i - h)
        if pad:
            image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            x0, y0, x1i, y1i = x0 + pad, y0 + pad, x1i + pad, y1i + pad
        return image[y0:y1i, x0:x1i]


def keep_frame(media_timestamp: float, last_kept: float | None, fps: float) -> bool:
    """Greedy time-based decimation to ``fps`` (used live and in training)."""
    return last_kept is None or media_timestamp >= last_kept + 1.0 / fps - 0.25 / fps


def decimate_indices(timestamps, fps: float) -> list[int]:
    """Indices ``keep_frame`` would keep for a whole video."""
    keep, last = [], None
    for i, t in enumerate(timestamps):
        if keep_frame(float(t), last, fps):
            keep.append(i)
            last = float(t)
    return keep


@dataclass
class VideoScore:
    score: float
    window_start: float
    window_end: float


class VideoClassifierUnavailable(RuntimeError):
    pass


class TemporalVideoClassifier:
    """Sliding-window wrapper around a trained CNN-LSTM checkpoint."""

    def __init__(self, checkpoint: Path, device: str, stride_frames: int) -> None:
        import torch

        from ml.models.cnn_lstm import IMAGENET_MEAN, IMAGENET_STD, CnnLstmClassifier

        if not checkpoint.exists():
            raise VideoClassifierUnavailable(f"No video classifier checkpoint at {checkpoint}")
        bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
        cfg = bundle["model_config"]
        self.model = CnnLstmClassifier(pretrained=False, **cfg)
        self.model.load_state_dict(bundle["state_dict"])
        self.model.eval().to(device)
        self.device = device
        self.clip_length: int = int(bundle["clip_length"])
        self.image_size: int = int(bundle["image_size"])
        self.sample_fps: float = float(bundle["sample_fps"])
        self.temperature: float = float(bundle.get("temperature", 1.0))
        self.version: str = bundle.get("version", checkpoint.name)
        self.input_mode: str = bundle.get("input_mode", "full")
        crop = {**DEFAULT_CROP, **bundle.get("crop", {})}
        self.crop_tracker = CropTracker(**crop) if self.input_mode == "person_crop" else None
        self.stride_frames = stride_frames
        self._torch = torch
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self.clip_length)
        self._since_last = 0
        self._last: VideoScore | None = None
        self._last_kept: float | None = None

    def reset(self) -> None:
        self._frames.clear()
        self._since_last = 0
        self._last = None
        self._last_kept = None
        if self.crop_tracker is not None:
            self.crop_tracker.reset()

    def prepare(self, image_bgr: np.ndarray, bbox_norm=None) -> np.ndarray:
        """Frame -> model input (cropped if person_crop) as float32 RGB."""
        if self.crop_tracker is not None:
            image_bgr = self.crop_tracker.crop(image_bgr, bbox_norm)
        return preprocess_frame(image_bgr, self.image_size)

    def push(self, image_bgr: np.ndarray, media_timestamp: float, bbox_norm=None) -> VideoScore | None:
        """Add a sampled frame; returns the latest available window score.

        Every frame updates the person crop, but only frames at the
        classifier's own rate (``sample_fps``) enter the clip.
        """
        prepared = self.prepare(image_bgr, bbox_norm)
        return self.push_preprocessed(prepared, media_timestamp)

    def push_preprocessed(self, frame_rgb: np.ndarray, media_timestamp: float) -> VideoScore | None:
        """Same as ``push`` for a frame already passed through ``prepare``."""
        if not keep_frame(media_timestamp, self._last_kept, self.sample_fps):
            return self._last
        self._last_kept = media_timestamp
        self._frames.append((media_timestamp, frame_rgb))
        self._since_last += 1
        if len(self._frames) < self.clip_length:
            return None
        if self._last is None or self._since_last >= self.stride_frames:
            self._since_last = 0
            self._last = self._predict()
        return self._last

    def _predict(self) -> VideoScore:
        torch = self._torch
        clip = np.stack([f for _, f in self._frames])                    # T,H,W,3
        tensor = torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0)   # 1,T,3,H,W
        tensor = (tensor.to(self.device) - self._mean) / self._std
        with torch.inference_mode():
            logit = float(self.model(tensor)[0])
        score = 1.0 / (1.0 + np.exp(-logit / self.temperature))
        return VideoScore(float(score), self._frames[0][0], self._frames[-1][0])

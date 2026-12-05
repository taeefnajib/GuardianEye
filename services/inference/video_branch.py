"""Branch B: temporal video classifier over short frame sequences.

The classifier consumes the most recent ``clip_length`` sampled frames
(spanning ``clip_seconds`` at the configured sampling rate) and returns a
calibrated score with the time window it represents. If no trained checkpoint
exists the branch reports itself unavailable; it never fabricates scores.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def preprocess_frame(image_bgr: np.ndarray, size: int) -> np.ndarray:
    """BGR uint8 frame -> RGB float32 (size, size, 3) in [0,1].

    Shared by training and inference so both see identical inputs.
    """
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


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
        self.stride_frames = stride_frames
        self._torch = torch
        self._mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
        self._frames: deque[tuple[float, np.ndarray]] = deque(maxlen=self.clip_length)
        self._since_last = 0
        self._last: VideoScore | None = None

    def reset(self) -> None:
        self._frames.clear()
        self._since_last = 0
        self._last = None

    def push(self, image_bgr: np.ndarray, media_timestamp: float) -> VideoScore | None:
        """Add a sampled frame; returns the latest available window score."""
        return self.push_preprocessed(preprocess_frame(image_bgr, self.image_size), media_timestamp)

    def push_preprocessed(self, frame_rgb: np.ndarray, media_timestamp: float) -> VideoScore | None:
        """Same as ``push`` for a frame already passed through ``preprocess_frame``."""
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

"""Repetitive-motion detector (exercise guard).

Push-ups, sit-ups and similar exercises move the shoulders up and down
several times within a few seconds; a fall is a single drop. This detector
counts shoulder-height direction reversals over a recent window, using
hysteresis so that jitter below ``min_amplitude`` (in body heights) is
ignored. When the count reaches ``min_reversals`` the event engine *holds*
alerts: a fall candidate cannot become an alert while repetition continues.

The hold delays an alert rather than cancelling it: once repetition stops
(the reversals age out of the window) a still-high score alerts at once.

The amplitude, window and count were chosen from the development data
(exercise clips of GMDCSA-24 subjects 1-3, and the 3 s before onset of every
annotated fall); see docs/model-evaluation.md. They are not clinically
validated.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .config import RepetitionConfig
from .pose import PoseFrame
from .skeleton import DEFAULT_SMOOTHING, KeypointSmoother, frame_arrays

LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6


def count_reversals(values: "list[float] | np.ndarray", min_amplitude: float) -> int:
    """Direction reversals of at least ``min_amplitude`` (NaNs skipped)."""
    extreme: float | None = None
    direction = 0
    n = 0
    for v in values:
        if v is None or not np.isfinite(v):
            continue
        if extreme is None:
            extreme = v
            continue
        if direction == 0:
            if abs(v - extreme) >= min_amplitude:
                direction = 1 if v > extreme else -1
                extreme = v
            continue
        if (direction == 1 and v > extreme) or (direction == -1 and v < extreme):
            extreme = v
        elif abs(v - extreme) >= min_amplitude:
            n += 1
            direction = -direction
            extreme = v
    return n


class RepetitionDetector:
    def __init__(self, config: RepetitionConfig) -> None:
        self.config = config
        self.smoother = KeypointSmoother(**DEFAULT_SMOOTHING)
        self.reset()

    def reset(self) -> None:
        self.smoother.reset()
        self._history: deque[tuple[float, float]] = deque()
        self._ref_height = 0.0
        self.count = 0

    def update(self, pose: PoseFrame) -> int:
        """Push one sampled frame; return the reversal count in the window."""
        t = pose.media_timestamp
        kp, _, box = frame_arrays(pose)
        if box is not None:
            kp = self.smoother(kp, t)
            self._ref_height = max(self._ref_height, float(box[3] - box[1]))
            ys = kp[[LEFT_SHOULDER, RIGHT_SHOULDER], 1]
            ys = ys[np.isfinite(ys)]
            if len(ys) and self._ref_height > 0:
                self._history.append((t, float(ys.mean()) / self._ref_height))
        while self._history and t - self._history[0][0] > self.config.window_seconds:
            self._history.popleft()
        self.count = count_reversals([y for _, y in self._history], self.config.min_amplitude)
        return self.count

    @property
    def repetitive(self) -> bool:
        return self.config.enabled and self.count >= self.config.min_reversals

"""Video decoding and timestamped frame sampling (OpenCV)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class VideoReadError(RuntimeError):
    """Raised when a video cannot be opened or decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    fps: float
    frame_count: int
    width: int
    height: int
    duration_seconds: float


@dataclass(frozen=True)
class SampledFrame:
    index: int                 # source frame index
    media_timestamp: float     # seconds from the start of the media
    image: np.ndarray          # BGR uint8, HxWx3


def probe_video(path: str | Path) -> VideoMetadata:
    path = Path(path)
    if not path.exists():
        raise VideoReadError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoReadError(f"Unsupported or unreadable video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, _ = cap.read()
        if not ok or fps <= 0 or width <= 0 or height <= 0:
            raise VideoReadError(f"Video has no decodable frames or invalid metadata: {path}")
        duration = frame_count / fps if frame_count > 0 else 0.0
        return VideoMetadata(str(path), fps, frame_count, width, height, duration)
    finally:
        cap.release()


def iter_sampled_frames(
    path: str | Path, target_fps: float, start_seconds: float = 0.0
) -> Iterator[SampledFrame]:
    """Yield frames at roughly ``target_fps`` with media timestamps.

    Frames are decoded sequentially (seeking in many codecs is inaccurate) and
    selected so that the sampled timestamps track the source timeline. The
    timestamp of a frame is ``index / source_fps``, which is what an HTML5
    player reports as ``currentTime`` for constant-frame-rate files.
    """
    meta = probe_video(path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoReadError(f"Unsupported or unreadable video: {path}")
    step = 1.0 / target_fps if target_fps < meta.fps else 0.0
    next_time = start_seconds
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = index / meta.fps
            if ts + 1e-6 >= next_time:
                yield SampledFrame(index=index, media_timestamp=ts, image=frame)
                next_time = (next_time + step) if step else ts
                if step and next_time < ts:  # resynchronise after long gaps
                    next_time = ts + step
            index += 1
    finally:
        cap.release()

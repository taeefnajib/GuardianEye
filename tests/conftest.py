from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_fixture_video(path: Path, seconds: float = 4.0, fps: int = 20, size=(320, 240)) -> Path:
    """Tiny synthetic clip: a bright 'person' rectangle that tips over halfway."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    w, h = size
    for i in range(int(seconds * fps)):
        frame = np.full((h, w, 3), 30, np.uint8)
        if i < seconds * fps / 2:
            cv2.rectangle(frame, (w // 2 - 15, 40), (w // 2 + 15, 200), (220, 220, 220), -1)
        else:
            cv2.rectangle(frame, (w // 2 - 80, 170), (w // 2 + 80, 200), (220, 220, 220), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def fixture_video(tmp_path: Path) -> Path:
    return write_fixture_video(tmp_path / "videos" / "fixture.mp4")

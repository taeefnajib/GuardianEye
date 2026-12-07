import math

import numpy as np

from services.inference.config import RepetitionConfig
from services.inference.pose import PersonPose, PoseFrame
from services.inference.repetition import RepetitionDetector, count_reversals


def test_count_reversals_ignores_jitter():
    assert count_reversals([0, 0.02, -0.01, 0.03, 0.0], 0.06) == 0
    assert count_reversals([0, 0.1, 0, 0.1, 0], 0.06) == 3
    assert count_reversals([0, np.nan, 0.1, 0.0], 0.06) == 1


def _frame(t, shoulder_y):
    kp = np.full((17, 2), 0.5)
    kp[5, 1] = kp[6, 1] = shoulder_y
    conf = np.ones(17)
    person = PersonPose((0.3, 0.1, 0.7, 0.9), 1.0, kp, conf)
    return PoseFrame(t, 640, 480, person, 1)


def test_pushups_trigger_guard_single_drop_does_not():
    cfg = RepetitionConfig(window_seconds=3.5, min_amplitude=0.06, min_reversals=3)
    det = RepetitionDetector(cfg)
    for i in range(64):                                   # 4 s of push-ups at ~1 Hz, 16 fps
        t = i / 16
        det.update(_frame(t, 0.5 + 0.08 * math.sin(2 * math.pi * t)))
    assert det.repetitive

    det = RepetitionDetector(cfg)
    for i in range(64):                                   # one drop, then still
        t = i / 16
        det.update(_frame(t, 0.3 if t < 1 else min(0.8, 0.3 + (t - 1) * 1.0)))
    assert not det.repetitive


def test_guard_can_be_disabled():
    det = RepetitionDetector(RepetitionConfig(enabled=False))
    for i in range(64):
        t = i / 16
        det.update(_frame(t, 0.5 + 0.08 * math.sin(2 * math.pi * t)))
    assert det.count >= 3 and not det.repetitive

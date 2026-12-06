import math

import numpy as np
import pytest

from services.inference.features import PoseWindow, frame_features
from services.inference.fusion import ScoreFusion
from services.inference.pose import COCO_KEYPOINTS, PersonPose, PoseFrame
from services.inference.pose_branch import HeuristicPoseScorer


# ---- fusion -----------------------------------------------------------------

def test_fusion_weighted_both_branches():
    f = ScoreFusion(0.4, 0.6)
    r = f.fuse(0.5, 1.0)
    assert r.hybrid_score == pytest.approx(0.8)
    assert r.contributing == ("pose", "video")
    assert r.method == "weighted"


def test_fusion_renormalises_when_branch_missing():
    f = ScoreFusion(0.4, 0.6)
    assert f.fuse(0.7, None).hybrid_score == pytest.approx(0.7)
    assert f.fuse(None, 0.3).hybrid_score == pytest.approx(0.3)
    assert f.fuse(0.7, None).contributing == ("pose",)


def test_fusion_none_when_no_evidence():
    r = ScoreFusion(0.5, 0.5).fuse(None, None)
    assert r.hybrid_score is None and r.method == "none"


def test_fusion_meta_model(tmp_path):
    p = tmp_path / "meta.json"
    p.write_text('{"intercept": -2.0, "coef_pose": 2.0, "coef_video": 2.0}')
    f = ScoreFusion(0.5, 0.5, p)
    r = f.fuse(1.0, 0.5)
    assert r.method == "meta"
    assert r.hybrid_score == pytest.approx(1 / (1 + math.exp(-1.0)))
    p2 = tmp_path / "meta2.json"
    p2.write_text('{"intercept": -2.0, "coef_pose": 0.0, "coef_video": 0.0, "coef_interaction": 4.0}')
    assert ScoreFusion(0.5, 0.5, p2).fuse(1.0, 0.5).hybrid_score == pytest.approx(0.5)
    # Meta model needs both branches; otherwise falls back to weighted.
    assert f.fuse(0.6, None).method == "weighted"


# ---- features ---------------------------------------------------------------

def make_frame(ts, shoulders, hips, bbox, w=640, h=480, missing=()):
    kp = np.full((17, 2), np.nan)
    conf = np.zeros(17)
    for name, xy in (("left_shoulder", shoulders), ("right_shoulder", shoulders),
                     ("left_hip", hips), ("right_hip", hips)):
        if name in missing:
            continue
        i = COCO_KEYPOINTS.index(name)
        kp[i] = xy
        conf[i] = 0.9
    person = PersonPose(bbox=bbox, confidence=0.9, keypoints=kp, keypoint_confidence=conf)
    return PoseFrame(ts, w, h, person, 1)


def test_upright_torso_angle_near_zero():
    ff = frame_features(make_frame(0, (0.5, 0.3), (0.5, 0.6), (0.45, 0.2, 0.55, 0.9)))
    assert ff.torso_angle_deg == pytest.approx(0, abs=1e-6)
    assert ff.bbox_aspect < 1


def test_horizontal_torso_angle_near_ninety():
    ff = frame_features(make_frame(0, (0.3, 0.8), (0.6, 0.8), (0.2, 0.7, 0.8, 0.9)))
    assert ff.torso_angle_deg == pytest.approx(90, abs=1e-6)
    assert ff.bbox_aspect > 1


def test_missing_keypoints_yield_nan_not_zero():
    ff = frame_features(make_frame(0, (0.5, 0.3), (0.5, 0.6), (0.4, 0.2, 0.6, 0.9),
                                   missing=("left_hip", "right_hip")))
    assert math.isnan(ff.torso_angle_deg)


def test_no_person_gives_no_window_features():
    win = PoseWindow(1.5)
    win.push(frame_features(PoseFrame(0.0, 640, 480, None)))
    assert win.features() is None


def simulate(fall: bool):
    win = PoseWindow(1.5)
    scorer = HeuristicPoseScorer()
    scores = []
    for i in range(24):
        t = i / 8
        if fall and i >= 12:
            frame = make_frame(t, (0.3, 0.85), (0.6, 0.85), (0.2, 0.75, 0.8, 0.95))
        else:
            frame = make_frame(t, (0.5, 0.3), (0.5, 0.6), (0.45, 0.2, 0.55, 0.9))
        win.push(frame_features(frame))
        feats = win.features()
        scores.append(scorer.score(feats).score)
    return scores


def test_heuristic_pose_score_rises_on_simulated_fall():
    normal = simulate(fall=False)
    fall = simulate(fall=True)
    assert max(normal) < 0.2
    assert max(fall[12:16]) > 0.7


def test_window_features_report_hip_drop():
    win = PoseWindow(1.5)
    win.push(frame_features(make_frame(0.0, (0.5, 0.3), (0.5, 0.6), (0.45, 0.2, 0.55, 0.9))))
    win.push(frame_features(make_frame(0.25, (0.3, 0.85), (0.6, 0.85), (0.2, 0.75, 0.8, 0.95))))
    f = win.features()
    assert f["hip_drop"] == pytest.approx((0.85 - 0.6) / 0.7)
    assert f["max_down_velocity"] > 1.0
    assert f["observed_fraction"] == 1.0

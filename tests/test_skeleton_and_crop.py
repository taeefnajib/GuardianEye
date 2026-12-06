import numpy as np

from services.inference.pose import COCO_KEYPOINTS, PersonPose, PoseFrame
from services.inference.skeleton import FRAME_FEATURES, N_KP, SkeletonWindow, build_sequence, frame_arrays, mirror
from services.inference.video_branch import CropTracker

L_SH, R_SH = COCO_KEYPOINTS.index("left_shoulder"), COCO_KEYPOINTS.index("right_shoulder")


def person_frame(t, bbox, kp_offset=0.0, visible=True):
    kps = np.full((N_KP, 2), np.nan)
    if visible:
        cx = (bbox[0] + bbox[2]) / 2
        kps[:, 0] = cx + np.linspace(-0.02, 0.02, N_KP) + kp_offset
        kps[:, 1] = np.linspace(bbox[1], bbox[3], N_KP)
    conf = np.where(np.isnan(kps[:, 0]), 0.0, 0.9)
    return PoseFrame(t, 640, 480, PersonPose(bbox, 0.9, kps, conf))


def test_sequence_shape_and_missing_frames_are_zero():
    frames = [person_frame(i / 8, (0.4, 0.2, 0.6, 0.9)) for i in range(4)]
    frames[1] = PoseFrame(1 / 8, 640, 480, None)
    kps, confs, boxes = zip(*(frame_arrays(f) for f in frames))
    seq = build_sequence(list(kps), list(confs), list(boxes))
    assert seq.shape == (4, FRAME_FEATURES)
    assert np.all(seq[1] == 0)                       # undetected frame: observed flag 0, no fake coordinates
    assert seq[0, N_KP * 3] == 1.0 and seq[2, N_KP * 3] == 1.0
    assert np.all(np.isfinite(seq))


def test_fall_shows_as_shrinking_box_relative_to_upright_height():
    upright = person_frame(0.0, (0.45, 0.1, 0.55, 0.9))
    lying = person_frame(0.5, (0.2, 0.75, 0.8, 0.95))
    kps, confs, boxes = zip(*(frame_arrays(f) for f in (upright, lying)))
    seq = build_sequence(list(kps), list(confs), list(boxes))
    rel_height = seq[:, N_KP * 3 + 2]
    assert rel_height[0] == 1.0 and rel_height[1] < 0.4
    assert seq[1, N_KP * 3 + 1] > 1.5                # wide box when lying


def test_mirror_swaps_left_right_and_negates_x():
    kps, confs, boxes = frame_arrays(person_frame(0.0, (0.4, 0.2, 0.6, 0.9), kp_offset=0.05))
    seq = build_sequence([kps], [confs], [boxes])
    m = mirror(seq)
    assert np.isclose(m[0, L_SH * 3], -seq[0, R_SH * 3])
    assert np.allclose(mirror(m), seq)


def test_window_waits_until_full():
    w = SkeletonWindow(3)
    outs = [w.push(person_frame(i / 8, (0.4, 0.2, 0.6, 0.9))) for i in range(3)]
    assert outs[0] is None and outs[1] is None and outs[2].shape == (3, FRAME_FEATURES)
    w.reset()
    assert w.push(person_frame(0, (0.4, 0.2, 0.6, 0.9))) is None


def test_crop_tracker_centres_on_person_and_keeps_last_crop():
    img = np.zeros((480, 640, 3), np.uint8)
    img[200:300, 500:540] = 255                     # the "person"
    tr = CropTracker(scale=1.6, min_fraction=0.35, smoothing=0.0)
    full = tr.crop(img, None)
    assert full.shape == img.shape                  # no detection yet -> whole frame
    crop = tr.crop(img, (500 / 640, 200 / 480, 540 / 640, 300 / 480))
    assert crop.shape[0] == crop.shape[1] and crop.shape[0] < 480
    assert crop[crop.shape[0] // 2, crop.shape[1] // 2].max() == 255
    again = tr.crop(img, None)                      # lost detection -> previous crop kept
    assert again.shape == crop.shape


def test_crop_near_border_is_padded_not_shifted():
    img = np.zeros((480, 640, 3), np.uint8)
    tr = CropTracker(scale=1.6, min_fraction=0.35, smoothing=0.0)
    crop = tr.crop(img, (0.95, 0.0, 1.0, 0.2))
    assert crop.shape[0] == crop.shape[1]

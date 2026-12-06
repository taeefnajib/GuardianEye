"""Run the runtime pose adapter over manifest videos and cache per-frame outputs.

For every manifest row with a ``processed_path`` (the MP4 the app plays), this
samples frames at the configured rate - exactly as the live pipeline does -
and stores:

* per-frame pose features (``FrameFeatures`` fields) and pose overlay data
* the frame resized for the video classifier (uint8, RGB, image_size^2), both
  whole-frame (``frames``) and person-centred (``crop_frames``, produced by the
  same ``CropTracker`` the live pipeline uses)
* media timestamps and per-frame ground-truth labels (1 = annotated fall)

Training, fusion fitting and evaluation all read this cache, so offline
results use the same frame sampling and pose code as the application.

Usage:
    python scripts/extract_features.py [--limit N] [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402
from services.inference.features import frame_features  # noqa: E402
from services.inference.pose import YoloPoseAdapter  # noqa: E402
from services.inference.video_branch import DEFAULT_CROP, CropTracker, preprocess_frame  # noqa: E402
from services.inference.video_io import iter_sampled_frames  # noqa: E402
from ml.datasets.cache import CACHE_DIR, FF_FIELDS  # noqa: E402



def frame_labels(timestamps: np.ndarray, row: pd.Series) -> np.ndarray:
    start, end = row.get("annotated_fall_start_seconds"), row.get("annotated_fall_end_seconds")
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return np.zeros(len(timestamps), dtype=np.int8)
    if np.isnan(start) or np.isnan(end):
        return np.zeros(len(timestamps), dtype=np.int8)
    return ((timestamps >= start) & (timestamps <= end)).astype(np.int8)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dataset", default=None, help="Only videos of this dataset_name")
    args = parser.parse_args()

    cfg = get_config()
    manifest = pd.read_csv(resolve_path(cfg.paths.video_catalogue), dtype=str, keep_default_na=False)
    manifest = manifest[manifest["processed_path"] != ""]
    if args.dataset:
        manifest = manifest[manifest["dataset_name"] == args.dataset]
    if args.limit:
        manifest = manifest.head(args.limit)

    adapter = YoloPoseAdapter(cfg.pose)
    adapter.load()
    size = cfg.video_classifier.image_size
    fps = cfg.sampling.target_fps
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    total_frames, total_ms = 0, 0.0

    for n, (_, row) in enumerate(manifest.iterrows(), 1):
        out = CACHE_DIR / f"{row['video_id']}.npz"
        if out.exists() and not args.force:
            continue
        path = resolve_path(Path(cfg.paths.video_root) / row["processed_path"])
        adapter.reset()
        cropper = CropTracker(**DEFAULT_CROP)
        ts, observed, feats, frames, crops, bboxes, kps, kp_conf = [], [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for frame in iter_sampled_frames(path, fps):
            pose = adapter.infer(frame.image, frame.media_timestamp)
            ff = frame_features(pose)
            ts.append(frame.media_timestamp)
            observed.append(ff.observed)
            feats.append([getattr(ff, f) for f in FF_FIELDS])
            frames.append((preprocess_frame(frame.image, size) * 255).round().astype(np.uint8))
            crop = cropper.crop(frame.image, pose.person.bbox if pose.person is not None else None)
            crops.append((preprocess_frame(crop, size) * 255).round().astype(np.uint8))
            if pose.person is not None:
                bboxes.append(pose.person.bbox)
                kps.append(pose.person.keypoints)
                kp_conf.append(pose.person.keypoint_confidence)
            else:
                bboxes.append((np.nan,) * 4)
                kps.append(np.full((len(pose.keypoint_names), 2), np.nan))
                kp_conf.append(np.zeros(len(pose.keypoint_names)))
            total_ms += pose.inference_ms
        elapsed = time.perf_counter() - t0
        ts_arr = np.asarray(ts)
        np.savez_compressed(
            out,
            timestamps=ts_arr,
            observed=np.asarray(observed, dtype=bool),
            features=np.asarray(feats, dtype=np.float32),
            feature_names=np.asarray(FF_FIELDS),
            frames=np.stack(frames) if frames else np.zeros((0, size, size, 3), np.uint8),
            crop_frames=np.stack(crops) if crops else np.zeros((0, size, size, 3), np.uint8),
            bboxes=np.asarray(bboxes, dtype=np.float32),
            keypoints=np.asarray(kps, dtype=np.float32),
            keypoint_confidence=np.asarray(kp_conf, dtype=np.float32),
            labels=frame_labels(ts_arr, row),
            frame_width=pose.frame_width if ts else 0,
            frame_height=pose.frame_height if ts else 0,
        )
        total_frames += len(ts)
        print(f"[{n}/{len(manifest)}] {row['video_id']}: {len(ts)} frames in {elapsed:.1f}s "
              f"({len(ts) / max(elapsed, 1e-6):.1f} fps)")

    if total_frames:
        print(f"Pose inference: {total_frames} frames, mean {total_ms / total_frames:.1f} ms/frame on {adapter.device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

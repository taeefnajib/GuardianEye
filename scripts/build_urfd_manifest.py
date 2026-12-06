"""Add the UR Fall Detection Dataset (camera 0) to the video manifest.

* Each URFD camera-0 MP4 shows depth (left half) and RGB (right half) side by
  side; only the RGB half (320x240) is kept, transcoded to H.264 at the source
  30 fps so frame numbers and media timestamps stay aligned.
* Labels come from the dataset's per-frame posture files
  (urfall-cam0-falls.csv / urfall-cam0-adls.csv, column 3: -1 not lying,
  0 falling, 1 lying on the ground). For fall sequences the annotated fall
  interval runs from the first "falling" frame to the end of the clip, the
  same convention as CAUCAFall. ADL sequences are non-falls; those whose labels
  contain lying frames are intentional lying down (noted, not relabelled).
* Subject IDs are not published per sequence, so they are recorded as
  Unknown. Splits are made by sequence number in contiguous blocks (adjacent
  recordings are most likely the same session):
    - test: fall-21..30 and adl-31..40 (20 clips), never used for training,
      calibration or tuning;
    - train: the remaining 50 clips, in 4 blocks (``cv_group`` URFD-B0..B3),
      one block per cross-validation fold.
  The same person may still appear in both train and test, so URFD test
  results are likely optimistic.

Usage:
    python scripts/fetch_urfd.py
    python scripts/build_urfd_manifest.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402
from services.inference.video_io import probe_video  # noqa: E402

RAW = Path("raw/urfd")                 # relative to paths.video_root
OUT = Path("processed/mp4")
SOURCE_URL = "https://fenix.ur.edu.pl/~mkepski/ds/uf.html"
LICENCE = "CC BY-NC-SA 4.0"
FPS = 30.0
LOW_POSTURE_CLASS = "Daily activity with low posture (dataset labels)"


def transcode_rgb_half(src: Path, dst: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    subprocess.run([
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-an",
        "-vf", "crop=iw/2:ih:iw/2:0", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", f"{FPS:g}", "-fps_mode", "cfr", "-movflags", "+faststart", str(tmp),
    ], check=True)
    tmp.replace(dst)


def main() -> int:
    cfg = get_config()
    root = resolve_path(cfg.paths.video_root)
    manifest_path = resolve_path(cfg.paths.video_catalogue)
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    manifest = manifest[manifest["dataset_name"] != "URFD"]

    labels = pd.concat([
        pd.read_csv(root / RAW / "urfall-cam0-falls.csv", header=None),
        pd.read_csv(root / RAW / "urfall-cam0-adls.csv", header=None),
    ])
    rows = []
    for seq, g in labels.groupby(0):
        seq = str(seq)
        src = root / RAW / f"{seq}-cam0.mp4"
        if not src.exists():
            print(f"missing {src}, skipped")
            continue
        vid = f"urfd-{seq}"
        dst = root / OUT / f"{vid}.mp4"
        if not dst.exists():
            transcode_rgb_half(src, dst)
        meta = probe_video(dst)
        g = g.sort_values(1)
        is_fall = seq.startswith("fall")
        n = int(g[1].max())
        start = end = ""
        notes = "RGB half of the side-by-side depth/RGB camera-0 video; per-frame posture labels from the dataset."
        if is_fall:
            first = int(g.loc[g[2] == 0, 1].min())
            start, end = f"{(first - 1) / FPS:.3f}", f"{meta.duration_seconds:.3f}"
        low_posture = (not is_fall) and bool((g[2] >= 0).any())
        if low_posture:
            notes += (" Daily activity that includes low-posture frames in the dataset labels"
                      " (e.g. lying or crouching on purpose): treated as a hard negative in training.")
        num = seq.split("-")[1]
        idx = int(num)
        if is_fall:
            split, block = ("test", "") if idx >= 21 else ("train", f"URFD-B{(idx - 1) // 5}")
        else:
            split, block = ("test", "") if idx >= 31 else ("train", f"URFD-B{min(3, (idx - 1) // 8)}")
        rows.append({
            "video_id": vid,
            "title": f"URFD {'fall' if is_fall else 'daily activity'} {num}",
            "relative_path": str((RAW / f"{seq}-cam0.mp4").as_posix()),
            "processed_path": str((OUT / f"{vid}.mp4").as_posix()),
            "demo_path": str((OUT / f"{vid}.mp4").as_posix()),
            "dataset_name": "URFD",
            "source_url": SOURCE_URL,
            "licence": LICENCE,
            "activity_label": "Fall" if is_fall else "Non-fall",
            "activity_class": "Fall (type not specified)" if is_fall else (
                LOW_POSTURE_CLASS if low_posture else "Daily activity (type not specified)"),
            "subject_id": "Unknown",
            "recording_id": seq,
            "camera_view": "Kinect camera 0, parallel to the floor (dataset)",
            "fps": f"{meta.fps:g}",
            "frame_count": str(meta.frame_count),
            "width": str(meta.width),
            "height": str(meta.height),
            "duration_seconds": f"{meta.duration_seconds:.3f}",
            "annotation_status": "per-frame posture labels (dataset)",
            "annotated_fall_start_seconds": start,
            "annotated_fall_end_seconds": end,
            "labelled_frames": str(n),
            "fall_frames": str(int((g[2] >= 0).sum())) if is_fall else "0",
            "split": split,
            "cv_group": block,
            "notes": notes,
        })
    out = pd.concat([manifest, pd.DataFrame(rows)], ignore_index=True).fillna("")
    out.to_csv(manifest_path, index=False)
    cols = ["video_id", "dataset_name", "subject_id", "activity_label"]
    for split in ("train", "test"):
        path = resolve_path(f"data/splits/{split}.csv")
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        existing = existing[existing["dataset_name"] != "URFD"]
        new = out.loc[(out["dataset_name"] == "URFD") & (out["split"] == split), cols]
        pd.concat([existing, new], ignore_index=True).to_csv(path, index=False)
    resolve_path("data/splits/external.csv").unlink(missing_ok=True)
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"added {len(rows)} URFD videos: {len(rows) - n_test} train (4 CV blocks), {n_test} test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

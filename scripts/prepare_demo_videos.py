"""Transcode manifest videos to browser-playable H.264 MP4.

The app analyses the same MP4 the browser plays, so this keeps the source
frame rate (constant) and frame count, which keeps media timestamps aligned.
Updates ``processed_path`` and ``demo_path`` in data/manifests/videos.csv.

Usage:
    python scripts/prepare_demo_videos.py [--splits test validation] [--force]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402
from services.inference.video_io import VideoReadError, probe_video  # noqa: E402

OUT_DIR = Path("processed/mp4")   # relative to paths.video_root


def transcode(src: Path, dst: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
        "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-r", f"{fps:g}", "-fps_mode", "cfr",
        "-movflags", "+faststart", str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="*", default=None,
                        help="Splits shown in the demo catalogue (default: all). All rows are transcoded.")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = get_config()
    manifest_path = resolve_path(cfg.paths.video_catalogue)
    root = resolve_path(cfg.paths.video_root)
    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    for col in ("processed_path", "demo_path"):
        if col not in df.columns:
            df[col] = ""

    for idx, row in df.iterrows():
        src = root / row["relative_path"]
        rel_out = OUT_DIR / f"{row['video_id']}.mp4"
        dst = root / rel_out
        try:
            meta = probe_video(src)
        except VideoReadError as exc:
            print(f"skip {row['video_id']}: {exc}")
            df.at[idx, "processed_path"] = ""
            df.at[idx, "demo_path"] = ""
            continue
        if args.force or not dst.exists():
            transcode(src, dst, meta.fps)
        out_meta = probe_video(dst)
        if abs(out_meta.frame_count - meta.frame_count) > 1:
            print(f"warning {row['video_id']}: frame count {meta.frame_count} -> {out_meta.frame_count}")
        df.at[idx, "processed_path"] = rel_out.as_posix()
        in_demo = args.splits is None or row.get("split", "") in args.splits
        df.at[idx, "demo_path"] = rel_out.as_posix() if in_demo else ""
        print(f"ok {row['video_id']} ({out_meta.frame_count} frames @ {out_meta.fps:g} fps)")

    df.to_csv(manifest_path, index=False)
    print(f"updated {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

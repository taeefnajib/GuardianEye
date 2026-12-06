"""Add GMDCSA-24 to the video manifest.

Source:   https://zenodo.org/records/13354453 (v2.1) /
          https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos
Licence:  CC BY 4.0 on the Zenodo dataset record (the GitHub repository is MIT);
          both permit this use with attribution.
Citation: E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, "GMDCSA24: A
          Dataset for Human Fall Detection in Videos", Data in Brief (2024,
          "communicated" per the README); dataset DOI 10.5281/zenodo.12921216.

Layout: ``Subject N/{ADL,Fall}/NN.mp4`` with ``Subject N/{ADL,Fall}.csv``
describing each clip and its activity intervals, e.g.
``Falling (SW)[3.4 to 6]; Sitting[0 to 3.4]`` or ``Sitting[0 to 1]; Sleeping[2 to 8]``.

* Fall interval = the "Falling ..." interval (onset to its end).
* ADL activity class (derived from the dataset's own labels, not filenames):
  "Lie down on bed" when the clip contains a Sleeping interval (deliberate
  lying on a bed), "Pick up object" when the description says picking
  something up, otherwise the labelled activities joined.
* Splits are subject-wise: Subject 4 is held out as test (fixed before any
  results were seen); Subjects 1-3 go to cross-validation folds 0-2
  (``cv_group`` GMDCSA-B0..B2). Subject IDs are given by the dataset folders.

Usage:
    unzip the Zenodo archive into data/raw/gmdcsa24/extracted
    python scripts/build_gmdcsa_manifest.py
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402
from services.inference.video_io import probe_video  # noqa: E402

RAW = Path("raw/gmdcsa24/extracted")     # relative to paths.video_root
OUT = Path("processed/mp4")
SOURCE_URL = "https://zenodo.org/records/13354453"
LICENCE = "CC BY 4.0"
TEST_SUBJECT = 4
# "to" is optional: one dataset row reads "[2.3 6]". Rows without times are skipped.
INTERVAL = re.compile(r"([A-Za-z][A-Za-z ()/-]*?)\s*\[\s*([\d.]+)\s*(?:to)?\s*([\d.]+)\s*\]")


def parse_intervals(text: str) -> list[tuple[str, float, float]]:
    return [(m.group(1).strip(), float(m.group(2)), float(m.group(3))) for m in INTERVAL.finditer(text or "")]


def transcode(src: Path, dst: Path, fps: float) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found on PATH")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".part.mp4")
    subprocess.run([
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-an",
        "-vf", "scale='min(960,iw)':-2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-r", f"{fps:g}", "-fps_mode", "cfr", "-movflags", "+faststart", str(tmp),
    ], check=True)
    tmp.replace(dst)


def find_subject_dirs(root: Path) -> dict[int, Path]:
    out = {}
    for d in root.rglob("Subject *"):
        m = re.fullmatch(r"Subject (\d+)", d.name)
        if d.is_dir() and m and (d / "ADL.csv").exists():
            out[int(m.group(1))] = d
    return out


def main() -> int:
    cfg = get_config()
    root = resolve_path(cfg.paths.video_root)
    manifest_path = resolve_path(cfg.paths.video_catalogue)
    manifest = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    manifest = manifest[manifest["dataset_name"] != "GMDCSA-24"]
    subjects = find_subject_dirs(root / RAW)
    if not subjects:
        raise SystemExit(f"No 'Subject N' folders with ADL.csv under {root / RAW}")

    rows = []
    for subj, sdir in sorted(subjects.items()):
        for kind in ("ADL", "Fall"):
            table = pd.read_csv(sdir / f"{kind}.csv", dtype=str, keep_default_na=False, skipinitialspace=True)
            table.columns = [c.strip() for c in table.columns]
            for _, r in table.iterrows():
                name = r["File Name"].strip()
                src = sdir / kind / name
                if not src.exists():
                    print(f"missing {src}, skipped")
                    continue
                vid = f"gmdcsa-s{subj}-{kind.lower()}-{Path(name).stem}"
                dst = root / OUT / f"{vid}.mp4"
                src_meta = probe_video(src)
                if not dst.exists():
                    transcode(src, dst, src_meta.fps)
                meta = probe_video(dst)
                intervals = parse_intervals(r["Classes"])
                desc = r["Description"].strip()
                start = end = ""
                if kind == "Fall":
                    falls = [iv for iv in intervals if iv[0].lower().startswith("fall")]
                    if not falls:
                        print(f"{vid}: no Falling interval in {r['Classes']!r}; skipped")
                        continue
                    start = f"{min(f[1] for f in falls):.3f}"
                    end = f"{min(max(f[2] for f in falls), meta.duration_seconds):.3f}"
                    activity_class = "Fall"
                elif any(iv[0].lower() == "sleeping" for iv in intervals):
                    activity_class = "Lie down on bed"
                elif "pick" in desc.lower():
                    activity_class = "Pick up object"
                else:
                    activity_class = ", ".join(dict.fromkeys(iv[0] for iv in intervals)) or "Unknown"
                split = "test" if subj == TEST_SUBJECT else "train"
                rows.append({
                    "video_id": vid,
                    "title": f"{activity_class if kind == 'ADL' else 'Fall'} — GMDCSA subject {subj} ({Path(name).stem})",
                    "relative_path": (RAW / src.relative_to(root / RAW)).as_posix(),
                    "processed_path": (OUT / f"{vid}.mp4").as_posix(),
                    "demo_path": (OUT / f"{vid}.mp4").as_posix(),
                    "dataset_name": "GMDCSA-24",
                    "source_url": SOURCE_URL,
                    "licence": LICENCE,
                    "activity_label": "Fall" if kind == "Fall" else "Non-fall",
                    "activity_class": activity_class,
                    "subject_id": f"GMDCSA-S{subj}",
                    "recording_id": f"S{subj}/{kind}/{name}",
                    "camera_view": "Single camera, indoor room (dataset)",
                    "fps": f"{meta.fps:g}",
                    "frame_count": str(meta.frame_count),
                    "width": str(meta.width),
                    "height": str(meta.height),
                    "duration_seconds": f"{meta.duration_seconds:.3f}",
                    "annotation_status": "per-clip activity intervals (dataset)",
                    "annotated_fall_start_seconds": start,
                    "annotated_fall_end_seconds": end,
                    "labelled_frames": "",
                    "fall_frames": "",
                    "split": split,
                    "cv_group": "" if split == "test" else f"GMDCSA-B{subj - 1}",
                    "notes": f"{desc} | {r.get('Time of Recording', '').strip()} | labels: {r['Classes'].strip()}",
                })
    out = pd.concat([manifest, pd.DataFrame(rows)], ignore_index=True).fillna("")
    out.to_csv(manifest_path, index=False)
    cols = ["video_id", "dataset_name", "subject_id", "activity_label"]
    for split in ("train", "test"):
        path = resolve_path(f"data/splits/{split}.csv")
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        existing = existing[existing["dataset_name"] != "GMDCSA-24"]
        new = out.loc[(out["dataset_name"] == "GMDCSA-24") & (out["split"] == split), cols]
        pd.concat([existing, new], ignore_index=True).to_csv(path, index=False)
    df = pd.DataFrame(rows)
    print(df.groupby(["split", "activity_label", "activity_class"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

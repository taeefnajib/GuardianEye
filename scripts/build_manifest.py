"""Build data/manifests/videos.csv from downloaded datasets.

Currently supports CAUCAFall (see docs/dataset-catalogue.md). Each activity
folder contains one .avi and per-frame YOLO-format label files
(``<prefix><5-digit frame>.txt``: ``class cx cy w h``) with classes from
``classes.txt`` (``nofall``, ``fall``). The annotated fall interval is the span
of frames labelled ``fall``; it is converted to seconds with the *probed*
video frame rate. Frames without a label file are counted, not guessed.

Usage:
    python scripts/build_manifest.py --caucafall data/raw/caucafall
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402
from services.inference.video_io import VideoReadError, probe_video  # noqa: E402

CAUCAFALL = {
    "dataset_name": "CAUCAFall",
    "source_url": "https://data.mendeley.com/datasets/7w7fccy7ky/4",
    "licence": "CC BY 4.0",
}
# Activity folder -> label. Documented by the dataset: 5 fall types and 5 ADLs.
CAUCAFALL_ACTIVITIES = {
    "Fall backwards": "Fall",
    "Fall forward": "Fall",
    "Fall left": "Fall",
    "Fall right": "Fall",
    "Fall sitting": "Fall",
    "Hop": "Non-fall",
    "Kneel": "Non-fall",
    "Pick up object": "Non-fall",
    "Sit down": "Non-fall",
    "Walk": "Non-fall",
}
FRAME_RE = re.compile(r"(\d{5})\.txt$")

COLUMNS = [
    "video_id", "title", "relative_path", "processed_path", "demo_path", "dataset_name", "source_url", "licence",
    "activity_label", "activity_class", "subject_id", "recording_id", "camera_view", "fps", "frame_count",
    "width", "height", "duration_seconds", "annotation_status", "annotated_fall_start_seconds",
    "annotated_fall_end_seconds", "labelled_frames", "fall_frames", "split", "notes",
]


def parse_caucafall_labels(folder: Path) -> tuple[dict[int, int], list[str]]:
    classes_file = folder / "classes.txt"
    classes = [c.strip() for c in classes_file.read_text().splitlines() if c.strip()] if classes_file.exists() else []
    if classes and classes != ["nofall", "fall"][: len(classes)]:
        raise ValueError(f"Unexpected classes {classes} in {folder}")
    labels: dict[int, int] = {}
    for txt in folder.glob("*.txt"):
        m = FRAME_RE.search(txt.name)
        if not m or txt.name == "classes.txt":
            continue
        lines = [ln.split() for ln in txt.read_text().splitlines() if ln.strip()]
        if not lines:
            continue
        # One annotated person per frame in this dataset; any 'fall' box marks the frame.
        labels[int(m.group(1))] = int(any(int(float(ln[0])) == 1 for ln in lines))
    return labels, classes


def caucafall_rows(root: Path, data_root: Path) -> list[dict]:
    rows = []
    for avi in sorted(root.rglob("*.avi")):
        activity = avi.parent.name
        subject_dir = avi.parent.parent.name            # e.g. "Subject.3"
        subject = subject_dir.split(".")[-1]
        label = CAUCAFALL_ACTIVITIES.get(activity, "Unknown")
        notes = []
        try:
            meta = probe_video(avi)
        except VideoReadError as exc:
            print(f"unreadable: {avi} ({exc})")
            continue
        labels, _ = parse_caucafall_labels(avi.parent)
        fall_frames = sorted(f for f, v in labels.items() if v == 1)
        start = end = ""
        status = "per-frame labels (dataset)" if labels else "no labels found"
        if fall_frames:
            # Frame files are 1-based; media time of frame k is (k - 1) / fps.
            start = round((fall_frames[0] - 1) / meta.fps, 3)
            end = round((fall_frames[-1] - 1) / meta.fps, 3)
            span = fall_frames[-1] - fall_frames[0] + 1
            if span != len(fall_frames):
                notes.append(f"fall labels non-contiguous ({len(fall_frames)} of {span} frames)")
        if label == "Fall" and not fall_frames:
            notes.append("folder is a fall activity but no frame is labelled fall")
        if label == "Non-fall" and fall_frames:
            notes.append("non-fall activity contains frames labelled fall")
        missing = meta.frame_count - len(labels)
        if missing > 1:
            notes.append(f"{missing} frames without label files")
        slug = re.sub(r"[^a-z0-9]+", "-", activity.lower()).strip("-")
        rows.append({
            "video_id": f"caucafall-s{int(subject):02d}-{slug}",
            "title": f"{activity} — subject {subject}",
            "relative_path": avi.relative_to(data_root).as_posix(),
            "processed_path": "",
            "demo_path": "",
            **CAUCAFALL,
            "activity_label": label,
            "activity_class": activity,
            "subject_id": f"S{int(subject):02d}",
            "recording_id": avi.stem,
            "camera_view": "Single fixed indoor camera (dataset)",
            "fps": meta.fps,
            "frame_count": meta.frame_count,
            "width": meta.width,
            "height": meta.height,
            "duration_seconds": round(meta.duration_seconds, 3),
            "annotation_status": status,
            "annotated_fall_start_seconds": start,
            "annotated_fall_end_seconds": end,
            "labelled_frames": len(labels),
            "fall_frames": len(fall_frames),
            "split": "",
            "notes": "; ".join(notes),
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--caucafall", type=Path, default=Path("data/raw/caucafall"))
    args = parser.parse_args()

    cfg = get_config()
    data_root = resolve_path(cfg.paths.video_root)
    out = resolve_path(cfg.paths.video_catalogue)
    rows = caucafall_rows(resolve_path(args.caucafall), data_root)
    df = pd.DataFrame(rows, columns=COLUMNS)
    if out.exists():
        # Preserve derived columns (split, processed/demo paths) for existing rows.
        old = pd.read_csv(out, dtype=str, keep_default_na=False).set_index("video_id")
        for col in ("split", "processed_path", "demo_path"):
            if col in old.columns:
                df[col] = df["video_id"].map(old[col]).fillna(df[col])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows to {out}")
    print(df.groupby("activity_label").size().to_string())
    flagged = df[df["notes"] != ""]
    if len(flagged):
        print(f"\n{len(flagged)} rows with notes:")
        print(flagged[["video_id", "notes"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Write configs/checkpoints.json from the local trained checkpoints (maintainers).

The trained weights are not committed to Git. They are published as assets of
a GitHub Release, and configs/checkpoints.json (committed) records each file's
SHA-256, so scripts/bootstrap.py can download them on another machine and
prove they are byte-identical to the ones evaluated here.

Run this after retraining, then upload the files it lists:

    python scripts/package_checkpoints.py --tag models-v2
    gh release create models-v2 <files printed below> --title ... --notes ...

The YOLO pose weights are not re-hosted: bootstrap fetches Ultralytics'
official file and checks it against the hash recorded here.

Usage:
    python scripts/package_checkpoints.py [--tag models-v1]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = REPO_ROOT / "artifacts" / "checkpoints"
MANIFEST = REPO_ROOT / "configs" / "checkpoints.json"
REPO = "taeefnajib/GuardianEye"

# Files the inference service loads (see configs/guardianeye.yaml).
RELEASE_FILES = (
    "video_cnn_lstm.pt",
    "pose_skeleton_gru.pt",
    "pose_classifier.joblib",
    "fusion_meta.json",
)
YOLO_FILE = "yolo11n-pose.pt"
YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def version(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "Unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="models-v1", help="GitHub Release tag the files go to")
    args = parser.parse_args()

    files = []
    for name in (*RELEASE_FILES, YOLO_FILE):
        path = CHECKPOINT_DIR / name
        if not path.exists():
            sys.exit(f"missing {path}")
        url = YOLO_URL if name == YOLO_FILE else (
            f"https://github.com/{REPO}/releases/download/{args.tag}/{name}")
        files.append({"name": name, "size": path.stat().st_size, "sha256": sha256(path), "url": url})

    manifest = {
        "release_tag": args.tag,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "destination": "artifacts/checkpoints",
        "trained_with": {pkg: version(pkg) for pkg in ("torch", "scikit-learn", "joblib", "ultralytics")},
        "files": files,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {MANIFEST.relative_to(REPO_ROOT)}")
    print("upload to the release:")
    for name in RELEASE_FILES:
        print(f"  {(CHECKPOINT_DIR / name).relative_to(REPO_ROOT).as_posix()}")


if __name__ == "__main__":
    main()

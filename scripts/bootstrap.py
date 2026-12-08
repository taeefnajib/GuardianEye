"""Set up a fresh clone: trained checkpoints, and optionally the datasets.

Default (models only, ~12 MB): downloads the trained checkpoints listed in
configs/checkpoints.json from the GitHub Release, plus the official YOLO pose
weights, and verifies every SHA-256. A file whose hash does not match is
rejected, so inference runs on exactly the weights that were evaluated. It
also copies the 10 committed showcase clips into data/processed/mp4, so live
inference works on them without any dataset.

--datasets adds the raw datasets from their original sources (they are not
re-hosted here; see docs/dataset-catalogue.md for licences):
  * CAUCAFall (CC BY 4.0)        scripts/fetch_caucafall.py   ~150 MB
  * URFD (CC BY-NC-SA 4.0)       scripts/fetch_urfd.py        ~90 MB
  * GMDCSA-24 (CC BY 4.0)        Zenodo record 13354453       1.1 GB zip, md5-checked
then transcodes them to browser-playable MP4 (needs ffmpeg on PATH). The
committed manifests and splits are reused, not regenerated.

Usage:
    python scripts/bootstrap.py              # checkpoints + showcase clips
    python scripts/bootstrap.py --datasets   # also every dataset
    python scripts/bootstrap.py --verify     # only check local checkpoints
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "configs" / "checkpoints.json"
SHOWCASE_MEDIA = REPO_ROOT / "apps" / "web" / "public" / "showcase" / "media"
SHOWCASE_THUMBS = REPO_ROOT / "apps" / "web" / "public" / "showcase" / "thumbs"
PROCESSED = REPO_ROOT / "data" / "processed"
USER_AGENT = "guardianeye-bootstrap/0.1"

GMDCSA_URL = ("https://zenodo.org/api/records/13354453/files/"
              "ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-v2.1.zip/content")
GMDCSA_MD5 = "3d36f2c5c1a666b99639e4e9fd843efb"
GMDCSA_DIR = REPO_ROOT / "data" / "raw" / "gmdcsa24"


def file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 3) -> None:
    """Download to dest via a .part file, so an interrupted run leaves nothing half-written."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if total > 50 << 20:
                        print(f"\r    {done / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
                if total > 50 << 20:
                    print()
            tmp.replace(dest)
            return
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise SystemExit(f"download failed: {url}: {exc}") from exc
            print(f"    retry {attempt}/{retries - 1} after error: {exc}")
            time.sleep(2 * attempt)


def load_manifest() -> dict:
    if not MANIFEST.exists():
        sys.exit(f"missing {MANIFEST}")
    return json.loads(MANIFEST.read_text())


def checkpoints(manifest: dict, verify_only: bool, force: bool) -> bool:
    dest_dir = REPO_ROOT / manifest["destination"]
    print(f"Checkpoints (release {manifest['release_tag']}) -> {dest_dir.relative_to(REPO_ROOT)}")
    ok = True
    for entry in manifest["files"]:
        dest = dest_dir / entry["name"]
        matches = dest.exists() and file_hash(dest) == entry["sha256"]
        if matches and not force:
            print(f"  ok        {entry['name']}")
            continue
        if verify_only:
            print(f"  {'MISMATCH' if dest.exists() else 'MISSING ':9} {entry['name']}")
            ok = False
            continue
        if dest.exists() and not matches:
            # Keep a locally trained file rather than overwrite it silently.
            backup = dest.with_name(dest.name + ".local")
            n = 1
            while backup.exists():
                backup = dest.with_name(f"{dest.name}.local{n}")
                n += 1
            shutil.move(str(dest), backup)
            print(f"  kept the differing local file as {backup.name}")
        print(f"  download  {entry['name']} ({entry['size'] / 2**20:.1f} MB)")
        download(entry["url"], dest)
        got = file_hash(dest)
        if got != entry["sha256"]:
            dest.unlink()
            sys.exit(f"  SHA-256 mismatch for {entry['name']}: expected {entry['sha256']}, got {got}")
        print(f"  verified  {entry['name']}")
    return ok


def check_versions(manifest: dict) -> None:
    """Warn when the installed libraries differ from the ones that wrote the pickles."""
    for pkg, trained in manifest.get("trained_with", {}).items():
        try:
            installed = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            print(f"  note: {pkg} is not installed (checkpoints were written with {trained})")
            continue
        if installed.split("+")[0] != trained.split("+")[0]:
            print(f"  note: {pkg} {installed} installed; checkpoints were written with {trained}. "
                  "Pin it if loading fails or scores differ.")


def showcase_clips() -> None:
    """The committed showcase MP4s are the exact files the catalogue points at."""
    clips = sorted(SHOWCASE_MEDIA.glob("*.mp4"))
    print(f"Showcase clips -> data/processed/mp4 ({len(clips)} files)")
    for src in clips:
        dst = PROCESSED / "mp4" / src.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        thumb = SHOWCASE_THUMBS / f"{src.stem}.jpg"
        thumb_dst = PROCESSED / "thumbnails" / thumb.name
        if thumb.exists() and not thumb_dst.exists():
            thumb_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(thumb, thumb_dst)


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / script), *args]
    print(f"  $ {' '.join(cmd[1:])}")
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def gmdcsa() -> None:
    extracted = GMDCSA_DIR / "extracted"
    if extracted.exists() and any(extracted.iterdir()):
        print("  GMDCSA-24 already extracted")
        return
    archive = GMDCSA_DIR / "gmdcsa24-v2.1.zip"
    if not (archive.exists() and file_hash(archive, "md5") == GMDCSA_MD5):
        print("  download  GMDCSA-24 (1.1 GB, Zenodo)")
        download(GMDCSA_URL, archive)
        if file_hash(archive, "md5") != GMDCSA_MD5:
            archive.unlink()
            sys.exit("  GMDCSA-24 md5 mismatch; archive removed")
    print("  extract   GMDCSA-24")
    with zipfile.ZipFile(archive) as z:
        z.extractall(extracted)


def datasets() -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is needed on PATH to transcode the datasets")
    print("Datasets (from their original sources)")
    run("fetch_caucafall.py", "--out", "data/raw/caucafall")
    run("fetch_urfd.py", "--out", "data/raw/urfd")
    gmdcsa()
    run("prepare_demo_videos.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", action="store_true", help="also download and transcode every dataset")
    parser.add_argument("--verify", action="store_true", help="only verify local checkpoints; download nothing")
    parser.add_argument("--force", action="store_true", help="re-download checkpoints even if present")
    args = parser.parse_args()

    manifest = load_manifest()
    ok = checkpoints(manifest, args.verify, args.force)
    check_versions(manifest)
    if args.verify:
        sys.exit(0 if ok else 1)
    showcase_clips()
    if args.datasets:
        datasets()
    print("Done.")


if __name__ == "__main__":
    main()

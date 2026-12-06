"""Download the UR Fall Detection Dataset (URFD) camera-0 videos and labels.

Source:  https://fenix.ur.edu.pl/~mkepski/ds/uf.html
Licence: CC BY-NC-SA 4.0 (non-commercial academic use; attribution; share-alike)
Citation: B. Kwolek, M. Kepski, "Human fall detection on embedded platform
          using depth maps and wireless accelerometer", Computer Methods and
          Programs in Biomedicine, 117(3), 2014, 489-501.

Only camera 0 (mounted parallel to the floor, the CCTV-like view) is fetched:
30 fall sequences, 40 ADL sequences, plus the per-frame posture label CSVs.
Used as an EXTERNAL (cross-dataset) test set; see docs/dataset-catalogue.md.

Usage:
    python scripts/fetch_urfd.py --out data/raw/urfd
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

BASE = "https://fenix.ur.edu.pl/~mkepski/ds/data"
USER_AGENT = "guardianeye-dataset-fetcher/0.1"
FILES = (
    [f"fall-{i:02d}-cam0.mp4" for i in range(1, 31)]
    + [f"adl-{i:02d}-cam0.mp4" for i in range(1, 41)]
    + ["urfall-cam0-falls.csv", "urfall-cam0-adls.csv"]
)


def fetch(url: str, dst: Path) -> None:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                expected = int(resp.headers.get("Content-Length") or 0)
                data = resp.read()
            if expected and len(data) != expected:
                raise OSError(f"short read {len(data)}/{expected}")
            tmp = dst.with_suffix(dst.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return
        except Exception as exc:  # noqa: BLE001 - retry any transport error
            wait = min(30, 2 ** attempt)
            print(f"  {dst.name}: {exc}; retrying in {wait}s")
            time.sleep(wait)
    raise OSError(f"failed to download {url}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/raw/urfd"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for n, name in enumerate(FILES, 1):
        dst = args.out / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        fetch(f"{BASE}/{name}", dst)
        print(f"[{n}/{len(FILES)}] {name} ({dst.stat().st_size / 1e6:.1f} MB)")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download only the videos and labels of CAUCAFall (CC BY 4.0) from Mendeley Data.

The published archive (~8.3 GB) mostly consists of per-frame PNGs. This script
reads the remote zip's central directory with HTTP range requests and
extracts only the members we need (*.avi, per-frame *.txt labels, and the
dataset details sheet), which is far smaller.

Source:  https://data.mendeley.com/datasets/7w7fccy7ky/4
DOI:     10.17632/7w7fccy7ky.4
Licence: CC BY 4.0 (attribution required; see docs/dataset-catalogue.md)

Usage:
    python scripts/fetch_caucafall.py --out data/raw/caucafall
"""

from __future__ import annotations

import argparse
import io
import shutil
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
import urllib.request
import zipfile
from pathlib import Path

ZIP_ENDPOINT = "https://data.mendeley.com/public-api/zip/7w7fccy7ky/download/4"
WANTED_SUFFIXES = (".avi", ".txt", ".xlsx")
USER_AGENT = "guardianeye-dataset-fetcher/0.1"


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests.

    The Mendeley endpoint redirects to a short-lived presigned URL, so the
    redirect is re-resolved whenever a request fails.
    """

    def __init__(self, url: str, block_size: int = 1 << 20) -> None:
        self.url = url
        self.block_size = block_size
        self.pos = 0
        self._cache: dict[int, bytes] = {}
        self._resolved: str | None = None
        self._resolved_at = 0.0
        self.size = self._probe_size()

    def _target(self) -> str:
        if self._resolved is None or time.time() - self._resolved_at > 240:
            req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                self._resolved = resp.geturl()
            self._resolved_at = time.time()
        return self._resolved

    def _get(self, start: int, end: int) -> bytes:
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    self._target(), headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if len(data) != end - start + 1:
                    raise OSError(f"short read {len(data)} for {start}-{end}")
                return data
            except Exception as exc:  # noqa: BLE001 - retry on any transport error
                self._resolved = None
                wait = min(30, 2 ** attempt)
                print(f"  range request failed ({exc}); retrying in {wait}s", file=sys.stderr)
                time.sleep(wait)
        raise OSError(f"Failed to fetch bytes {start}-{end}")

    def _probe_size(self) -> int:
        req = urllib.request.Request(self.url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            self._resolved = resp.geturl()
            self._resolved_at = time.time()
            content_range = resp.headers["Content-Range"]
        return int(content_range.rsplit("/", 1)[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block_size:
            # Large sequential read (file payload): fetch directly, no caching.
            data = self._get(self.pos, self.pos + n - 1)
            self.pos += n
            return data
        out = bytearray()
        while len(out) < n:
            block = self.pos // self.block_size
            if block not in self._cache:
                start = block * self.block_size
                end = min(self.size, start + self.block_size) - 1
                if len(self._cache) > 64:
                    self._cache.clear()
                self._cache[block] = self._get(start, end)
            data = self._cache[block]
            offset = self.pos - block * self.block_size
            chunk = data[offset : offset + (n - len(out))]
            out += chunk
            self.pos += len(chunk)
        return bytes(out)

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


SMALL_MEMBER_BYTES = 64 * 1024


def fetch_small_member(url_file: HttpRangeFile, info: zipfile.ZipInfo) -> bytes:
    """Fetch one small member with a single range request (local header + data)."""
    # Local header: 30 bytes + name + extra. Extra length can differ from the
    # central directory, so over-fetch generously and parse.
    start = info.header_offset
    end = min(url_file.size - 1, start + 30 + len(info.orig_filename.encode()) + 1024 + info.compress_size)
    blob = url_file._get(start, end)
    sig, *_rest = struct.unpack("<IHHHHHIIIHH", blob[:30])
    if sig != 0x04034B50:
        raise OSError(f"Bad local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    data_start = 30 + name_len + extra_len
    raw = blob[data_start : data_start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        data = raw
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(raw, -15)
    else:
        raise OSError(f"Unsupported compression {info.compress_type} for {info.filename}")
    if zlib.crc32(data) & 0xFFFFFFFF != info.CRC:
        raise OSError(f"CRC mismatch for {info.filename}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/raw/caucafall"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--list-only", action="store_true", help="List archive contents and exit")
    args = parser.parse_args()

    remote = HttpRangeFile(ZIP_ENDPOINT)
    print(f"Remote archive: {remote.size / 1e9:.2f} GB")
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=1 << 16)) as zf:
        infos = zf.infolist()
        wanted = [i for i in infos if not i.is_dir() and i.filename.lower().endswith(WANTED_SUFFIXES)]
        total = sum(i.file_size for i in wanted)
        print(f"{len(infos)} members; selecting {len(wanted)} ({total / 1e6:.1f} MB uncompressed)")
        if args.list_only:
            for i in wanted[:50]:
                print(f"  {i.file_size:>12,}  {i.filename}")
            return 0
        args.out.mkdir(parents=True, exist_ok=True)
        root = args.out.resolve()

        def target_for(info: zipfile.ZipInfo) -> Path | None:
            target = (args.out / info.filename).resolve()
            if not str(target).startswith(str(root)):
                print(f"  skipping unsafe path {info.filename}", file=sys.stderr)
                return None
            if target.exists() and target.stat().st_size == info.file_size:
                return None
            return target

        large = [i for i in wanted if i.compress_size > SMALL_MEMBER_BYTES]
        small = [i for i in wanted if i.compress_size <= SMALL_MEMBER_BYTES]
        for n, info in enumerate(large, 1):
            target = target_for(info)
            if target is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            with zf.open(info) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            tmp.replace(target)
            print(f"  [{n}/{len(large)}] {info.filename} ({info.file_size / 1e6:.1f} MB)")

        todo = [(i, t) for i in small if (t := target_for(i)) is not None]
        print(f"Fetching {len(todo)} small files in parallel")

        def work(item: tuple[zipfile.ZipInfo, Path]) -> None:
            info, target = item
            data = fetch_small_member(remote, info)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(work, item) for item in todo]
            for n, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if n % 1000 == 0:
                    print(f"  {n}/{len(todo)} small files")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

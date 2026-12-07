"""Manifest-backed test-video catalogue.

The catalogue lists manifest rows that have a browser-playable ``demo_path``
(H.264 MP4 produced by ``scripts/prepare_demo_videos.py``). Analysis runs on
the *same file* the browser plays, so media timestamps line up exactly.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import pandas as pd

from services.inference.config import resolve_path
from services.inference.video_io import VideoReadError, probe_video

from .schemas import ActivityLabel, VideoSummary

log = logging.getLogger(__name__)

SUPPORTED_BROWSER_EXTENSIONS = {".mp4", ".webm"}


@dataclass
class CatalogueEntry:
    summary: VideoSummary
    path: Path | None


def _str(row: pd.Series, key: str, default: str = "Unknown") -> str:
    value = row.get(key)
    if value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == "":
        return default
    return str(value)


def _float(row: pd.Series, key: str) -> float | None:
    try:
        value = float(row.get(key))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def _label(value: str) -> ActivityLabel:
    v = value.strip().lower()
    if v in {"fall", "falls"}:
        return ActivityLabel.FALL
    if v in {"non-fall", "nonfall", "non_fall", "adl", "no-fall"}:
        return ActivityLabel.NON_FALL
    return ActivityLabel.UNKNOWN


class VideoCatalogue:
    def __init__(self, manifest_path: Path, video_root: Path, thumbnail_dir: Path,
                 showcase_path: Path | None = None) -> None:
        self.manifest_path = manifest_path
        self.showcase_path = showcase_path
        self.showcase: list[str] | None = None
        self.video_root = video_root
        self.thumbnail_dir = thumbnail_dir
        self._entries: dict[str, CatalogueEntry] = {}
        self.load_error: str | None = None
        self.reload()

    def reload(self) -> None:
        self._entries = {}
        self.load_error = None
        if not self.manifest_path.exists():
            self.load_error = f"Manifest not found: {self.manifest_path}"
            log.warning(self.load_error)
            return
        try:
            df = pd.read_csv(self.manifest_path, dtype=str, keep_default_na=False)
        except Exception as exc:  # noqa: BLE001
            self.load_error = f"Could not read manifest: {exc}"
            log.error(self.load_error)
            return
        if "demo_path" not in df.columns:
            self.load_error = "Manifest has no demo_path column; run scripts/prepare_demo_videos.py"
            return
        rows = df[df["demo_path"].str.strip() != ""]
        self.showcase = None
        if self.showcase_path is not None:
            if self.showcase_path.exists():
                self.showcase = pd.read_csv(self.showcase_path, dtype=str)["video_id"].str.strip().tolist()
                rows = rows[rows["video_id"].isin(self.showcase)]
                missing = sorted(set(self.showcase) - set(rows["video_id"]))
                if missing:
                    log.warning("Showcase videos not in manifest: %s", ", ".join(missing))
            else:
                log.warning("Showcase list %s not found; showing the full catalogue", self.showcase_path)
        for _, row in rows.iterrows():
            entry = self._build_entry(row)
            self._entries[entry.summary.video_id] = entry

    def _build_entry(self, row: pd.Series) -> CatalogueEntry:
        video_id = _str(row, "video_id")
        rel = _str(row, "demo_path", "")
        path = resolve_path(Path(self.video_root) / rel) if rel else None
        available, detail = False, "No demo file"
        meta = None
        if path is not None:
            if path.suffix.lower() not in SUPPORTED_BROWSER_EXTENSIONS:
                detail = f"Unsupported format for browser playback: {path.suffix}"
            else:
                try:
                    meta = probe_video(path)
                    available, detail = True, "Ready"
                except VideoReadError as exc:
                    detail = str(exc)
        summary = VideoSummary(
            video_id=video_id,
            title=_str(row, "title", video_id),
            dataset_name=_str(row, "dataset_name"),
            source_url=_str(row, "source_url"),
            licence=_str(row, "licence"),
            activity_label=_label(_str(row, "activity_label")),
            subject_id=_str(row, "subject_id"),
            camera_view=_str(row, "camera_view"),
            fps=meta.fps if meta else _float(row, "fps"),
            duration_seconds=meta.duration_seconds if meta else _float(row, "duration_seconds"),
            width=meta.width if meta else None,
            height=meta.height if meta else None,
            annotation_status=_str(row, "annotation_status"),
            annotated_fall_start_seconds=_float(row, "annotated_fall_start_seconds"),
            annotated_fall_end_seconds=_float(row, "annotated_fall_end_seconds"),
            split=_str(row, "split"),
            notes=_str(row, "notes", ""),
            available=available,
            availability_detail=detail,
            media_url=f"/api/videos/{video_id}/media" if available else None,
            thumbnail_url=f"/api/videos/{video_id}/thumbnail" if available else None,
        )
        return CatalogueEntry(summary, path if available else None)

    def list(self) -> list[VideoSummary]:
        if self.showcase is not None:
            pos = {v: i for i, v in enumerate(self.showcase)}
            return [e.summary for e in sorted(self._entries.values(), key=lambda e: pos.get(e.summary.video_id, 1e9))]
        # Held-out clips first: demoing on training subjects overstates performance.
        order = {"test": 0, "external": 1, "validation": 2, "train": 3}
        return [e.summary for e in sorted(
            self._entries.values(),
            key=lambda e: (order.get(e.summary.split, 4), e.summary.activity_label.value, e.summary.title),
        )]

    def get(self, video_id: str) -> CatalogueEntry | None:
        return self._entries.get(video_id)

    def thumbnail(self, video_id: str) -> Path | None:
        entry = self.get(video_id)
        if entry is None or entry.path is None:
            return None
        out = self.thumbnail_dir / f"{video_id}.jpg"
        if out.exists() and out.stat().st_mtime >= entry.path.stat().st_mtime:
            return out
        cap = cv2.VideoCapture(str(entry.path))
        try:
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frames // 5))
            ok, frame = cap.read()
        finally:
            cap.release()
        if not ok:
            return None
        h, w = frame.shape[:2]
        scale = 320 / max(w, 1)
        frame = cv2.resize(frame, (320, int(h * scale)), interpolation=cv2.INTER_AREA)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return out

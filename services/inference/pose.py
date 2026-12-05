"""Branch A input: YOLO pose estimation adapter (Ultralytics).

The adapter returns plain dataclasses so downstream feature code does not
depend on Ultralytics types. Keypoint names come from the loaded model when it
exposes them; the default yolo*-pose checkpoints use the 17-point COCO layout.
"""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PoseConfig, resolve_device, resolve_path

log = logging.getLogger(__name__)

COCO_KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

# Skeleton edges as pairs of COCO keypoint names (used by the UI overlay).
COCO_SKELETON: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("nose", "left_eye"), ("nose", "right_eye"),
    ("left_eye", "left_ear"), ("right_eye", "right_ear"),
)


class PoseModelError(RuntimeError):
    """Raised when the pose model cannot be loaded."""


@dataclass
class PersonPose:
    """One detected person in normalised image coordinates (0..1)."""

    bbox: tuple[float, float, float, float]          # x1, y1, x2, y2
    confidence: float
    keypoints: np.ndarray                            # (K, 2) normalised xy; NaN if not visible
    keypoint_confidence: np.ndarray                  # (K,)
    track_id: int | None = None


@dataclass
class PoseFrame:
    media_timestamp: float
    frame_width: int
    frame_height: int
    person: PersonPose | None                        # primary subject, if any
    num_people: int = 0
    inference_ms: float = 0.0
    keypoint_names: tuple[str, ...] = field(default=COCO_KEYPOINTS)


class YoloPoseAdapter:
    def __init__(self, config: PoseConfig) -> None:
        self.config = config
        self.device = resolve_device(config.device)
        self._model = None
        self.keypoint_names: tuple[str, ...] = COCO_KEYPOINTS
        self._last_track_id: int | None = None

    @property
    def model_name(self) -> str:
        return Path(self.config.checkpoint).name

    def load(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise PoseModelError("ultralytics is not installed") from exc

        checkpoint = resolve_path(self.config.checkpoint)
        if not checkpoint.exists():
            if not self.config.fallback_model_name:
                raise PoseModelError(f"Pose checkpoint not found: {checkpoint}")
            log.info("Pose checkpoint %s missing; fetching %s", checkpoint, self.config.fallback_model_name)
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            try:
                model = YOLO(self.config.fallback_model_name)
                downloaded = Path(model.ckpt_path) if getattr(model, "ckpt_path", None) else None
                if downloaded and downloaded.exists() and downloaded.resolve() != checkpoint.resolve():
                    shutil.move(str(downloaded), checkpoint)
            except Exception as exc:  # noqa: BLE001 - surface any download/load failure
                raise PoseModelError(f"Could not obtain pose model: {exc}") from exc
        try:
            self._model = YOLO(str(checkpoint))
        except Exception as exc:  # noqa: BLE001
            raise PoseModelError(f"Could not load pose model {checkpoint}: {exc}") from exc
        kpt_names = getattr(self._model, "kpt_names", None) or None
        if isinstance(kpt_names, dict):
            kpt_names = kpt_names.get(0)
        if kpt_names and len(kpt_names) == len(COCO_KEYPOINTS):
            self.keypoint_names = tuple(kpt_names)
        log.info("Loaded pose model %s on %s", checkpoint.name, self.device)

    def reset(self) -> None:
        """Clear tracker state between videos/sessions."""
        self._last_track_id = None
        if self._model is not None and getattr(self._model, "predictor", None) is not None:
            trackers = getattr(self._model.predictor, "trackers", None)
            if trackers:
                for tracker in trackers:
                    tracker.reset()

    def infer(self, image: np.ndarray, media_timestamp: float) -> PoseFrame:
        if self._model is None:
            raise PoseModelError("Pose model not loaded")
        h, w = image.shape[:2]
        kwargs = dict(
            imgsz=self.config.image_size,
            conf=self.config.person_confidence_threshold,
            device=self.device,
            verbose=False,
        )
        start = time.perf_counter()
        if self.config.use_tracking:
            results = self._model.track(image, persist=True, tracker="bytetrack.yaml", **kwargs)
        else:
            results = self._model.predict(image, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        return self._to_pose_frame(results[0], w, h, media_timestamp, elapsed_ms)

    def _to_pose_frame(self, result, w: int, h: int, ts: float, ms: float) -> PoseFrame:
        boxes = result.boxes
        kpts = result.keypoints
        if boxes is None or len(boxes) == 0 or kpts is None:
            return PoseFrame(ts, w, h, None, 0, ms, self.keypoint_names)

        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
        kdata = kpts.data.cpu().numpy()  # (N, K, 3) pixel x, y, conf

        idx = self._select_primary(xyxy, conf, ids)
        k_xy = kdata[idx, :, :2].astype(np.float64)
        k_conf = kdata[idx, :, 2].astype(np.float64) if kdata.shape[2] > 2 else np.ones(len(k_xy))
        k_norm = np.column_stack([k_xy[:, 0] / w, k_xy[:, 1] / h])
        # Missing/low-confidence keypoints are NaN, never treated as real coordinates.
        k_norm[k_conf < self.config.keypoint_confidence_threshold] = np.nan

        x1, y1, x2, y2 = xyxy[idx]
        track_id = int(ids[idx]) if ids is not None else None
        self._last_track_id = track_id
        person = PersonPose(
            bbox=(float(x1 / w), float(y1 / h), float(x2 / w), float(y2 / h)),
            confidence=float(conf[idx]),
            keypoints=k_norm,
            keypoint_confidence=k_conf,
            track_id=track_id,
        )
        return PoseFrame(ts, w, h, person, int(len(conf)), ms, self.keypoint_names)

    def _select_primary(self, xyxy: np.ndarray, conf: np.ndarray, ids: np.ndarray | None) -> int:
        """Keep following the same track if possible, else the largest confident person."""
        if ids is not None and self._last_track_id is not None:
            matches = np.flatnonzero(ids == self._last_track_id)
            if len(matches):
                return int(matches[0])
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        return int(np.argmax(areas * conf))

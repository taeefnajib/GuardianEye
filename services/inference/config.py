"""Validated runtime configuration for GuardianEye.

Values come from ``configs/guardianeye.yaml`` (override with the
``GUARDIANEYE_CONFIG`` environment variable). Relative paths are resolved
against the repository root so scripts and the API agree on file locations.
"""

from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "guardianeye.yaml"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (REPO_ROOT / path)


class PathsConfig(BaseModel):
    video_catalogue: str = "data/manifests/videos.csv"
    video_root: str = "data"
    database: str = "artifacts/guardianeye.sqlite3"
    # Optional list of video_ids to show (a curated showcase); null shows the full catalogue.
    showcase_list: str | None = None


class SamplingConfig(BaseModel):
    target_fps: float = Field(8.0, gt=0, le=60)
    max_lookahead_seconds: float = Field(3.0, ge=0)


class PoseConfig(BaseModel):
    checkpoint: str = "artifacts/checkpoints/yolo11n-pose.pt"
    fallback_model_name: str | None = "yolo11n-pose.pt"
    image_size: int = Field(640, ge=64)
    person_confidence_threshold: float = Field(0.35, ge=0, le=1)
    keypoint_confidence_threshold: float = Field(0.35, ge=0, le=1)
    device: str = "auto"
    use_tracking: bool = True
    window_seconds: float = Field(1.5, gt=0)
    # Skeleton-sequence GRU (preferred) and window-feature classifier (fallback).
    sequence_model_path: str | None = "artifacts/checkpoints/pose_skeleton_gru.pt"
    classifier_path: str | None = None


class VideoClassifierConfig(BaseModel):
    checkpoint: str = "artifacts/checkpoints/video_cnn_lstm.pt"
    clip_length: int = Field(16, ge=2)
    clip_seconds: float = Field(2.0, gt=0)
    image_size: int = Field(112, ge=32)
    stride_frames: int = Field(4, ge=1)
    device: str = "auto"

    @property
    def sample_fps(self) -> float:
        """Frame rate the classifier consumes (decimated from the sampling rate)."""
        return self.clip_length / self.clip_seconds


class FusionConfig(BaseModel):
    pose_weight: float = Field(0.45, ge=0)
    video_weight: float = Field(0.55, ge=0)
    meta_model_path: str | None = None

    @model_validator(mode="after")
    def _weights_not_both_zero(self) -> "FusionConfig":
        if self.pose_weight + self.video_weight <= 0:
            raise ValueError("At least one fusion weight must be positive")
        return self


class EventConfig(BaseModel):
    possible_threshold: float = Field(0.45, ge=0, le=1)
    candidate_threshold: float = Field(0.6, ge=0, le=1)
    persistence_seconds: float = Field(0.6, ge=0)
    release_seconds: float = Field(0.75, ge=0)
    cooldown_seconds: float = Field(8.0, ge=0)

    @model_validator(mode="after")
    def _ordered_thresholds(self) -> "EventConfig":
        if self.candidate_threshold < self.possible_threshold:
            raise ValueError("candidate_threshold must be >= possible_threshold")
        return self


class RepetitionConfig(BaseModel):
    """Exercise guard: hold alerts while the shoulders move up and down repeatedly."""
    enabled: bool = True
    window_seconds: float = Field(3.5, gt=0)
    min_amplitude: float = Field(0.06, gt=0)    # body heights
    min_reversals: int = Field(3, ge=1)


class NotificationConfig(BaseModel):
    mode: Literal["not_configured", "simulated"] = "simulated"


class GuardianEyeConfig(BaseModel):
    paths: PathsConfig = PathsConfig()
    sampling: SamplingConfig = SamplingConfig()
    pose: PoseConfig = PoseConfig()
    video_classifier: VideoClassifierConfig = VideoClassifierConfig()
    fusion: FusionConfig = FusionConfig()
    events: EventConfig = EventConfig()
    repetition: RepetitionConfig = RepetitionConfig()
    notifications: NotificationConfig = NotificationConfig()

    def fingerprint(self) -> str:
        """Short hash identifying the analysis-relevant configuration."""
        relevant = self.model_dump(exclude={"paths", "notifications"})
        blob = json.dumps(relevant, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


def load_config(path: str | Path | None = None) -> GuardianEyeConfig:
    config_path = Path(path or os.environ.get("GUARDIANEYE_CONFIG") or DEFAULT_CONFIG_PATH)
    if not config_path.exists():
        return GuardianEyeConfig()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return GuardianEyeConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_config() -> GuardianEyeConfig:
    return load_config()


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover - torch is a hard dependency in practice
        return "cpu"

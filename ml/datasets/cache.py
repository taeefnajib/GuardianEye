"""Access to the per-video feature/frame cache written by scripts/extract_features.py."""

from __future__ import annotations

import dataclasses

import numpy as np

from services.inference.config import resolve_path
from services.inference.features import FrameFeatures

CACHE_DIR = resolve_path("data/processed/features")
FF_FIELDS = [f.name for f in dataclasses.fields(FrameFeatures) if f.name not in ("media_timestamp", "observed")]


def load_cache(video_id: str) -> dict:
    data = np.load(CACHE_DIR / f"{video_id}.npz", allow_pickle=False)
    return {k: data[k] for k in data.files}


def cached_frame_features(cache: dict) -> list[FrameFeatures]:
    names = [str(n) for n in cache["feature_names"]]
    out = []
    for t, obs, row in zip(cache["timestamps"], cache["observed"], cache["features"]):
        values = {name: float(v) for name, v in zip(names, row)}
        out.append(FrameFeatures(media_timestamp=float(t), observed=bool(obs), **values))
    return out

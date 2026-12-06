"""Train the skeleton-sequence GRU (pose branch) from the feature cache.

Each video's keypoints are smoothed with the same causal filter the live
scorer uses, then windows of ``SEQUENCE_SECONDS`` (left-padded until
``MIN_SECONDS`` of frames exist) are encoded with the same
``services.inference.skeleton.build_sequence``. A window is used only if a
person is visible in its last frame, which matches when the live scorer emits
a score. Window label: the same rule as the video
classifier (most of the window's second half annotated as fall).

Used by ``ml.training.cross_validate``; no CLI of its own.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.datasets.cache import load_cache
from ml.models.skeleton_gru import SkeletonGRU
from ml.training.train_video_classifier import HARD_NEGATIVE_CLASSES, activity_classes, clip_label, seed_everything
from services.inference.config import get_config
from services.inference.skeleton import DEFAULT_SMOOTHING, build_sequence, mirror, smoothed_stream

SEQUENCE_SECONDS = 3.0        # long enough to see sit -> pause -> recline
MIN_SECONDS = 1.0             # start scoring after 1 s (short clips still get scores)
MODEL_CONFIG = {"hidden_size": 64, "num_layers": 2, "dropout": 0.2}


def sequence_lengths() -> tuple[int, int, float]:
    fps = get_config().sampling.target_fps
    return round(SEQUENCE_SECONDS * fps), round(MIN_SECONDS * fps), fps


def video_sequences(video_id: str, length: int, min_frames: int, stride: int = 1
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All scoreable windows of one cached video: (X (N,T,F), y (N,), end index (N,))."""
    cache = load_cache(video_id)
    w, h = float(cache["frame_width"]), float(cache["frame_height"])
    ts = [float(t) for t in cache["timestamps"]]
    kps = smoothed_stream([k * np.array([w, h]) for k in cache["keypoints"]], ts, DEFAULT_SMOOTHING)
    confs = list(cache["keypoint_confidence"])
    boxes = [None if not np.all(np.isfinite(b)) else b * np.array([w, h, w, h]) for b in cache["bboxes"]]
    labels = cache["labels"]
    xs, ys, ends = [], [], []
    for end in range(min_frames - 1, len(kps), stride):
        if boxes[end] is None:
            continue
        sl = slice(max(0, end - length + 1), end + 1)
        xs.append(build_sequence(kps[sl], confs[sl], boxes[sl], ts[sl], length))
        ys.append(clip_label(labels, end, min(length, end + 1)))
        ends.append(end)
    if not xs:
        return np.zeros((0, length, 0), np.float32), np.zeros(0), np.zeros(0, int)
    return np.stack(xs), np.asarray(ys, dtype=np.float32), np.asarray(ends)


class SequenceDataset(Dataset):
    def __init__(self, video_ids: list[str], augment: bool, hard_negative_weight: float) -> None:
        classes = activity_classes()
        length, min_frames, _ = sequence_lengths()
        xs, ys, ws = [], [], []
        for vid in video_ids:
            x, y, _ = video_sequences(vid, length, min_frames)
            if not len(x):
                continue
            hard = classes.get(vid) in HARD_NEGATIVE_CLASSES
            xs.append(x)
            ys.append(y)
            ws.append(np.where((y == 0) & hard, hard_negative_weight, 1.0))
        self.x = np.concatenate(xs).astype(np.float32)
        self.y = np.concatenate(ys).astype(np.float32)
        self.w = np.concatenate(ws).astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        x = self.x[idx]
        if self.augment:
            if random.random() < 0.5:
                x = mirror(x)
            x = x.copy()
            # small global scale jitter on coordinates + per-point noise on visible joints
            vis = x[:, 2:51:3] > 0
            coords = x[:, :51].reshape(len(x), 17, 3)
            scale = random.uniform(0.9, 1.1)
            coords[:, :, :2] *= scale
            coords[:, :, :2] += np.random.normal(0, 0.01, coords[:, :, :2].shape) * vis[..., None]
            x[:, :51] = coords.reshape(len(x), -1)
            x[:, 54:57] *= scale                       # velocities scale with coordinates
        return torch.from_numpy(x), torch.tensor(self.y[idx]), torch.tensor(self.w[idx])


def train_skeleton(
    train_ids: list[str],
    *,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    hard_negative_weight: float = 2.0,
    device: str = "cpu",
    seed: int = 7,
    log_prefix: str = "",
) -> dict:
    seed_everything(seed)
    data = SequenceDataset(train_ids, augment=True, hard_negative_weight=hard_negative_weight)
    loader = DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True)
    model = SkeletonGRU(**MODEL_CONFIG).to(device)
    pos = max(1.0, float(data.y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(data) - pos) / pos, device=device), reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, y, w in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            loss = (loss_fn(model(x), y) * w).sum() / w.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(y)
        sched.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{log_prefix}skeleton epoch {epoch}: loss {total / len(data):.4f}")
    print(f"{log_prefix}skeleton GRU: {len(data)} windows (pos {int(data.y.sum())}), "
          f"{time.perf_counter() - t0:.0f}s")
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def save_skeleton_checkpoint(path: Path, state: dict, temperature: float, version: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    length, min_frames, fps = sequence_lengths()
    torch.save({"state_dict": state, "model_config": MODEL_CONFIG, "sequence_length": length,
                "min_frames": min_frames, "sample_fps": fps, "smoothing": DEFAULT_SMOOTHING,
                "temperature": temperature, "version": version}, path)

"""Train the CNN-LSTM temporal video classifier (Branch B).

Clips are cut from the feature cache (scripts/extract_features.py), so they
use the same frame sampling and preprocessing as the live pipeline.

Clip label: positive when at least half of the frames in the *second half* of
the clip are annotated as fall. The classifier is therefore asked "is a fall
happening / just happened at the end of this window?", which is what the
event engine consumes at the current media time.

Hard negatives: non-fall activities that resemble the start of a fall
(kneel, pick up object, sit down) get a larger loss weight
(``--hard-negative-weight``), because these produce the false alarms.

``train_model`` is reused by ``ml.training.cross_validate``. The CLI trains on
the train split and selects the epoch / temperature on the validation split.

Usage:
    python -m ml.training.train_video_classifier --epochs 10
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.datasets.cache import load_cache
from ml.models.cnn_lstm import IMAGENET_MEAN, IMAGENET_STD, CnnLstmClassifier
from services.inference.config import get_config, resolve_device, resolve_path
from services.inference.video_branch import DEFAULT_CROP, decimate_indices

# Non-falls that resemble falls. CAUCAFall activity names, plus URFD daily
# activities whose dataset labels contain low-posture frames.
HARD_NEGATIVE_CLASSES = frozenset({"Kneel", "Pick up object", "Sit down",
                                   "Daily activity with low posture (dataset labels)", "Lie down on bed"})


def clip_label(labels: np.ndarray, end: int, length: int) -> int:
    tail = labels[end - length // 2 + 1 : end + 1]
    return int(tail.mean() >= 0.5)


@dataclass
class ClipIndex:
    video_id: str
    end: int
    label: int
    weight: float


def activity_classes() -> dict[str, str]:
    manifest = pd.read_csv(resolve_path(get_config().paths.video_catalogue), dtype=str, keep_default_na=False)
    return dict(zip(manifest["video_id"], manifest.get("activity_class", manifest["activity_label"])))


class ClipDataset(Dataset):
    def __init__(
        self,
        video_ids: list[str],
        clip_length: int,
        stride: int,
        augment: bool,
        hard_negative_weight: float = 1.0,
        input_mode: str = "full",
    ) -> None:
        self.clip_length = clip_length
        self.augment = augment
        self.frames: dict[str, np.ndarray] = {}
        self.items: list[ClipIndex] = []
        classes = activity_classes()
        fps = get_config().video_classifier.sample_fps
        for vid in video_ids:
            cache = load_cache(vid)
            idx = decimate_indices(cache["timestamps"], fps)   # same rule as live inference
            frames = (cache["crop_frames"] if input_mode == "person_crop" else cache["frames"])[idx]
            labels = cache["labels"][idx]
            if len(frames) < clip_length:
                continue
            self.frames[vid] = frames
            hard = classes.get(vid) in HARD_NEGATIVE_CLASSES
            for end in range(clip_length - 1, len(frames), stride):
                label = clip_label(labels, end, clip_length)
                weight = hard_negative_weight if (hard and label == 0) else 1.0
                self.items.append(ClipIndex(vid, end, label, weight))
        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return len(self.items)

    @property
    def labels(self) -> np.ndarray:
        return np.array([i.label for i in self.items])

    def __getitem__(self, idx: int):
        item = self.items[idx]
        clip = self.frames[item.video_id][item.end - self.clip_length + 1 : item.end + 1]
        x = torch.from_numpy(clip).float().div(255).permute(0, 3, 1, 2)  # T,3,H,W
        if self.augment:
            if random.random() < 0.5:
                x = x.flip(-1)
            x = (x * random.uniform(0.75, 1.25) + random.uniform(-0.08, 0.08)).clamp(0, 1)
        x = (x - self.mean) / self.std
        return x, torch.tensor(float(item.label)), torch.tensor(item.weight)


def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, ys = [], []
    with torch.inference_mode():
        for x, y, _ in loader:
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                logits.append(model(x.to(device)).float().cpu())
            ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Single-parameter temperature scaling minimising NLL."""
    t = torch.zeros(1, requires_grad=True)  # log temperature
    lg = torch.from_numpy(logits).float()
    y = torch.from_numpy(labels).float()
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(lg / t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.exp().clamp(0.05, 20).item())


def metrics(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    out = {"n": int(len(labels)), "positives": int(labels.sum())}
    if 0 < labels.sum() < len(labels):
        out["roc_auc"] = float(roc_auc_score(labels, probs))
        out["average_precision"] = float(average_precision_score(labels, probs))
    out["f1@0.5"] = float(f1_score(labels, probs >= threshold, zero_division=0))
    return out


def split_ids(name: str) -> list[str]:
    return pd.read_csv(resolve_path(f"data/splits/{name}.csv"))["video_id"].tolist()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    train_ids: list[str],
    val_ids: list[str] | None,
    *,
    epochs: int,
    select_best_epoch: bool,
    batch_size: int = 16,
    lr: float = 3e-4,
    stride: int = 2,
    backbone: str = "mobilenet_v3_small",
    hard_negative_weight: float = 1.0,
    input_mode: str = "full",
    seed: int = 7,
    log_prefix: str = "",
) -> tuple[dict, dict, list[dict]]:
    """Train one model. Returns (state_dict, model_config, history).

    With ``select_best_epoch`` the epoch with the best validation AP is kept
    (validation then no longer gives an unbiased estimate); otherwise the last
    epoch is returned and ``val_ids`` is only used for logging.
    """
    seed_everything(seed)
    cfg = get_config()
    vc = cfg.video_classifier
    device = resolve_device(vc.device)
    train = ClipDataset(train_ids, vc.clip_length, stride, augment=True,
                        hard_negative_weight=hard_negative_weight, input_mode=input_mode)
    val = ClipDataset(val_ids, vc.clip_length, 2, augment=False, input_mode=input_mode) if val_ids else None
    print(f"{log_prefix}train clips {len(train)} (pos {train.labels.sum()})"
          + (f", val clips {len(val)} (pos {val.labels.sum()})" if val else ""))
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val, batch_size=32) if val else None

    model_config = {"backbone": backbone, "hidden_size": 128}
    model = CnnLstmClassifier(pretrained=True, **model_config).to(device)
    pos = max(1, int(train.labels.sum()))
    pos_weight = torch.tensor((len(train) - pos) / pos, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=device.startswith("cuda"))

    best_ap, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for x, y, w in loader:
            x, y, w = x.to(device), y.to(device), w.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device.startswith("cuda")):
                loss = (loss_fn(model(x).float(), y) * w).sum() / w.sum()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        sched.step()
        entry = {"epoch": epoch, "train_loss": total / len(train)}
        if val_loader is not None:
            logits, labels = predict(model, val_loader, device)
            m = metrics(1 / (1 + np.exp(-logits)), labels)
            entry.update({f"val_{k}": v for k, v in m.items()})
        history.append(entry)
        print(f"{log_prefix}epoch {epoch}: loss {entry['train_loss']:.4f} "
              f"val AP {entry.get('val_average_precision', float('nan')):.3f} ({time.perf_counter() - t0:.0f}s)")
        ap = entry.get("val_average_precision", 0.0)
        if not select_best_epoch or ap > best_ap:
            best_ap = ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    return best_state, model_config, history


def load_model(state: dict, model_config: dict, device: str) -> CnnLstmClassifier:
    model = CnnLstmClassifier(pretrained=False, **model_config)
    model.load_state_dict(state)
    return model.eval().to(device)


def save_checkpoint(path, state: dict, model_config: dict, temperature: float, version: str,
                    input_mode: str = "full") -> None:
    cfg = get_config()
    vc = cfg.video_classifier
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": state,
            "model_config": model_config,
            "clip_length": vc.clip_length,
            "image_size": vc.image_size,
            "sample_fps": vc.sample_fps,
            "temperature": temperature,
            "version": version,
            "input_mode": input_mode,
            "crop": DEFAULT_CROP,
        },
        path,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--stride", type=int, default=2, help="Train clip stride in sampled frames")
    parser.add_argument("--backbone", default="mobilenet_v3_small")
    parser.add_argument("--hard-negative-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = get_config()
    vc = cfg.video_classifier
    device = resolve_device(vc.device)
    expected_len = round(vc.clip_seconds * cfg.sampling.target_fps)
    if expected_len != vc.clip_length:
        raise SystemExit(f"clip_length {vc.clip_length} != clip_seconds*target_fps {expected_len}")

    state, model_config, history = train_model(
        split_ids("train"), split_ids("validation"), epochs=args.epochs, select_best_epoch=True,
        batch_size=args.batch_size, lr=args.lr, stride=args.stride, backbone=args.backbone,
        hard_negative_weight=args.hard_negative_weight, seed=args.seed,
    )
    model = load_model(state, model_config, device)
    val_loader = DataLoader(ClipDataset(split_ids("validation"), vc.clip_length, 2, augment=False), batch_size=32)
    logits, labels = predict(model, val_loader, device)
    temperature = fit_temperature(logits, labels)
    val_metrics = metrics(1 / (1 + np.exp(-logits / temperature)), labels)
    print(f"temperature {temperature:.3f}; calibrated val {val_metrics}")

    version = f"cnn_lstm-{args.backbone}-{datetime.now(timezone.utc):%Y%m%d%H%M}"
    out = resolve_path(vc.checkpoint)
    save_checkpoint(out, state, model_config, temperature, version)
    report = {
        "version": version,
        "protocol": "train split; best epoch and temperature selected on validation split",
        "args": vars(args),
        "config_fingerprint": cfg.fingerprint(),
        "history": history,
        "validation_calibrated": val_metrics,
        "temperature": temperature,
    }
    metrics_path = resolve_path("artifacts/metrics/video_classifier_training.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2))
    print(f"saved {out} and {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

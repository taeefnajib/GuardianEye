"""Article figures for GuardianEye, generated from the project's real data.

Usage: .venv/Scripts/python docs/article/make_figures.py . [figure_name]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1])
OUT = ROOT / "docs/article/images"
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def title(ax, t, sub=None):
    ax.set_title(t, loc="left", fontsize=13, color=INK, fontweight="bold", pad=22 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=10, color=INK2, va="bottom")


# ---------------------------------------------------------------- 1. architecture
def architecture():
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")

    def box(x, y, w, h, head, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc="white", ec=color, lw=1.8))
        ax.text(x + w / 2, y + h - 0.28, head, ha="center", va="top", fontsize=10.5, color=INK, fontweight="bold")
        ax.text(x + w / 2, y + h - 0.65, body, ha="center", va="top", fontsize=8.8, color=INK2, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1.3, shrinkA=2, shrinkB=2))

    box(0.1, 1.9, 1.9, 1.5, "Video", "CCTV-style clip\nsampled at 16 fps\n(OpenCV)", INK2)
    box(2.5, 3.1, 2.4, 1.7, "Pose branch", "YOLO11n-pose + ByteTrack\n17 keypoints, smoothed\n→ skeleton GRU (3 s)", BLUE)
    box(2.5, 0.4, 2.4, 1.7, "Video branch", "Person-centred crop\n8 fps, 2 s clips\n→ MobileNetV3 + LSTM", ORANGE)
    box(5.5, 1.75, 2.0, 1.8, "Fusion", "Calibrated scores\n→ logistic meta-\nclassifier\n(hybrid score)", AQUA)
    box(8.0, 1.75, 2.0, 1.8, "Event engine", "IDLE → POSSIBLE →\nCANDIDATE → ALERTED\n→ COOLDOWN\n+ exercise guard", INK2)
    box(10.4, 1.75, 1.5, 1.8, "Dashboard", "Next.js\nwaveform,\nalert, review\n(SMS simulated)", INK2)
    arrow(2.0, 2.9, 2.5, 3.8); arrow(2.0, 2.4, 2.5, 1.3)
    arrow(4.9, 3.9, 5.5, 3.0); arrow(4.9, 1.25, 5.5, 2.3)
    arrow(7.5, 2.65, 8.0, 2.65); arrow(10.0, 2.65, 10.4, 2.65)
    ax.text(9.0, 1.45, "repetitive up-down motion\nholds alerts", ha="center", va="top", fontsize=8.3, color=INK2, style="italic")
    ax.text(6.0, 5.1, "FastAPI service streams per-frame results over a WebSocket, aligned to video playback time",
            ha="center", va="top", fontsize=9.5, color=INK2)
    fig.savefig(OUT / "architecture.png")
    plt.close(fig)


# ---------------------------------------------------------------- shared helpers
from ml.datasets.cache import load_cache
from services.inference.skeleton import smoothed_stream
manifest = pd.read_csv("data/manifests/videos.csv", dtype=str, keep_default_na=False).set_index("video_id")


def series(vid, joints):
    c = load_cache(vid)
    w, h = float(c["frame_width"]), float(c["frame_height"])
    ts = np.array([float(t) for t in c["timestamps"]])
    kps = smoothed_stream([k * np.array([w, h]) for k in c["keypoints"]], list(ts))
    y = np.array([np.nanmean(k[joints, 1]) if np.isfinite(k[joints, 1]).any() else np.nan for k in kps])
    b = c["bboxes"]
    H = np.nanmax((b[:, 3] - b[:, 1]) * h)
    return ts, y / H


# ---------------------------------------------------------------- 2. repetition signal
def repetition():
    from services.inference.repetition import count_reversals
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, vid, name, color in [(axes[0], "gmdcsa-s4-adl-06", "Push-ups (non-fall)", ORANGE),
                                 (axes[1], "gmdcsa-s4-fall-06", "Fall", BLUE)]:
        ts, y = series(vid, [5, 6])
        y = pd.Series(y).interpolate(limit=4).values
        y = y - np.nanmin(y)
        ax.plot(ts, y, color=color, lw=2)
        n = count_reversals(y, 0.06)
        ax.set_xlabel("Video time (s)")
        ax.text(0.02, 0.95, f"{n} direction reversals", transform=ax.transAxes, va="top", fontsize=10.5, color=INK)
        ax.set_title(name, loc="left", fontsize=11.5, color=INK)
        if vid.endswith("fall-06") and manifest.loc[vid, "annotated_fall_start_seconds"]:
            t0 = float(manifest.loc[vid, "annotated_fall_start_seconds"])
            ax.axvline(t0, color=INK2, lw=1, ls="--")
            ax.text(t0 + 0.08, 0.05, "annotated\nfall start", transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2)
    axes[0].set_ylabel("Shoulder drop from start (body heights)")
    fig.suptitle("Exercise repeats; a fall happens once", x=0.06, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.09)
    fig.text(0.06, 1.0, "Smoothed shoulder position from YOLO pose keypoints (GMDCSA-24, held-out subject 4)",
             fontsize=10, color=INK2)
    fig.savefig(OUT / "repetition-signal.png")
    plt.close(fig)


# ---------------------------------------------------------------- 3. descent speed
def descent():
    rows = []
    for vid, r in manifest[manifest.dataset_name == "GMDCSA-24"].iterrows():
        kind = "Fall" if r.activity_label == "Fall" else ("Lying down on a bed" if r.activity_class == "Lie down on bed" else None)
        if kind is None:
            continue
        ts, y = series(vid, [11, 12])
        v = pd.Series(np.diff(y) / np.diff(ts)).rolling(4, min_periods=3).mean()
        if v.notna().any():
            rows.append((kind, float(v.max())))
    d = pd.DataFrame(rows, columns=["kind", "speed"])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    rng = np.random.default_rng(3)
    for i, (kind, color) in enumerate([("Lying down on a bed", ORANGE), ("Fall", BLUE)]):
        s = d[d.kind == kind].speed.values
        ax.scatter(s, i + rng.uniform(-0.17, 0.17, len(s)), s=34, color=color, alpha=0.85,
                   edgecolor="white", linewidth=1)
        ax.text(-0.04, i, f"{kind}\n(n={len(s)})", ha="right", va="center", fontsize=10.5, color=INK,
                transform=ax.get_yaxis_transform())
    ax.set_yticks([]); ax.set_ylim(-0.6, 1.6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Peak downward hip speed (body heights per second)")
    title(ax, "Deliberate lying is slow, but so are some falls",
          "GMDCSA-24 clips; each dot is one clip. Overlap below ~0.4 is why speed alone is not a safe rule")
    fig.savefig(OUT / "descent-speed.png")
    plt.close(fig)


# ---------------------------------------------------------------- 4. threshold trade-off (with exercise guard)
def tradeoff():
    from services.inference.config import get_config, resolve_path, resolve_device
    from services.inference.pose_branch import PoseScorerFactory
    from services.inference.video_branch import TemporalVideoClassifier
    from services.inference.fusion import ScoreFusion
    from ml.evaluation.replay import branch_scores, fuse_and_detect, repetition_hold
    cfg = get_config(); dev = resolve_device("auto")
    f = PoseScorerFactory(resolve_path(cfg.pose.sequence_model_path), None, dev)
    clf = TemporalVideoClassifier(resolve_path(cfg.video_classifier.checkpoint), dev, cfg.video_classifier.stride_frames)
    fu = ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight, resolve_path(cfg.fusion.meta_model_path))
    ids = pd.read_csv("data/splits/test.csv").video_id.tolist()
    cache = {v: branch_scores(v, f.create(), clf, cfg.pose.window_seconds) for v in ids}
    holds = {v: repetition_hold(v, cfg.repetition)[1] for v in ids}
    fall = {v: manifest.loc[v, "activity_label"] == "Fall" for v in ids}
    thr = np.round(np.arange(0.5, 0.951, 0.01), 2)
    rec, far = [], []
    for t in thr:
        ev = cfg.events.model_copy(update={"candidate_threshold": float(t), "possible_threshold": float(max(0.05, t - 0.1))})
        res = {v: bool(fuse_and_detect(v, *cache[v][:4], fu, ev, cache[v][4], holds[v]).alerts) for v in ids}
        nf = [v for v in ids if fall[v]]; nn = [v for v in ids if not fall[v]]
        rec.append(100 * sum(res[v] for v in nf) / len(nf)); far.append(100 * sum(res[v] for v in nn) / len(nn))
    pd.DataFrame({"threshold": thr, "falls_caught_pct": rec, "nonfalls_alerted_pct": far}).to_csv(
        OUT / "threshold-tradeoff.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(thr, rec, color=BLUE, lw=2)
    ax.plot(thr, far, color=ORANGE, lw=2)
    ax.text(thr[0], rec[0] + 3, "Falls caught", color=INK, fontsize=10.5)
    ax.text(thr[0], far[0] + 3, "Non-falls that alerted", color=INK, fontsize=10.5)
    ax.axvline(cfg.events.candidate_threshold, color=INK2, lw=1, ls="--")
    ax.text(cfg.events.candidate_threshold + 0.004, 50, "default 0.80\n(tuned on\nvalidation folds)", fontsize=9, color=INK2)
    ax.set_ylim(0, 105); ax.set_xlabel("Alert threshold (hybrid score)"); ax.set_ylabel("% of test clips")
    title(ax, "Every threshold trades missed falls for false alarms",
          f"Held-out test clips ({sum(fall.values())} falls, {len(ids) - sum(fall.values())} non-falls), deployed model with exercise guard")
    fig.savefig(OUT / "threshold-tradeoff.png")
    plt.close(fig)


if __name__ == "__main__":
    (globals()[sys.argv[2]]() if len(sys.argv) > 2 else (architecture(), repetition(), descent(), tradeoff()))
    print("done")

"""Subject-wise cross-validation for calibration, fusion and alert thresholds.

Why: the original validation split had 20 videos (10 non-falls), too few to
fit a fusion model or tune alert thresholds reliably. This script:

1. Splits the non-test subjects into K folds (2 subjects per fold).
2. For each fold trains the pose classifier and the CNN-LSTM on the other
   folds (fixed epochs, so the held-out fold is never used for selection) and
   scores the held-out videos -> out-of-fold (OOF) branch scores.
3. On the pooled OOF scores (every non-test video, each scored by models that
   never saw that subject):
   - fits pose sigmoid calibration and video temperature,
   - fits fusion variants (logistic; logistic + interaction),
   - tunes event thresholds *separately for every configuration*
     (pose-only, video-only, weighted, meta, meta+interaction) for a fair
     comparison, and selects the deployed hybrid configuration.
4. Trains final models on all non-test subjects with the same recipe and
   writes checkpoints, fusion JSON and thresholds into the runtime config.

The test split is never touched; evaluate it afterwards with
``python -m ml.evaluation.evaluate --split test``.

Usage:
    python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.evaluation.evaluate import event_metrics
from ml.evaluation.replay import branch_scores, fuse_and_detect
from ml.models.calibrated import SigmoidCalibrated, logit
from ml.training.train_pose_classifier import window_dataset
from ml.training.train_skeleton import save_skeleton_checkpoint, train_skeleton
from ml.training.train_video_classifier import (
    HARD_NEGATIVE_CLASSES, fit_temperature, save_checkpoint, train_model,
)
from services.inference.config import DEFAULT_CONFIG_PATH, get_config, resolve_device, resolve_path
from services.inference.features import WINDOW_FEATURE_NAMES
from services.inference.fusion import ScoreFusion
from services.inference.pose_branch import LearnedPoseScorer, SequenceModel, SequencePoseScorer
from services.inference.video_branch import TemporalVideoClassifier

CV_DIR = resolve_path("artifacts/checkpoints/cv")
CANDIDATE = [0.4, 0.5, 0.6, 0.7, 0.8]
PERSISTENCE = [0.25, 0.5, 0.75, 1.0]


def pose_model(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
        class_weight="balanced", random_state=seed,
    )


def make_folds(manifest: pd.DataFrame, k: int, seed: int) -> list[list[str]]:
    """K folds of CV groups: CAUCAFall subjects (shuffled, seeded) plus, for
    datasets without subject IDs, their pre-assigned blocks (``cv_group``,
    e.g. URFD-B0..B3 -> fold 0..3)."""
    dev = manifest[manifest["split"] != "test"]
    subjects = sorted(dev.loc[dev["cv_group"] == "", "subject_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(subjects)
    folds = [sorted(subjects[i::k]) for i in range(k)]
    for block in sorted(dev.loc[dev["cv_group"] != "", "cv_group"].unique()):
        folds[int(block.rsplit("B", 1)[1]) % k].append(block)
    return folds


def frame_auc(labels: np.ndarray, scores: np.ndarray) -> dict:
    ok = ~np.isnan(scores)
    y, s = labels[ok], scores[ok]
    if not (0 < y.sum() < len(y)):
        return {}
    return {"roc_auc": float(roc_auc_score(y, s)), "average_precision": float(average_precision_score(y, s)),
            "coverage": float(ok.mean())}


def sweep(name: str, fusion: ScoreFusion, oof: dict, manifest: pd.DataFrame, events_cfg) -> tuple[dict, pd.DataFrame]:
    rows = []
    for cand, pers in itertools.product(CANDIDATE, PERSISTENCE):
        ev = events_cfg.model_copy(update={
            "candidate_threshold": cand, "possible_threshold": round(cand - 0.1, 3), "persistence_seconds": pers,
        })
        res = [fuse_and_detect(v, o["ts"], o["labels"], o["pose"], o["video"], fusion, ev, o["duration"])
               for v, o in oof.items()]
        m = event_metrics(res, manifest)
        hard_fp = sum(p["false_positives"] for p in m["per_video"]
                      if manifest.set_index("video_id").loc[p["video_id"], "activity_class"]
                      in HARD_NEGATIVE_CLASSES)
        rows.append({"config": name, "candidate": cand, "possible": round(cand - 0.1, 3), "persistence": pers,
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "fp": m["false_positive_alerts"], "hard_negative_fp": hard_fp,
                     "latency": m["latency_seconds_median"] if m["latency_seconds_median"] is not None else 99.0})
    df = pd.DataFrame(rows).sort_values(["f1", "fp", "latency"], ascending=[False, True, True])
    return df.iloc[0].to_dict(), df


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--hard-negative-weight", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pose-model", choices=["sequence", "hgb"], default="sequence",
                        help="sequence = skeleton GRU; hgb = gradient boosting on window features")
    parser.add_argument("--video-input", choices=["person_crop", "full"], default="person_crop")
    parser.add_argument("--skeleton-epochs", type=int, default=30)
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Restrict development data to these dataset_name values (default: all)")
    parser.add_argument("--no-write", action="store_true", help="Do not update runtime checkpoints/config")
    parser.add_argument("--tag", default="", help="Suffix for metric file names (experiments)")
    args = parser.parse_args()

    cfg = get_config()
    device = resolve_device(cfg.video_classifier.device)
    manifest = pd.read_csv(resolve_path(cfg.paths.video_catalogue), dtype=str, keep_default_na=False)
    # Development data = CAUCAFall train+validation subjects. Test subjects and
    # external datasets (split "external") never enter this script.
    manifest = manifest[manifest["split"].isin(["train", "validation", "test"])].copy()
    if args.datasets:
        manifest = manifest[manifest["dataset_name"].isin(args.datasets)].copy()
    if "cv_group" not in manifest:
        manifest["cv_group"] = ""
    manifest["group"] = manifest["cv_group"].where(manifest["cv_group"] != "", manifest["subject_id"])
    folds = make_folds(manifest, args.folds, args.seed)
    print("folds:", folds)
    CV_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 1-2. out-of-fold branch scores --------------------------------------------
    oof: dict[str, dict] = {}
    for k, held in enumerate(folds):
        held_ids = manifest.loc[(manifest["split"] != "test") & manifest["group"].isin(held), "video_id"].tolist()
        train_ids = manifest.loc[(manifest["split"] != "test") & ~manifest["group"].isin(held),
                                 "video_id"].tolist()
        print(f"\n== fold {k}: held-out {held} ({len(held_ids)} videos), train {len(train_ids)} videos")

        if args.pose_model == "hgb":
            x, y, _ = window_dataset(train_ids, cfg.pose.window_seconds)
            pose_path = CV_DIR / f"pose_fold{k}.joblib"
            joblib.dump({"model": pose_model(args.seed).fit(x, y), "feature_names": list(WINDOW_FEATURE_NAMES),
                         "version": f"cv-fold{k}"}, pose_path)
            scorer = LearnedPoseScorer(pose_path)
        else:
            pose_path = CV_DIR / f"skeleton_fold{k}.pt"
            sk_state = train_skeleton(train_ids, epochs=args.skeleton_epochs,
                                      hard_negative_weight=args.hard_negative_weight, device=device,
                                      seed=args.seed, log_prefix=f"[fold {k}] ")
            save_skeleton_checkpoint(pose_path, sk_state, 1.0, f"cv-fold{k}")
            scorer = SequencePoseScorer(SequenceModel(pose_path, device))

        state, model_config, _ = train_model(
            train_ids, None, epochs=args.epochs, select_best_epoch=False,
            hard_negative_weight=args.hard_negative_weight, input_mode=args.video_input,
            seed=args.seed, log_prefix=f"[fold {k}] ",
        )
        video_path = CV_DIR / f"video_fold{k}.pt"
        save_checkpoint(video_path, state, model_config, 1.0, f"cv-fold{k}", args.video_input)

        clf = TemporalVideoClassifier(video_path, device, cfg.video_classifier.stride_frames)
        for vid in held_ids:
            ts, labels, pose, video, duration = branch_scores(vid, scorer, clf, cfg.pose.window_seconds)
            oof[vid] = {"ts": ts, "labels": labels, "pose_raw": pose, "video_raw": video, "duration": duration}

    # ---- 3a. calibration on pooled OOF scores ----------------------------------
    labels = np.concatenate([o["labels"] for o in oof.values()])
    pose_raw = np.concatenate([o["pose_raw"] for o in oof.values()])
    video_raw = np.concatenate([o["video_raw"] for o in oof.values()])
    okp = ~np.isnan(pose_raw)
    if args.pose_model == "hgb":
        platt = LogisticRegression(C=1e6).fit(logit(pose_raw[okp]).reshape(-1, 1), labels[okp])
        pose_a, pose_b = float(platt.coef_[0, 0]), float(platt.intercept_[0])
    else:  # temperature scaling (stored in the GRU checkpoint): a = 1/T, b = 0
        pose_a, pose_b = 1.0 / fit_temperature(logit(pose_raw[okp]), labels[okp]), 0.0
    okv = ~np.isnan(video_raw)
    temperature = fit_temperature(logit(video_raw[okv]), labels[okv])
    print(f"\npose calibration a={pose_a:.3f} b={pose_b:.3f}; video temperature {temperature:.3f}")

    def cal_pose(p: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-(pose_a * logit(p) + pose_b)))

    def cal_video(v: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-logit(v) / temperature))

    for o in oof.values():
        o["pose"] = np.where(np.isnan(o["pose_raw"]), np.nan, cal_pose(o["pose_raw"]))
        o["video"] = np.where(np.isnan(o["video_raw"]), np.nan, cal_video(o["video_raw"]))

    # ---- 3b. fusion variants ----------------------------------------------------
    pose_c = np.concatenate([o["pose"] for o in oof.values()])
    video_c = np.concatenate([o["video"] for o in oof.values()])
    both = ~np.isnan(pose_c) & ~np.isnan(video_c)
    p, v, yb = pose_c[both], video_c[both], labels[both]
    lr2 = LogisticRegression().fit(np.column_stack([p, v]), yb)
    lr3 = LogisticRegression().fit(np.column_stack([p, v, p * v]), yb)
    metas = {
        "hybrid_meta": {"intercept": float(lr2.intercept_[0]), "coef_pose": float(lr2.coef_[0, 0]),
                        "coef_video": float(lr2.coef_[0, 1])},
        "hybrid_meta_interaction": {"intercept": float(lr3.intercept_[0]), "coef_pose": float(lr3.coef_[0, 0]),
                                    "coef_video": float(lr3.coef_[0, 1]),
                                    "coef_interaction": float(lr3.coef_[0, 2])},
    }
    fusions: dict[str, ScoreFusion] = {
        "pose_only": ScoreFusion(1.0, 0.0),
        "video_only": ScoreFusion(0.0, 1.0),
        "hybrid_weighted": ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight),
    }
    for name, meta in metas.items():
        path = CV_DIR / f"{name}.json"
        path.write_text(json.dumps(meta))
        fusions[name] = ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight, path)
        print(name, json.dumps(meta))

    # ---- 3c. per-configuration threshold tuning on OOF --------------------------
    best: dict[str, dict] = {}
    sweeps = []
    for name, fusion in fusions.items():
        best[name], df = sweep(name, fusion, oof, manifest, cfg.events)
        sweeps.append(df)
        b = best[name]
        print(f"{name:>24}: cand {b['candidate']} pers {b['persistence']} | P {b['precision']:.2f} "
              f"R {b['recall']:.2f} F1 {b['f1']:.2f} FP {b['fp']} (hard-neg FP {b['hard_negative_fp']}) "
              f"latency {b['latency']:.2f}")
        ev = cfg.events.model_copy(update={"candidate_threshold": b["candidate"], "possible_threshold": b["possible"],
                                           "persistence_seconds": b["persistence"]})
        datasets = manifest.set_index("video_id")["dataset_name"]
        b["by_dataset"] = {}
        for ds in sorted({datasets[v] for v in oof}):
            res = [fuse_and_detect(v, o["ts"], o["labels"], o["pose"], o["video"], fusion, ev, o["duration"])
                   for v, o in oof.items() if datasets[v] == ds]
            dm = event_metrics(res, manifest)
            b["by_dataset"][ds] = {k: dm[k] for k in ("precision", "recall", "f1", "false_positive_alerts")}
            print(f"{'':>26}{ds:>10} ({len(res)}): P {dm['precision']:.2f} R {dm['recall']:.2f} "
                  f"F1 {dm['f1']:.2f} FP {dm['false_positive_alerts']}")
    sfx = f"_{args.tag}" if args.tag else ""
    pd.concat(sweeps).to_csv(resolve_path(f"artifacts/metrics/cv_threshold_sweep{sfx}.csv"), index=False)
    hybrids = {k: b for k, b in best.items() if k.startswith("hybrid")}
    deployed = sorted(hybrids, key=lambda k: (-hybrids[k]["f1"], hybrids[k]["fp"], hybrids[k]["latency"]))[0]
    print(f"\ndeployed hybrid configuration: {deployed}")

    oof_frame = {
        "pose": frame_auc(labels, pose_c),
        "video": frame_auc(labels, video_c),
    }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pose_model": args.pose_model,
        "video_input": args.video_input,
        "protocol": f"{args.folds}-fold subject-wise CV over non-test subjects; fixed {args.epochs} epochs; "
                    f"hard-negative weight {args.hard_negative_weight}; calibration, fusion and thresholds "
                    "fitted on pooled out-of-fold scores",
        "folds": folds,
        "oof_videos": len(oof),
        "pose_calibration": {"a": pose_a, "b": pose_b},
        "video_temperature": temperature,
        "fusion_models": metas,
        "oof_frame_metrics": oof_frame,
        "best_per_config": best,
        "deployed": deployed,
        "args": vars(args),
    }
    tag = "" if (args.pose_model, args.video_input) == ("sequence", "person_crop") else \
        f"_{args.pose_model}_{args.video_input}"
    out = resolve_path(f"artifacts/metrics/cross_validation{tag}{sfx}.json")
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"wrote {out}")
    resolve_path(f"artifacts/metrics/cv_thresholds{sfx}.json").write_text(json.dumps(best, indent=2, default=float))
    if args.no_write:
        return 0

    # ---- 4. final models on all non-test subjects -------------------------------
    all_ids = manifest.loc[manifest["split"] != "test", "video_id"].tolist()
    print(f"\n== final models on {len(all_ids)} videos")
    stamp = f"{datetime.now(timezone.utc):%Y%m%d%H%M}"
    seq_path = resolve_path(cfg.pose.sequence_model_path)
    if args.pose_model == "hgb":
        x, y, _ = window_dataset(all_ids, cfg.pose.window_seconds)
        final_pose = SigmoidCalibrated(pose_model(args.seed).fit(x, y), pose_a, pose_b)
        joblib.dump({"model": final_pose, "feature_names": list(WINDOW_FEATURE_NAMES),
                     "version": f"pose_hgb-cv-{stamp}"}, resolve_path(cfg.pose.classifier_path))
        seq_path.unlink(missing_ok=True)   # the runtime prefers the sequence model if present
    else:
        sk_state = train_skeleton(all_ids, epochs=args.skeleton_epochs, hard_negative_weight=args.hard_negative_weight,
                                  device=device, seed=args.seed, log_prefix="[final] ")
        save_skeleton_checkpoint(seq_path, sk_state, 1.0 / pose_a, f"skeleton_gru-cv-{stamp}")
    state, model_config, history = train_model(
        all_ids, None, epochs=args.epochs, select_best_epoch=False,
        hard_negative_weight=args.hard_negative_weight, input_mode=args.video_input,
        seed=args.seed, log_prefix="[final] ",
    )
    save_checkpoint(resolve_path(cfg.video_classifier.checkpoint), state, model_config, temperature,
                    f"cnn_lstm-{args.video_input}-cv-{stamp}", args.video_input)

    meta_path = resolve_path(cfg.fusion.meta_model_path)
    if deployed in metas:
        meta_path.write_text(json.dumps({**metas[deployed], "fitted_on": "pooled out-of-fold scores",
                                         "variant": deployed}, indent=2))
    else:  # weighted fusion won: remove the meta model so ScoreFusion uses weights
        meta_path.unlink(missing_ok=True)
    b = best[deployed]
    text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
    for key, value in (("possible_threshold", b["possible"]), ("candidate_threshold", b["candidate"]),
                       ("persistence_seconds", b["persistence"])):
        text = re.sub(rf"(\n  {key}: )[0-9.]+", rf"\g<1>{value:g}", text)
    DEFAULT_CONFIG_PATH.write_text(text, encoding="utf-8")
    Path(resolve_path("artifacts/metrics/cv_thresholds.json")).write_text(json.dumps(best, indent=2, default=float))
    print(f"updated checkpoints, {meta_path.name} and {DEFAULT_CONFIG_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

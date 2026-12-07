"""Evaluate pose-only, video-only and hybrid detection on a held-out split.

Event-level protocol (per video):
* Fall video: detected (TP) if an alert fires within
  [annotated_start - PRE_TOLERANCE, annotated_end + POST_TOLERANCE];
  latency = first matching alert - annotated_start. Other alerts are FPs.
* Non-fall video: every alert is a false positive.

Also reports frame-level ROC-AUC / average precision of each score stream,
confusion matrix (video level), false positives per video-hour, bootstrap
95% CIs over videos, and throughput from the feature cache.

Usage:
    python -m ml.evaluation.evaluate --split test
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ml.evaluation.replay import ReplayResult, branch_scores, fuse_and_detect, repetition_hold
from services.inference.config import get_config, resolve_device, resolve_path
from services.inference.fusion import ScoreFusion
from services.inference.pose_branch import HeuristicPoseScorer, PoseScorerFactory
from services.inference.video_branch import TemporalVideoClassifier, VideoClassifierUnavailable

PRE_TOLERANCE = 1.0
POST_TOLERANCE = 3.0


def event_metrics(results: list[ReplayResult], manifest: pd.DataFrame) -> dict:
    rows = manifest.set_index("video_id")
    tp = fn = fp = 0
    fall_videos_detected = nonfall_videos_alerted = n_fall = n_nonfall = 0
    latencies, fp_hours = [], 0.0
    per_video = []
    for r in results:
        row = rows.loc[r.video_id]
        is_fall = row["activity_label"] == "Fall"
        fp_hours += r.duration / 3600
        matched = False
        video_fp = 0
        if is_fall:
            n_fall += 1
            start = float(row["annotated_fall_start_seconds"])
            end = float(row["annotated_fall_end_seconds"])
            for a in r.alerts:
                if not matched and start - PRE_TOLERANCE <= a <= end + POST_TOLERANCE:
                    matched = True
                    latencies.append(a - start)
                else:
                    video_fp += 1
            tp += matched
            fn += not matched
            fall_videos_detected += matched
        else:
            n_nonfall += 1
            video_fp = len(r.alerts)
            nonfall_videos_alerted += video_fp > 0
        fp += video_fp
        per_video.append({"video_id": r.video_id, "label": row["activity_label"], "alerts": r.alerts,
                          "detected": matched if is_fall else None, "false_positives": video_fp})
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "false_negatives": fn,
        "false_positive_alerts": fp,
        "confusion_matrix_videos": {
            "fall_detected": fall_videos_detected,
            "fall_missed": n_fall - fall_videos_detected,
            "nonfall_alerted": nonfall_videos_alerted,
            "nonfall_clear": n_nonfall - nonfall_videos_alerted,
        },
        "false_positives_per_video_hour": fp / fp_hours if fp_hours else None,
        "video_hours": fp_hours,
        "latency_seconds_mean": float(np.mean(latencies)) if latencies else None,
        "latency_seconds_median": float(np.median(latencies)) if latencies else None,
        "per_video": per_video,
    }


def bootstrap_ci(results: list[ReplayResult], manifest: pd.DataFrame, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    stats = {"precision": [], "recall": [], "f1": []}
    for _ in range(n):
        sample = [results[i] for i in rng.integers(0, len(results), len(results))]
        m = event_metrics(sample, manifest)
        for k in stats:
            stats[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}


def frame_metrics(results: list[ReplayResult], key: str) -> dict:
    scores = np.concatenate([getattr(r, key) for r in results])
    labels = np.concatenate([r.labels for r in results])
    ok = ~np.isnan(scores)
    out = {"coverage": float(ok.mean()) if len(ok) else 0.0}
    y, s = labels[ok], scores[ok]
    if len(y) and 0 < y.sum() < len(y):
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["average_precision"] = float(average_precision_score(y, s))
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    cfg = get_config()
    manifest = pd.read_csv(resolve_path(cfg.paths.video_catalogue), dtype=str, keep_default_na=False)
    ids = pd.read_csv(resolve_path(f"data/splits/{args.split}.csv"))["video_id"].tolist()

    factory = PoseScorerFactory(
        resolve_path(cfg.pose.sequence_model_path) if cfg.pose.sequence_model_path else None,
        resolve_path(cfg.pose.classifier_path) if cfg.pose.classifier_path else None,
        resolve_device(cfg.pose.device),
    )
    scorer = factory.create()
    try:
        clf = TemporalVideoClassifier(resolve_path(cfg.video_classifier.checkpoint),
                                      resolve_device(cfg.video_classifier.device), cfg.video_classifier.stride_frames)
    except VideoClassifierUnavailable:
        clf = None

    # Branch scores once per video; each configuration only re-runs fusion + events.
    cached = {vid: branch_scores(vid, scorer, clf, cfg.pose.window_seconds) for vid in ids}
    heuristic = HeuristicPoseScorer()
    heuristic_cached = {vid: branch_scores(vid, heuristic, None, cfg.pose.window_seconds) for vid in ids}

    meta_path = resolve_path(cfg.fusion.meta_model_path) if cfg.fusion.meta_model_path else None
    configs: dict[str, tuple[ScoreFusion, dict]] = {
        "pose_only_heuristic": (ScoreFusion(1.0, 0.0), heuristic_cached),
        f"pose_only_{scorer.kind}": (ScoreFusion(1.0, 0.0), cached),
    }
    if clf is not None:
        configs["video_only"] = (ScoreFusion(0.0, 1.0), cached)
        configs["hybrid_weighted"] = (ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight), cached)
        if meta_path and meta_path.exists():
            configs["hybrid_meta"] = (ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight, meta_path), cached)

    # Per-configuration thresholds tuned on out-of-fold scores (cross_validate.py),
    # so baselines are not judged at thresholds tuned for the deployed hybrid.
    cv_path = resolve_path("artifacts/metrics/cv_thresholds.json")
    cv_best = json.loads(cv_path.read_text()) if cv_path.exists() else {}
    cv_key = {"pose_only_learned": "pose_only", "pose_only_sequence": "pose_only", "video_only": "video_only", "hybrid_weighted": "hybrid_weighted"}

    def events_for(name: str):
        b = cv_best.get(cv_key.get(name, ""))
        if not b:
            return cfg.events  # deployed thresholds (hybrid_meta, heuristic, or no CV run)
        return cfg.events.model_copy(update={"candidate_threshold": b["candidate"],
                                             "possible_threshold": b["possible"],
                                             "persistence_seconds": b["persistence"]})

    report: dict = {
        "split": args.split,
        "videos": len(ids),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_fingerprint": cfg.fingerprint(),
        "events_config": cfg.events.model_dump(),
        "pose_scorer": scorer.kind,
        "pose_model_version": factory.version,
        "video_classifier": clf.version if clf else None,
        "tolerance_seconds": {"pre": PRE_TOLERANCE, "post": POST_TOLERANCE},
        "results": {},
    }
    # Exercise guard, applied as in the live pipeline (configs/guardianeye.yaml: repetition)
    holds = {vid: repetition_hold(vid, cfg.repetition)[1] if cfg.repetition.enabled else None for vid in ids}
    report["repetition_config"] = cfg.repetition.model_dump()
    for name, (fusion, source) in configs.items():
        events = events_for(name)
        results = [fuse_and_detect(vid, *source[vid][:4], fusion, events, source[vid][4], holds[vid]) for vid in ids]
        em = event_metrics(results, manifest)
        report["results"][name] = {
            "thresholds": {"candidate": events.candidate_threshold, "possible": events.possible_threshold,
                           "persistence_seconds": events.persistence_seconds},
            "event": em,
            "event_ci95": bootstrap_ci(results, manifest, args.bootstrap) if args.bootstrap else None,
            "frame_hybrid": frame_metrics(results, "hybrid"),
            "frame_pose": frame_metrics(results, "pose"),
            "frame_video": frame_metrics(results, "video"),
        }
        print(f"{name:>22}: P {em['precision']:.2f} R {em['recall']:.2f} F1 {em['f1']:.2f} "
              f"FP {em['false_positive_alerts']} latency {em['latency_seconds_median']}")
        datasets = manifest.set_index("video_id").loc[ids, "dataset_name"]
        if datasets.nunique() > 1:
            report["results"][name]["by_dataset"] = {}
            for ds in sorted(datasets.unique()):
                sub = [r for r in results if datasets[r.video_id] == ds]
                dm = event_metrics(sub, manifest)
                report["results"][name]["by_dataset"][ds] = {
                    "event": dm,
                    "event_ci95": bootstrap_ci(sub, manifest, args.bootstrap) if args.bootstrap else None,
                    "frame_hybrid": frame_metrics(sub, "hybrid"),
                }
                print(f"{'':>24}{ds:>10} ({len(sub)}): P {dm['precision']:.2f} R {dm['recall']:.2f} "
                      f"F1 {dm['f1']:.2f} FP {dm['false_positive_alerts']}")

    out = resolve_path(f"artifacts/metrics/evaluation_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

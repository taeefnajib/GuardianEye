"""Grid-search event-engine thresholds on the VALIDATION split only.

Branch scores are computed once; each grid point re-runs fusion + the event
engine. Selection: highest event F1, ties broken by fewer false-positive
alerts, then lower median latency. The chosen values are printed (and
optionally written to configs/guardianeye.yaml with --write); the test split
must only be evaluated after the choice is fixed.

Usage:
    python -m ml.evaluation.tune_thresholds [--write]
"""

from __future__ import annotations

import argparse
import itertools
import json
import re

import pandas as pd

from ml.evaluation.evaluate import event_metrics
from ml.evaluation.replay import branch_scores, fuse_and_detect
from services.inference.config import DEFAULT_CONFIG_PATH, get_config, resolve_device, resolve_path
from services.inference.fusion import ScoreFusion
from services.inference.pose_branch import PoseScorerFactory
from services.inference.video_branch import TemporalVideoClassifier

CANDIDATE = [0.4, 0.5, 0.6, 0.7]
POSSIBLE_GAP = [0.1]           # possible = candidate - gap
PERSISTENCE = [0.25, 0.5, 0.75, 1.0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Write the selection into configs/guardianeye.yaml")
    args = parser.parse_args()

    cfg = get_config()
    manifest = pd.read_csv(resolve_path(cfg.paths.video_catalogue), dtype=str, keep_default_na=False)
    ids = pd.read_csv(resolve_path("data/splits/validation.csv"))["video_id"].tolist()
    factory = PoseScorerFactory(
        resolve_path(cfg.pose.sequence_model_path) if cfg.pose.sequence_model_path else None,
        resolve_path(cfg.pose.classifier_path) if cfg.pose.classifier_path else None,
        resolve_device(cfg.pose.device),
    )
    scorer = factory.create()
    clf = TemporalVideoClassifier(resolve_path(cfg.video_classifier.checkpoint),
                                  resolve_device(cfg.video_classifier.device), cfg.video_classifier.stride_frames)
    cached = {vid: branch_scores(vid, scorer, clf, cfg.pose.window_seconds) for vid in ids}
    meta = resolve_path(cfg.fusion.meta_model_path) if cfg.fusion.meta_model_path else None
    fusion = ScoreFusion(cfg.fusion.pose_weight, cfg.fusion.video_weight, meta)

    rows = []
    for cand, gap, pers in itertools.product(CANDIDATE, POSSIBLE_GAP, PERSISTENCE):
        events = cfg.events.model_copy(update={
            "candidate_threshold": cand, "possible_threshold": round(cand - gap, 3), "persistence_seconds": pers,
        })
        results = [fuse_and_detect(v, *cached[v][:4], fusion, events, cached[v][4]) for v in ids]
        m = event_metrics(results, manifest)
        rows.append({"candidate": cand, "possible": round(cand - gap, 3), "persistence": pers,
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "fp": m["false_positive_alerts"], "latency": m["latency_seconds_median"] or 99})
    df = pd.DataFrame(rows).sort_values(["f1", "fp", "latency"], ascending=[False, True, True])
    print(df.head(10).to_string(index=False))
    best = df.iloc[0].to_dict()
    print("selected:", json.dumps(best))
    out = resolve_path("artifacts/metrics/threshold_sweep_validation.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    if args.write:
        text = DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")
        for key, value in (("possible_threshold", best["possible"]), ("candidate_threshold", best["candidate"]),
                           ("persistence_seconds", best["persistence"])):
            text = re.sub(rf"(\n  {key}: )[0-9.]+", rf"\g<1>{value:g}", text)
        DEFAULT_CONFIG_PATH.write_text(text, encoding="utf-8")
        print(f"updated {DEFAULT_CONFIG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

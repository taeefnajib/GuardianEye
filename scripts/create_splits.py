"""Create subject-wise train/validation/test splits from the manifest.

All recordings of a subject land in the same split, so no person appears in
both training and evaluation data (prevents identity/appearance leakage).
The assignment is deterministic for a given seed and written to
data/splits/{train,validation,test}.csv and back into the manifest's
``split`` column.

Usage:
    python scripts/create_splits.py --val-subjects 2 --test-subjects 2 --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.inference.config import get_config, resolve_path  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-subjects", type=int, default=2)
    parser.add_argument("--test-subjects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    cfg = get_config()
    manifest_path = resolve_path(cfg.paths.video_catalogue)
    df = pd.read_csv(manifest_path, dtype=str, keep_default_na=False)
    # Group key: dataset + subject, so subjects from different datasets never merge.
    df["_group"] = df["dataset_name"] + "/" + df["subject_id"]
    if (df["subject_id"] == "Unknown").any():
        # Without subject IDs fall back to recording-level groups.
        unknown = df["subject_id"] == "Unknown"
        df.loc[unknown, "_group"] = df.loc[unknown, "dataset_name"] + "/rec/" + df.loc[unknown, "recording_id"]

    groups = sorted(df["_group"].unique())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(groups)
    n_test, n_val = args.test_subjects, args.val_subjects
    if n_test + n_val >= len(groups):
        raise SystemExit(f"Only {len(groups)} groups; cannot hold out {n_test + n_val}")
    test, val = set(groups[:n_test]), set(groups[n_test : n_test + n_val])
    df["split"] = df["_group"].map(lambda g: "test" if g in test else "validation" if g in val else "train")

    out_dir = resolve_path("data/splits")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        part = df[df["split"] == split]
        part[["video_id", "dataset_name", "subject_id", "activity_label"]].to_csv(out_dir / f"{split}.csv", index=False)
        counts = part["activity_label"].value_counts().to_dict()
        print(f"{split:>10}: {len(part):3d} videos, groups {sorted(part['_group'].unique())}, labels {counts}")
    df.drop(columns="_group").to_csv(manifest_path, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

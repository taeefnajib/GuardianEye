# Model evaluation

All numbers below come from `artifacts/metrics/*.json`, produced by the
commands in the README. They are measured on **CAUCAFall only** (staged falls,
one camera setup, 10 subjects). They do **not** establish real-world
aged-care performance.

## Setup

| Item | Value |
| --- | --- |
| Data | CAUCAFall v4, 100 videos (50 fall / 50 non-fall), 720×480 @ 20 fps |
| Splits | Subject-wise, seed 7: **train** S03 S04 S05 S06 S07 S10 (60 videos) · **validation** S02 S08 (20) · **test** S01 S09 (20) |
| Sampling | 8 fps; YOLO11n-pose + ByteTrack on an RTX 3060: **14.8 ms/frame** (7,976 frames) |
| Pose branch | HistGradientBoosting on 9 window features (1.5 s window), sigmoid-calibrated on validation |
| Video branch | MobileNetV3-small + LSTM(128), 16 frames / 2 s clips at 112 px, 12 epochs, best epoch by validation AP, temperature 2.05 fitted on validation |
| Fusion | Logistic meta-classifier on validation branch scores: `σ(−4.38 + 4.58·pose + 3.91·video)` |
| Event engine | Thresholds tuned on **validation only** by grid search (best F1, then fewer FPs): possible 0.6, candidate 0.7, persistence 0.75 s, release 0.75 s, cooldown 8 s |
| Ground truth | CAUCAFall per-frame labels. *Note:* "fall" frames run from fall onset to the end of each clip (they include lying on the floor) |

**Event protocol.** A fall video counts as detected if an alert fires within
[annotated start − 1 s, annotated end + 3 s]. Latency = alert time − annotated
start. Every other alert is a false positive.

## Held-out test split (S01, S09 — 10 falls, 10 non-falls)

| Configuration | Precision | Recall | F1 (95% bootstrap CI) | FP alerts | Median latency |
| --- | --- | --- | --- | --- | --- |
| Pose only — heuristic | 1.00 | 0.20 | 0.33 (0.00–0.67) | 0 | 3.50 s |
| Pose only — learned | 1.00 | 0.50 | 0.67 (0.33–0.91) | 0 | 1.95 s |
| Video classifier only | 0.83 | **1.00** | **0.91** (0.74–1.00) | 2 | 1.80 s |
| Hybrid — weighted | 0.82 | 0.90 | 0.86 (0.63–1.00) | 2 | 1.90 s |
| Hybrid — meta (deployed) | 0.82 | 0.90 | 0.86 (0.63–1.00) | 2 | **1.65 s** |

Video-level confusion matrix, deployed hybrid: falls detected 9 / missed 1;
non-falls clear 8 / alerted 2. The test split holds 0.054 video-hours, so
the false-positive rate (≈ 38 per video-hour) rests on just 2 alerts and
should not be extrapolated.

**Frame-level ranking quality (test, frames where the score exists):**

| Score stream | ROC-AUC | Average precision | Coverage |
| --- | --- | --- | --- |
| Pose (learned) | 0.977 | 0.935 | 84% of frames (needs a detected person) |
| Video classifier | 0.910 | 0.807 | 80% (needs 2 s of history) |
| Hybrid (meta) | **0.971** | 0.927 | union of both |

**Errors (deployed hybrid):**
- Missed: `caucafall-s09-fall-forward`. Falls toward or away from the camera
  foreshorten the torso, which weakens the angle and aspect-ratio features.
  Both validation misses were also forward falls.
- False positives: `caucafall-s01-kneel` (4.5 s) and
  `caucafall-s09-pick-up-object` (6.5 s). Both are rapid descents toward the
  floor that look like the start of a fall.

## Interpretation (honest reading)

- **The test split is too small to rank hybrid against video-only.** They
  differ by a single video, and the confidence intervals overlap almost
  entirely. On frame-level ranking the hybrid score is clearly better than
  video alone (AP 0.93 vs 0.81).
- **Pose-only looks weak at event level but strong at frame level.** The
  event thresholds were tuned for the hybrid score; pose scores rarely stay
  above 0.7 for 0.75 s. The pose-only event rows are therefore *not* a
  tuned-for-purpose baseline. Tuning thresholds separately per configuration
  on validation would make the comparison fairer.
- **Validation and test disagree on which configuration wins.** On
  validation (with the final thresholds), hybrid-meta and learned pose-only
  tie at F1 0.89 (P 1.00, R 0.80, 0 FPs; hybrid latency 1.0 s vs 1.3 s), and
  video-only scores 0.86 with 2 false alarms. Note that validation also chose
  the thresholds, so it is optimistic. With 10 falls per split, these
  differences are within noise.
- **Threshold trade-off.** On validation, a recall-oriented setting
  (candidate 0.5, persistence 0.25 s) caught 10/10 falls with 3 false alarms,
  versus 8/10 with 0 false alarms for the chosen setting. For a real care
  setting, recall would usually be prioritised; the choice should be revisited
  with more data.

## Known limitations / next steps

1. **Single dataset, no cross-dataset test.** Add an external test set
   (e.g. the upstream sources of the Kaggle "Fall Video Dataset" once their
   licences are verified) before claiming generalisation.
2. Small splits → wide CIs. Use subject-wise cross-validation (10 folds of one
   subject) for more stable estimates.
3. Label definition: fall labels include post-fall lying, so frame metrics
   reward recognising "person on floor", not only the fall motion.
4. Video classifier overfits after ~5 epochs; augmentations and a frozen-
   backbone variant are worth comparing. A skeleton-based ST-GCN is a natural
   later experiment.
5. Per-configuration threshold tuning and repeated training seeds for
   variability estimates.

## Reproduce

```bash
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python -m ml.training.train_pose_classifier
.venv/Scripts/python -m ml.training.train_video_classifier --epochs 12
.venv/Scripts/python -m ml.training.fit_fusion
.venv/Scripts/python -m ml.evaluation.tune_thresholds --write   # validation only
.venv/Scripts/python -m ml.evaluation.evaluate --split test
```

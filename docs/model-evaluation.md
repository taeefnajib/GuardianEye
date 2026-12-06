# Model evaluation

All numbers come from `artifacts/metrics/*.json`. They are measured on
**CAUCAFall only** (staged falls, one camera setup, 10 subjects). They do
**not** establish real-world aged-care performance.

## Current protocol (v2: subject-wise cross-validation)

| Item | Value |
| --- | --- |
| Data | CAUCAFall v4, 100 videos (50 fall / 50 non-fall), 720×480 @ 20 fps |
| Held-out test | Subjects **S01, S09** (20 videos). Not used for any training, calibration, fusion or threshold choice |
| Development data | The other 8 subjects (80 videos) in 4 subject-wise folds: [S02 S06] [S07 S08] [S03 S10] [S04 S05] |
| Pose branch | YOLO11n-pose + ByteTrack at 8 fps (14.8 ms/frame on an RTX 3060) → 9 window features → HistGradientBoosting |
| Video branch | MobileNetV3-small + LSTM(128), 16-frame / 2 s clips at 112 px, **fixed 6 epochs** (no epoch selection on held-out data), hard non-falls (kneel, pick up object, sit down) weighted ×2 in the loss |
| Out-of-fold (OOF) scoring | Each development video is scored by models trained on the other 3 folds |
| Calibration | Pose: Platt scaling (a 0.49, b −0.62); video: temperature 1.81. Both fitted on pooled OOF scores |
| Fusion | Logistic meta-classifier on OOF scores: `σ(−4.32 + 4.00·pose + 5.85·video)`. A variant with a pose×video interaction term performed the same and was not chosen |
| Thresholds | Tuned on OOF events **separately for every configuration** (selection: best F1, then fewer FPs, then lower latency). Deployed hybrid: possible 0.7, candidate 0.8, persistence 0.5 s, release 0.75 s, cooldown 8 s |
| Final models | Retrained on all 80 development videos with the same recipe; OOF calibration applied |

Command: `python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2`

**Event protocol.** A fall video is detected if an alert fires within
[annotated start − 1 s, annotated end + 3 s]. Latency = alert time − annotated
start. Every other alert is a false positive. CAUCAFall's "fall" frames run
from fall onset to the end of the clip (they include lying on the floor).

### Out-of-fold results (80 development videos: 40 falls, 40 non-falls)

| Configuration | Precision | Recall | F1 | FP alerts (of which on kneel / pick up / sit) | Median latency |
| --- | --- | --- | --- | --- | --- |
| Pose only (learned) | 0.85 | 0.88 | 0.86 | 6 (5) | 0.95 s |
| Video only | 0.92 | 0.90 | 0.91 | 3 (2) | 1.73 s |
| Hybrid weighted | 0.92 | 0.90 | 0.91 | 3 (2) | 1.25 s |
| **Hybrid meta (deployed)** | 0.90 | 0.93 | 0.91 | 4 (3) | 1.35 s |

OOF frame-level ROC-AUC / AP: pose 0.932 / 0.891, video 0.965 / 0.960.

### Held-out test (S01, S09: 10 falls, 10 non-falls)

| Configuration | Precision | Recall | F1 (95% bootstrap CI) | FP alerts | Median latency |
| --- | --- | --- | --- | --- | --- |
| Pose only (heuristic) | 1.00 | 0.10 | 0.18 (0.00–0.46) | 0 | 5.15 s |
| Pose only (learned) | 0.70 | 0.70 | 0.70 (0.42–0.90) | 3 | 0.70 s |
| Video only | 0.83 | 1.00 | 0.91 (0.74–1.00) | 2 | 1.78 s |
| Hybrid weighted | 0.83 | 1.00 | 0.91 (0.74–1.00) | 2 | 1.23 s |
| **Hybrid meta (deployed)** | 0.83 | **1.00** | **0.91** (0.74–1.00) | 2 | 1.45 s |

Deployed confusion matrix (videos): falls detected 10 / missed 0; non-falls
clear 8 / alerted 2. Frame-level hybrid ROC-AUC 0.953, AP 0.868 (video alone:
0.911 / 0.802).

**Caveat:** the two remaining false alarms were reported while using the app
(both are test clips). They prompted the v2 retrain, but no test video was
used for fitting or selection, and thresholds were not adjusted after seeing
test results.

### Remaining false alarms: diagnosis

| Clip | Alert | What the branches say |
| --- | --- | --- |
| `caucafall-s01-kneel` | 3.9 s | Video classifier 0.94–0.97 for ~7 s (confidently wrong). YOLO loses the kneeling person behind furniture for stretches, so only video evidence exists then. When pose is present it disagrees (torso 4–19° from vertical, pose 0.17–0.34), but the fusion weights video more heavily (5.85 vs 4.00) because video is the more reliable branch on OOF data |
| `caucafall-s09-pick-up-object` | 5.9 s | Video 0.87–0.97 *and* pose partly agrees (torso bent 66–94°, pose up to 0.86). From this viewpoint, bending to the floor resembles the early part of a fall |

Neither is fixable by threshold tuning without losing falls. Earlier
experiments (see history) showed that discounting single-branch evidence and
requiring a "lying" end posture both cost real falls: forward falls and
falls from sitting often never look horizontal in 2D. Likely fixes are
modelling changes:

1. **Person-centred video input:** crop the clip around the tracked bounding
   box so the classifier sees the body at higher resolution instead of a
   112 px whole frame.
2. **Skeleton sequence model** (GRU / ST-GCN on keypoint sequences) instead
   of summary window features.
3. **More, and more varied, non-fall data** (an external dataset), plus
   cross-dataset evaluation.

## History

**v1 (superseded):** trained on 6 subjects, with calibration, fusion and
thresholds fitted on a 20-video validation split (S02, S08). Test: hybrid
P 0.82, R 0.90, F1 0.86, 2 FPs (the same kneel and pick-up clips), missed
`s09-fall-forward`. v2 improved recall (0.90 → 1.00) and latency, but not
these false alarms.

**Tried and rejected:**
- Single-branch discount (×0.7–0.8 on frames with only one branch). It did
  not remove the kneel alert at 0.8; at 0.7 it did, but test recall dropped
  from 0.9 to 0.5.
- "Lying posture" confirmation. Several real falls never show a horizontal
  torso or a wide box, while pick-up-object does.

## Limitations

- Single dataset, staged falls, one camera layout, 10 subjects.
- The test set is small: 10 falls and 2 false-alarm events, so confidence
  intervals are wide. The false-positive rate per hour is not meaningful at
  this size.
- Fall labels include post-fall lying, so frame metrics also reward
  recognising "person on the floor".
- Thresholds are not clinically validated; every alert needs human review.

## Reproduce

```bash
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2
.venv/Scripts/python -m ml.evaluation.evaluate --split test
```

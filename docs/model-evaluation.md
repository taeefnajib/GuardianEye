# Model evaluation

All numbers come from `artifacts/metrics/*.json`. They are measured on
**CAUCAFall** and **URFD** (staged falls, one camera setup, 10 subjects). They do
**not** establish real-world aged-care performance.

## Current deployed model (v5: sharper motion + three datasets)

**Why:** the deployed model alerted when someone deliberately lay down on a
bed (e.g. URFD daily activity 10). Two changes:

1. **Sharper motion.** Pose at 16 fps (was 8; the video classifier still
   takes 8 fps, decimated by the same rule in training and live). A causal
   One-Euro filter on keypoints (smooths jitter, keeps fast motion).
   Explicit hip and shoulder velocity inputs. A 3 s skeleton window
   (sit, pause, recline), scored from 1 s with left padding. Pose costs
   14–17 ms per frame on an RTX 3060, so analysis is still faster than real
   time. A unit test checks that live and training sequences are identical.
2. **A third dataset: GMDCSA-24** (CC BY 4.0, 4 subjects, 159 clips),
   which has labelled deliberate lying on a bed. "Lie down on bed" is a
   hard-negative class. Subject 4 is the held-out test.

Development = 253 videos (CAUCAFall 80, GMDCSA-24 123, URFD 50) in 4
grouped folds; the deployed fusion is logistic meta (candidate 0.8, possible
0.7, persistence 0.25 s).

**Ablation, CAUCAFall only (experiment A, out-of-fold):** hybrid F1 0.96 with
2 FPs (baseline 0.96 with 1) and median latency 1.00 s (baseline 1.25 s).
Sharper motion alone is neutral on CAUCAFall, which has no deliberate
lying to learn from.

### Out-of-fold (v5, deployed configuration)

| Dataset | Hybrid meta P / R / F1 | FP alerts |
| --- | --- | --- |
| CAUCAFall (80) | 1.00 / 0.93 / 0.96 | 0 |
| GMDCSA-24 (123) | 0.83 / 0.87 / 0.85 | 11 |
| URFD (50) | 0.78 / 0.90 / 0.84 | 5 |

### Held-out tests (v5)

| Test set | Falls detected | Non-falls alerted | F1 |
| --- | --- | --- | --- |
| CAUCAFall S01/S09 | 10 / 10 | **0 / 10** | 1.00 |
| GMDCSA-24 Subject 4 | 16 / 16 | 5 / 20 | 0.86 |
| URFD fall-21–30 / adl-31–40 | 7 / 10 | 7 / 10 | 0.58 |
| **Combined** | 33 / 36 | 12 / 40 | **0.81** |

Previously deployed baseline on the same CAUCAFall and URFD tests:
CAUCAFall 10/10 falls with 0 FP; URFD 2/10 falls with 8 FP. It was never
evaluated on GMDCSA-24, and comparing it now is not straightforward: it was
built for 8 fps input, and the cache is now 16 fps.

**Deployment rule (fixed before results):** a new model replaces the baseline
only if the CAUCAFall test stays at 10/10 falls with 0 false alarms; among
those that pass, the best combined F1 wins. v5 passes.

**Remaining false alarms (GMDCSA-24 Subject 4):**
- 2 of 4 lying-on-bed clips: adl-10, lying down with the lights off, and
  adl-15. adl-16 and adl-08 are quiet.
- 3 push-up exercise clips (adl-05–07, three views). Exercising on the floor
  looks like a fall to both branches.

All 4 pick-up clips and sitting on the floor are quiet. URFD false alarms are
still adl-31–37 (deliberate floor activity in the URFD fall room).

**Live check (API, v5):** URFD adl-10 peak 0.16 (baseline alerted; note that
this clip is in v5's training pool). `s01-kneel` peaks at 0.66, under the 0.8
threshold but closer than the baseline's 0.28. Pick-up 0.15, sit-down 0.42.
Falls alert at 3.7–4.4 s.

### Exercise guard (repetitive-motion hold)

`services/inference/repetition.py`, configured under `repetition:` in
`configs/guardianeye.yaml`. It counts shoulder-height direction reversals
of at least 0.06 body heights (smoothed keypoints, running-max body height)
within the last 3.5 s. With 3 or more, the event engine holds a fall
candidate instead of alerting. A hold delays an alert; it never cancels one.
When the repetition ages out of the window and the score is still high, the
alert fires at once.

How the parameters were chosen: from development data only (GMDCSA-24
exercise clips from subjects 1-3, and the 3 s before onset of every
annotated fall, where at least 3 reversals occur in 1 of 158 falls).
GMDCSA-24 subject 4 clip 06 was the false alarm that motivated the guard,
so the subject 4 result is no longer fully independent.

Effect, using the same models and thresholds, with vs without the guard:

| | Falls alerted | Non-falls alerted | Falls delayed |
| --- | --- | --- | --- |
| Test (76 clips) | 33/36 → 33/36 | 12/40 → 11/40 (`gmdcsa-s4-adl-06` removed) | none |
| Development (253 clips, in-sample models) | 120/122 → 120/122 | 0/131 → 0/131 | 5 falls, by 0.1–2.7 s |

The deployed `hybrid_meta` test result with the guard: combined F1 0.83
(previously 0.81) and 11 false positives. GMDCSA-24: 16/16 falls, 4 false
positives (previously 5). CAUCAFall and URFD are unchanged.

Push-up clips `s4-adl-05` and `s4-adl-07` still alert. The model scores high
on the first descent to the floor, before three reversals have accumulated.
Catching them would need a lower count, which would be tuned on test data
and would delay more falls, so it was not changed. The guard only covers
*repetitive* exercise: slow stretches or holds show no reversals.

### Alert threshold setting (dashboard → Settings)

The alert threshold and persistence can be changed from the dashboard. The
defaults are the CV-tuned values (0.8, 0.25 s). Trade-off on all held-out
test clips (36 falls, 40 non-falls), with persistence 0.25 s:

| Threshold | Falls caught | Non-falls alerted | `s01-kneel` | GMDCSA `s4-adl-10` (bed) | URFD adl-33/34/35 |
| --- | --- | --- | --- | --- | --- |
| 0.60 | 35/36 | 14/40 | alerts | alerts | 3 alert |
| 0.70 | 34/36 | 12/40 | quiet | alerts | 3 alert |
| **0.80 (default)** | 33/36 | 12/40 | quiet | alerts | 3 alert |
| 0.85 | 32/36 | 11/40 | quiet | alerts | 3 alert |
| 0.88 | 28/36 | 7/40 | quiet | alerts | 1 alerts |
| 0.90 | 24/36 | 5/40 | quiet | alerts | quiet |
| 0.92 | 14/36 | 0/40 | quiet | quiet | quiet |

The remaining false alarms score as high as real falls (about 0.90–0.92 vs
0.93), so a threshold high enough to silence them misses a third or more of
real falls. (This table was computed on the test clips, so it describes the
trade-off; it was not used to choose the default.)

**Restore the baseline:** `git checkout baseline-caucafall-only`, copy the
weights back from `artifacts/checkpoints/backup-baseline-caucafall-only/`,
and set `sampling.target_fps: 8` (included in the backed-up config).

## Joint training on CAUCAFall + URFD (v4, not deployed)

Same models and recipe as v3, now trained on **both datasets**:

| Data | Development (CV) | Held-out test |
| --- | --- | --- |
| CAUCAFall | 8 subjects, 80 videos, same 4 subject folds as v2/v3 | S01, S09 (20 videos) |
| URFD | fall-01–20 + adl-01–30 (50 clips) in 4 contiguous blocks `URFD-B0..B3`, one per fold | fall-21–30 + adl-31–40 (20 clips) |

URFD publishes no subject IDs, so it is split **by sequence number in
contiguous blocks**. The same person may appear on both sides of the split.
Calibration, fusion and thresholds are fitted on the pooled out-of-fold
scores of both datasets (130 videos). Deployed: logistic fusion with
interaction term, candidate 0.8, possible 0.7, persistence 0.25 s.

### Out-of-fold (130 development videos)

| Configuration | CAUCAFall (80) F1 / FP | URFD (50) F1 / FP |
| --- | --- | --- |
| Pose only (skeleton GRU) | 0.88 / 7 | 0.71 / 2 |
| Video only (person crop) | 0.94 / 4 | 0.85 / 3 |
| Hybrid weighted | 0.94 / 3 | 0.82 / 3 |
| **Hybrid meta + interaction (deployed)** | **0.95 / 2** | **0.82 / 3** |

v3 (CAUCAFall-only) had CAUCAFall OOF F1 0.96 with 1 FP, so adding URFD costs
a little on CAUCAFall.

### Held-out tests

| Model | CAUCAFall test (10 falls / 10 non-falls) | URFD test (10 falls / 10 non-falls) | Combined (20 / 20) |
| --- | --- | --- | --- |
| v3: CAUCAFall-only hybrid | 10/10 falls, **0 FP**, F1 1.00 | 2/10 falls, 8 FP, F1 0.20 | F1 0.60 |
| **v4: joint hybrid (deployed)** | 10/10 falls, 1 FP (`s01-kneel`), F1 0.95 (CI 0.82–1.00) | **5/10 falls, 7 FP**, F1 0.45 (CI 0.13–0.67) | **F1 0.70** |

v4 single-branch, CAUCAFall / URFD test F1: skeleton GRU 0.84 / 0.14; video
0.95 / 0.45.

**Findings**

1. **Joint training helps on the new domain, but the URFD test set is still
   poor.** Out-of-fold URFD F1 is 0.82, but held-out URFD is 0.45, because the
   held-out block is much harder than the rest:
2. **URFD has a scene confound.** Every URFD fall is recorded in one office.
   The daily-activity clips come from several rooms: adl-01–11 a living
   room, 12–23 a dark room, 24–29 the office (crouching), 30 and 36–40 a
   bedroom, 31–35 the office with deliberate crawling and lying on the floor.
   The held-out ADLs (31–40) are therefore deliberate floor activity *in the
   fall room* plus a bedroom seen only once in training (adl-30). Six of the
   seven URFD false alarms are adl-31–37. A model can partly "solve" the
   training part of URFD by learning "office = fall", and this test exposes
   that.
3. **The `s01-kneel` false alarm returned** (peak hybrid 0.95; v3: 0.28). Its
   onset looks like the URFD floor-crawling clips, which are labelled
   non-fall, but URFD falls in the same office are labelled fall, so the
   video branch learned a less specific "getting low" signal.

**v4b: URFD low-posture hard negatives.** The 16 URFD daily-activity clips
whose dataset labels contain lying or falling-pose frames (6 of them in the
training pool) were added to the hard-negative class (weight ×2). No
improvement: OOF hybrid CAUCAFall F1 0.94 / URFD 0.82; test CAUCAFall 10/10
falls with 1 FP (`s01-kneel` still alerts), URFD 5/10 falls with 7 FP.

### Baseline (deployed until v5): CAUCAFall-only (v3 recipe)

The `s01-kneel` false alarm was reported twice in the demo, so the app ran
the CAUCAFall-only recipe until v5:
`cross_validate --epochs 6 --hard-negative-weight 2 --datasets CAUCAFall`.
Retraining reproduced v3's out-of-fold results exactly (hybrid weighted,
F1 0.96, 1 FP). Held-out:

| | CAUCAFall test | URFD test (20 clips) |
| --- | --- | --- |
| **Deployed (CAUCAFall-only)** | 10/10 falls, **0 FP**, F1 1.00 | 2/10 falls, 8 FP, F1 0.20 |
| v4 joint (not deployed) | 10/10 falls, 1 FP (kneel), F1 0.95 | 5/10 falls, 7 FP, F1 0.45 |

This choice favours the CAUCAFall demo clips over generalisation. Neither
model is usable on URFD's rooms. In the live app: `s01-kneel` peaks at 0.28,
`s09-pick-up-object` 0.24, `s01-sit-down` 0.36 (threshold 0.7); the subject-1
backward fall and subject-9 forward fall alert at 4.4 s and 3.9 s.

Next steps: a dataset whose falls and non-falls share rooms (or
scene-balanced sampling); more scenes overall; model the "deliberately
lowering to the floor" non-fall class explicitly.

## v3: skeleton sequences + person crops + external test (CAUCAFall-only training)

Same subject-wise cross-validation as v2 (4 folds of the 8 non-test
CAUCAFall subjects, test subjects S01/S09 untouched). Three modelling changes:

| Change | v2 | v3 |
| --- | --- | --- |
| Pose branch | 9 summary features per 1.5 s window → HistGradientBoosting | **Skeleton GRU** over 16 frames (2 s) of normalised keypoints: hip-centred, scaled by the window's upright body height, with confidences, a visibility flag, box aspect and relative box height (`services/inference/skeleton.py`). Temperature-calibrated (T = 2.69) |
| Video input | Whole frame resized to 112 px | **Person-centred crop**: a square of 1.6 × the tracked box, smoothed over time, and kept when the person is briefly lost (`CropTracker`), resized to 112 px. Temperature 2.08 |
| Second dataset | none | **URFD** (70 clips, 320×240, another room, camera and set of people) as an **external test only**. No URFD clip is used for training or tuning |

The training and live paths share the same encoding and crop code, and the
crop mode is stored in the checkpoint. Command:
`python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2`
(defaults: `--pose-model sequence --video-input person_crop`).

### Out-of-fold results (80 development videos)

| Configuration | v2 F1 (FPs) | **v3 P / R / F1** | v3 FP alerts (of which on kneel / pick up / sit) | Median latency |
| --- | --- | --- | --- | --- |
| Pose only | 0.86 (6) | 0.90 / 0.88 / 0.89 | 4 (2) | 1.45 s |
| Video only | 0.91 (3) | 0.87 / 0.97 / 0.92 | 6 (5) | 1.10 s |
| **Hybrid weighted (deployed)** | 0.91 (3) | **0.97 / 0.95 / 0.96** | **1 (1)** | 1.25 s |
| Hybrid meta / meta + interaction | 0.91 (4) | 0.97 / 0.95 / 0.96 | 1 (1) | 1.27 s |

OOF frame-level ROC-AUC / AP: skeleton GRU 0.974 / 0.958 (v2 pose 0.932 / 0.891);
person-crop video 0.967 / 0.959 (v2 0.965 / 0.960).

On their own, the crops do not make the video branch better at ranking
frames. What changes is that the two branches are now **both strong and make
different mistakes**: the logistic fusion weights them almost equally
(pose 3.90, video 4.16; v2: 4.00 vs 5.85). Combining them removes most false
alarms. Weighted fusion tied the meta models and alerted slightly sooner, so
it was deployed: 0.45 · pose + 0.55 · video, candidate 0.7, possible 0.6,
persistence 0.5 s.

### Held-out CAUCAFall test (S01, S09: 10 falls, 10 non-falls)

| Configuration | Precision | Recall | F1 (95% bootstrap CI) | FP alerts | Median latency |
| --- | --- | --- | --- | --- | --- |
| Pose only (heuristic) | 1.00 | 0.20 | 0.33 (0.00–0.67) | 0 | 3.25 s |
| Pose only (skeleton GRU) | 1.00 | 0.70 | 0.82 (0.55–1.00) | 0 | 1.45 s |
| Video only (person crop) | 1.00 | 1.00 | 1.00 | 0 | 1.23 s |
| **Hybrid weighted (deployed)** | **1.00** | **1.00** | **1.00** | **0** | 1.40 s |

The two false alarms reported in the app are gone. Peak hybrid score:
`s01-kneel` 0.28 (v2: 0.98), `s09-pick-up-object` 0.24 (v2: 0.99). The live API
gives the same result. Frame-level hybrid ROC-AUC 0.971, AP 0.914.

**Read this with care:** 20 test videos is very small, and a perfect score
here is not evidence that the system is perfect. The test set is also no
longer fully independent, because the v2 → v3 changes were motivated by two
test clips (no test video was used for fitting, selection or thresholds). The
external test below is the more honest estimate of generalisation.

### External test: URFD (cross-dataset; 30 falls, 40 daily activities)

| Configuration | Precision | Recall | F1 (95% CI) | FP alerts | Non-fall clips alerted |
| --- | --- | --- | --- | --- | --- |
| Pose only (heuristic) | 0.83 | 0.17 | 0.28 (0.07–0.47) | 1 | 1 / 40 |
| Pose only (skeleton GRU) | 0.82 | 0.30 | 0.44 (0.23–0.62) | 2 | 2 / 40 (both intentional lying down) |
| Video only (person crop) | 0.35 | 0.67 | 0.46 (0.32–0.58) | 37 | 34 / 40 |
| **Hybrid weighted (deployed)** | 0.46 | 0.53 | **0.49** (0.34–0.64) | 19 | 19 / 40 |

**The system does not generalise to a new camera and room.** Thresholds,
calibration and models are all CAUCAFall-only. Diagnosis:

- **Person detection transfers**: YOLO finds the person in 77–82% of URFD
  frames (CAUCAFall 86%).
- **The video classifier does not**: frame ROC-AUC drops from 0.97 to 0.73. It
  scores ordinary URFD activity as fall-like, presumably because it learned
  CAUCAFall's room, lighting and image statistics as well as body motion.
- **The skeleton GRU transfers better** (ROC-AUC 0.84, only 2 false alarms,
  both clips where the person deliberately lies on the floor), but it is too
  conservative at the CAUCAFall-tuned threshold and catches only 30% of falls.

Deploying a model like this in a new room would need data from that room, or
from many varied rooms, for training and calibration. Next experiments: train
on CAUCAFall + URFD with URFD held out by sequence (no subject IDs are
published), rely more on the pose branch out-of-domain, and add a third
dataset so one stays fully external.

## History

**v2:** HGB pose features, whole-frame video, CV-fitted logistic fusion.
CAUCAFall test: P 0.83, R 1.00, F1 0.91, 2 FPs (`s01-kneel`,
`s09-pick-up-object`). The video branch was confidently wrong on both clips,
and the pose branch was too weak to override it.

**v1:** trained on 6 subjects, with calibration, fusion and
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

- Trained on a single dataset (staged falls, one camera layout, 10 subjects); the cross-dataset results above show poor transfer.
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

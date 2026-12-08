<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.png">
    <img alt="GuardianEye" src="docs/assets/logo-light.png" width="440">
  </picture>
</p>

<p align="center">
  <b>Intelligent fall detection. Faster awareness. Safer care.</b><br>
  A computer-vision prototype for aged care. It watches a CCTV-style video, combines YOLO pose estimation with a
  temporal video classifier, and raises a <i>potential fall</i> alert for staff review within seconds.
</p>

<p align="center">
  <a href="#quick-start"><img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white"></a>
  <a href="#quick-start"><img alt="Next.js 16" src="https://img.shields.io/badge/next.js-16-000000?logo=nextdotjs&logoColor=white"></a>
  <a href="https://fastapi.tiangolo.com"><img alt="FastAPI" src="https://img.shields.io/badge/backend-FastAPI-009688?logo=fastapi&logoColor=white"></a>
  <a href="https://pytorch.org"><img alt="PyTorch" src="https://img.shields.io/badge/models-PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://docs.ultralytics.com/tasks/pose/"><img alt="YOLO11 pose" src="https://img.shields.io/badge/pose-YOLO11n--pose-111F68"></a>
  <a href="#results"><img alt="Held-out test: 33/36 falls caught" src="https://img.shields.io/badge/held--out%20test-33%2F36%20falls%20caught-2dd4bf"></a>
  <a href="docs/privacy-and-safety.md"><img alt="Prototype, not a medical device" src="https://img.shields.io/badge/prototype-not%20a%20medical%20device-f5b041"></a>
  <a href="docs/deployment.md"><img alt="Static showcase on Vercel" src="https://img.shields.io/badge/showcase-Vercel%20ready-000000?logo=vercel&logoColor=white"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#features">Features</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#results">Results</a> ·
  <a href="docs/article/building-guardianeye.md">Build story</a>
</p>

<p align="center">
  <img alt="A person walks, falls backwards and the detection signal rises until GuardianEye raises a potential-fall alert awaiting staff review" src="docs/assets/demo.gif" width="100%">
</p>

> [!IMPORTANT]
> GuardianEye is a decision-support prototype built on staged public datasets. It is **not** a medical device, does
> not diagnose injury, is not clinically validated, and does not replace staff observation or emergency procedures.
> Every alert means *a human should check*. See [privacy and safety](docs/privacy-and-safety.md).

---

## Features

- **Hybrid fall detection.** Two models look at the same video in different ways. A **skeleton GRU** reads 3 s of
  YOLO11 pose keypoints, and a **MobileNetV3 + LSTM** reads 2 s person-centred clips. A calibrated logistic
  meta-classifier fuses their scores.
- **One alert per event.** A temporal state machine (`IDLE → POSSIBLE_EVENT → FALL_CANDIDATE → ALERTED →
  COOLDOWN`) requires the evidence to persist, raises a single incident and then cools down.
- **Exercise guard.** Repetitive up-and-down motion such as push-ups *holds* an alert instead of raising it. A hold
  only delays: if the repetition stops and the score is still high, the alert fires.
- **Analysis in sync with playback.** Results stream over a WebSocket and are revealed exactly when the video reaches
  them, so an alert never appears before the fall.
- **Explainable incidents.** Each alert shows its timestamp, pose, video and hybrid scores, and a plain-language
  evidence summary. Staff can acknowledge it or mark it as a false positive.
- **Detection signal.** A live waveform of the hybrid score that rises at a likely fall. It is labelled as an AI
  detection signal, never as an ECG or a vital sign.
- **Adjustable alert threshold.** A settings panel shows the trade-off between missed falls and false alarms, with
  the cross-validated default.
- **Honest evaluation.** Subject-wise cross-validation with out-of-fold calibration, held-out test subjects,
  results per dataset, and an unseen-room test. All are documented, including what doesn't work yet.
- **Simulated notifications only.** The UI says *SMS simulated* and nothing is ever sent.
- **Two ways to run.** Live inference locally on a GPU, or a static showcase for Vercel that replays outputs
  recorded from the real pipeline.

## Screenshots

<table>
  <tr>
    <td width="50%"><img alt="A potential fall alert with the pose skeleton, rising detection signal and incident card" src="docs/article/images/dashboard-fall-alert.jpg"><br><sub><b>Potential fall.</b> The skeleton, the rising detection signal and an incident card with the model evidence, awaiting staff review.</sub></td>
    <td width="50%"><img alt="A person kneeling: the detection signal moves but stays below the alert threshold" src="docs/article/images/dashboard-kneel-no-alert.jpg"><br><sub><b>Not a fall.</b> Kneeling used to raise a false alarm. Now the signal stays below the threshold.</sub></td>
  </tr>
  <tr>
    <td><img alt="The alert settings panel with the threshold slider and trade-off guidance" src="docs/assets/settings.jpg"><br><sub><b>Alert settings.</b> Choose the threshold and how long the score must hold. The panel explains the trade-off.</sub></td>
    <td><img alt="Shoulder height over time: push-ups repeat while a fall is a single drop" src="docs/article/images/repetition-signal.png"><br><sub><b>Exercise guard.</b> Push-ups repeat and a fall happens once. Counting reversals tells them apart.</sub></td>
  </tr>
  <tr>
    <td colspan="2"><img alt="Falls caught and false alarms at each alert threshold" src="docs/article/images/threshold-tradeoff.png"><br><sub><b>The trade-off.</b> Falls caught against false alarms at each threshold, on held-out test clips.</sub></td>
  </tr>
</table>

---

## Quick start

| Tool | Version | Purpose |
|------|---------|---------|
| **Python** | 3.11 | API, inference and training |
| **[uv](https://docs.astral.sh/uv/)** | Latest | Python environment and packages |
| **Node.js** | 20 or newer | Dashboard |
| **NVIDIA GPU** | Recommended | Faster-than-real-time inference (CPU works, more slowly) |
| **ffmpeg** | On `PATH` | Transcoding dataset videos |

```bash
# 1. Python environment (CUDA build of PyTorch; use the CPU build if you have no GPU)
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 2. Trained checkpoints (~12 MB, SHA-256 verified) + the 10 showcase clips
.venv/Scripts/python scripts/bootstrap.py

# 3. Run
.venv/Scripts/python -m uvicorn services.api.main:app --port 8000
cd apps/web && npm install && npm run dev      # http://localhost:3000
```

Open http://localhost:3000, pick a clip from the **Test video library** and press **Play & monitor**. You don't need
any dataset for this: the showcase clips are committed and the models come from the release.

### Trained checkpoints

Model weights are not committed to Git. They are published as assets of the
[`models-v1` GitHub Release](https://github.com/taeefnajib/GuardianEye/releases/tag/models-v1), and
[`configs/checkpoints.json`](configs/checkpoints.json) records the SHA-256 of each file. `scripts/bootstrap.py`
downloads them into `artifacts/checkpoints/` and rejects any file whose hash doesn't match. The pose weights
(`yolo11n-pose.pt`) come from Ultralytics' official release and are hash-checked the same way.

| File | Role |
|---|---|
| `video_cnn_lstm.pt` | Video branch: CNN-LSTM on person crops |
| `pose_skeleton_gru.pt` | Pose branch: skeleton-sequence GRU |
| `pose_classifier.joblib` | Pose branch fallback: window-feature classifier |
| `fusion_meta.json` | Logistic fusion of the two branches |
| `yolo11n-pose.pt` | Person detection and keypoints (Ultralytics) |

These are byte-identical to the checkpoints behind
[`artifacts/metrics/evaluation_test.json`](artifacts/metrics/evaluation_test.json). Re-running the held-out evaluation
with them reproduces that file exactly. They were written with torch 2.14.1, scikit-learn 1.9.1 and joblib 1.6.0;
bootstrap warns if your versions differ. Pin those versions if a checkpoint fails to load.

`python scripts/bootstrap.py --verify` checks local checkpoints without downloading anything. If a local file
differs (for example, you retrained), bootstrap keeps it as `<name>.local` instead of overwriting it.

The weights were trained partly on URFD (CC BY-NC-SA 4.0), so treat them as **non-commercial, share-alike** and keep
the dataset attribution below. If a checkpoint is missing, the app still runs and reports that branch as
**unavailable**. Nothing is faked.

### Retrain from the datasets

The manifests and subject-wise splits are committed, so retraining only needs the raw videos:

```bash
# Datasets from their original sources (~1.4 GB download), then browser-playable MP4s (needs ffmpeg)
.venv/Scripts/python scripts/bootstrap.py --datasets

# Feature cache → subject-wise CV → final models → held-out evaluation
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2
.venv/Scripts/python -m ml.evaluation.evaluate --split test

# Publish new checkpoints: update configs/checkpoints.json, then upload the files it lists
.venv/Scripts/python scripts/package_checkpoints.py --tag models-v2
```

<details>
<summary>Rebuilding the manifests and splits from scratch</summary>

```bash
.venv/Scripts/python scripts/fetch_caucafall.py --out data/raw/caucafall        # CAUCAFall, CC BY 4.0
.venv/Scripts/python scripts/build_manifest.py
.venv/Scripts/python scripts/create_splits.py --val-subjects 2 --test-subjects 2
.venv/Scripts/python scripts/prepare_demo_videos.py
.venv/Scripts/python scripts/fetch_urfd.py --out data/raw/urfd                  # URFD, CC BY-NC-SA 4.0 (after create_splits)
.venv/Scripts/python scripts/build_urfd_manifest.py
# GMDCSA-24 (CC BY 4.0): Zenodo record 13354453, unzip into data/raw/gmdcsa24/extracted
.venv/Scripts/python scripts/build_gmdcsa_manifest.py
```

This rewrites `data/manifests/` and `data/splits/`. Do it only to change the splits; the committed ones are what the
reported results use.

</details>

### Just want to see it? Run the static showcase

The 10 showcase clips and their recorded model outputs are committed, so the dashboard runs with no Python, models
or datasets:

```bash
cd apps/web && npm install
NEXT_PUBLIC_DEMO_MODE=static npx next build && npx next start      # http://localhost:3000
```

---

## How it works

<p align="center">
  <img alt="Architecture: video goes to a pose branch and a video branch, fusion produces a hybrid score, an event engine decides, the dashboard shows the result" src="docs/article/images/architecture.png" width="100%">
</p>

| Stage | What happens | Code |
|---|---|---|
| **Sampling** | OpenCV decodes the clip at 16 fps with media timestamps | `services/inference/video_io.py` |
| **Pose branch** | YOLO11n-pose + ByteTrack produce 17 keypoints. A causal One-Euro filter smooths them, they are hip-centred and normalised by body height, velocities are added, and a 3 s GRU scores them | `services/inference/skeleton.py`, `pose_branch.py` |
| **Video branch** | A smoothed person-centred crop at 8 fps goes into a MobileNetV3-small + LSTM over 2 s clips | `services/inference/video_branch.py` |
| **Fusion** | Temperature- and Platt-calibrated scores go into a logistic meta-classifier, fitted out-of-fold | `services/inference/fusion.py` |
| **Event engine** | Thresholds, persistence, release, cooldown and the exercise-guard hold. Everything is configurable | `services/inference/events.py`, `repetition.py` |
| **API** | FastAPI with REST and WebSocket, playback-paced analysis, and SQLite incidents | `services/api/` |
| **Dashboard** | Next.js 16, React 19 and Tailwind v4, with a canvas waveform and pose overlay | `apps/web/` |

All thresholds, paths and model settings live in [`configs/guardianeye.yaml`](configs/guardianeye.yaml), validated by
Pydantic. Training and live inference share the same encoding, smoothing, crop and decimation code, and unit tests
check that they stay identical.

---

## Results

Held-out test subjects, never used for training or tuning (deployed hybrid model, default threshold 0.80):

| Test set | Falls caught | Non-falls that alerted |
|---|---|---|
| CAUCAFall (subjects 1 and 9) | 10 / 10 | 0 / 10 |
| GMDCSA-24 (subject 4) | 16 / 16 | 4 / 20 |
| URFD (unseen sequences, different rooms) | 7 / 10 | 7 / 10 |
| **Combined** | **33 / 36** | **11 / 40** |

Combined F1 is **0.83**, and alerts fire a median of about **1.3 s** after the annotated start of the fall. Pose
inference takes 14–17 ms per frame on an RTX 3060. The test sets are small and the falls are staged, so these
numbers do **not** establish real-world performance. Rooms the model hasn't seen remain the weakest case. Ablations,
the history of every model version, confidence intervals and the known failure cases are in
[docs/model-evaluation.md](docs/model-evaluation.md).

---

## Showcase and hosting

The dashboard lists a curated showcase of **10 held-out test clips** (5 falls and 5 non-falls, shuffled on every
visit), all from CC BY 4.0 datasets. It is set by `paths.showcase_list` in the config; set that key to `null` for
the full catalogue.

Vercel can't run the PyTorch/YOLO service, so the hosted version uses **static showcase mode**
(`NEXT_PUBLIC_DEMO_MODE=static`). It replays outputs that `scripts/export_showcase.py` recorded from the real
pipeline, in sync with playback, and labels them as recorded. To deploy, set the root directory to `apps/web`, add
that one environment variable, and deploy. See [docs/deployment.md](docs/deployment.md).

---

## Development

| Command | What it does |
|---|---|
| `.venv/Scripts/python -m pytest` | Unit tests and API integration tests (synthetic fixture video) |
| `cd apps/web && npx tsc --noEmit && npm run lint` | Strict TypeScript check and ESLint |
| `cd apps/web && npm run build` | Production build of the dashboard |
| `.venv/Scripts/python -m ml.evaluation.evaluate --split test` | Held-out evaluation, per dataset, written to `artifacts/metrics/` |
| `.venv/Scripts/python scripts/bootstrap.py --verify` | Check local checkpoints against `configs/checkpoints.json` |
| `.venv/Scripts/python scripts/export_showcase.py` | Re-record the static showcase after a model or config change |
| `.venv/Scripts/python scripts/build_logo.py` | Regenerate the header logo, favicons and README wordmarks from the source mark |
| `.venv/Scripts/python docs/article/make_figures.py .` | Regenerate the article charts from project data |

### Repository layout

```
apps/web/                Next.js + TypeScript + Tailwind dashboard (live and static showcase modes)
services/api/            FastAPI: catalogue, sessions, WebSocket, settings, incidents (SQLite)
services/inference/      Sampling, YOLO pose, skeleton encoding, branches, fusion, events, exercise guard
ml/                      Models, training, cross-validation, calibration, evaluation
scripts/                 Bootstrap, dataset fetch, manifests, splits, transcoding, feature cache, showcase export
configs/guardianeye.yaml All thresholds, paths and model settings
configs/checkpoints.json Release URLs and SHA-256 of the trained checkpoints
data/manifests/          videos.csv and showcase.csv (raw data is never committed)
docs/                    Architecture, datasets, evaluation, privacy and safety, deployment, article
tests/                   Unit and API integration tests
```

### Documentation

- [Architecture and playback alignment](docs/architecture.md)
- [Dataset catalogue, licences and label mapping](docs/dataset-catalogue.md)
- [Model evaluation](docs/model-evaluation.md): every version, ablations and known failure cases
- [Privacy, safety and limitations](docs/privacy-and-safety.md)
- [Demo walkthrough](docs/demo-walkthrough.md)
- [Deployment (static showcase on Vercel)](docs/deployment.md)
- [Build story: teaching a camera to notice a fall](docs/article/building-guardianeye.md)

---

## Dataset attribution

- **CAUCAFall**: Eraso, J. C.; Muñoz, E.; Muñoz, M.; Pinto, J. (2022), Mendeley Data V4,
  https://doi.org/10.17632/7w7fccy7ky.4, CC BY 4.0. Used for training, evaluation and the showcase.
- **GMDCSA-24**: E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed, "GMDCSA24: A Dataset for Human Fall Detection in
  Videos". Dataset: https://doi.org/10.5281/zenodo.12921216, CC BY 4.0. Used for training, evaluation and the
  showcase.
- **URFD**: B. Kwolek, M. Kepski, "Human fall detection on embedded platform using depth maps and wireless
  accelerometer", *Computer Methods and Programs in Biomedicine* 117(3), 2014, CC BY-NC-SA 4.0 (non-commercial).
  Used for training and evaluation; the videos are not redistributed.

Raw datasets and model weights are not committed. The only videos in the repository are the 10 CC BY 4.0 showcase
clips needed for static hosting. The trained weights are published separately in the `models-v1` release; because
URFD was part of their training data, they are shared on non-commercial, share-alike terms (CC BY-NC-SA 4.0).

## Licence

No licence has been chosen for the GuardianEye code yet. Each dataset keeps its own licence, listed above.

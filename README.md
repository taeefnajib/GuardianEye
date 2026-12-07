# GuardianEye

**Intelligent fall detection. Faster awareness. Safer care.**

GuardianEye is a portfolio-grade computer-vision prototype that analyses a
CCTV-style video and flags **potential falls** for human review. It combines:

1. **YOLO pose estimation** (Ultralytics `yolo11n-pose` + ByteTrack) → pose
   movement features → a calibrated pose classifier (or a transparent
   heuristic fallback);
2. a **CNN-LSTM temporal video classifier** over 2-second clips;
3. a **fusion + temporal event engine** (`IDLE → POSSIBLE_EVENT →
   FALL_CANDIDATE → ALERTED → COOLDOWN`) that needs persistent evidence,
   raises one incident per event and applies a cooldown.

A Next.js dashboard plays a selected test video, streams model evidence in
step with playback, draws the pose overlay and a *detection activity*
waveform, and raises an alert with the model evidence when a potential fall is
detected. Notifications are **simulated** only.

> ⚠️ GuardianEye is a decision-support prototype built on staged public
> datasets. It is **not** a medical device, does not diagnose injury, is not
> clinically validated, and does not replace staff observation or emergency
> procedures. See [docs/privacy-and-safety.md](docs/privacy-and-safety.md).

## Repository layout

```text
apps/web/              Next.js + TypeScript + Tailwind dashboard
services/api/          FastAPI: catalogue, sessions, WebSocket, incidents (SQLite)
services/inference/    Video sampling, YOLO pose, features, branches, fusion, events
ml/                    CNN-LSTM model, training, fusion fitting, evaluation
scripts/               Dataset fetch, manifest, splits, transcoding, feature cache
configs/guardianeye.yaml   All thresholds, paths and model settings
data/manifests/        videos.csv (generated); raw data is never committed
docs/                  Architecture, datasets, evaluation, privacy & safety
tests/                 Unit + API integration tests (synthetic fixture video)
```

## Quick start (Windows / PowerShell or Git Bash; Python 3.11, Node 20+)

```bash
# 1. Python environment (CUDA build of PyTorch; use the CPU build if no GPU)
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 2. Dataset (CAUCAFall, CC BY 4.0) → manifest → splits → browser-playable MP4s
.venv/Scripts/python scripts/fetch_caucafall.py --out data/raw/caucafall
.venv/Scripts/python scripts/build_manifest.py
.venv/Scripts/python scripts/create_splits.py --val-subjects 2 --test-subjects 2
.venv/Scripts/python scripts/prepare_demo_videos.py
# Second dataset: URFD camera 0 (CC BY-NC-SA 4.0, non-commercial); run after create_splits.py
.venv/Scripts/python scripts/fetch_urfd.py --out data/raw/urfd
.venv/Scripts/python scripts/build_urfd_manifest.py
# Third dataset: GMDCSA-24 (CC BY 4.0), Zenodo record 13354453 (1.1 GB zip, unzip into data/raw/gmdcsa24/extracted)
.venv/Scripts/python scripts/build_gmdcsa_manifest.py
.venv/Scripts/python scripts/inspect_videos.py --sheets

# 3. Models: pose + crop cache → subject-wise CV (skeleton GRU, person-crop CNN-LSTM,
#    calibration, fusion, thresholds) → final models → held-out test evaluation (reported per dataset)
.venv/Scripts/python scripts/extract_features.py
.venv/Scripts/python -m ml.training.cross_validate --epochs 6 --hard-negative-weight 2
.venv/Scripts/python -m ml.evaluation.evaluate --split test

# 4. Run
.venv/Scripts/python -m uvicorn services.api.main:app --port 8000
cd apps/web && npm install && npm run dev      # http://localhost:3000
```

The YOLO pose checkpoint is downloaded by Ultralytics on first start into
`artifacts/checkpoints/`. If the CNN-LSTM checkpoint is missing the app still
runs: the video branch is reported **unavailable** and fusion uses the pose
branch only (the UI says so). Nothing is faked.

## Tests

```bash
.venv/Scripts/python -m pytest          # unit + API integration tests
cd apps/web && npx tsc --noEmit && npm run lint && npm run build
```

## Showcase and hosting

The dashboard lists a curated showcase of 10 held-out test clips (5 falls,
5 non-falls, in random order). It is configured by `paths.showcase_list`;
set that key to `null` for the full catalogue. To host on Vercel, build with
`NEXT_PUBLIC_DEMO_MODE=static`. The UI then replays model outputs recorded
from the real pipeline (`scripts/export_showcase.py`). See
[docs/deployment.md](docs/deployment.md).

## Documentation

- [Architecture & playback alignment](docs/architecture.md)
- [Dataset catalogue, licences & label mapping](docs/dataset-catalogue.md)
- [Dataset summary](docs/dataset-summary.md) (generated)
- [Model evaluation](docs/model-evaluation.md)
- [Privacy, safety & limitations](docs/privacy-and-safety.md)
- [Demo walkthrough](docs/demo-walkthrough.md)
- [Deployment (static showcase on Vercel)](docs/deployment.md)
- [Article: building GuardianEye](docs/article/building-guardianeye.md)

## Dataset attribution

Demo videos and training data: **CAUCAFall** — Eraso, J. C.; Muñoz, E.;
Muñoz, M.; Pinto, J. (2022), Mendeley Data V4,
https://doi.org/10.17632/7w7fccy7ky.4, licensed CC BY 4.0.

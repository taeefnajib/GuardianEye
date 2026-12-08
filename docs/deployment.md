# Deploying the showcase (Vercel)

GuardianEye has two modes:

| Mode | What runs | Use |
| --- | --- | --- |
| **Live** (default) | Next.js UI + FastAPI + PyTorch/YOLO inference (GPU recommended) | Local development and live demos |
| **Static showcase** (`NEXT_PUBLIC_DEMO_MODE=static`) | Next.js UI only | Hosting on Vercel or any static host |

Vercel can't host the inference service: it has no GPU, PyTorch and YOLO
exceed its function size limits, and its serverless functions don't keep
WebSocket connections open. The showcase therefore replays **recorded
pipeline output**. `scripts/export_showcase.py` runs the real live pipeline
(the same `SessionManager` code path as the API, with the default tuned alert
settings) over each showcase clip and saves every message it streams. The UI
reveals each message when playback reaches its media timestamp, exactly as
in live mode, and a banner states that the outputs are recorded. Alert
settings are disabled in this mode because changing them would need the
models.

## Showcase clips

`data/manifests/showcase.csv` lists 10 clips: 5 falls and 5 non-falls. The
UI shuffles them on every visit. All come from **held-out test subjects**
(CAUCAFall S01/S09, GMDCSA-24 subject 4) and from **CC BY 4.0** datasets.
URFD (CC BY-NC-SA 4.0) is excluded. Attribution is shown with each clip
(dataset name, licence, source link):

- CAUCAFall: https://data.mendeley.com/datasets/7w7fccy7ky/4 (CC BY 4.0)
- GMDCSA-24: E. Alam, A. Sufian, P. Dutta, M. Leo, I. A. Hameed,
  doi:10.5281/zenodo.12921216 (CC BY 4.0)

On all 10 clips the model is correct, so they show the intended behaviour. They
are not a performance estimate. On the full held-out test set the model
catches 33/36 falls and raises 11 false alarms on 40 non-falls (see
`docs/model-evaluation.md`).

The live API uses the same list (`paths.showcase_list` in
`configs/guardianeye.yaml`). Set that key to `null` to get the full catalogue
back.

## Regenerate the recordings

Run this after changing models, thresholds or the showcase list:

```bash
.venv/Scripts/python scripts/export_showcase.py
```

It writes `apps/web/public/showcase/` (about 7.6 MB: clips, thumbnails,
`status.json`, `videos.json` and `recordings/*.json`).

## Deploy on Vercel

1. Commit `apps/web/public/showcase/`. `.gitignore` already makes an
   exception for the 10 showcase MP4s, which are the only videos meant to be
   committed.
2. In Vercel, import the repository and set:
   - **Root Directory:** `apps/web`
   - **Framework preset:** Next.js (detected)
   - **Environment variable:** `NEXT_PUBLIC_DEMO_MODE` = `static`
     (Production and Preview)
3. Deploy. No backend URL or secrets are needed.

To check the build locally:

```bash
cd apps/web
NEXT_PUBLIC_DEMO_MODE=static npx next build && npx next start -p 3001
```

## Live mode with a hosted backend (optional, not set up)

To run live inference online, host the FastAPI service on a machine with a
GPU (or a CPU with lower fps). On that machine, `python scripts/bootstrap.py`
fetches the trained checkpoints (hash-verified) and the showcase clips; no
dataset is needed. Then set `NEXT_PUBLIC_API_URL` to its URL and
`GUARDIANEYE_CORS_ORIGINS` to the Vercel domain, and leave
`NEXT_PUBLIC_DEMO_MODE` unset. Before doing this, add authentication and
rate limiting: the API currently assumes a trusted local network.

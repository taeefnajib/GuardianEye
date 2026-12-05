# Architecture

```text
Next.js dashboard (apps/web)
  │  REST: catalogue, sessions, incidents          WS: /ws/sessions/{id}
  ▼
FastAPI (services/api)
  catalogue.py   manifest-backed video catalogue, media + thumbnails
  sessions.py    one paced analysis worker per session, WS fan-out
  db.py          SQLite incident store
  ▼
Inference (services/inference)        — no FastAPI imports
  video_io.py     OpenCV decode + timestamped sampling (target_fps)
  pose.py         YOLO pose adapter (Ultralytics) + ByteTrack
  features.py     pose window features (NaN for missing keypoints)
  pose_branch.py  learned (HistGradientBoosting, calibrated) or heuristic scorer
  video_branch.py CNN-LSTM sliding-window classifier (temperature-calibrated)
  fusion.py       weighted or validation-fitted logistic fusion
  events.py       IDLE → POSSIBLE_EVENT → FALL_CANDIDATE → ALERTED → COOLDOWN
  pipeline.py     ModelBundle (shared models) + VideoAnalyzer (per-video state)
```

## Playback / inference alignment

1. The browser plays the **same MP4 file** the worker analyses, so media
   timestamps match (`frame_index / fps`).
2. The browser reports `video.currentTime` over the WebSocket every 200 ms and
   on play/pause/seek.
3. The worker decodes frames sequentially but blocks whenever the next frame
   is more than `sampling.max_lookahead_seconds` (default 3 s) ahead of the
   reported playback position.
4. Every message carries `media_timestamp_seconds`. The frontend buffers
   messages and reveals each one only when `currentTime` reaches it: overlays,
   the waveform, the alert banner and incident cards all appear in step with
   playback, never at analysis time.
5. Seeking back re-uses already-received results; seeking forward lets the
   worker catch up (the seek bar shows the analysed range).

Incidents are persisted when the event engine raises them (up to the
look-ahead before playback reaches them) but are only *shown* at their media
timestamp.

## Concurrency

The pose tracker is stateful and the GPU is shared, so the MVP runs one
active analysis at a time: starting a session stops any other running one.
Model inference is serialised with a lock in `ModelBundle`.

## Graceful degradation

| Failure | Behaviour |
| --- | --- |
| Pose model missing / fails to load | `/api/status` reports `error` with the reason; monitoring is disabled |
| Video classifier checkpoint missing | Branch reported unavailable; fusion renormalises to pose only and says so |
| Learned pose classifier missing | Falls back to the heuristic pose scorer, labelled `heuristic` in the UI |
| Video file missing / unsupported | Catalogue entry marked unavailable with the reason; session creation refused |
| Corrupt video mid-analysis / inference exception | Session status `error` with message pushed to the UI |
| API unreachable | Header shows `Offline`, with the command to start the API |

## Configuration

All thresholds, paths, sampling and fusion settings live in
`configs/guardianeye.yaml`, validated by Pydantic
(`services/inference/config.py`). The config fingerprint is stored with every
incident and every evaluation report.

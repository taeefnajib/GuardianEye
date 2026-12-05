# Demo walkthrough

Prerequisites: steps 1–3 of the README quick start have been run (dataset,
manifest, MP4s, models). Start both services:

```bash
.venv/Scripts/python -m uvicorn services.api.main:app --port 8000
cd apps/web && npm run dev        # open http://localhost:3000
```

1. **Header** shows `Loading model` while YOLO loads, then `Ready`. The
   `DEMO MODE` badge is always visible.
2. **Test video library** (left) lists CAUCAFall clips with thumbnail,
   duration, `Fall` / `Non-fall` label (from the dataset's folder structure),
   subject and **split**. Prefer `test`-split clips: those subjects were
   never seen in training or threshold tuning.
3. Select a `Fall` clip from the test split, e.g. *Fall forward — subject N*.
   The status panel shows dataset, licence (CC BY 4.0), fps and the
   dataset's annotated fall interval. The seek bar shows that interval as an
   amber band (ground truth, for comparison only).
4. Press **Start monitoring** (or **Play & monitor**). The video plays; the
   bounding box and skeleton overlay track the person; the seek bar's teal
   fill shows how far analysis has run (at most 3 s ahead of playback).
5. **Detection activity** shows the hybrid score (teal) plus the pose and
   video branch scores. It stays low while the person walks, then rises
   through the dashed review/candidate thresholds as the fall happens. The
   line turns amber when the score enters review range and red once an alert
   is raised. This is an AI detection signal, not an ECG.
6. When the event engine raises a candidate that persists, a **Potential fall
   detected** banner appears at the matching playback time, the waveform shows
   a red marker, and an incident card lists the timestamp, onset, hybrid /
   pose / video scores, the fusion method, a plain-language evidence summary
   and `Demo notification · SMS simulated (nothing was sent)`.
7. Use **Jump to event** to replay the moment, **Acknowledge** to clear the
   alert, and **Mark false positive** / **Reviewer confirms fall** to record
   reviewer feedback (kept separate from the model's classification).
8. Select a `Non-fall` clip (e.g. *Sit down* or *Kneel*) to show the system
   staying quiet — or, where it does alert, to discuss a false positive
   honestly.
9. Stop the API to show graceful degradation: the header switches to
   `Offline` with the command to restart it.

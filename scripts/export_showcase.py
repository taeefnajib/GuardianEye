"""Record real model outputs for the showcase clips, for static hosting.

A static host (e.g. Vercel) cannot run the PyTorch/YOLO inference service, so
this script runs the *actual* live pipeline (the same ``SessionManager`` code
path the API uses, default alert settings) over each showcase clip and saves
every message it would have streamed: per-frame inference updates, event
transitions and incidents. The web app's static mode replays them in sync
with video playback. Nothing is invented or edited: the files are the
pipeline's own output, labelled in the UI as recorded.

Output (served by Next.js from apps/web/public/showcase/):
    status.json                 system status at recording time
    videos.json                 catalogue entries (URLs rewritten to static paths)
    media/<video_id>.mp4        the clip (the same file that was analysed)
    thumbs/<video_id>.jpg
    recordings/<video_id>.json  recorded messages + model/config versions

Usage:
    .venv/Scripts/python scripts/export_showcase.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "apps" / "web" / "public" / "showcase"
KEEP_TYPES = {"inference_update", "state_transition", "potential_fall"}


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="ge-showcase-"))
    # Use the tuned defaults, never a local threshold override, and a throwaway incident DB.
    os.environ["GUARDIANEYE_SETTINGS_PATH"] = str(tmp / "no-overrides.json")
    os.environ.setdefault("GUARDIANEYE_LOG_LEVEL", "WARNING")

    from services.api import main as api
    from services.api.db import IncidentStore

    state = api.AppState()
    if state.catalogue.showcase is None:
        raise SystemExit("paths.showcase_list is not set or missing; nothing to export")
    state.models.load()
    if not state.models.pose_status.available:
        raise SystemExit(f"Pose model unavailable: {state.models.pose_status.detail}")
    state.model_state = "ready"
    api.state = state
    state.sessions.store = IncidentStore(tmp / "incidents.sqlite3")

    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("media", "thumbs", "recordings"):
        (OUT / sub).mkdir(parents=True)

    status = api.system_status().model_dump(mode="json")
    # The hosted showcase runs no models; say where the recorded outputs came from.
    for key in ("pose", "video_classifier"):
        status[key]["detail"] = f"Recorded outputs · {status[key]['detail']}"
    (OUT / "status.json").write_text(json.dumps(status, indent=1))

    videos = []
    for summary in state.catalogue.list():
        vid = summary.video_id
        entry = state.catalogue.get(vid)
        if entry is None or entry.path is None:
            print(f"skip {vid}: {summary.availability_detail}")
            continue
        shutil.copy2(entry.path, OUT / "media" / f"{vid}.mp4")
        thumb = state.catalogue.thumbnail(vid)
        if thumb is not None:
            shutil.copy2(thumb, OUT / "thumbs" / f"{vid}.jpg")

        session = state.sessions.create(vid, entry.path)
        session.playback = 1e9            # no playback pacing: analyse the whole clip
        state.sessions._run(session)      # same worker code the API runs in a thread
        if session.error:
            raise SystemExit(f"{vid}: {session.error}")
        messages = [m for m in session.history if m.get("type") in KEEP_TYPES]
        incidents = [m["incident"]["media_timestamp_seconds"] for m in messages if m["type"] == "potential_fall"]
        recording = {
            "video_id": vid,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "note": "Recorded output of the GuardianEye pipeline (not live inference).",
            "config_fingerprint": status["config_fingerprint"],
            "pose_model": state.models.pose_factory.version,
            "video_model": state.models.video_status.detail,
            "events": (session.events or state.config.events).model_dump(),
            "repetition": state.config.repetition.model_dump(),
            "messages": messages,
        }
        (OUT / "recordings" / f"{vid}.json").write_text(json.dumps(recording, separators=(",", ":")))
        d = summary.model_dump(mode="json")
        d["media_url"] = f"/showcase/media/{vid}.mp4"
        d["thumbnail_url"] = f"/showcase/thumbs/{vid}.jpg" if thumb is not None else None
        videos.append(d)
        print(f"{vid:32s} {summary.activity_label.value:9s} frames={sum(m['type'] == 'inference_update' for m in messages):4d} "
              f"alerts={incidents}")

    (OUT / "videos.json").write_text(json.dumps(videos, indent=1))
    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"wrote {len(videos)} clips to {OUT} ({total / 1e6:.1f} MB)")
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

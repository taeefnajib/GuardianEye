"""GuardianEye FastAPI application.

Run from the repository root:
    .venv/Scripts/python -m uvicorn services.api.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from services.inference.config import get_config, resolve_path
from services.inference.pipeline import SKELETON_EDGES, ModelBundle
from services.inference.pose import COCO_KEYPOINTS

from .catalogue import VideoCatalogue
from .db import IncidentStore
from .schemas import (
    ComponentStatusModel,
    FeedbackRequest,
    Incident,
    SessionCreate,
    SessionInfo,
    SystemStatus,
    VideoSummary,
)
from .sessions import SessionManager
from .settings import AlertSettings, AlertSettingsUpdate, SettingsStore

logging.basicConfig(
    level=os.environ.get("GUARDIANEYE_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("guardianeye.api")


class AppState:
    def __init__(self) -> None:
        self.config = get_config()
        self.models = ModelBundle(self.config)
        self.model_state = "loading_model"
        self.catalogue = VideoCatalogue(
            resolve_path(self.config.paths.video_catalogue),
            resolve_path(self.config.paths.video_root),
            resolve_path("data/processed/thumbnails"),
            resolve_path(self.config.paths.showcase_list) if self.config.paths.showcase_list else None,
        )
        self.store = IncidentStore(resolve_path(self.config.paths.database))
        self.settings = SettingsStore(
            resolve_path(os.environ.get("GUARDIANEYE_SETTINGS_PATH", "artifacts/alert_settings.json")),
            self.config.events,
        )
        self.sessions = SessionManager(self.models, self.store, self.config, self.settings)


state: AppState | None = None


def _state() -> AppState:
    if state is None:
        raise HTTPException(503, "Service starting")
    return state


@asynccontextmanager
async def lifespan(_: FastAPI):
    global state
    state = AppState()
    state.sessions.bind_loop(asyncio.get_running_loop())
    if os.environ.get("GUARDIANEYE_SKIP_MODEL_LOAD") == "1":
        state.model_state = "ready"
    else:
        async def load() -> None:
            assert state is not None
            await asyncio.to_thread(state.models.load)
            state.model_state = "ready" if state.models.pose_status.available else "error"
        asyncio.create_task(load())
    yield
    state.sessions.stop_all()
    state.store.close()


app = FastAPI(title="GuardianEye API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("GUARDIANEYE_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/status", response_model=SystemStatus)
def system_status() -> SystemStatus:
    s = _state()
    cfg = s.config
    m = s.models
    return SystemStatus(
        state=s.model_state,  # type: ignore[arg-type]
        demo_mode=True,
        notification_mode=cfg.notifications.mode,
        pose=ComponentStatusModel(**vars(m.pose_status)),
        pose_scorer=m.pose_kind,  # type: ignore[arg-type]
        video_classifier=ComponentStatusModel(**vars(m.video_status)),
        fusion_method=("meta" if cfg.fusion.meta_model_path and resolve_path(cfg.fusion.meta_model_path).exists()
                       else "weighted"),
        sampling_fps=cfg.sampling.target_fps,
        config_fingerprint=cfg.fingerprint(),
        thresholds={   # the active alert settings (user overrides or tuned defaults)
            "possible": (ev := s.settings.events()).possible_threshold,
            "candidate": ev.candidate_threshold,
            "persistence_seconds": ev.persistence_seconds,
            "cooldown_seconds": ev.cooldown_seconds,
        },
        skeleton=[(COCO_KEYPOINTS.index(a), COCO_KEYPOINTS.index(b)) for a, b in SKELETON_EDGES],
        keypoint_names=list(m.pose_adapter.keypoint_names if m.pose_adapter else COCO_KEYPOINTS),
    )


# ---- alert settings -----------------------------------------------------------


@app.get("/api/settings", response_model=AlertSettings)
def get_settings() -> AlertSettings:
    return _state().settings.get()


@app.put("/api/settings", response_model=AlertSettings)
def update_settings(body: AlertSettingsUpdate) -> AlertSettings:
    return _state().settings.update(body)


@app.post("/api/settings/reset", response_model=AlertSettings)
def reset_settings() -> AlertSettings:
    return _state().settings.reset()


# ---- videos -------------------------------------------------------------------


@app.get("/api/videos", response_model=list[VideoSummary])
def list_videos() -> list[VideoSummary]:
    return _state().catalogue.list()


@app.post("/api/videos/reload", response_model=list[VideoSummary])
def reload_videos() -> list[VideoSummary]:
    s = _state()
    s.catalogue.reload()
    return s.catalogue.list()


@app.get("/api/videos/{video_id}", response_model=VideoSummary)
def get_video(video_id: str) -> VideoSummary:
    entry = _state().catalogue.get(video_id)
    if entry is None:
        raise HTTPException(404, "Video not found")
    return entry.summary


@app.get("/api/videos/{video_id}/media")
def video_media(video_id: str) -> FileResponse:
    entry = _state().catalogue.get(video_id)
    if entry is None or entry.path is None:
        raise HTTPException(404, "Video file not available")
    return FileResponse(entry.path, media_type="video/mp4" if entry.path.suffix == ".mp4" else "video/webm")


@app.get("/api/videos/{video_id}/thumbnail")
def video_thumbnail(video_id: str) -> FileResponse:
    path = _state().catalogue.thumbnail(video_id)
    if path is None:
        raise HTTPException(404, "Thumbnail not available")
    return FileResponse(path, media_type="image/jpeg")


# ---- sessions -----------------------------------------------------------------


@app.post("/api/sessions", response_model=SessionInfo, status_code=201)
def create_session(body: SessionCreate) -> SessionInfo:
    s = _state()
    entry = s.catalogue.get(body.video_id)
    if entry is None:
        raise HTTPException(404, "Video not found")
    if entry.path is None:
        raise HTTPException(409, f"Video unavailable: {entry.summary.availability_detail}")
    return s.sessions.create(body.video_id, entry.path).info()


@app.post("/api/sessions/{session_id}/start", response_model=SessionInfo)
def start_session(session_id: str) -> SessionInfo:
    s = _state()
    session = s.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    if s.model_state != "ready" or s.models.pose_adapter is None:
        raise HTTPException(503, f"Models not ready: {s.models.pose_status.detail}")
    try:
        s.sessions.start(session)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return session.info()


@app.post("/api/sessions/{session_id}/stop", response_model=SessionInfo)
def stop_session(session_id: str) -> SessionInfo:
    s = _state()
    session = s.sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    s.sessions.stop(session)
    return session.info()


@app.get("/api/sessions/{session_id}", response_model=SessionInfo)
def get_session(session_id: str) -> SessionInfo:
    session = _state().sessions.get(session_id)
    if session is None:
        raise HTTPException(404, "Session not found")
    return session.info()


@app.websocket("/ws/sessions/{session_id}")
async def session_socket(websocket: WebSocket, session_id: str) -> None:
    s = _state()
    session = s.sessions.get(session_id)
    await websocket.accept()
    if session is None:
        await websocket.send_json({"type": "error", "message": "Session not found"})
        await websocket.close(code=4404)
        return
    queue, backlog = s.sessions.subscribe(session)
    await websocket.send_json({"type": "session_status", "session": session.info().model_dump(mode="json")})
    for message in backlog:
        await websocket.send_json(message)

    async def sender() -> None:
        while True:
            await websocket.send_json(await queue.get())

    async def receiver() -> None:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if msg.get("type") == "playback" and isinstance(msg.get("media_time"), (int, float)):
                s.sessions.update_playback(session, msg["media_time"])

    tasks = [asyncio.create_task(sender()), asyncio.create_task(receiver())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            exc = t.exception()
            if exc is not None and not isinstance(exc, WebSocketDisconnect):
                log.warning("websocket session=%s closed with %r", session_id, exc)
    finally:
        for t in tasks:
            t.cancel()
        s.sessions.unsubscribe(session, queue)


# ---- incidents ----------------------------------------------------------------


@app.get("/api/incidents", response_model=list[Incident])
def list_incidents(session_id: str | None = None) -> list[Incident]:
    return _state().store.list(session_id)


@app.get("/api/incidents/{incident_id}", response_model=Incident)
def get_incident(incident_id: str) -> Incident:
    incident = _state().store.get(incident_id)
    if incident is None:
        raise HTTPException(404, "Incident not found")
    return incident


@app.post("/api/incidents/{incident_id}/acknowledge", response_model=Incident)
def acknowledge_incident(incident_id: str) -> Incident:
    incident = _state().store.acknowledge(incident_id)
    if incident is None:
        raise HTTPException(404, "Incident not found")
    return incident


@app.post("/api/incidents/{incident_id}/feedback", response_model=Incident)
def incident_feedback(incident_id: str, body: FeedbackRequest) -> Incident:
    incident = _state().store.set_feedback(incident_id, body.feedback, body.note)
    if incident is None:
        raise HTTPException(404, "Incident not found")
    return incident

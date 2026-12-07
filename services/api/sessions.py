"""Monitoring sessions: a paced analysis worker per session plus WS fan-out.

Playback alignment
------------------
The browser reports its playback position over the WebSocket. The worker
analyses frames sequentially but never runs more than
``max_lookahead_seconds`` ahead of that position, so results arrive just
before the player reaches them. Every message carries a media timestamp and
the frontend reveals it only once ``video.currentTime`` reaches it. Incidents
therefore appear when playback reaches the event, never at analysis time.

Only one session analyses at a time (single camera MVP, one shared tracker).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from services.inference.config import EventConfig, GuardianEyeConfig
from services.inference.pipeline import FrameAnalysis, ModelBundle, VideoAnalyzer
from services.inference.video_io import VideoReadError

from .db import IncidentStore
from .settings import SettingsStore
from .schemas import (
    Incident,
    IncidentStatus,
    InferenceUpdate,
    NotificationStatus,
    PoseOverlay,
    PotentialFallMessage,
    SessionInfo,
    SessionStatus,
    SessionStatusMessage,
    StateTransitionMessage,
)

log = logging.getLogger(__name__)

HISTORY_LIMIT = 20000   # messages retained per session for WS (re)connects


@dataclass
class Session:
    session_id: str
    video_id: str
    video_path: Path
    status: SessionStatus = SessionStatus.CREATED
    analysed_until: float = 0.0
    playback: float = 0.0
    error: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    history: list[dict] = field(default_factory=list)
    subscribers: set[asyncio.Queue] = field(default_factory=set)
    stop_event: threading.Event = field(default_factory=threading.Event)
    playback_changed: threading.Condition = field(default_factory=threading.Condition)
    thread: threading.Thread | None = None
    events: EventConfig | None = None          # alert settings captured at start

    def info(self) -> SessionInfo:
        return SessionInfo(
            session_id=self.session_id,
            video_id=self.video_id,
            status=self.status,
            analysed_until_seconds=round(self.analysed_until, 3),
            playback_seconds=round(self.playback, 3),
            error=self.error,
            created_at=self.created_at,
        )


def _r(v: float | None, n: int = 4) -> float | None:
    return None if v is None else round(float(v), n)


def build_overlay(analysis: FrameAnalysis) -> PoseOverlay:
    person = analysis.pose.person
    if person is None:
        return PoseOverlay(bbox=None, keypoints=None, person_confidence=None, track_id=None,
                           num_people=analysis.pose.num_people)
    kps: list[tuple[float, float] | None] = [
        None if np.isnan(p).any() else (round(float(p[0]), 4), round(float(p[1]), 4))
        for p in person.keypoints
    ]
    return PoseOverlay(
        bbox=tuple(round(v, 4) for v in person.bbox),  # type: ignore[arg-type]
        keypoints=kps,
        person_confidence=_r(person.confidence, 3),
        track_id=person.track_id,
        num_people=analysis.pose.num_people,
    )


def evidence_summary(analysis: FrameAnalysis, ev: EventConfig, pose_kind: str) -> str:
    """Plain-language summary built only from model outputs."""
    parts = [
        f"Hybrid detection score {analysis.fusion.hybrid_score:.2f} stayed at or above the "
        f"candidate threshold ({ev.candidate_threshold:.2f}) for at least {ev.persistence_seconds:.1f} s "
        f"({', '.join(analysis.fusion.contributing) or 'no'} branch evidence, {analysis.fusion.method} fusion)."
    ]
    if analysis.pose_score is not None:
        e = analysis.pose_score.evidence
        detail = []
        if e.get("torso_angle_deg") is not None:
            detail.append(f"torso about {e['torso_angle_deg']:.0f}° from vertical")
        if e.get("hip_drop_body_heights") is not None:
            detail.append(f"hip centre dropped {e['hip_drop_body_heights']:.2f} body heights")
        label = "Pose branch (heuristic, uncalibrated)" if pose_kind == "heuristic" else "Pose branch"
        parts.append(f"{label}: {analysis.pose_score.score:.2f}" + (f"; {', '.join(detail)}." if detail else "."))
    else:
        parts.append("Pose branch: no person detected in the current frame.")
    if analysis.video_score is not None:
        v = analysis.video_score
        parts.append(f"Video classifier: {v.score:.2f} over {v.window_start:.1f}–{v.window_end:.1f} s.")
    else:
        parts.append("Video classifier: not available for this decision.")
    if analysis.repetition_count:
        parts.append(f"Repetitive up-down motion: {analysis.repetition_count} shoulder reversals in the recent window "
                     "(below the exercise-guard level at alert time).")
    parts.append("Requires staff review; this is not a confirmed fall.")
    return " ".join(parts)


class SessionManager:
    def __init__(self, models: ModelBundle, store: IncidentStore, config: GuardianEyeConfig,
                 settings: SettingsStore | None = None) -> None:
        self.models = models
        self.store = store
        self.config = config
        self.settings = settings
        self.sessions: dict[str, Session] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    # ---- lifecycle ---------------------------------------------------------

    def create(self, video_id: str, video_path: Path) -> Session:
        session = Session(session_id=f"sess-{uuid.uuid4().hex[:12]}", video_id=video_id, video_path=video_path)
        with self._lock:
            self.sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    def start(self, session: Session) -> None:
        if session.status == SessionStatus.RUNNING:
            return
        if session.status != SessionStatus.CREATED:
            raise ValueError(f"Session is {session.status.value}; create a new session to re-analyse")
        with self._lock:
            for other in self.sessions.values():
                if other is not session and other.status == SessionStatus.RUNNING:
                    self.stop(other)
        session.status = SessionStatus.RUNNING
        session.thread = threading.Thread(target=self._run, args=(session,), daemon=True,
                                          name=f"analysis-{session.session_id}")
        session.thread.start()
        self._publish_status(session)

    def stop(self, session: Session) -> None:
        session.stop_event.set()
        with session.playback_changed:
            session.playback_changed.notify_all()
        if session.status in (SessionStatus.RUNNING, SessionStatus.CREATED):
            session.status = SessionStatus.STOPPED
            self._publish_status(session)

    def stop_all(self) -> None:
        for s in list(self.sessions.values()):
            self.stop(s)

    def update_playback(self, session: Session, media_time: float) -> None:
        with session.playback_changed:
            session.playback = max(0.0, float(media_time))
            session.playback_changed.notify_all()

    # ---- worker ------------------------------------------------------------

    def _wait_for_playhead(self, session: Session, ts: float) -> bool:
        lookahead = self.config.sampling.max_lookahead_seconds
        with session.playback_changed:
            while ts > session.playback + lookahead and not session.stop_event.is_set():
                session.playback_changed.wait(timeout=0.5)
        return not session.stop_event.is_set()

    def _run(self, session: Session) -> None:
        log.info("analysis start session=%s video=%s", session.session_id, session.video_id)
        session.events = self.settings.events() if self.settings else self.config.events
        analyzer = VideoAnalyzer(self.models, session.events)
        log.info("alert settings session=%s candidate=%.2f persistence=%.2f", session.session_id,
                 session.events.candidate_threshold, session.events.persistence_seconds)
        target_fps = self.config.sampling.target_fps
        try:
            for analysis in self._iter_paced(analyzer, session, target_fps):
                session.analysed_until = analysis.media_timestamp
                self._emit_analysis(session, analysis)
            if not session.stop_event.is_set():
                session.status = SessionStatus.COMPLETED
                log.info("analysis complete session=%s", session.session_id)
        except VideoReadError as exc:
            session.status, session.error = SessionStatus.ERROR, str(exc)
            log.error("video error session=%s: %s", session.session_id, exc)
        except Exception as exc:  # noqa: BLE001 - report any inference failure to the UI
            session.status, session.error = SessionStatus.ERROR, f"Inference error: {exc}"
            log.exception("inference error session=%s", session.session_id)
        self._publish_status(session)

    def _iter_paced(self, analyzer: VideoAnalyzer, session: Session, target_fps: float):
        from services.inference.video_io import iter_sampled_frames

        with self.models.lock:
            if self.models.pose_adapter is not None:
                self.models.pose_adapter.reset()
        for frame in iter_sampled_frames(session.video_path, target_fps):
            if not self._wait_for_playhead(session, frame.media_timestamp):
                return
            yield analyzer.analyse_frame(frame)

    def _emit_analysis(self, session: Session, a: FrameAnalysis) -> None:
        update = InferenceUpdate(
            session_id=session.session_id,
            media_timestamp_seconds=round(a.media_timestamp, 3),
            pose_score=_r(a.pose_score.score if a.pose_score else None),
            video_score=_r(a.video_score.score if a.video_score else None),
            video_window=(round(a.video_score.window_start, 3), round(a.video_score.window_end, 3))
            if a.video_score else None,
            hybrid_score=_r(a.fusion.hybrid_score),
            contributing_branches=list(a.fusion.contributing),
            event_state=a.event_state.value,
            overlay=build_overlay(a),
            processing_ms=round(a.processing_ms, 1),
            repetition_count=a.repetition_count,
            repetitive_motion=a.repetitive_motion,
        )
        self._publish(session, update.model_dump(mode="json"))
        for tr in a.transitions:
            log.info("event transition session=%s t=%.2f %s->%s score=%s", session.session_id,
                     tr.media_timestamp, tr.from_state.value, tr.to_state.value, tr.score)
            self._publish(session, StateTransitionMessage(
                session_id=session.session_id, media_timestamp_seconds=round(tr.media_timestamp, 3),
                from_state=tr.from_state.value, to_state=tr.to_state.value, score=_r(tr.score),
            ).model_dump(mode="json"))
        if a.alert and a.fusion.hybrid_score is not None:
            incident = self._create_incident(session, a)
            self._publish(session, PotentialFallMessage(incident=incident).model_dump(mode="json"))

    def _create_incident(self, session: Session, a: FrameAnalysis) -> Incident:
        mode = self.config.notifications.mode
        incident = Incident(
            incident_id=f"inc-{uuid.uuid4().hex[:12]}",
            session_id=session.session_id,
            video_id=session.video_id,
            media_timestamp_seconds=round(a.media_timestamp, 3),
            onset_timestamp_seconds=_r(a.onset_timestamp, 3),
            pose_score=_r(a.pose_score.score if a.pose_score else None),
            video_score=_r(a.video_score.score if a.video_score else None),
            hybrid_score=round(a.fusion.hybrid_score or 0.0, 4),
            peak_hybrid_score=_r(a.peak_score),
            fusion_method=a.fusion.method,
            contributing_branches=list(a.fusion.contributing),
            pose_scorer=self.models.pose_kind,
            evidence_summary=evidence_summary(a, session.events or self.config.events, self.models.pose_kind),
            status=IncidentStatus.AWAITING_REVIEW,
            notification_mode=NotificationStatus.SIMULATED if mode == "simulated" else NotificationStatus.NOT_CONFIGURED,
            config_fingerprint=self.config.fingerprint(),
            created_at=datetime.now(timezone.utc),
        )
        self.store.add(incident)
        log.info("incident created id=%s session=%s video=%s t=%.2f score=%.3f notification=%s",
                 incident.incident_id, session.session_id, session.video_id,
                 incident.media_timestamp_seconds, incident.hybrid_score, incident.notification_mode.value)
        return incident

    # ---- pub/sub -----------------------------------------------------------

    def _publish_status(self, session: Session) -> None:
        self._publish(session, SessionStatusMessage(session=session.info()).model_dump(mode="json"), keep=False)

    def _publish(self, session: Session, message: dict, keep: bool = True) -> None:
        if keep and len(session.history) < HISTORY_LIMIT:
            session.history.append(message)
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        for queue in list(session.subscribers):
            loop.call_soon_threadsafe(queue.put_nowait, message)

    def subscribe(self, session: Session) -> tuple[asyncio.Queue, list[dict]]:
        queue: asyncio.Queue = asyncio.Queue()
        session.subscribers.add(queue)
        return queue, list(session.history)

    def unsubscribe(self, session: Session, queue: asyncio.Queue) -> None:
        session.subscribers.discard(queue)

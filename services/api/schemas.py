"""Typed API and WebSocket contracts (v1)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

API_VERSION = "1"


class ActivityLabel(str, Enum):
    FALL = "Fall"
    NON_FALL = "Non-fall"
    UNKNOWN = "Unknown"


class VideoSummary(BaseModel):
    video_id: str
    title: str
    dataset_name: str
    source_url: str
    licence: str
    activity_label: ActivityLabel
    subject_id: str
    camera_view: str
    fps: float | None
    duration_seconds: float | None
    width: int | None = None
    height: int | None = None
    annotation_status: str
    annotated_fall_start_seconds: float | None = None
    annotated_fall_end_seconds: float | None = None
    split: str
    notes: str
    available: bool
    availability_detail: str
    media_url: str | None
    thumbnail_url: str | None


class ComponentStatusModel(BaseModel):
    name: str
    available: bool
    detail: str
    version: str | None = None


class SystemStatus(BaseModel):
    api_version: str = API_VERSION
    state: Literal["ready", "loading_model", "error"]
    demo_mode: bool
    notification_mode: str
    pose: ComponentStatusModel
    pose_scorer: Literal["sequence", "learned", "heuristic"]
    video_classifier: ComponentStatusModel
    fusion_method: str
    sampling_fps: float
    config_fingerprint: str
    thresholds: dict[str, float]
    skeleton: list[tuple[int, int]]
    keypoint_names: list[str]


class SessionCreate(BaseModel):
    video_id: str


class SessionStatus(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    COMPLETED = "completed"
    STOPPED = "stopped"
    ERROR = "error"


class SessionInfo(BaseModel):
    session_id: str
    video_id: str
    status: SessionStatus
    analysed_until_seconds: float
    playback_seconds: float
    error: str | None = None
    created_at: datetime


class NotificationStatus(str, Enum):
    NOT_CONFIGURED = "not_configured"
    SIMULATED = "simulated"
    QUEUED = "queued"
    PROVIDER_ACCEPTED = "provider_accepted"
    DELIVERED = "delivered"
    FAILED = "failed"


class IncidentStatus(str, Enum):
    AWAITING_REVIEW = "awaiting_review"
    ACKNOWLEDGED = "acknowledged"


class ReviewerFeedback(str, Enum):
    FALSE_POSITIVE = "false_positive"
    CONFIRMED_FALL = "confirmed_fall"   # a human reviewer's judgement, not the model's


class Incident(BaseModel):
    incident_id: str
    session_id: str
    video_id: str
    media_timestamp_seconds: float
    onset_timestamp_seconds: float | None
    pose_score: float | None
    video_score: float | None
    hybrid_score: float
    peak_hybrid_score: float | None
    fusion_method: str
    contributing_branches: list[str]
    pose_scorer: str
    evidence_summary: str
    status: IncidentStatus
    feedback: ReviewerFeedback | None = None
    feedback_note: str | None = None
    notification_mode: NotificationStatus
    config_fingerprint: str
    created_at: datetime
    reviewed_at: datetime | None = None


class FeedbackRequest(BaseModel):
    feedback: ReviewerFeedback
    note: str | None = Field(default=None, max_length=500)


# ---- WebSocket messages (server -> client) ---------------------------------


class PoseOverlay(BaseModel):
    bbox: tuple[float, float, float, float] | None
    keypoints: list[tuple[float, float] | None] | None   # normalised xy; None = not visible
    person_confidence: float | None
    track_id: int | None
    num_people: int


class InferenceUpdate(BaseModel):
    type: Literal["inference_update"] = "inference_update"
    session_id: str
    media_timestamp_seconds: float
    pose_score: float | None
    video_score: float | None
    video_window: tuple[float, float] | None
    hybrid_score: float | None
    contributing_branches: list[str]
    event_state: str
    overlay: PoseOverlay
    processing_ms: float
    repetition_count: int = 0          # shoulder up/down reversals in the recent window
    repetitive_motion: bool = False    # exercise guard active: alerts are held


class StateTransitionMessage(BaseModel):
    type: Literal["state_transition"] = "state_transition"
    session_id: str
    media_timestamp_seconds: float
    from_state: str
    to_state: str
    score: float | None


class PotentialFallMessage(BaseModel):
    type: Literal["potential_fall"] = "potential_fall"
    incident: Incident


class SessionStatusMessage(BaseModel):
    type: Literal["session_status"] = "session_status"
    session: SessionInfo

// Mirrors services/api/schemas.py (API v1). Keep in sync.

export type ActivityLabel = "Fall" | "Non-fall" | "Unknown";

export interface VideoSummary {
  video_id: string;
  title: string;
  dataset_name: string;
  source_url: string;
  licence: string;
  activity_label: ActivityLabel;
  subject_id: string;
  camera_view: string;
  fps: number | null;
  duration_seconds: number | null;
  width: number | null;
  height: number | null;
  annotation_status: string;
  annotated_fall_start_seconds: number | null;
  annotated_fall_end_seconds: number | null;
  split: string;
  notes: string;
  available: boolean;
  availability_detail: string;
  media_url: string | null;
  thumbnail_url: string | null;
}

export interface ComponentStatus {
  name: string;
  available: boolean;
  detail: string;
  version: string | null;
}

export interface SystemStatus {
  api_version: string;
  state: "ready" | "loading_model" | "error";
  demo_mode: boolean;
  notification_mode: string;
  pose: ComponentStatus;
  pose_scorer: "sequence" | "learned" | "heuristic";
  video_classifier: ComponentStatus;
  fusion_method: string;
  sampling_fps: number;
  config_fingerprint: string;
  thresholds: {
    possible: number;
    candidate: number;
    persistence_seconds: number;
    cooldown_seconds: number;
  };
  skeleton: [number, number][];
  keypoint_names: string[];
}

export type SessionStatus = "created" | "running" | "completed" | "stopped" | "error";

export interface SessionInfo {
  session_id: string;
  video_id: string;
  status: SessionStatus;
  analysed_until_seconds: number;
  playback_seconds: number;
  error: string | null;
  created_at: string;
}

export type EventState =
  | "IDLE"
  | "POSSIBLE_EVENT"
  | "FALL_CANDIDATE"
  | "ALERTED"
  | "COOLDOWN";

export interface PoseOverlay {
  bbox: [number, number, number, number] | null;
  keypoints: ([number, number] | null)[] | null;
  person_confidence: number | null;
  track_id: number | null;
  num_people: number;
}

export interface InferenceUpdate {
  type: "inference_update";
  session_id: string;
  media_timestamp_seconds: number;
  pose_score: number | null;
  video_score: number | null;
  video_window: [number, number] | null;
  hybrid_score: number | null;
  contributing_branches: string[];
  event_state: EventState;
  overlay: PoseOverlay;
  processing_ms: number;
  repetition_count?: number;
  repetitive_motion?: boolean;
}

export interface StateTransition {
  type: "state_transition";
  session_id: string;
  media_timestamp_seconds: number;
  from_state: EventState;
  to_state: EventState;
  score: number | null;
}

export type NotificationStatus =
  | "not_configured"
  | "simulated"
  | "queued"
  | "provider_accepted"
  | "delivered"
  | "failed";

export type ReviewerFeedback = "false_positive" | "confirmed_fall";

export interface Incident {
  incident_id: string;
  session_id: string;
  video_id: string;
  media_timestamp_seconds: number;
  onset_timestamp_seconds: number | null;
  pose_score: number | null;
  video_score: number | null;
  hybrid_score: number;
  peak_hybrid_score: number | null;
  fusion_method: string;
  contributing_branches: string[];
  pose_scorer: string;
  evidence_summary: string;
  status: "awaiting_review" | "acknowledged";
  feedback: ReviewerFeedback | null;
  feedback_note: string | null;
  notification_mode: NotificationStatus;
  config_fingerprint: string;
  created_at: string;
  reviewed_at: string | null;
}

export type ServerMessage =
  | InferenceUpdate
  | StateTransition
  | { type: "potential_fall"; incident: Incident }
  | { type: "session_status"; session: SessionInfo }
  | { type: "error"; message: string };

// User-adjustable alert settings (services/api/settings.py).
export interface AlertSettings {
  candidate_threshold: number;
  possible_threshold: number;
  persistence_seconds: number;
  cooldown_seconds: number;
  is_default: boolean;
  defaults: { candidate_threshold: number; possible_threshold: number; persistence_seconds: number };
}

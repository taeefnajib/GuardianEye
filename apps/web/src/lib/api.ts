import type {
  AlertSettings,
  Incident,
  ReviewerFeedback,
  SessionInfo,
  SystemStatus,
  VideoSummary,
} from "./types";

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function wsUrl(path: string): string {
  return API_BASE.replace(/^http/, "ws") + path;
}

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(apiUrl(path), {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
      cache: "no-store",
    });
  } catch {
    throw new ApiError(0, "Inference service unreachable");
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  status: () => request<SystemStatus>("/api/status"),
  videos: () => request<VideoSummary[]>("/api/videos"),
  createSession: (videoId: string) =>
    request<SessionInfo>("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ video_id: videoId }),
    }),
  startSession: (sessionId: string) =>
    request<SessionInfo>(`/api/sessions/${sessionId}/start`, { method: "POST" }),
  stopSession: (sessionId: string) =>
    request<SessionInfo>(`/api/sessions/${sessionId}/stop`, { method: "POST" }),
  acknowledge: (incidentId: string) =>
    request<Incident>(`/api/incidents/${incidentId}/acknowledge`, { method: "POST" }),
  settings: () => request<AlertSettings>("/api/settings"),
  updateSettings: (candidate_threshold: number, persistence_seconds: number) =>
    request<AlertSettings>("/api/settings", {
      method: "PUT",
      body: JSON.stringify({ candidate_threshold, persistence_seconds }),
    }),
  resetSettings: () => request<AlertSettings>("/api/settings/reset", { method: "POST" }),
  feedback: (incidentId: string, feedback: ReviewerFeedback, note?: string) =>
    request<Incident>(`/api/incidents/${incidentId}/feedback`, {
      method: "POST",
      body: JSON.stringify({ feedback, note }),
    }),
};

import type {
  AlertSettings,
  Incident,
  ReviewerFeedback,
  SessionInfo,
  SystemStatus,
  VideoSummary,
} from "./types";

import { STATIC_DEMO } from "./demo";

export const API_BASE = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export function apiUrl(path: string): string {
  return STATIC_DEMO ? path : `${API_BASE}${path}`;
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

// ---- static showcase: recorded outputs, reviews kept in this browser tab only ----
const staticIncidents = new Map<string, Incident>();

/** Static mode: make recorded incidents reviewable (reviews live only in this tab). */
export function registerIncidents(incidents: Incident[]): Incident[] {
  return incidents.map((i) => {
    const known = staticIncidents.get(i.incident_id) ?? i;
    staticIncidents.set(i.incident_id, known);
    return known;
  });
}

async function staticJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new ApiError(res.status, `Could not load ${path}`);
  return (await res.json()) as T;
}

function staticUnavailable(): never {
  throw new ApiError(501, "Not available in the static showcase (needs the live inference service)");
}

function review(incidentId: string, change: Partial<Incident>): Promise<Incident> {
  const current = staticIncidents.get(incidentId);
  if (!current) return Promise.reject(new ApiError(404, "Incident not found"));
  const updated: Incident = { ...current, ...change, status: "acknowledged", reviewed_at: new Date().toISOString() };
  staticIncidents.set(incidentId, updated);
  return Promise.resolve(updated);
}

const staticApi = {
  status: () => staticJson<SystemStatus>("/showcase/status.json"),
  videos: () => staticJson<VideoSummary[]>("/showcase/videos.json"),
  createSession: (): Promise<SessionInfo> => staticUnavailable(),
  startSession: (): Promise<SessionInfo> => staticUnavailable(),
  stopSession: (): Promise<SessionInfo> => Promise.resolve({} as SessionInfo),
  acknowledge: (incidentId: string) => review(incidentId, {}),
  settings: (): Promise<AlertSettings> => staticUnavailable(),
  updateSettings: (): Promise<AlertSettings> => staticUnavailable(),
  resetSettings: (): Promise<AlertSettings> => staticUnavailable(),
  feedback: (incidentId: string, feedback: ReviewerFeedback, note?: string) =>
    review(incidentId, { feedback, feedback_note: note ?? null }),
};

const liveApi = {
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

export const api: typeof liveApi = STATIC_DEMO ? (staticApi as unknown as typeof liveApi) : liveApi;

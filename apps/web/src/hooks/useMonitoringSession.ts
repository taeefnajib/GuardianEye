"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { api, ApiError, registerIncidents, wsUrl } from "@/lib/api";
import { loadRecording, STATIC_DEMO } from "@/lib/demo";
import type {
  Incident,
  InferenceUpdate,
  ServerMessage,
  SessionInfo,
  StateTransition,
} from "@/lib/types";

/** Index of the last element with timestamp <= t, or -1. */
export function lastAtOrBefore<T extends { media_timestamp_seconds: number }>(items: T[], t: number): number {
  let lo = 0;
  let hi = items.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (items[mid].media_timestamp_seconds <= t + 1e-3) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function insertSorted<T extends { media_timestamp_seconds: number }>(items: T[], item: T, key?: (x: T) => string) {
  const n = items.length;
  if (n === 0 || items[n - 1].media_timestamp_seconds < item.media_timestamp_seconds) {
    items.push(item);
    return;
  }
  const idx = lastAtOrBefore(items, item.media_timestamp_seconds);
  // Deduplicate replayed messages (WS backlog can overlap the live stream).
  for (let i = Math.max(0, idx - 2); i <= Math.min(n - 1, idx + 1); i++) {
    const existing = items[i];
    if (
      Math.abs(existing.media_timestamp_seconds - item.media_timestamp_seconds) < 1e-6 &&
      (!key || key(existing) === key(item))
    ) {
      return;
    }
  }
  items.splice(idx + 1, 0, item);
}

export interface MonitoringData {
  updates: InferenceUpdate[];
  transitions: StateTransition[];
}

export type MonitorPhase = "idle" | "starting" | "monitoring" | "complete" | "error";

export function useMonitoringSession(videoRef: RefObject<HTMLVideoElement | null>, videoId: string | null) {
  const dataRef = useRef<MonitoringData>({ updates: [], transitions: [] });
  const incidentsRef = useRef<Incident[]>([]);
  const wsRef = useRef<WebSocket | null>(null);
  const sessionIdRef = useRef<string | null>(null);

  const [session, setSession] = useState<SessionInfo | null>(null);
  const [phase, setPhase] = useState<MonitorPhase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [current, setCurrent] = useState<InferenceUpdate | null>(null);
  const [revealed, setRevealed] = useState<Incident[]>([]);
  const [analysedUntil, setAnalysedUntil] = useState(0);

  const teardown = useCallback(() => {
    wsRef.current?.close();
    wsRef.current = null;
    const sid = sessionIdRef.current;
    sessionIdRef.current = null;
    if (sid && !STATIC_DEMO) api.stopSession(sid).catch(() => undefined);
    dataRef.current = { updates: [], transitions: [] };
    incidentsRef.current = [];
  }, []);

  // Tear down the session when the selected video changes or on unmount.
  useEffect(() => teardown, [videoId, teardown]);

  /** Clear all session state (call before switching video). */
  const reset = useCallback(() => {
    teardown();
    setSession(null);
    setPhase("idle");
    setError(null);
    setCurrent(null);
    setRevealed([]);
    setAnalysedUntil(0);
  }, [teardown]);

  const sendPlayback = useCallback(() => {
    const ws = wsRef.current;
    const video = videoRef.current;
    if (ws && ws.readyState === WebSocket.OPEN && video) {
      ws.send(JSON.stringify({ type: "playback", media_time: video.currentTime, playing: !video.paused }));
    }
  }, [videoRef]);

  const handleMessage = useCallback((msg: ServerMessage) => {
    switch (msg.type) {
      case "inference_update":
        insertSorted(dataRef.current.updates, msg);
        setAnalysedUntil((prev) => Math.max(prev, msg.media_timestamp_seconds));
        break;
      case "state_transition":
        insertSorted(dataRef.current.transitions, msg, (x) => `${x.from_state}>${x.to_state}`);
        break;
      case "potential_fall":
        if (!incidentsRef.current.some((i) => i.incident_id === msg.incident.incident_id)) {
          incidentsRef.current = [...incidentsRef.current, msg.incident].sort(
            (a, b) => a.media_timestamp_seconds - b.media_timestamp_seconds,
          );
        }
        break;
      case "session_status":
        setSession(msg.session);
        if (msg.session.status === "error") {
          setPhase("error");
          setError(msg.session.error ?? "Analysis failed");
        } else if (msg.session.status === "completed") {
          setPhase("complete");
        } else if (msg.session.status === "running") {
          setPhase("monitoring");
        }
        break;
      case "error":
        setError(msg.message);
        setPhase("error");
        break;
    }
  }, []);

  const start = useCallback(async () => {
    if (!videoId || sessionIdRef.current) return;
    setPhase("starting");
    setError(null);
    if (STATIC_DEMO) {
      // Replay recorded pipeline output; the reveal loop below still gates it on playback time.
      try {
        const rec = await loadRecording(videoId);
        sessionIdRef.current = `recorded-${videoId}`;
        dataRef.current = { updates: rec.updates, transitions: rec.transitions };
        incidentsRef.current = registerIncidents(rec.incidents);
        setAnalysedUntil(rec.updates.at(-1)?.media_timestamp_seconds ?? 0);
        setPhase("monitoring");
      } catch (e) {
        sessionIdRef.current = null;
        setPhase("error");
        setError(e instanceof Error ? e.message : "Could not load recorded analysis");
      }
      return;
    }
    try {
      const created = await api.createSession(videoId);
      sessionIdRef.current = created.session_id;
      setSession(created);
      const ws = new WebSocket(wsUrl(`/ws/sessions/${created.session_id}`));
      wsRef.current = ws;
      ws.onmessage = (ev) => {
        try {
          handleMessage(JSON.parse(ev.data) as ServerMessage);
        } catch {
          /* ignore malformed frames */
        }
      };
      ws.onopen = () => sendPlayback();
      ws.onerror = () => {
        setError("Lost connection to the inference service");
      };
      const started = await api.startSession(created.session_id);
      setSession(started);
      setPhase("monitoring");
    } catch (e) {
      teardown();
      setPhase("error");
      setError(e instanceof ApiError ? e.message : "Could not start monitoring");
    }
  }, [videoId, handleMessage, sendPlayback, teardown]);

  // Report playback position to the worker so analysis stays just ahead of it.
  useEffect(() => {
    const id = window.setInterval(sendPlayback, 200);
    const video = videoRef.current;
    const events = ["seeked", "play", "pause"] as const;
    events.forEach((e) => video?.addEventListener(e, sendPlayback));
    return () => {
      window.clearInterval(id);
      events.forEach((e) => video?.removeEventListener(e, sendPlayback));
    };
  }, [sendPlayback, videoRef, videoId]);

  // Reveal results only once playback reaches their media timestamp.
  useEffect(() => {
    let raf = 0;
    let lastIdx = -2;
    let lastRevealedCount = -1;
    const tick = () => {
      const video = videoRef.current;
      if (video) {
        const t = video.currentTime;
        const updates = dataRef.current.updates;
        const idx = lastAtOrBefore(updates, t);
        // Treat results older than ~1 s as stale (e.g. after seeking into an unanalysed region).
        const effective = idx >= 0 && t - updates[idx].media_timestamp_seconds < 1.0 ? idx : -1;
        if (effective !== lastIdx) {
          lastIdx = effective;
          setCurrent(effective >= 0 ? updates[effective] : null);
        }
        const reached = incidentsRef.current.filter((i) => i.media_timestamp_seconds <= t + 1e-3);
        if (reached.length !== lastRevealedCount) {
          lastRevealedCount = reached.length;
          setRevealed((prev) => {
            const known = new Map(prev.map((p) => [p.incident_id, p]));
            const merged = reached.map((r) => known.get(r.incident_id) ?? r);
            prev.forEach((p) => {
              if (!merged.some((m) => m.incident_id === p.incident_id)) merged.push(p);
            });
            return merged.sort((a, b) => a.media_timestamp_seconds - b.media_timestamp_seconds);
          });
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [videoRef, videoId]);

  const replaceIncident = useCallback((incident: Incident) => {
    incidentsRef.current = incidentsRef.current.map((i) => (i.incident_id === incident.incident_id ? incident : i));
    setRevealed((prev) => prev.map((i) => (i.incident_id === incident.incident_id ? incident : i)));
  }, []);

  return {
    dataRef,
    session,
    phase,
    error,
    current,
    incidents: revealed,
    analysedUntil,
    start,
    stop: reset,
    reset,
    replaceIncident,
  };
}

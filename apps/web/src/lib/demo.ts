/**
 * Static showcase mode (NEXT_PUBLIC_DEMO_MODE=static), for hosts that cannot
 * run the Python inference service (e.g. Vercel). The app then replays model
 * outputs recorded by `scripts/export_showcase.py` from the real pipeline,
 * in sync with video playback, and says so in the UI.
 */
import type { Incident, InferenceUpdate, ServerMessage, StateTransition } from "./types";

export const STATIC_DEMO = process.env.NEXT_PUBLIC_DEMO_MODE === "static";

export interface Recording {
  video_id: string;
  recorded_at: string;
  note: string;
  messages: ServerMessage[];
}

export async function loadRecording(videoId: string): Promise<{
  updates: InferenceUpdate[];
  transitions: StateTransition[];
  incidents: Incident[];
}> {
  const res = await fetch(`/showcase/recordings/${encodeURIComponent(videoId)}.json`);
  if (!res.ok) throw new Error(`No recorded analysis for ${videoId}`);
  const rec = (await res.json()) as Recording;
  const updates: InferenceUpdate[] = [];
  const transitions: StateTransition[] = [];
  const incidents: Incident[] = [];
  for (const m of rec.messages) {
    if (m.type === "inference_update") updates.push(m);
    else if (m.type === "state_transition") transitions.push(m);
    else if (m.type === "potential_fall") incidents.push(m.incident);
  }
  const byTime = (a: { media_timestamp_seconds: number }, b: { media_timestamp_seconds: number }) =>
    a.media_timestamp_seconds - b.media_timestamp_seconds;
  return { updates: updates.sort(byTime), transitions: transitions.sort(byTime), incidents: incidents.sort(byTime) };
}

/** Fisher–Yates shuffle (returns a new array). */
export function shuffled<T>(items: T[]): T[] {
  const a = [...items];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

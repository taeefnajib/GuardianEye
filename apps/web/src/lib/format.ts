export function formatTime(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "--:--";
  const s = Math.max(0, seconds);
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${String(m).padStart(2, "0")}:${rem.toFixed(1).padStart(4, "0")}`;
}

export function formatScore(value: number | null | undefined): string {
  return value == null ? "—" : value.toFixed(2);
}

export const EVENT_STATE_LABEL: Record<string, string> = {
  IDLE: "Idle",
  POSSIBLE_EVENT: "Possible event",
  FALL_CANDIDATE: "Fall candidate",
  ALERTED: "Potential fall detected",
  COOLDOWN: "Cooldown",
};

"use client";

import { useState } from "react";
import { api, ApiError } from "@/lib/api";
import { formatScore, formatTime } from "@/lib/format";
import type { Incident, NotificationStatus } from "@/lib/types";

const NOTIFICATION_TEXT: Record<NotificationStatus, string> = {
  not_configured: "Notifications not configured",
  simulated: "Demo notification · SMS simulated (nothing was sent)",
  queued: "Notification queued",
  provider_accepted: "Accepted by provider (delivery not confirmed)",
  delivered: "Delivery receipt received",
  failed: "Notification failed",
};

interface Props {
  incidents: Incident[];
  onJump: (t: number) => void;
  onUpdate: (incident: Incident) => void;
}

function ScoreRow({ label, value, hint }: { label: string; value: number | null; hint?: string }) {
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-28 shrink-0 text-ink-300" title={hint}>
        {label}
      </span>
      <div className="h-1.5 flex-1 overflow-hidden rounded bg-ink-700">
        {value != null && <div className="h-full rounded bg-signal" style={{ width: `${value * 100}%` }} />}
      </div>
      <span className="w-10 text-right font-mono tabular text-ink-100">{formatScore(value)}</span>
    </div>
  );
}

function IncidentCard({ incident, onJump, onUpdate, latest }: { incident: Incident; latest: boolean } & Omit<Props, "incidents">) {
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const awaiting = incident.status === "awaiting_review";

  const act = async (fn: () => Promise<Incident>) => {
    setBusy(true);
    setErr(null);
    try {
      onUpdate(await fn());
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : "Action failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <article
      className={`rounded-lg border p-3 ${
        awaiting ? (latest ? "border-alert/60 bg-alert/10" : "border-review/50 bg-review/5") : "border-ink-700 bg-ink-850"
      }`}
    >
      <header className="flex items-start justify-between gap-2">
        <div>
          <h3 className={`text-sm font-semibold ${awaiting ? "text-alert" : "text-ink-100"}`}>Potential fall detected</h3>
          <p className="text-xs text-ink-300">
            at <span className="font-mono tabular text-ink-100">{formatTime(incident.media_timestamp_seconds)}</span>
            {incident.onset_timestamp_seconds != null && (
              <> · onset {formatTime(incident.onset_timestamp_seconds)}</>
            )}
          </p>
        </div>
        <span
          className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
            awaiting ? "bg-review/15 text-review" : "bg-ink-700 text-ink-300"
          }`}
        >
          {awaiting ? "Awaiting staff review" : incident.feedback === "false_positive" ? "False positive" : incident.feedback === "confirmed_fall" ? "Reviewer confirmed" : "Acknowledged"}
        </span>
      </header>

      <div className="mt-3 space-y-1.5">
        <ScoreRow label="Hybrid score" value={incident.hybrid_score} hint={`${incident.fusion_method} fusion of: ${incident.contributing_branches.join(", ")}`} />
        <ScoreRow
          label={incident.pose_scorer === "heuristic" ? "Pose (heuristic)" : "Pose branch"}
          value={incident.pose_score}
        />
        <ScoreRow label="Video classifier" value={incident.video_score} />
      </div>

      <p className="mt-3 text-xs leading-relaxed text-ink-200">{incident.evidence_summary}</p>

      <p className="mt-2 text-[11px] text-ink-400">{NOTIFICATION_TEXT[incident.notification_mode]}</p>

      <div className="mt-3 flex flex-wrap gap-2">
        <button
          type="button"
          onClick={() => onJump(Math.max(0, (incident.onset_timestamp_seconds ?? incident.media_timestamp_seconds) - 1))}
          className="rounded border border-ink-600 px-2.5 py-1 text-xs text-ink-200 hover:bg-ink-800"
        >
          Jump to event
        </button>
        {awaiting && (
          <button
            type="button"
            disabled={busy}
            onClick={() => act(() => api.acknowledge(incident.incident_id))}
            className="rounded bg-signal px-2.5 py-1 text-xs font-semibold text-ink-950 hover:bg-signal-strong disabled:opacity-50"
          >
            Acknowledge
          </button>
        )}
        {!incident.feedback && (
          <>
            <button
              type="button"
              disabled={busy}
              onClick={() => act(() => api.feedback(incident.incident_id, "false_positive"))}
              className="rounded border border-ink-600 px-2.5 py-1 text-xs text-ink-200 hover:bg-ink-800 disabled:opacity-50"
            >
              Mark false positive
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => act(() => api.feedback(incident.incident_id, "confirmed_fall"))}
              className="rounded border border-ink-600 px-2.5 py-1 text-xs text-ink-200 hover:bg-ink-800 disabled:opacity-50"
              title="Record that a human reviewer judged this to be a fall (for evaluation)"
            >
              Reviewer confirms fall
            </button>
          </>
        )}
      </div>
      {err && <p className="mt-2 text-xs text-alert">{err}</p>}
    </article>
  );
}

export function IncidentPanel({ incidents, onJump, onUpdate }: Props) {
  const ordered = [...incidents].reverse();
  const awaiting = incidents.filter((i) => i.status === "awaiting_review").length;
  return (
    <section className="panel flex min-h-0 flex-col" aria-labelledby="incident-title">
      <div className="flex items-center justify-between border-b border-ink-700 px-4 py-3">
        <h2 id="incident-title" className="panel-title">
          Incidents
        </h2>
        <span className={`text-xs ${awaiting ? "text-review" : "text-ink-400"}`}>
          {awaiting ? `${awaiting} awaiting review` : "All clear"}
        </span>
      </div>
      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto p-3" aria-live="polite">
        {ordered.length === 0 ? (
          <div className="rounded-lg border border-dashed border-ink-700 p-4 text-center text-xs text-ink-400">
            No potential falls detected in this session.
          </div>
        ) : (
          ordered.map((i, idx) => (
            <IncidentCard key={i.incident_id} incident={i} onJump={onJump} onUpdate={onUpdate} latest={idx === 0} />
          ))
        )}
      </div>
      <p className="border-t border-ink-700 px-4 py-2 text-[10px] leading-snug text-ink-400">
        Alerts are model outputs that require human review. GuardianEye does not diagnose injury or replace emergency
        procedures.
      </p>
    </section>
  );
}

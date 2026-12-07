import { EVENT_STATE_LABEL, formatScore, formatTime } from "@/lib/format";
import type { InferenceUpdate, SessionInfo, SystemStatus, VideoSummary } from "@/lib/types";
import { LabelBadge } from "./VideoLibrary";

function Dot({ ok }: { ok: boolean }) {
  return <span className={`inline-block h-2 w-2 rounded-full ${ok ? "bg-healthy" : "bg-ink-400"}`} aria-hidden="true" />;
}

const STATE_COLOR: Record<string, string> = {
  IDLE: "text-ink-200",
  POSSIBLE_EVENT: "text-review",
  FALL_CANDIDATE: "text-review",
  ALERTED: "text-alert",
  COOLDOWN: "text-ink-300",
};

interface Props {
  status: SystemStatus | null;
  current: InferenceUpdate | null;
  session: SessionInfo | null;
  video: VideoSummary | null;
  analysedUntil: number;
}

export function StatusPanel({ status, current, session, video, analysedUntil }: Props) {
  return (
    <section className="panel" aria-labelledby="status-title">
      <div className="border-b border-ink-700 px-4 py-3">
        <h2 id="status-title" className="panel-title">
          Model evidence &amp; system status
        </h2>
      </div>
      <div className="grid gap-4 p-4 text-xs md:grid-cols-3">
        <div className="space-y-2">
          <div className="text-ink-400">Event state</div>
          <div className={`text-base font-semibold ${STATE_COLOR[current?.event_state ?? "IDLE"]}`}>
            {current ? EVENT_STATE_LABEL[current.event_state] : "—"}
          </div>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
            <dt className="text-ink-400">Hybrid score</dt>
            <dd className="font-mono tabular">{formatScore(current?.hybrid_score)}</dd>
            <dt className="text-ink-400">Pose branch</dt>
            <dd className="font-mono tabular">
              {formatScore(current?.pose_score)}
              {status?.pose_scorer === "heuristic" && <span className="ml-1 font-sans text-ink-400">(heuristic)</span>}
            </dd>
            <dt className="text-ink-400">Video classifier</dt>
            <dd className="font-mono tabular">
              {formatScore(current?.video_score)}
              {current?.video_window && (
                <span className="ml-1 font-sans text-ink-400">
                  {current.video_window[0].toFixed(1)}–{current.video_window[1].toFixed(1)} s
                </span>
              )}
            </dd>
            <dt className="text-ink-400">Contributing</dt>
            <dd>{current?.contributing_branches.join(" + ") || "—"}</dd>
            <dt className="text-ink-400">Repetitive motion</dt>
            <dd className="tabular">
              {current ? `${current.repetition_count ?? 0} reversals` : "—"}
              {current?.repetitive_motion && (
                <span className="ml-1 rounded bg-review/15 px-1 text-review" title="Exercise guard: alerts are held while the shoulders move up and down repeatedly">
                  alerts held
                </span>
              )}
            </dd>
            <dt className="text-ink-400">People in frame</dt>
            <dd className="tabular">{current ? current.overlay.num_people : "—"}</dd>
          </dl>
        </div>

        <div className="space-y-2">
          <div className="text-ink-400">Models</div>
          <ul className="space-y-1.5">
            <li className="flex items-start gap-2">
              <Dot ok={!!status?.pose.available} />
              <span>
                <span className="text-ink-100">Pose (YOLO)</span>
                <span className="block text-ink-400">{status?.pose.detail ?? "Unknown"}</span>
              </span>
            </li>
            <li className="flex items-start gap-2">
              <Dot ok={!!status?.video_classifier.available} />
              <span>
                <span className="text-ink-100">Video classifier (CNN-LSTM)</span>
                <span className="block text-ink-400">
                  {status?.video_classifier.available
                    ? `${status.video_classifier.detail}${status.video_classifier.version ? ` · ${status.video_classifier.version}` : ""}`
                    : `Unavailable — ${status?.video_classifier.detail ?? "unknown"}`}
                </span>
              </span>
            </li>
            <li className="flex items-start gap-2">
              <Dot ok={!!status} />
              <span>
                <span className="text-ink-100">Fusion</span>
                <span className="block text-ink-400">
                  {status ? `${status.fusion_method} · pose scorer: ${status.pose_scorer}` : "—"}
                </span>
              </span>
            </li>
          </ul>
          {status && (
            <div className="text-ink-400">
              Sampling {status.sampling_fps} fps · thresholds {status.thresholds.possible}/{status.thresholds.candidate} ·
              persistence {status.thresholds.persistence_seconds}s · cooldown {status.thresholds.cooldown_seconds}s
              <span className="block">
                config {status.config_fingerprint} · thresholds are not clinically validated
              </span>
            </div>
          )}
        </div>

        <div className="space-y-2">
          <div className="text-ink-400">Selected video</div>
          {video ? (
            <div className="space-y-1">
              <div className="font-medium text-ink-100">{video.title}</div>
              <div className="flex flex-wrap items-center gap-1.5">
                <LabelBadge label={video.activity_label} />
                <span className="text-ink-400">{video.split} split</span>
              </div>
              <div className="text-ink-300">
                {video.dataset_name} · subject {video.subject_id} · {formatTime(video.duration_seconds)}
                {video.fps ? ` · ${video.fps.toFixed(0)} fps` : ""}
              </div>
              <div className="text-ink-400">
                Licence: {video.licence}
                {video.source_url !== "Unknown" && (
                  <>
                    {" · "}
                    <a href={video.source_url} target="_blank" rel="noreferrer" className="text-signal hover:underline">
                      source
                    </a>
                  </>
                )}
              </div>
              {video.annotated_fall_start_seconds != null && (
                <div className="text-ink-400">
                  Dataset annotation: fall {formatTime(video.annotated_fall_start_seconds)}–
                  {formatTime(video.annotated_fall_end_seconds)}
                </div>
              )}
              {session && (
                <div className="text-ink-400">
                  Session {session.status} · analysed to {formatTime(analysedUntil)}
                  {current && <> · {current.processing_ms.toFixed(0)} ms/frame</>}
                </div>
              )}
            </div>
          ) : (
            <div className="text-ink-400">None</div>
          )}
        </div>
      </div>
    </section>
  );
}

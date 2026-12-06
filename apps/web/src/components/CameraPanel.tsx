"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { apiUrl } from "@/lib/api";
import { formatTime } from "@/lib/format";
import type { Incident, InferenceUpdate, VideoSummary } from "@/lib/types";

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  video: VideoSummary | null;
  current: InferenceUpdate | null;
  skeleton: [number, number][];
  incidents: Incident[];
  analysedUntil: number;
  alertActive: boolean;
  monitoring: boolean;
  canMonitor: boolean;
  onPlayRequest: () => void;
}

function displayedRect(video: HTMLVideoElement) {
  const cw = video.clientWidth;
  const ch = video.clientHeight;
  const vw = video.videoWidth || 16;
  const vh = video.videoHeight || 9;
  const scale = Math.min(cw / vw, ch / vh);
  const w = vw * scale;
  const h = vh * scale;
  return { x: (cw - w) / 2, y: (ch - h) / 2, w, h };
}

export function CameraPanel({
  videoRef,
  video,
  current,
  skeleton,
  incidents,
  analysedUntil,
  alertActive,
  monitoring,
  canMonitor,
  onPlayRequest,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(video?.duration_seconds ?? 0); // panel is keyed by video id
  const [showOverlay, setShowOverlay] = useState(true);
  const [mediaError, setMediaError] = useState<string | null>(null);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const el = videoRef.current;
    if (!canvas || !el) return;
    const dpr = window.devicePixelRatio || 1;
    const cw = el.clientWidth;
    const ch = el.clientHeight;
    if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
      canvas.width = Math.round(cw * dpr);
      canvas.height = Math.round(ch * dpr);
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    if (!showOverlay || !current?.overlay.bbox) return;
    const r = displayedRect(el);
    const px = (x: number) => r.x + x * r.w;
    const py = (y: number) => r.y + y * r.h;
    const state = current.event_state;
    const color =
      state === "ALERTED" ? "#ef5350" : state === "FALL_CANDIDATE" || state === "POSSIBLE_EVENT" ? "#f5b041" : "#2dd4bf";

    const [x1, y1, x2, y2] = current.overlay.bbox;
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.strokeRect(px(x1), py(y1), px(x2) - px(x1), py(y2) - py(y1));
    ctx.font = "600 11px var(--font-geist-mono), monospace";
    const label = `person ${current.overlay.person_confidence?.toFixed(2) ?? ""}${
      current.overlay.track_id != null ? ` · id ${current.overlay.track_id}` : ""
    }`;
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = "rgba(7,11,20,0.75)";
    ctx.fillRect(px(x1), py(y1) - 16, tw, 16);
    ctx.fillStyle = color;
    ctx.fillText(label, px(x1) + 4, py(y1) - 4);

    const kps = current.overlay.keypoints;
    if (kps) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(45,212,191,0.85)";
      for (const [a, b] of skeleton) {
        const pa = kps[a];
        const pb = kps[b];
        if (!pa || !pb) continue; // only draw where keypoint confidence is sufficient
        ctx.beginPath();
        ctx.moveTo(px(pa[0]), py(pa[1]));
        ctx.lineTo(px(pb[0]), py(pb[1]));
        ctx.stroke();
      }
      ctx.fillStyle = "#e6ebf3";
      for (const p of kps) {
        if (!p) continue;
        ctx.beginPath();
        ctx.arc(px(p[0]), py(p[1]), 2.5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }, [current, showOverlay, skeleton, videoRef]);

  useEffect(() => {
    draw();
  }, [draw]);

  useEffect(() => {
    const el = videoRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => draw());
    ro.observe(el);
    return () => ro.disconnect();
  }, [draw, videoRef]);

  const togglePlay = async () => {
    const el = videoRef.current;
    if (!el) return;
    if (el.paused) {
      if (!monitoring && canMonitor) onPlayRequest();
      try {
        await el.play();
      } catch {
        /* autoplay restrictions or media error are reported via onError */
      }
    } else {
      el.pause();
    }
  };

  const restart = () => {
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = 0;
  };

  const seek = (value: number) => {
    const el = videoRef.current;
    if (el) el.currentTime = value;
  };

  const dur = duration || 0;
  const pct = (t: number) => (dur > 0 ? `${Math.min(100, (t / dur) * 100)}%` : "0%");
  const annStart = video?.annotated_fall_start_seconds;
  const annEnd = video?.annotated_fall_end_seconds;

  return (
    <section
      className={`panel overflow-hidden transition-[border-color,box-shadow] duration-500 ${
        alertActive ? "border-alert/70 shadow-[0_0_0_1px_rgba(239,83,80,0.35)]" : ""
      }`}
      aria-label="Camera panel"
    >
      <div className="relative aspect-video max-h-[58vh] w-full bg-black">
        {video?.media_url ? (
          <video
            key={video.video_id}
            ref={videoRef}
            src={apiUrl(video.media_url)}
            className="absolute inset-0 h-full w-full object-contain"
            preload="auto"
            playsInline
            muted
            onPlay={() => setPlaying(true)}
            onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)}
            onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
            onLoadedMetadata={(e) => {
              setDuration(e.currentTarget.duration);
              draw();
            }}
            onError={() => setMediaError("This video could not be played (missing file or unsupported format).")}
          />
        ) : (
          <div className="absolute inset-0 flex items-center justify-center text-sm text-ink-400">
            Select a test video to begin
          </div>
        )}
        <canvas ref={canvasRef} className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden="true" />
        <div className="pointer-events-none absolute left-3 top-3 flex gap-2 text-[10px] font-semibold tracking-widest">
          <span className="rounded bg-black/60 px-2 py-1 text-ink-200">DEMO VIDEO</span>
          {monitoring && <span className="rounded bg-black/60 px-2 py-1 text-signal">● ANALYSING</span>}
        </div>
        {video && (
          <div className="pointer-events-none absolute right-3 top-3 rounded bg-black/60 px-2 py-1 font-mono text-xs text-ink-200 tabular">
            {formatTime(time)} / {formatTime(dur)}
          </div>
        )}
        {mediaError && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/80 p-6 text-center text-sm text-alert">
            {mediaError}
          </div>
        )}
      </div>

      <div className="space-y-2 border-t border-ink-700 px-4 py-3">
        <div className="relative h-5">
          {/* Analysed range, dataset annotation band and incident markers sit behind the range input. */}
          <div className="absolute inset-x-0 top-2 h-1 rounded bg-ink-700" />
          <div className="absolute left-0 top-2 h-1 rounded bg-signal-dim" style={{ width: pct(analysedUntil) }} />
          {annStart != null && annEnd != null && (
            <div
              className="absolute top-1 h-3 rounded-sm border border-review/40 bg-review/15"
              style={{ left: pct(annStart), width: `calc(${pct(annEnd)} - ${pct(annStart)})` }}
              title="Dataset fall annotation (ground truth, for evaluation)"
            />
          )}
          {incidents.map((i) => (
            <div
              key={i.incident_id}
              className="absolute top-0 h-5 w-0.5 bg-alert"
              style={{ left: pct(i.media_timestamp_seconds) }}
              title={`Potential fall at ${formatTime(i.media_timestamp_seconds)}`}
            />
          ))}
          <input
            type="range"
            min={0}
            max={dur || 0}
            step={0.05}
            value={Math.min(time, dur || 0)}
            onChange={(e) => seek(Number(e.target.value))}
            disabled={!video}
            aria-label="Seek"
            className="absolute inset-0 w-full cursor-pointer appearance-none bg-transparent accent-signal"
          />
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={togglePlay}
            disabled={!video?.available}
            className="rounded-md bg-signal px-4 py-1.5 text-sm font-semibold text-ink-950 hover:bg-signal-strong disabled:opacity-40"
          >
            {playing ? "Pause" : monitoring ? "Play" : "Play & monitor"}
          </button>
          <button
            type="button"
            onClick={restart}
            disabled={!video}
            className="rounded-md border border-ink-600 px-3 py-1.5 text-sm text-ink-200 hover:bg-ink-800 disabled:opacity-40"
          >
            Restart
          </button>
          <label className="ml-auto flex cursor-pointer items-center gap-2 text-xs text-ink-300">
            <input
              type="checkbox"
              checked={showOverlay}
              onChange={(e) => setShowOverlay(e.target.checked)}
              className="accent-signal"
            />
            Pose overlay
          </label>
          <span className="flex items-center gap-1.5 text-[11px] text-ink-400">
            <span className="inline-block h-2 w-3 rounded-sm bg-signal-dim" /> analysed
            <span className="ml-2 inline-block h-2 w-3 rounded-sm border border-review/40 bg-review/15" /> dataset annotation
            <span className="ml-2 inline-block h-2 w-0.5 bg-alert" /> detection
          </span>
        </div>
      </div>
    </section>
  );
}

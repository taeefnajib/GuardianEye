"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { lastAtOrBefore, type MonitoringData } from "@/hooks/useMonitoringSession";
import type { Incident } from "@/lib/types";

const WINDOW_SECONDS = 20;

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  dataRef: RefObject<MonitoringData>;
  incidents: Incident[];
  thresholds: { possible: number; candidate: number } | null;
  active: boolean;
}

/**
 * Detection activity waveform: the hybrid detection score over the last
 * WINDOW_SECONDS of media time, revealed in step with playback. It is an AI
 * detection signal - not an ECG and not a vital-sign measurement.
 */
export function DetectionActivity({ videoRef, dataRef, incidents, thresholds, active }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [showBranches, setShowBranches] = useState(true);
  const incidentsRef = useRef(incidents);
  useEffect(() => {
    incidentsRef.current = incidents;
  }, [incidents]);

  useEffect(() => {
    let raf = 0;
    const draw = () => {
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = window.devicePixelRatio || 1;
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }
        const ctx = canvas.getContext("2d");
        if (ctx) render(ctx, w, h, dpr);
      }
      raf = requestAnimationFrame(draw);
    };

    const render = (ctx: CanvasRenderingContext2D, w: number, h: number, dpr: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const padTop = 10;
      const padBottom = 18;
      const plotH = h - padTop - padBottom;
      const now = videoRef.current?.currentTime ?? 0;
      const t0 = now - WINDOW_SECONDS;
      const x = (t: number) => ((t - t0) / WINDOW_SECONDS) * w;
      const y = (v: number) => padTop + (1 - v) * plotH;

      // Grid: one vertical line per 2 s of media time.
      ctx.strokeStyle = "rgba(43,59,87,0.45)";
      ctx.lineWidth = 1;
      for (let t = Math.ceil(t0 / 2) * 2; t <= now; t += 2) {
        ctx.beginPath();
        ctx.moveTo(x(t), padTop);
        ctx.lineTo(x(t), padTop + plotH);
        ctx.stroke();
        if (t >= 0) {
          ctx.fillStyle = "#6b7a94";
          ctx.font = "10px var(--font-geist-mono), monospace";
          ctx.fillText(`${t.toFixed(0)}s`, x(t) + 3, h - 5);
        }
      }

      if (thresholds) {
        const lines: [number, string, string][] = [
          [thresholds.possible, "rgba(245,176,65,0.35)", "review"],
          [thresholds.candidate, "rgba(239,83,80,0.4)", "candidate"],
        ];
        ctx.setLineDash([4, 4]);
        for (const [v, color, label] of lines) {
          ctx.strokeStyle = color;
          ctx.beginPath();
          ctx.moveTo(0, y(v));
          ctx.lineTo(w, y(v));
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.font = "10px var(--font-geist-mono), monospace";
          ctx.fillText(`${label} ${v.toFixed(2)}`, w - 92, y(v) - 3);
        }
        ctx.setLineDash([]);
      }

      // Baseline: flat, low line whenever there is no detection evidence.
      ctx.strokeStyle = "rgba(45,212,191,0.25)";
      ctx.beginPath();
      ctx.moveTo(0, y(0));
      ctx.lineTo(w, y(0));
      ctx.stroke();

      const updates = dataRef.current?.updates ?? [];
      const end = lastAtOrBefore(updates, now);
      let start = lastAtOrBefore(updates, t0);
      start = Math.max(0, start);
      if (end >= start && end >= 0) {
        const slice = updates.slice(start, end + 1);
        const segments = (key: "hybrid_score" | "pose_score" | "video_score") => {
          // Split into contiguous runs; gaps (missing score or >1 s apart) break the line.
          const out: [number, number][][] = [];
          let run: [number, number][] = [];
          for (let i = 0; i < slice.length; i++) {
            const u = slice[i];
            const v = u[key];
            const gap = i > 0 && u.media_timestamp_seconds - slice[i - 1].media_timestamp_seconds > 1.0;
            if (v == null || gap) {
              if (run.length) out.push(run);
              run = [];
              if (v == null) continue;
            }
            run.push([x(u.media_timestamp_seconds), y(v)]);
          }
          if (run.length) out.push(run);
          return out;
        };
        const series = (key: "hybrid_score" | "pose_score" | "video_score", color: string, width: number, fill: boolean) => {
          for (const run of segments(key)) {
            if (fill && run.length > 1) {
              const grad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
              grad.addColorStop(0, "rgba(45,212,191,0.28)");
              grad.addColorStop(1, "rgba(45,212,191,0.0)");
              ctx.fillStyle = grad;
              ctx.beginPath();
              ctx.moveTo(run[0][0], y(0));
              run.forEach(([px, py]) => ctx.lineTo(px, py));
              ctx.lineTo(run[run.length - 1][0], y(0));
              ctx.closePath();
              ctx.fill();
            }
            ctx.strokeStyle = color;
            ctx.lineWidth = width;
            ctx.lineJoin = "round";
            ctx.beginPath();
            run.forEach(([px, py], i) => (i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py)));
            ctx.stroke();
          }
        };
        if (showBranches) {
          series("pose_score", "rgba(147,161,184,0.55)", 1, false);
          series("video_score", "rgba(14,165,233,0.6)", 1, false);
        }
        series("hybrid_score", "#2dd4bf", 2, true);

        // Highlight segments above the review threshold.
        if (thresholds) {
          for (let i = 1; i < slice.length; i++) {
            const a = slice[i - 1];
            const b = slice[i];
            if (a.hybrid_score == null || b.hybrid_score == null) continue;
            const v = Math.max(a.hybrid_score, b.hybrid_score);
            if (v < thresholds.possible) continue;
            ctx.strokeStyle = b.event_state === "ALERTED" || a.event_state === "ALERTED" ? "#ef5350" : "#f5b041";
            ctx.lineWidth = 2.5;
            ctx.beginPath();
            ctx.moveTo(x(a.media_timestamp_seconds), y(a.hybrid_score));
            ctx.lineTo(x(b.media_timestamp_seconds), y(b.hybrid_score));
            ctx.stroke();
          }
        }
      }

      // Incident markers aligned to media time.
      for (const inc of incidentsRef.current) {
        const t = inc.media_timestamp_seconds;
        if (t < t0 || t > now) continue;
        ctx.strokeStyle = "#ef5350";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x(t), padTop);
        ctx.lineTo(x(t), padTop + plotH);
        ctx.stroke();
        ctx.fillStyle = "#ef5350";
        ctx.font = "600 10px var(--font-geist-sans), sans-serif";
        ctx.fillText("Potential fall", Math.min(x(t) + 4, w - 70), padTop + 10);
      }

      // Playhead.
      ctx.strokeStyle = "rgba(230,235,243,0.6)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(w - 1, padTop);
      ctx.lineTo(w - 1, padTop + plotH);
      ctx.stroke();
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [dataRef, videoRef, thresholds, showBranches]);

  return (
    <section className="panel" aria-labelledby="activity-title">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ink-700 px-4 py-2.5">
        <div className="flex items-baseline gap-3">
          <h2 id="activity-title" className="panel-title">
            Detection activity
          </h2>
          <span className="text-[11px] text-ink-400">
            AI detection signal (hybrid score) — not an ECG or vital-sign measurement
          </span>
        </div>
        <div className="flex items-center gap-3 text-[11px] text-ink-300">
          <span className="flex items-center gap-1">
            <span className="inline-block h-0.5 w-4 bg-signal" /> hybrid
          </span>
          {showBranches && (
            <>
              <span className="flex items-center gap-1">
                <span className="inline-block h-0.5 w-4 bg-ink-300/60" /> pose
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-0.5 w-4 bg-sky-500/70" /> video
              </span>
            </>
          )}
          <label className="flex cursor-pointer items-center gap-1.5">
            <input
              type="checkbox"
              checked={showBranches}
              onChange={(e) => setShowBranches(e.target.checked)}
              className="accent-signal"
            />
            branch scores
          </label>
        </div>
      </div>
      <div className="relative h-36 px-2 py-1">
        <canvas ref={canvasRef} className="h-full w-full" role="img" aria-label="Detection activity over the last 20 seconds of video" />
        {!active && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-xs text-ink-400">
            Idle — start monitoring to stream detection activity
          </div>
        )}
      </div>
    </section>
  );
}

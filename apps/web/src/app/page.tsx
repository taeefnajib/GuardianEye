"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CameraPanel } from "@/components/CameraPanel";
import { DetectionActivity } from "@/components/DetectionActivity";
import { Header, type SystemState } from "@/components/Header";
import { IncidentPanel } from "@/components/IncidentPanel";
import { SettingsPanel } from "@/components/SettingsPanel";
import { StatusPanel } from "@/components/StatusPanel";
import { VideoLibrary } from "@/components/VideoLibrary";
import { useMonitoringSession } from "@/hooks/useMonitoringSession";
import { api, ApiError } from "@/lib/api";
import { shuffled, STATIC_DEMO } from "@/lib/demo";
import { formatTime } from "@/lib/format";
import type { AlertSettings, SystemStatus, VideoSummary } from "@/lib/types";

export default function Dashboard() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [videos, setVideos] = useState<VideoSummary[]>([]);
  const [videosLoading, setVideosLoading] = useState(true);
  const [videosError, setVideosError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState<Set<string>>(new Set());
  const [settings, setSettings] = useState<AlertSettings | null>(null);
  const [settingsError, setSettingsError] = useState<string | null>(null);

  const openSettings = async () => {
    try {
      setSettingsError(null);
      setSettings(await api.settings());
    } catch (e) {
      setSettingsError(e instanceof ApiError ? e.message : "Could not load settings");
    }
  };

  const monitor = useMonitoringSession(videoRef, selectedId);
  const selected = useMemo(() => videos.find((v) => v.video_id === selectedId) ?? null, [videos, selectedId]);

  // Poll system status (model loading happens in the background on the API) and
  // load the catalogue once the service is reachable.
  const reloadVideosRef = useRef(true);
  useEffect(() => {
    let cancelled = false;
    let timer: number;
    const poll = async () => {
      try {
        const s = await api.status();
        if (cancelled) return;
        setStatus(s);
        setStatusError(null);
        if (reloadVideosRef.current) {
          try {
            // Random order on every visit, so falls and non-falls are not grouped.
            const list = shuffled(await api.videos());
            if (cancelled) return;
            reloadVideosRef.current = false;
            setVideos(list);
            setVideosError(null);
            setSelectedId((prev) => prev ?? list.find((v) => v.available)?.video_id ?? null);
          } catch (e) {
            setVideosError(e instanceof ApiError ? e.message : "Could not load catalogue");
          } finally {
            setVideosLoading(false);
          }
        }
        timer = window.setTimeout(poll, s.state === "loading_model" || reloadVideosRef.current ? 1500 : 10000);
      } catch (e) {
        if (cancelled) return;
        setStatusError(e instanceof ApiError ? e.message : "Inference service unreachable");
        setVideosLoading(false);
        reloadVideosRef.current = true;
        timer = window.setTimeout(poll, 3000);
      }
    };
    poll();
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, []);

  const activeAlert = monitor.incidents
    .filter((i) => i.status === "awaiting_review" && !dismissed.has(i.incident_id))
    .at(-1);

  const systemState: SystemState = statusError
    ? "Offline"
    : !status || status.state === "loading_model"
      ? "Loading model"
      : status.state === "error" || monitor.phase === "error"
        ? "Error"
        : activeAlert
          ? "Alert"
          : monitor.phase === "monitoring" || monitor.phase === "starting"
            ? "Monitoring"
            : "Ready";

  const canMonitor = status?.state === "ready" && !!selected?.available;
  const monitoringActive = monitor.phase !== "idle" && monitor.phase !== "error";

  const jumpTo = (t: number) => {
    const v = videoRef.current;
    if (v) v.currentTime = t;
  };

  return (
    <div className="flex min-h-screen flex-col">
      <Header
        state={systemState}
        detail={statusError ?? (status?.state === "error" ? status.pose.detail : monitor.error ?? undefined)}
        onOpenSettings={statusError || STATIC_DEMO ? undefined : openSettings}
      />

      {STATIC_DEMO && (
        <div className="border-b border-signal/30 bg-signal/10 px-6 py-2 text-xs text-ink-200">
          <strong className="font-semibold text-signal">Showcase mode.</strong> This hosted demo replays model outputs
          recorded from the GuardianEye pipeline on these clips (held-out test subjects), revealed in sync with
          playback. Live inference and alert settings need the local inference service. Reviews are kept in this tab
          only.
        </div>
      )}

      {settings && (
        <SettingsPanel
          initial={settings}
          onClose={() => setSettings(null)}
          onSaved={(s) =>
            setStatus((prev) =>
              prev
                ? {
                    ...prev,
                    thresholds: {
                      ...prev.thresholds,
                      possible: s.possible_threshold,
                      candidate: s.candidate_threshold,
                      persistence_seconds: s.persistence_seconds,
                    },
                  }
                : prev,
            )
          }
        />
      )}
      {settingsError && (
        <div className="border-b border-ink-700 bg-ink-900 px-6 py-2 text-xs text-alert">{settingsError}</div>
      )}

      {activeAlert && (
        <div
          role="alert"
          className="flex flex-wrap items-center gap-3 border-b border-alert/40 bg-alert-dim/60 px-6 py-2.5 text-sm"
        >
          <span className="h-2.5 w-2.5 rounded-full bg-alert" aria-hidden="true" />
          <strong className="font-semibold text-ink-100">Potential fall detected</strong>
          <span className="text-ink-200">
            at {formatTime(activeAlert.media_timestamp_seconds)} · hybrid score {activeAlert.hybrid_score.toFixed(2)} ·
            awaiting staff review
          </span>
          <span className="rounded bg-ink-900/70 px-2 py-0.5 text-xs text-review">Demo notification · SMS simulated</span>
          <button
            type="button"
            onClick={() => setDismissed((d) => new Set(d).add(activeAlert.incident_id))}
            className="ml-auto rounded border border-ink-500/50 px-2.5 py-1 text-xs text-ink-100 hover:bg-ink-800"
          >
            Dismiss banner
          </button>
        </div>
      )}

      {(statusError || monitor.error || status?.state === "error") && (
        <div className="border-b border-ink-700 bg-ink-900 px-6 py-2 text-xs text-alert">
          {statusError
            ? `${statusError}. Start the API with: python -m uvicorn services.api.main:app --port 8000`
            : status?.state === "error"
              ? `Model loading failed: ${status.pose.detail}`
              : monitor.error}
        </div>
      )}

      <main className="grid flex-1 gap-4 p-4 lg:grid-cols-[280px_minmax(0,1fr)_340px] xl:p-6">
        <div className="flex min-h-0 flex-col gap-4 lg:max-h-[calc(100vh-110px)]">
          <VideoLibrary
            videos={videos}
            selectedId={selectedId}
            onSelect={(id) => {
              if (id === selectedId) return;
              monitor.reset();
              setSelectedId(id);
            }}
            loading={videosLoading}
            error={videosError}
          />
        </div>

        <div className="flex min-w-0 flex-col gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <div className="min-w-0 flex-1">
              <h1 className="truncate text-base font-semibold">{selected?.title ?? "No video selected"}</h1>
              <p className="text-xs text-ink-400">
                {selected
                  ? `${selected.dataset_name} · ${selected.camera_view} · ${selected.licence}`
                  : "Choose a clip from the test video library"}
              </p>
            </div>
            {monitoringActive ? (
              <button
                type="button"
                onClick={monitor.stop}
                className="rounded-md border border-ink-600 px-3 py-1.5 text-sm text-ink-200 hover:bg-ink-800"
              >
                Stop monitoring
              </button>
            ) : (
              <button
                type="button"
                onClick={async () => {
                  await monitor.start();
                  videoRef.current?.play().catch(() => undefined);
                }}
                disabled={!canMonitor}
                className="rounded-md bg-signal px-3 py-1.5 text-sm font-semibold text-ink-950 hover:bg-signal-strong disabled:opacity-40"
              >
                Start monitoring
              </button>
            )}
          </div>

          <CameraPanel
            key={selectedId ?? "none"}
            videoRef={videoRef}
            video={selected}
            current={monitor.current}
            skeleton={status?.skeleton ?? []}
            incidents={monitor.incidents}
            analysedUntil={monitor.analysedUntil}
            alertActive={!!activeAlert}
            monitoring={monitoringActive}
            canMonitor={canMonitor}
            onPlayRequest={monitor.start}
          />

          <DetectionActivity
            videoRef={videoRef}
            dataRef={monitor.dataRef}
            incidents={monitor.incidents}
            thresholds={status ? status.thresholds : null}
            active={monitoringActive}
          />

          <StatusPanel
            status={status}
            current={monitor.current}
            session={monitor.session}
            video={selected}
            analysedUntil={monitor.analysedUntil}
          />
        </div>

        <div className="flex min-h-0 flex-col gap-4 lg:max-h-[calc(100vh-110px)]">
          <IncidentPanel incidents={monitor.incidents} onJump={jumpTo} onUpdate={monitor.replaceIncident} />
        </div>
      </main>

      <footer className="border-t border-ink-700 px-6 py-3 text-[11px] text-ink-400">
        GuardianEye is a decision-support prototype for demonstration with public research datasets. It is not a medical
        device, does not diagnose injury, and does not replace staff observation or emergency procedures.
      </footer>
    </div>
  );
}

"use client";

import { apiUrl } from "@/lib/api";
import { formatTime } from "@/lib/format";
import type { ActivityLabel, VideoSummary } from "@/lib/types";

const LABEL_STYLE: Record<ActivityLabel, string> = {
  Fall: "border-review/50 text-review bg-review/10",
  "Non-fall": "border-signal/40 text-signal bg-signal/10",
  Unknown: "border-ink-600 text-ink-300 bg-ink-800",
};

export function LabelBadge({ label }: { label: ActivityLabel }) {
  return (
    <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${LABEL_STYLE[label]}`}>
      {label === "Unknown" ? "Unknown / unverified" : label}
    </span>
  );
}

interface Props {
  videos: VideoSummary[];
  selectedId: string | null;
  onSelect: (id: string) => void;
  loading: boolean;
  error: string | null;
}

export function VideoLibrary({ videos, selectedId, onSelect, loading, error }: Props) {
  return (
    <section className="panel flex min-h-0 flex-col" aria-labelledby="library-title">
      <div className="flex items-center justify-between border-b border-ink-700 px-4 py-3">
        <h2 id="library-title" className="panel-title">
          Test video library
        </h2>
        <span className="text-xs text-ink-400 tabular">{videos.length} clips</span>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto p-2">
        {loading && <p className="p-3 text-sm text-ink-300">Loading catalogue…</p>}
        {error && <p className="p-3 text-sm text-alert">{error}</p>}
        {!loading && !error && videos.length === 0 && (
          <p className="p-3 text-sm text-ink-300">
            No demo videos in the catalogue. Run <code className="text-signal">scripts/prepare_demo_videos.py</code> after
            obtaining a dataset (see docs/dataset-catalogue.md).
          </p>
        )}
        <ul className="space-y-1.5">
          {videos.map((v) => {
            const selected = v.video_id === selectedId;
            return (
              <li key={v.video_id}>
                <button
                  type="button"
                  disabled={!v.available}
                  onClick={() => onSelect(v.video_id)}
                  aria-pressed={selected}
                  className={`flex w-full gap-3 rounded-lg border p-2 text-left transition-colors ${
                    selected
                      ? "border-signal/60 bg-signal/10"
                      : "border-transparent hover:border-ink-600 hover:bg-ink-800"
                  } disabled:cursor-not-allowed disabled:opacity-50`}
                >
                  <div className="relative aspect-video w-24 shrink-0 overflow-hidden rounded bg-ink-800">
                    {v.thumbnail_url && (
                      // eslint-disable-next-line @next/next/no-img-element
                      <img src={apiUrl(v.thumbnail_url)} alt="" className="h-full w-full object-cover" loading="lazy" />
                    )}
                    <span className="absolute bottom-0.5 right-0.5 rounded bg-black/70 px-1 text-[10px] tabular text-ink-100">
                      {formatTime(v.duration_seconds)}
                    </span>
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="line-clamp-2 text-sm font-medium leading-snug text-ink-100" title={v.title}>{v.title}</div>
                    <div className="mt-0.5 truncate text-xs text-ink-400">{v.dataset_name}</div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5">
                      <LabelBadge label={v.activity_label} />
                      <span className="text-[10px] uppercase tracking-wide text-ink-400">{splitLabel(v.split)}</span>
                      {!v.available && <span className="text-[10px] text-alert">{v.availability_detail}</span>}
                    </div>
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      </div>
    </section>
  );
}

function splitLabel(split: string): string {
  // "external" = a different dataset never used in training (cross-dataset test).
  return split === "external" ? "external test" : `${split} split`;
}

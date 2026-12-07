"use client";

import { useState } from "react";
import { api, ApiError } from "@/lib/api";
import type { AlertSettings } from "@/lib/types";

const PERSISTENCE_OPTIONS = [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3];

/**
 * Alert threshold settings. The defaults were tuned on validation data; any
 * change is a trade-off between false alarms and missed falls, and applies to
 * monitoring sessions started after saving.
 */
export function SettingsPanel({
  initial,
  onClose,
  onSaved,
}: {
  initial: AlertSettings;
  onClose: () => void;
  onSaved: (s: AlertSettings) => void;
}) {
  const [threshold, setThreshold] = useState(initial.candidate_threshold);
  const [persistence, setPersistence] = useState(initial.persistence_seconds);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const d = initial.defaults;
  const dirty = threshold !== initial.candidate_threshold || persistence !== initial.persistence_seconds;
  const delta = threshold - d.candidate_threshold;

  const run = async (fn: () => Promise<AlertSettings>) => {
    setBusy(true);
    setError(null);
    try {
      const s = await fn();
      onSaved(s);
      onClose();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not save settings");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 p-4 pt-20"
      role="dialog"
      aria-modal="true"
      aria-labelledby="settings-title"
      onKeyDown={(e) => e.key === "Escape" && onClose()}
    >
      <div className="w-full max-w-md rounded-lg border border-ink-600 bg-ink-900 p-5 shadow-xl">
        <div className="mb-4 flex items-center justify-between">
          <h2 id="settings-title" className="text-base font-semibold text-ink-100">
            Alert settings
          </h2>
          <button type="button" onClick={onClose} className="rounded px-2 py-1 text-sm text-ink-300 hover:bg-ink-800">
            Close
          </button>
        </div>

        <label htmlFor="threshold" className="flex items-baseline justify-between text-sm text-ink-200">
          <span>Alert threshold (hybrid detection score)</span>
          <span className="tabular text-lg font-semibold text-signal">{threshold.toFixed(2)}</span>
        </label>
        <input
          id="threshold"
          type="range"
          min={0.3}
          max={0.99}
          step={0.01}
          value={threshold}
          onChange={(e) => setThreshold(Number(e.target.value))}
          className="mt-2 w-full accent-teal-400"
        />
        <div className="mt-1 flex justify-between text-[11px] text-ink-400">
          <span>0.30 · more alerts</span>
          <span>tuned default {d.candidate_threshold.toFixed(2)}</span>
          <span>fewer alerts · 0.99</span>
        </div>

        <label htmlFor="persistence" className="mt-5 block text-sm text-ink-200">
          Score must stay above the threshold for
        </label>
        <select
          id="persistence"
          value={persistence}
          onChange={(e) => setPersistence(Number(e.target.value))}
          className="mt-1.5 w-full rounded border border-ink-600 bg-ink-800 px-2 py-1.5 text-sm text-ink-100"
        >
          {PERSISTENCE_OPTIONS.map((p) => (
            <option key={p} value={p}>
              {p} s{p === d.persistence_seconds ? " (tuned default)" : ""}
            </option>
          ))}
        </select>

        <p
          className={`mt-4 rounded border px-3 py-2 text-xs leading-relaxed ${
            Math.abs(delta) < 0.005
              ? "border-ink-700 text-ink-300"
              : delta > 0
                ? "border-review/40 bg-review/10 text-review"
                : "border-signal/40 bg-signal/10 text-signal"
          }`}
        >
          {Math.abs(delta) < 0.005
            ? "Using the threshold tuned on validation data."
            : delta > 0
              ? "Higher than the tuned value: fewer false alarms, but real falls are more likely to be missed."
              : "Lower than the tuned value: falls are caught more readily, but expect more false alarms."}{" "}
          A &ldquo;possible event&rdquo; is shown at {Math.max(0.05, threshold - 0.1).toFixed(2)}. Changes apply the next
          time you press Start monitoring. Thresholds are not clinically validated.
        </p>

        {error && <p className="mt-3 text-xs text-alert">{error}</p>}

        <div className="mt-5 flex items-center justify-between gap-2">
          <button
            type="button"
            disabled={busy || initial.is_default}
            onClick={() => run(api.resetSettings)}
            className="rounded border border-ink-600 px-3 py-1.5 text-sm text-ink-200 hover:bg-ink-800 disabled:opacity-40"
          >
            Reset to tuned defaults
          </button>
          <button
            type="button"
            disabled={busy || !dirty}
            onClick={() => run(() => api.updateSettings(threshold, persistence))}
            className="rounded bg-signal px-4 py-1.5 text-sm font-medium text-ink-950 hover:bg-signal/90 disabled:opacity-40"
          >
            {busy ? "Saving…" : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
}

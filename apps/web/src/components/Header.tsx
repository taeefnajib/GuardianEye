export type SystemState = "Ready" | "Loading model" | "Monitoring" | "Alert" | "Error" | "Offline";

const STATE_STYLE: Record<SystemState, string> = {
  Ready: "text-healthy border-healthy/40 bg-healthy/10",
  "Loading model": "text-signal border-signal/40 bg-signal/10",
  Monitoring: "text-signal border-signal/40 bg-signal/10",
  Alert: "text-alert border-alert/50 bg-alert/10",
  Error: "text-alert border-alert/50 bg-alert/10",
  Offline: "text-ink-300 border-ink-600 bg-ink-800",
};

function Logo() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8" aria-hidden="true">
      <defs>
        <linearGradient id="ge-g" x1="0" x2="1" y1="0" y2="1">
          <stop offset="0" stopColor="#2dd4bf" />
          <stop offset="1" stopColor="#0ea5e9" />
        </linearGradient>
      </defs>
      <path
        d="M16 3 4 8v7c0 7.2 5 12.6 12 14 7-1.4 12-6.8 12-14V8L16 3Z"
        fill="none"
        stroke="url(#ge-g)"
        strokeWidth="2"
        strokeLinejoin="round"
      />
      <path d="M8.5 16c2-3.3 4.5-5 7.5-5s5.5 1.7 7.5 5c-2 3.3-4.5 5-7.5 5s-5.5-1.7-7.5-5Z" fill="none" stroke="#2dd4bf" strokeWidth="1.6" />
      <circle cx="16" cy="16" r="2.4" fill="#2dd4bf" />
    </svg>
  );
}

export function Header({ state, detail }: { state: SystemState; detail?: string }) {
  return (
    <header className="flex flex-wrap items-center justify-between gap-4 border-b border-ink-700 bg-ink-900/80 px-6 py-3 backdrop-blur">
      <div className="flex items-center gap-3">
        <Logo />
        <div>
          <div className="text-lg font-semibold tracking-tight">
            Guardian<span className="text-signal">Eye</span>
          </div>
          <div className="text-xs text-ink-300">Intelligent fall detection. Faster awareness. Safer care.</div>
        </div>
      </div>
      <div className="flex items-center gap-3 text-xs">
        <span className="rounded-md border border-review/40 bg-review/10 px-2 py-1 font-medium text-review">
          DEMO MODE · prototype, not a medical device
        </span>
        <span
          className={`flex items-center gap-2 rounded-md border px-2.5 py-1 font-medium ${STATE_STYLE[state]}`}
          role="status"
          aria-live="polite"
          title={detail}
        >
          <span className="h-2 w-2 rounded-full bg-current" aria-hidden="true" />
          {state}
        </span>
      </div>
    </header>
  );
}

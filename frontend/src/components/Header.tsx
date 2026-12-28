import type { ServiceHealthMode } from "../hooks/useHealthStatus";

interface HeaderProps {
  healthMode: ServiceHealthMode;
}

const STATUS_BADGE_MAP: Record<
  ServiceHealthMode,
  { label: string; symbol: string; className: string }
> = {
  checking: {
    label: "Checking API",
    symbol: "○",
    className: "border-slate-300 bg-slate-100 text-slate-700",
  },
  operational: {
    label: "Operational",
    symbol: "●",
    className: "border-emerald-300 bg-emerald-50 text-emerald-800",
  },
  degraded: {
    label: "Degraded",
    symbol: "▲",
    className: "border-amber-300 bg-amber-50 text-amber-900",
  },
  unavailable: {
    label: "Unavailable",
    symbol: "■",
    className: "border-rose-300 bg-rose-50 text-rose-900",
  },
  unreachable: {
    label: "Offline",
    symbol: "✕",
    className: "border-slate-400 bg-slate-100 text-slate-800",
  },
};

export function Header({ healthMode }: HeaderProps) {
  const badge = STATUS_BADGE_MAP[healthMode];

  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="w-full px-4 py-5 sm:px-6 lg:px-8 xl:px-10">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="flex min-w-0 items-start gap-3">
            <div
              className="mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-slate-900 text-white"
              aria-hidden="true"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5"
              >
                <path d="M12 3l7 3v6c0 4.5-3 8-7 9-4-1-7-4.5-7-9V6l7-3z" />
                <path d="M9.5 12l1.8 1.8L15 10" />
              </svg>
            </div>
            <div className="min-w-0">
              <h1 className="text-2xl font-semibold leading-tight tracking-tight text-slate-900 sm:text-3xl">
                Job Offer Fraud Detection
              </h1>
              <p className="mt-0.5 max-w-[72ch] text-sm leading-relaxed text-slate-600 sm:text-base">
                Offline hybrid analysis of job and internship offers using ML patterns, behavioral
                rules, URL inspection, and company-domain checks.
              </p>
            </div>
          </div>

          <div className="shrink-0 sm:pt-1">
            <span
              aria-label={`Backend status: ${badge.label}`}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1 text-xs font-medium sm:text-sm ${badge.className}`}
            >
              <span aria-hidden="true">{badge.symbol}</span>
              <span>Backend: {badge.label}</span>
            </span>
          </div>
        </div>

        <div className="mt-4 rounded-md border border-slate-200 bg-slate-50 px-3 py-2 text-xs leading-relaxed text-slate-700 sm:text-sm">
          <p className="max-w-[95ch]">
            <strong className="font-semibold text-slate-900">Disclaimer:</strong> Results from this
            tool are heuristic risk assessments, not guarantees that an offer is genuine or
            fraudulent. Always verify offers independently through official company channels.
          </p>
        </div>
      </div>
    </header>
  );
}

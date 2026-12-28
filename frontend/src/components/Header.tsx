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
    <header className="relative border-b border-slate-200/90 bg-white/95 backdrop-blur-sm before:absolute before:inset-x-0 before:top-0 before:h-0.5 before:bg-gradient-to-r before:from-slate-900 before:via-indigo-700 before:to-slate-800">
      <div className="w-full px-4 pb-5 pt-5.5 sm:px-6 sm:pb-6 sm:pt-6.5 lg:px-8 xl:px-10">
        <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex min-w-0 items-start gap-3.5 sm:items-center">
            <div
              className="mt-0.5 flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-slate-900 to-slate-800 text-white shadow-sm ring-1 ring-slate-900/10 sm:mt-0 sm:h-12 sm:w-12"
              aria-hidden="true"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                className="h-5 w-5 sm:h-6 sm:w-6"
              >
                <path d="M12 3l7 3v6c0 4.5-3 8-7 9-4-1-7-4.5-7-9V6l7-3z" />
                <path d="M9.5 12l1.8 1.8L15 10" />
              </svg>
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                <h1 className="text-2xl font-bold leading-tight tracking-tight text-slate-900 sm:text-3xl">
                  Job Offer Fraud Detection
                </h1>
                <span className="inline-flex items-center rounded-md border border-indigo-200/80 bg-indigo-50/80 px-2 py-0.5 text-xs font-medium text-indigo-800">
                  Offline Analysis
                </span>
              </div>
              <p className="mt-1 max-w-[74ch] text-sm leading-relaxed text-slate-600 sm:text-base">
                Check job and internship offers for scam warning signs, link anomalies, and company
                domain mismatches — explained clearly and processed locally.
              </p>
            </div>
          </div>

          <div className="shrink-0">
            <span
              aria-label={`Backend status: ${badge.label}`}
              className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1.5 text-xs font-medium shadow-xs sm:text-sm ${badge.className}`}
            >
              <span aria-hidden="true">{badge.symbol}</span>
              <span>Backend: {badge.label}</span>
            </span>
          </div>
        </div>

        <div className="mt-4 rounded-xl border border-slate-200/80 bg-slate-50/90 px-4 py-2.5 text-xs leading-relaxed text-slate-700 sm:text-sm">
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

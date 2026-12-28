import type { ServiceHealthMode } from "../hooks/useHealthStatus";
import type { HealthResponse } from "../types/api";

interface ServiceStatusBannerProps {
  mode: ServiceHealthMode;
  health: HealthResponse | null;
  errorMessage: string | null;
  isChecking: boolean;
  onRetry: () => void;
}

export function ServiceStatusBanner({
  mode,
  health,
  errorMessage,
  isChecking,
  onRetry,
}: ServiceStatusBannerProps) {
  if (mode === "operational") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-emerald-200/90 bg-emerald-50/80 px-4 py-3 text-sm leading-relaxed text-emerald-950 shadow-xs sm:px-5"
      >
        <p>
          <span aria-hidden="true" className="mr-1.5 font-semibold">
            ●
          </span>
          <strong className="font-semibold">Service operational.</strong> Hybrid ML, rule, URL,
          company, and familiarity checks are ready.
        </p>
      </div>
    );
  }

  if (mode === "checking") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="rounded-xl border border-slate-200/90 bg-white px-4 py-3 text-sm leading-relaxed text-slate-700 shadow-xs sm:px-5"
      >
        <span aria-hidden="true" className="mr-2 inline-block">
          ○
        </span>
        Checking local backend service readiness…
      </div>
    );
  }

  if (mode === "degraded") {
    const mlNote =
      health?.ml_models_ready === false
        ? "One or both ML models are not currently loaded."
        : "One or more pipeline readiness checks reported degraded status.";
    return (
      <div
        role="status"
        aria-live="polite"
        className="flex flex-col gap-3 rounded-xl border border-amber-300/90 bg-amber-50/90 px-4 py-3.5 text-sm text-amber-950 shadow-xs sm:flex-row sm:items-center sm:justify-between sm:px-5 sm:text-base"
      >
        <div>
          <p className="font-semibold">
            <span aria-hidden="true" className="mr-1.5">
              ▲
            </span>
            Service running in degraded mode
          </p>
          <p className="mt-0.5 text-sm leading-relaxed text-amber-900">
            {mlNote} Offline rule, URL, and company checks remain available, but overall analysis
            coverage may be reduced.
          </p>
        </div>
        <button
          type="button"
          onClick={onRetry}
          disabled={isChecking}
          className="shrink-0 whitespace-nowrap rounded-lg border border-amber-400 bg-white px-3.5 py-1.5 text-sm font-medium text-amber-950 shadow-xs transition-colors hover:bg-amber-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-amber-600 focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isChecking ? "Checking…" : "Retry check"}
        </button>
      </div>
    );
  }

  if (mode === "unavailable") {
    return (
      <div
        role="alert"
        className="flex flex-col gap-3 rounded-xl border border-rose-300/90 bg-rose-50/90 px-4 py-3.5 text-sm text-rose-950 shadow-xs sm:flex-row sm:items-center sm:justify-between sm:px-5 sm:text-base"
      >
        <div>
          <p className="font-semibold">
            <span aria-hidden="true" className="mr-1.5">
              ■
            </span>
            Detection pipeline unavailable
          </p>
          <p className="mt-0.5 text-sm leading-relaxed text-rose-900">
            The backend process responded, but the analysis pipeline is not initialized. Check
            backend startup logs and retry when ready.
          </p>
        </div>
        <button
          type="button"
          onClick={onRetry}
          disabled={isChecking}
          className="shrink-0 whitespace-nowrap rounded-lg border border-rose-400 bg-white px-3.5 py-1.5 text-sm font-medium text-rose-950 shadow-xs transition-colors hover:bg-rose-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-rose-600 focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {isChecking ? "Checking…" : "Retry check"}
        </button>
      </div>
    );
  }

  // unreachable
  return (
    <div
      role="alert"
      className="flex flex-col gap-3 rounded-xl border border-slate-300/90 bg-slate-100 px-4 py-3.5 text-sm text-slate-900 shadow-xs sm:flex-row sm:items-center sm:justify-between sm:px-5 sm:text-base"
    >
      <div>
        <p className="font-semibold">
          <span aria-hidden="true" className="mr-1.5">
            ✕
          </span>
          Backend service unreachable
        </p>
        <p className="mt-0.5 text-sm leading-relaxed text-slate-700">
          {errorMessage ?? "Unable to reach the FastAPI backend."} Start the local backend with{" "}
          <code className="rounded bg-slate-200 px-1 py-0.5 font-mono text-xs">
            python -m src.api.main
          </code>{" "}
          and click Retry.
        </p>
      </div>
      <button
        type="button"
        onClick={onRetry}
        disabled={isChecking}
        className="shrink-0 whitespace-nowrap rounded-lg border border-slate-400 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-900 shadow-xs transition-colors hover:bg-slate-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-700 focus-visible:ring-offset-1 disabled:cursor-not-allowed disabled:opacity-60"
      >
        {isChecking ? "Checking…" : "Retry check"}
      </button>
    </div>
  );
}

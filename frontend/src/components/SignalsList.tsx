import { SIGNAL_FAMILY_LABELS, SIGNAL_SEVERITY_META } from "../lib/formatters";
import type { DetectedSignalResponse } from "../types/api";

interface SignalsListProps {
  signals: DetectedSignalResponse[];
  additionalSignals?: DetectedSignalResponse[];
}

function SignalItems({ signals }: { signals: DetectedSignalResponse[] }) {
  return (
    <ul className={`mt-4 grid grid-cols-1 gap-3.5 ${signals.length > 1 ? "lg:grid-cols-2" : ""}`}>
      {signals.map((signal, idx) => {
        const sevMeta = SIGNAL_SEVERITY_META[signal.severity];
        const familyLabel = SIGNAL_FAMILY_LABELS[signal.family];
        return (
          <li
            key={`${signal.rule_id}-${idx}`}
            className="min-w-0 rounded-xl border border-slate-200/80 bg-slate-50/70 p-4"
          >
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-semibold ${sevMeta.className}`}
              >
                <span aria-hidden="true">{sevMeta.symbol}</span>
                <span>{sevMeta.label}</span>
              </span>
              <span className="text-sm font-semibold text-slate-900">{familyLabel}</span>
              <span className="break-all rounded bg-slate-200/80 px-1.5 py-0.5 font-mono text-xs text-slate-700">
                {signal.rule_id}
              </span>
            </div>
            <p className="mt-2 break-words text-sm leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
              {signal.reason}
            </p>
            {signal.redacted_evidence ? (
              <div className="mt-3 rounded-lg border border-slate-200/80 bg-white px-3 py-2">
                <span className="block text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Redacted evidence
                </span>
                <code className="mt-0.5 block break-words font-mono text-sm leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
                  {signal.redacted_evidence}
                </code>
              </div>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}

export function SignalsList({ signals, additionalSignals = [] }: SignalsListProps) {
  return (
    <section
      aria-labelledby="detected-signals-heading"
      className="saas-card p-5 sm:p-6"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 id="detected-signals-heading" className="text-lg font-semibold tracking-tight text-slate-900">
          Detected Behavioral Signals
        </h3>
        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-0.5 text-sm font-medium tabular-nums text-slate-700">
          {signals.length} {signals.length === 1 ? "signal" : "signals"}
        </span>
      </div>

      {signals.length === 0 ? (
        <p className="mt-4 rounded-xl border border-slate-200/80 bg-slate-50/80 px-4 py-3 text-sm leading-relaxed text-slate-700">
          No rule-based behavioral warning signals were triggered. This does not guarantee that the
          offer is legitimate — review authenticity and unknown checks below.
        </p>
      ) : (
        <SignalItems signals={signals} />
      )}

      {additionalSignals.length > 0 ? (
        <div
          aria-labelledby="additional-signals-heading"
          className="mt-4 border-t border-slate-200 pt-4"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h4 id="additional-signals-heading" className="text-sm font-semibold text-slate-900">
              Additional Detected Signals (Explainability Only)
            </h4>
            <span className="text-xs tabular-nums text-slate-600">
              {additionalSignals.length}{" "}
              {additionalSignals.length === 1 ? "match" : "matches"}
            </span>
          </div>
          <p className="mt-1 max-w-[90ch] text-xs leading-relaxed text-slate-600 sm:text-sm">
            These additional rules matched within already-flagged families. They are displayed for
            transparency only and did not add extra risk points or count as independent
            corroboration.
          </p>
          <SignalItems signals={additionalSignals} />
        </div>
      ) : null}
    </section>
  );
}

import { ML_STATUS_LABELS, MODEL_AGREEMENT_LABELS } from "../lib/formatters";
import type { MLResultResponse } from "../types/api";

interface MLDetailsPanelProps {
  mlResult: MLResultResponse;
}

export function MLDetailsPanel({ mlResult }: MLDetailsPanelProps) {
  const statusLabel = ML_STATUS_LABELS[mlResult.status];
  const lr = mlResult.logreg_balanced;
  const svc = mlResult.linear_svc_balanced;

  return (
    <details className="saas-card-muted group">
      <summary className="flex cursor-pointer list-none flex-wrap items-center justify-between gap-2 rounded-2xl px-5 py-4 text-base font-semibold text-slate-900 transition-colors hover:bg-slate-100/70 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-inset group-open:rounded-b-none sm:px-6 sm:text-lg">
        <span>Technical ML Model Details</span>
        <span className="flex shrink-0 items-center gap-2 text-xs font-medium text-slate-600">
          <span className="whitespace-nowrap rounded-full border border-slate-300 bg-white px-2.5 py-0.5 text-xs">
            {statusLabel}
          </span>
          <span
            aria-hidden="true"
            className="text-slate-600 transition-transform group-open:rotate-180 motion-reduce:transition-none"
          >
            ▾
          </span>
        </span>
      </summary>

      <div className="space-y-4 border-t border-slate-200/90 bg-white px-5 py-5 text-sm leading-relaxed text-slate-800 rounded-b-2xl sm:px-6">
        <p className="max-w-[95ch] rounded-xl border border-slate-200/80 bg-slate-50/80 px-4 py-2.5 text-xs leading-relaxed text-slate-700 sm:text-sm">
          Both models share the same word-only TF-IDF features and are{" "}
          <strong className="font-semibold text-slate-900">correlated</strong> — agreement between
          them is not independent confirmation and does not prove authenticity. Their raw scores use{" "}
          <strong className="font-semibold text-slate-900">different scales</strong> and cannot be
          compared directly as percentages.
        </p>

        {/* Distinct model cards */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {/* Logistic Regression */}
          <div className="min-w-0 rounded-xl border border-slate-200/80 bg-slate-50/70 p-4">
            <h4 className="font-semibold text-slate-900">Logistic Regression (balanced)</h4>
            <p className="text-xs text-slate-600">
              Output type: <code>predict_proba</code> (uncalibrated class-weighted score)
            </p>
            {lr === null ? (
              <p className="mt-2 italic text-slate-600">Unavailable for this analysis.</p>
            ) : (
              <dl className="mt-2.5 space-y-1.5">
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Raw probability output</dt>
                  <dd className="font-semibold tabular-nums text-slate-900">
                    {lr.probability_suspicious.toFixed(3)}
                  </dd>
                </div>
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Default threshold</dt>
                  <dd className="tabular-nums text-slate-800">
                    &gt; {lr.default_threshold.toFixed(2)}
                  </dd>
                </div>
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Threshold status</dt>
                  <dd className="font-medium text-slate-900">
                    {lr.flagged ? "Above threshold" : "Below threshold"}
                  </dd>
                </div>
                <p className="pt-1 text-xs leading-relaxed text-slate-600">
                  Class-weighted probability is not calibrated to real-world fraud prevalence.
                </p>
              </dl>
            )}
          </div>

          {/* LinearSVC */}
          <div className="min-w-0 rounded-xl border border-slate-200/80 bg-slate-50/70 p-4">
            <h4 className="font-semibold text-slate-900">LinearSVC (balanced)</h4>
            <p className="text-xs text-slate-600">
              Output type: <code>decision_function</code> (raw margin — NOT a probability)
            </p>
            {svc === null ? (
              <p className="mt-2 italic text-slate-600">Unavailable for this analysis.</p>
            ) : (
              <dl className="mt-2.5 space-y-1.5">
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Raw decision margin</dt>
                  <dd className="font-semibold tabular-nums text-slate-900">
                    {svc.decision_margin.toFixed(3)}
                  </dd>
                </div>
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Default threshold</dt>
                  <dd className="tabular-nums text-slate-800">
                    &gt; {svc.default_threshold.toFixed(2)}
                  </dd>
                </div>
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5">
                  <dt className="text-slate-600">Threshold status</dt>
                  <dd className="font-medium text-slate-900">
                    {svc.flagged ? "Above threshold" : "Below threshold"}
                  </dd>
                </div>
                <p className="pt-1 text-xs leading-relaxed text-slate-600">{svc.note}</p>
              </dl>
            )}
          </div>
        </div>

        {/* Model agreement */}
        <div className="rounded-xl border border-slate-200/80 bg-slate-50/70 px-4 py-2.5">
          <span className="font-medium text-slate-600">Model agreement: </span>
          <span className="font-semibold text-slate-900">
            {mlResult.model_agreement === null
              ? "Not applicable (requires both models)"
              : MODEL_AGREEMENT_LABELS[mlResult.model_agreement]}
          </span>
        </div>

        {/* Top filtered terms */}
        {mlResult.top_terms_filtered.length > 0 ? (
          <div>
            <h4 className="font-semibold text-slate-900">Filtered Term Contributions</h4>
            <ul className="mt-2 flex flex-wrap gap-2">
              {mlResult.top_terms_filtered.map((item, idx) => (
                <li
                  key={`${item.term}-${idx}`}
                  className="inline-flex max-w-full flex-wrap items-center gap-1.5 break-all rounded border border-slate-200 bg-slate-50 px-2 py-1 font-mono text-xs text-slate-800"
                >
                  <span>{item.term}</span>
                  <span className="text-slate-600">
                    ({item.direction}, {item.contribution.toFixed(3)})
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        {/* Model notes */}
        {mlResult.notes.length > 0 ? (
          <div>
            <h4 className="font-semibold text-slate-900">Model Notes</h4>
            <ul className="mt-1.5 max-w-[95ch] list-disc space-y-1 pl-5 text-xs leading-relaxed text-slate-700 sm:text-sm">
              {mlResult.notes.map((note, idx) => (
                <li key={`ml-note-${idx}`} className="break-words [overflow-wrap:anywhere]">
                  {note}
                </li>
              ))}
            </ul>
          </div>
        ) : null}
      </div>
    </details>
  );
}

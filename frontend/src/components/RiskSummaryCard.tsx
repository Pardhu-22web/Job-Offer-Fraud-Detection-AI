import { RISK_LEVEL_META } from "../lib/formatters";
import type { RiskLevel } from "../types/api";

interface RiskSummaryCardProps {
  riskLevel: RiskLevel;
  riskScore: number;
  riskScoreNote: string;
  explanation: string;
}

export function RiskSummaryCard({
  riskLevel,
  riskScore,
  riskScoreNote,
  explanation,
}: RiskSummaryCardProps) {
  const meta = RISK_LEVEL_META[riskLevel];
  const clampedScore = Math.max(0, Math.min(100, riskScore));

  return (
    <section
      aria-labelledby="risk-summary-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <h2 id="risk-summary-heading" className="text-base font-semibold text-slate-900">
            Risk Assessment Summary
          </h2>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-sm font-semibold ${meta.badgeClass}`}
            >
              <span aria-hidden="true">{meta.symbol}</span>
              <span>{meta.label}</span>
            </span>
            <p className="text-2xl font-bold tabular-nums tracking-tight text-slate-900">
              {clampedScore}
              <span className="ml-1 text-sm font-medium text-slate-600">/ 100</span>
            </p>
          </div>
        </div>

        <div className="w-full sm:w-56">
          <div className="flex items-center justify-between text-[11px] font-medium text-slate-600">
            <span>Heuristic Risk Score</span>
            <span className="tabular-nums">{clampedScore} / 100</span>
          </div>
          <div
            role="meter"
            aria-label="Heuristic risk score"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={clampedScore}
            className="mt-1.5 h-2.5 w-full overflow-hidden rounded-full bg-slate-200"
          >
            <div
              className={`h-full rounded-full ${meta.meterClass}`}
              style={{ width: `${clampedScore}%` }}
            />
          </div>
          <div className="mt-1 flex justify-between text-[11px] text-slate-600">
            <span>0–29 Low</span>
            <span>30–59 Medium</span>
            <span>60–100 High</span>
          </div>
        </div>
      </div>

      <p className="mt-4 break-words text-sm leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
        {explanation}
      </p>

      <div className="mt-4 space-y-1.5 rounded-md border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs text-slate-700 [overflow-wrap:anywhere]">
        <p>
          <strong className="font-semibold text-slate-900">Score note:</strong> {riskScoreNote}
        </p>
        <p>
          <strong className="font-semibold text-slate-900">Disclaimer:</strong> This is a risk
          assessment, not a guarantee that an offer is genuine or fraudulent. A Low risk score does
          not mean an offer is confirmed safe.
        </p>
      </div>
    </section>
  );
}

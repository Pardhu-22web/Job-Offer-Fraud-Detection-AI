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
      className="flex min-w-0 flex-col rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <p className="text-[11px] font-semibold uppercase tracking-wide text-slate-600">
        Pillar A — Fraud Risk (Heuristic)
      </p>
      <h2 id="risk-summary-heading" className="mt-1 text-base font-semibold text-slate-900">
        Suspicious Signal Risk
      </h2>

      <div className="mt-3 flex flex-wrap items-center gap-3">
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

      <div className="mt-3">
        <div
          role="meter"
          aria-label="Heuristic risk score"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={clampedScore}
          className="h-2.5 w-full overflow-hidden rounded-full bg-slate-200"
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

      <p className="mt-3 break-words text-xs leading-relaxed text-slate-800 [overflow-wrap:anywhere]">
        {explanation}
      </p>

      <p className="mt-3 border-t border-slate-100 pt-2.5 text-[11px] text-slate-600 [overflow-wrap:anywhere]">
        {riskScoreNote} A Low risk score does not mean an offer is confirmed safe or genuine.
      </p>
    </section>
  );
}

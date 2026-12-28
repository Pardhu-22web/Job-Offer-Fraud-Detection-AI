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
      className="saas-card flex min-w-0 flex-col p-5 sm:p-6"
    >
      <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
        Pillar A — Fraud Risk (Heuristic)
      </p>
      <h2 id="risk-summary-heading" className="mt-1 text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
        Suspicious Signal Risk
      </h2>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-100 bg-slate-50/80 px-4 py-3.5">
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-3.5 py-1.5 text-sm font-semibold sm:text-base ${meta.badgeClass}`}
        >
          <span aria-hidden="true">{meta.symbol}</span>
          <span>{meta.label}</span>
        </span>
        <p className="text-3xl font-bold tabular-nums tracking-tight text-slate-900 sm:text-4xl">
          {clampedScore}
          <span className="ml-1 text-base font-medium text-slate-500">/ 100</span>
        </p>
      </div>

      <div className="mt-4">
        <div
          role="meter"
          aria-label="Heuristic risk score"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={clampedScore}
          className="h-3 w-full overflow-hidden rounded-full bg-slate-200/80"
        >
          <div
            className={`h-full rounded-full transition-all duration-300 motion-reduce:transition-none ${meta.meterClass}`}
            style={{ width: `${clampedScore}%` }}
          />
        </div>
        <div className="mt-1.5 flex justify-between text-xs font-medium text-slate-500">
          <span>0–29 Low</span>
          <span>30–59 Medium</span>
          <span>60–100 High</span>
        </div>
      </div>

      <p className="mt-4 break-words text-sm leading-relaxed text-slate-800 [overflow-wrap:anywhere] sm:text-base">
        {explanation}
      </p>

      <p className="mt-auto border-t border-slate-100 pt-3 text-xs leading-relaxed text-slate-600 [overflow-wrap:anywhere] sm:text-sm">
        {riskScoreNote} A Low risk score does not mean an offer is confirmed safe or genuine.
      </p>
    </section>
  );
}

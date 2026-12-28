import type { ScoreBreakdownResponse } from "../types/api";

interface ScoreBreakdownProps {
  breakdown: ScoreBreakdownResponse | null | undefined;
}

export function ScoreBreakdown({ breakdown }: ScoreBreakdownProps) {
  if (!breakdown) {
    return (
      <section
        aria-labelledby="score-breakdown-heading"
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
      >
        <h3 id="score-breakdown-heading" className="text-base font-semibold text-slate-900">
          Fraud Risk Score Breakdown
        </h3>
        <p className="mt-2 text-sm leading-relaxed text-slate-600">
          Detailed group-by-group score breakdown was not returned for this response.
        </p>
      </section>
    );
  }

  const hasOverlapAdjustment = breakdown.domain_overlap_adjustment !== 0;
  const hasPolicyAdjustment = breakdown.policy_adjustment !== 0;

  return (
    <section
      aria-labelledby="score-breakdown-heading"
      className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
    >
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 id="score-breakdown-heading" className="text-base font-semibold text-slate-900">
          Fraud Risk Score Breakdown (G1–G6)
        </h3>
        <span className="text-sm font-medium tabular-nums text-slate-700">
          Final: {breakdown.final_score} / 100
        </span>
      </div>

      <ul className="mt-3 divide-y divide-slate-100">
        {breakdown.groups.map((group) => {
          const pct = group.cap > 0 ? Math.min(100, Math.round((group.points / group.cap) * 100)) : 0;
          return (
            <li key={group.group_id} className="py-2.5 first:pt-1 last:pb-1">
              <div className="flex flex-wrap items-center justify-between gap-2 text-sm">
                <div className="min-w-0">
                  <span className="mr-1.5 inline-block rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs font-semibold text-slate-800">
                    {group.group_id}
                  </span>
                  <span className="font-medium text-slate-900">{group.label}</span>
                </div>
                <span className="shrink-0 font-semibold tabular-nums text-slate-900">
                  {group.points} / {group.cap}
                  <span className="ml-1 font-normal text-slate-600">pts</span>
                </span>
              </div>

              {group.cap > 0 ? (
                <div
                  aria-hidden="true"
                  className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-100"
                >
                  <div
                    className={`h-full rounded-full ${
                      group.points === 0 ? "bg-slate-200" : "bg-slate-700"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </div>
              ) : null}

              <p className="mt-1 break-words text-xs leading-relaxed text-slate-600 [overflow-wrap:anywhere] sm:text-sm">
                {group.explanation}
              </p>
            </li>
          );
        })}
      </ul>

      <dl className="mt-3 space-y-1.5 rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm">
        <div className="flex items-center justify-between gap-2">
          <dt className="text-slate-700">Raw group sum</dt>
          <dd className="font-medium tabular-nums text-slate-900">
            {breakdown.raw_group_sum} pts
          </dd>
        </div>

        {hasOverlapAdjustment ? (
          <div className="flex items-center justify-between gap-2">
            <dt className="text-slate-700">Domain-overlap adjustment</dt>
            <dd className="font-medium tabular-nums text-slate-900">
              {breakdown.domain_overlap_adjustment} pts
            </dd>
          </div>
        ) : null}

        {hasPolicyAdjustment ? (
          <div className="space-y-0.5">
            <div className="flex items-center justify-between gap-2">
              <dt className="text-slate-700">Policy floor / cap adjustment</dt>
              <dd className="font-medium tabular-nums text-slate-900">
                {breakdown.policy_adjustment > 0
                  ? `+${breakdown.policy_adjustment}`
                  : breakdown.policy_adjustment}{" "}
                pts
              </dd>
            </div>
            {breakdown.policy_adjustment_reason ? (
              <dd className="break-words text-xs leading-relaxed text-slate-600 [overflow-wrap:anywhere] sm:text-sm">
                {breakdown.policy_adjustment_reason}
              </dd>
            ) : null}
          </div>
        ) : null}

        <div className="flex items-center justify-between gap-2 border-t border-slate-200 pt-1.5">
          <dt className="font-semibold text-slate-900">Reconciled final score</dt>
          <dd className="font-bold tabular-nums text-slate-900">
            {breakdown.final_score} / 100
          </dd>
        </div>
      </dl>

      <p className="mt-2.5 break-words text-xs leading-relaxed text-slate-600 [overflow-wrap:anywhere] sm:text-sm">
        {breakdown.note}
      </p>
    </section>
  );
}

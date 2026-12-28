import { useEffect, useRef } from "react";
import {
  AUTHENTICITY_STATUS_META,
  COMPANY_STATUS_META,
  RISK_LEVEL_META,
} from "../lib/formatters";
import type { AnalyzeResponse } from "../types/api";
import { AuthenticitySummaryCard } from "./AuthenticitySummaryCard";
import { CompanyFindingCard } from "./CompanyFindingCard";
import { MLDetailsPanel } from "./MLDetailsPanel";
import { RecommendedActions } from "./RecommendedActions";
import { RiskSummaryCard } from "./RiskSummaryCard";
import { ScoreBreakdown } from "./ScoreBreakdown";
import { SignalsList } from "./SignalsList";
import { URLFindingsCard } from "./URLFindingsCard";
import { UncertaintyNotice } from "./UncertaintyNotice";

interface AnalysisResultProps {
  result: AnalyzeResponse;
}

export function AnalysisResult({ result }: AnalysisResultProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    containerRef.current?.focus();
  }, [result]);

  const riskLabel = RISK_LEVEL_META[result.risk_level].label;
  const signalCount = result.detected_signals.length;
  const additionalCount = result.additional_detected_signals?.length ?? 0;
  const authLabel = result.company_findings.authenticity_status
    ? AUTHENTICITY_STATUS_META[result.company_findings.authenticity_status].label
    : COMPANY_STATUS_META[result.company_findings.verification_status].label;

  const isLowRiskWithTrustedConflict =
    result.risk_level === "Low" &&
    result.company_findings.authenticity_status === "trusted_reference_conflict";

  const announcement =
    `Analysis complete. ${riskLabel}. Heuristic risk score ${result.risk_score} out of 100. ` +
    `Authenticity verification: ${authLabel}. ` +
    `${signalCount} behavioral warning ${signalCount === 1 ? "signal" : "signals"} detected` +
    (additionalCount > 0
      ? `, plus ${additionalCount} additional explainability ${additionalCount === 1 ? "match" : "matches"}.`
      : ".");

  return (
    <div
      ref={containerRef}
      role="region"
      tabIndex={-1}
      aria-label="Risk assessment results"
      className="space-y-6 rounded-2xl focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-600 focus-visible:ring-offset-2 lg:space-y-7"
    >
      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>

      {/* 1. At-a-glance Dual-Pillar Assessment */}
      <div className="space-y-3">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Assessment Summary
        </p>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:gap-6">
          <RiskSummaryCard
            riskLevel={result.risk_level}
            riskScore={result.risk_score}
            riskScoreNote={result.risk_score_note}
            explanation={result.explanation}
          />
          <AuthenticitySummaryCard companyFindings={result.company_findings} />
        </div>
      </div>

      {/* Prominent banner when Low Fraud Risk masks a trusted-reference domain conflict */}
      {isLowRiskWithTrustedConflict ? (
        <div
          role="alert"
          className="rounded-xl border border-rose-300/90 bg-rose-50/90 px-4 py-3.5 text-sm leading-relaxed text-rose-950 shadow-xs sm:px-5"
        >
          <p className="font-semibold">
            <span aria-hidden="true" className="mr-1.5">
              ■
            </span>
            Important: Domain conflicts with operator trusted reference despite Low fraud risk
          </p>
          <p className="mt-1 max-w-[90ch] text-rose-900">
            No strong behavioral scam demands were detected, so the heuristic risk score stayed Low
            — however, the observed corporate domain does not match the trusted reference list. Do
            not treat this offer as verified; confirm through the employer&apos;s official website.
          </p>
        </div>
      ) : null}

      {/* 2 & 3. Fraud Risk Score Breakdown (reconciled G1–G6) & Recommended Next Steps */}
      <div className="grid grid-cols-1 gap-4 lg:gap-6 xl:grid-cols-12">
        <div className="min-w-0 xl:col-span-7 [&>section]:h-full">
          <ScoreBreakdown breakdown={result.score_breakdown} />
        </div>
        <div className="min-w-0 xl:col-span-5 [&>section]:h-full">
          <RecommendedActions actions={result.recommended_user_actions} />
        </div>
      </div>

      {/* 4 & 5. Evidence & Verification Details */}
      <div className="space-y-4 lg:space-y-5">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Evidence &amp; Verification
        </p>

        <SignalsList
          signals={result.detected_signals}
          additionalSignals={result.additional_detected_signals}
        />

        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:gap-6">
          <CompanyFindingCard companyFindings={result.company_findings} />
          <URLFindingsCard urlFindings={result.url_findings} />
        </div>
      </div>

      {/* 6 & 7. Transparency & Technical Details */}
      <div className="space-y-4 lg:space-y-5">
        <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">
          Transparency &amp; Technical Details
        </p>

        <UncertaintyNotice
          unknownPatternCheck={result.unknown_pattern_check}
          uncertaintyNotes={result.uncertainty_notes}
        />

        <MLDetailsPanel mlResult={result.ml_result} />
      </div>
    </div>
  );
}

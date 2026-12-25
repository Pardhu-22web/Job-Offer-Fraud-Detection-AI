import { useEffect, useRef } from "react";
import { RISK_LEVEL_META } from "../lib/formatters";
import type { AnalyzeResponse } from "../types/api";
import { CompanyFindingCard } from "./CompanyFindingCard";
import { MLDetailsPanel } from "./MLDetailsPanel";
import { RecommendedActions } from "./RecommendedActions";
import { RiskSummaryCard } from "./RiskSummaryCard";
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
  const announcement = `Analysis complete. ${riskLabel}. Heuristic risk score ${result.risk_score} out of 100. ${signalCount} behavioral warning ${signalCount === 1 ? "signal" : "signals"} detected.`;

  return (
    <div
      ref={containerRef}
      tabIndex={-1}
      aria-label="Risk assessment results"
      className="space-y-4 rounded-xl focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-700 focus-visible:ring-offset-2"
    >
      <p role="status" aria-live="polite" className="sr-only">
        {announcement}
      </p>

      <RiskSummaryCard
        riskLevel={result.risk_level}
        riskScore={result.risk_score}
        riskScoreNote={result.risk_score_note}
        explanation={result.explanation}
      />

      <RecommendedActions actions={result.recommended_user_actions} />

      <SignalsList signals={result.detected_signals} />

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <URLFindingsCard urlFindings={result.url_findings} />
        <CompanyFindingCard companyFindings={result.company_findings} />
      </div>

      <UncertaintyNotice
        unknownPatternCheck={result.unknown_pattern_check}
        uncertaintyNotes={result.uncertainty_notes}
      />

      <MLDetailsPanel mlResult={result.ml_result} />
    </div>
  );
}

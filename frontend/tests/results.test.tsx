import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { AnalysisResult } from "../src/components/AnalysisResult";
import { CompanyFindingCard } from "../src/components/CompanyFindingCard";
import { MLDetailsPanel } from "../src/components/MLDetailsPanel";
import { URLFindingsCard } from "../src/components/URLFindingsCard";
import { UncertaintyNotice } from "../src/components/UncertaintyNotice";
import type {
  AnalyzeResponse,
  CompanyVerificationStatus,
  HealthResponse,
} from "../src/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeHealth(): HealthResponse {
  return {
    status: "ok",
    pipeline_ready: true,
    analysis_mode: "operational",
    api_version: "0.1.0",
    startup_status: "ready",
    ml_models_ready: true,
  };
}

function makeResult(overrides?: Partial<AnalyzeResponse>): AnalyzeResponse {
  return {
    risk_level: "Low",
    risk_score: 8,
    risk_score_note: "Heuristic composite risk score (0-100); not a calibrated fraud probability.",
    ml_result: {
      status: "ok",
      logreg_balanced: {
        score_type: "predict_proba",
        probability_suspicious: 0.215,
        default_threshold: 0.5,
        flagged: false,
        heuristic_contribution: 0.25,
      },
      linear_svc_balanced: {
        score_type: "decision_function",
        decision_margin: -0.642,
        default_threshold: 0.0,
        flagged: false,
        heuristic_contribution: 0.25,
        note: "Raw SVM margin score; NOT a probability.",
      },
      model_agreement: "both_clear",
      top_terms_filtered: [
        { term: "official careers", contribution: -0.184, direction: "legitimate" },
      ],
      notes: ["Both models share the same word-only TF-IDF features."],
    },
    detected_signals: [],
    url_findings: {
      urls_found_count: 0,
      email_domains_found: [],
      overall_status: "none_found",
      items: [],
    },
    company_findings: {
      claimed_company: "Northwind Software (Fictional)",
      verification_status: "unknown",
      checked_domains: [],
      explanation: "No trusted reference domain configured.",
    },
    unknown_pattern_check: {
      status: "in_distribution",
      raw_word_count: 24,
      in_vocab_features: 19,
      tfidf_oov_rate: 0.208,
      non_latin_ratio: 0.0,
      notes: [],
    },
    explanation: "No major heuristic warning signals were triggered.",
    recommended_user_actions: ["Verify independently via official company channels."],
    uncertainty_notes: ["Offline analysis only."],
    ...overrides,
  };
}

describe("Phase 9.4 Explainable Results Dashboard", () => {
  it("renders Low, Medium, and High risk summaries without claiming safety", () => {
    const { rerender } = render(<AnalysisResult result={makeResult({ risk_level: "Low", risk_score: 8 })} />);
    expect(screen.getByText("Low Risk")).toBeInTheDocument();
    expect(screen.getByRole("meter", { name: /heuristic risk score/i })).toHaveAttribute(
      "aria-valuenow",
      "8",
    );
    expect(screen.getByText(/not a calibrated fraud probability/i)).toBeInTheDocument();
    expect(screen.getByText(/does not mean an offer is confirmed safe/i)).toBeInTheDocument();
    expect(screen.getByText(/no rule-based behavioral warning signals were triggered/i)).toBeInTheDocument();

    rerender(<AnalysisResult result={makeResult({ risk_level: "Medium", risk_score: 45 })} />);
    expect(screen.getByText("Medium Risk")).toBeInTheDocument();
    expect(screen.getByRole("meter")).toHaveAttribute("aria-valuenow", "45");

    rerender(
      <AnalysisResult
        result={makeResult({
          risk_level: "High",
          risk_score: 85,
          detected_signals: [
            {
              family: "upfront_payment",
              rule_id: "pay_registration_fee",
              severity: "critical",
              reason: "Requests payment before employment.",
              redacted_evidence: "pay a [REDACTED] fee",
            },
          ],
          recommended_user_actions: [],
        })}
      />,
    );
    expect(screen.getByText("High Risk")).toBeInTheDocument();
    expect(screen.getByText("Upfront Payment")).toBeInTheDocument();
    expect(screen.getByText("pay_registration_fee")).toBeInTheDocument();
    expect(screen.getByText(/pay a \[REDACTED\] fee/i)).toBeInTheDocument();
    expect(screen.getByText(/no specific protective actions were returned/i)).toBeInTheDocument();
  });

  it("renders URL findings as inert text (zero clickable links) with and without warnings", () => {
    const { container, rerender } = render(
      <URLFindingsCard
        urlFindings={{
          urls_found_count: 1,
          email_domains_found: ["hr.northwind.example"],
          overall_status: "heuristic_warning",
          items: [
            {
              domain: "pay-confirm.example",
              scheme: "http",
              status: "heuristic_warning",
              flags: ["insecure_http", "suspicious_subdomain"],
              note: "Offline structural inspection only.",
            },
          ],
        }}
      />,
    );

    expect(screen.getByText(/urls found:/i)).toBeInTheDocument();
    expect(screen.getByText("hr.northwind.example")).toBeInTheDocument();
    expect(screen.getByText("insecure_http")).toBeInTheDocument();
    expect(screen.getByText("suspicious_subdomain")).toBeInTheDocument();
    expect(container.querySelectorAll("a").length).toBe(0);

    rerender(
      <URLFindingsCard
        urlFindings={{
          urls_found_count: 1,
          email_domains_found: [],
          overall_status: "no_suspicious_indicators",
          items: [
            {
              domain: "careers.northwind.example",
              scheme: "https",
              status: "no_suspicious_indicators",
              flags: [],
              note: "No structural warnings observed offline.",
            },
          ],
        }}
      />,
    );
    expect(screen.getAllByText(/no structural warnings/i).length).toBeGreaterThanOrEqual(1);
    expect(container.querySelectorAll("a").length).toBe(0);
  });

  it("renders all five company verification statuses accurately", () => {
    const cases: Array<{ status: CompanyVerificationStatus; expected: RegExp; caveat: RegExp }> = [
      {
        status: "verified_domain_match",
        expected: /verified domain match/i,
        caveat: /does not prove an offer is genuine/i,
      },
      {
        status: "plausible_domain_match",
        expected: /plausible domain match/i,
        caveat: /never treat this as proof of legitimacy/i,
      },
      {
        status: "mismatched",
        expected: /domain mismatch/i,
        caveat: /verify through official company channels/i,
      },
      {
        status: "free_email_for_company",
        expected: /free email provider used/i,
        caveat: /not proof of fraud/i,
      },
      {
        status: "unknown",
        expected: /unknown \/ unverified/i,
        caveat: /insufficient domain or company evidence/i,
      },
    ];

    for (const tc of cases) {
      const { unmount } = render(
        <CompanyFindingCard
          companyFindings={{
            claimed_company: "Northwind Software (Fictional)",
            verification_status: tc.status,
            checked_domains: ["northwind.example"],
            explanation: `Explanation for ${tc.status}.`,
          }}
        />,
      );
      expect(screen.getByText(tc.expected)).toBeInTheDocument();
      expect(screen.getByText(tc.caveat)).toBeInTheDocument();
      unmount();
    }
  });

  it("renders OOD and insufficient_text neutrally (not red/fraud styling)", () => {
    const { container, rerender } = render(
      <UncertaintyNotice
        unknownPatternCheck={{
          status: "out_of_distribution",
          raw_word_count: 35,
          in_vocab_features: 2,
          tfidf_oov_rate: 0.94,
          non_latin_ratio: 0.65,
          notes: ["High out-of-vocabulary rate observed."],
        }}
        uncertaintyNotes={["Unfamiliarity does not increase fraud risk."]}
      />,
    );
    expect(screen.getByText("Unfamiliar text (Out-of-distribution)")).toBeInTheDocument();
    expect(screen.getByText(/0 risk points/i)).toBeInTheDocument();
    expect(screen.getByText("94.0%")).toBeInTheDocument();
    expect(container.innerHTML).not.toContain("bg-rose-");
    expect(container.innerHTML).not.toContain("border-rose-");

    rerender(
      <UncertaintyNotice
        unknownPatternCheck={{
          status: "insufficient_text",
          raw_word_count: 3,
          in_vocab_features: 1,
          tfidf_oov_rate: 0.67,
          non_latin_ratio: 0.0,
          notes: ["Message too short for familiarity check."],
        }}
        uncertaintyNotes={[]}
      />,
    );
    expect(screen.getByText(/insufficient text/i)).toBeInTheDocument();
  });

  it("renders ML details distinctly for both, LR-only, SVC-only, unavailable, and skipped states", () => {
    // Both available
    const { rerender } = render(<MLDetailsPanel mlResult={makeResult().ml_result} />);
    fireEvent.click(screen.getByText(/technical ml model details/i));
    expect(screen.getByText("0.215")).toBeInTheDocument();
    expect(screen.getByText("-0.642")).toBeInTheDocument();
    expect(screen.getByText("Raw SVM margin score; NOT a probability.")).toBeInTheDocument();
    expect(screen.getByText(/correlated/i)).toBeInTheDocument();
    expect(screen.getByText("official careers")).toBeInTheDocument();

    // LR only (partial)
    rerender(
      <MLDetailsPanel
        mlResult={{
          status: "partial",
          logreg_balanced: makeResult().ml_result.logreg_balanced,
          linear_svc_balanced: null,
          model_agreement: null,
          top_terms_filtered: [],
          notes: ["LinearSVC unavailable."],
        }}
      />,
    );
    expect(screen.getByText(/partial model availability/i)).toBeInTheDocument();
    expect(screen.getByText("0.215")).toBeInTheDocument();
    expect(screen.getByText(/not applicable \(requires both models\)/i)).toBeInTheDocument();

    // SVC only (partial)
    rerender(
      <MLDetailsPanel
        mlResult={{
          status: "partial",
          logreg_balanced: null,
          linear_svc_balanced: makeResult().ml_result.linear_svc_balanced,
          model_agreement: null,
          top_terms_filtered: [],
          notes: ["LogReg unavailable."],
        }}
      />,
    );
    expect(screen.getByText("-0.642")).toBeInTheDocument();
    expect(screen.getByText(/unavailable for this analysis/i)).toBeInTheDocument();

    // Unavailable (both null)
    rerender(
      <MLDetailsPanel
        mlResult={{
          status: "unavailable",
          logreg_balanced: null,
          linear_svc_balanced: null,
          model_agreement: null,
          top_terms_filtered: [],
          notes: ["Both models unavailable."],
        }}
      />,
    );
    expect(screen.getByText(/ml models unavailable/i)).toBeInTheDocument();

    // Skipped empty
    rerender(
      <MLDetailsPanel
        mlResult={{
          status: "skipped_empty",
          logreg_balanced: null,
          linear_svc_balanced: null,
          model_agreement: null,
          top_terms_filtered: [],
          notes: [],
        }}
      />,
    );
    expect(screen.getByText(/skipped \(empty message\)/i)).toBeInTheDocument();
  });

  it("renders XSS-like strings safely as inert text", () => {
    const xss = `<img src=x onerror="alert(1)"><script>window.__xss=1</script>`;
    const { container } = render(
      <AnalysisResult
        result={makeResult({
          explanation: xss,
          detected_signals: [
            {
              family: "credential_theft",
              rule_id: "test_rule",
              severity: "high",
              reason: xss,
              redacted_evidence: xss,
            },
          ],
          url_findings: {
            urls_found_count: 1,
            email_domains_found: [xss],
            overall_status: "heuristic_warning",
            items: [
              {
                domain: xss,
                scheme: "http",
                status: "heuristic_warning",
                flags: [xss],
                note: xss,
              },
            ],
          },
          company_findings: {
            claimed_company: xss,
            verification_status: "unknown",
            checked_domains: [xss],
            explanation: xss,
          },
          recommended_user_actions: [xss],
          uncertainty_notes: [xss],
        })}
      />,
    );
    expect(container.querySelectorAll("script").length).toBe(0);
    expect(container.querySelectorAll("img").length).toBe(0);
    expect(container.querySelectorAll("a").length).toBe(0);
    expect(screen.getAllByText(xss).length).toBeGreaterThanOrEqual(5);
  });

  it("hides stale results during a new submission and clears results cleanly", async () => {
    let resolveSecond!: (res: Response) => void;
    const secondPending = new Promise<Response>((resolve) => {
      resolveSecond = resolve;
    });

    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse(makeHealth(), 200))
      .mockResolvedValueOnce(jsonResponse(makeResult({ risk_level: "High", risk_score: 82 }), 200))
      .mockReturnValueOnce(secondPending);

    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "First offer text." },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText("High Risk")).toBeInTheDocument();

    // Start second submission -> stale High result must immediately disappear
    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Second offer text." },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/analyzing…/i)).toBeInTheDocument();
    expect(screen.queryByText("High Risk")).not.toBeInTheDocument();

    resolveSecond(jsonResponse(makeResult({ risk_level: "Low", risk_score: 5 }), 200));
    expect(await screen.findByText("Low Risk")).toBeInTheDocument();

    // Clear removes result completely
    fireEvent.click(screen.getByRole("button", { name: /^clear$/i }));
    expect(screen.queryByText("Low Risk")).not.toBeInTheDocument();
  });

  it("moves focus to results region and announces a concise screen-reader summary", () => {
    render(<AnalysisResult result={makeResult({ risk_level: "Medium", risk_score: 48 })} />);
    const region = screen.getByLabelText(/risk assessment results/i);
    expect(region).toHaveFocus();
    expect(
      screen.getByText(
        /analysis complete\. medium risk\. heuristic risk score 48 out of 100\. 0 behavioral warning signals detected\./i,
      ),
    ).toBeInTheDocument();
  });

  it("renders URLFindingsCard none_found and unverified_external_link states safely", () => {
    const { container, rerender } = render(
      <URLFindingsCard
        urlFindings={{
          urls_found_count: 0,
          email_domains_found: [],
          overall_status: "none_found",
          items: [],
        }}
      />,
    );
    expect(screen.getByText("No URLs found")).toBeInTheDocument();
    expect(screen.getByText(/no url items were extracted/i)).toBeInTheDocument();

    rerender(
      <URLFindingsCard
        urlFindings={{
          urls_found_count: 1,
          email_domains_found: [],
          overall_status: "no_suspicious_indicators",
          items: [
            {
              domain: "external-portal.example",
              scheme: "https",
              status: "unverified_external_link",
              flags: [],
              note: "External domain could not be verified offline.",
            },
          ],
        }}
      />,
    );
    expect(screen.getByText("Unverified external link")).toBeInTheDocument();
    expect(container.querySelectorAll("a").length).toBe(0);
  });

  it("omits optional MLDetailsPanel sections when top_terms_filtered and notes are empty", () => {
    render(
      <MLDetailsPanel
        mlResult={{
          status: "ok",
          logreg_balanced: makeResult().ml_result.logreg_balanced,
          linear_svc_balanced: makeResult().ml_result.linear_svc_balanced,
          model_agreement: "both_clear",
          top_terms_filtered: [],
          notes: [],
        }}
      />,
    );
    fireEvent.click(screen.getByText(/technical ml model details/i));
    expect(screen.queryByText(/filtered term contributions/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/^model notes$/i)).not.toBeInTheDocument();
  });
});

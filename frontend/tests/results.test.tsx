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
  AuthenticityDetailStatus,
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
    const region = screen.getByRole("region", { name: /risk assessment results/i });
    expect(region).toHaveFocus();
    expect(
      screen.getByText(
        /analysis complete\. medium risk\. heuristic risk score 48 out of 100\. authenticity verification: unknown \/ unverified\. 0 behavioral warning signals detected\./i,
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

  it("renders dual-pillar combinations: Low+verified, Low+unknown, Low+trusted conflict, and High+signals", () => {
    // 1. Low + verified trusted reference (no conflict alert banner)
    const { rerender, queryByRole } = render(
      <AnalysisResult
        result={makeResult({
          risk_level: "Low",
          risk_score: 0,
          company_findings: {
            claimed_company: "Northwind Software",
            verification_status: "verified_domain_match",
            checked_domains: ["northwind.example"],
            explanation: "Matched operator trusted reference.",
            authenticity_status: "verified_trusted_reference",
            reference_source_trusted: true,
            domain_provenance: [
              { domain: "northwind.example", sources: ["sender_email"], category: "trusted_match" },
            ],
          },
        })}
      />,
    );
    expect(screen.getByText(/pillar a — fraud risk/i)).toBeInTheDocument();
    expect(screen.getByText(/pillar b — authenticity verification/i)).toBeInTheDocument();
    expect(screen.getAllByText(/verified trusted reference/i).length).toBeGreaterThanOrEqual(2);
    expect(queryByRole("alert")).not.toBeInTheDocument();

    // 2. Low + unknown authenticity (no alert banner, honest unknown wording)
    rerender(
      <AnalysisResult
        result={makeResult({
          risk_level: "Low",
          risk_score: 0,
          company_findings: {
            claimed_company: null,
            verification_status: "unknown",
            checked_domains: [],
            explanation: "No claimed company provided.",
            authenticity_status: "not_checked",
            reference_source_trusted: false,
            domain_provenance: [],
          },
        })}
      />,
    );
    expect(screen.getAllByText(/^not checked$/i).length).toBeGreaterThanOrEqual(2);
    expect(queryByRole("alert")).not.toBeInTheDocument();

    // 3. Low + trusted reference conflict -> prominent alert banner appears
    rerender(
      <AnalysisResult
        result={makeResult({
          risk_level: "Low",
          risk_score: 18,
          company_findings: {
            claimed_company: "Google",
            verification_status: "mismatched",
            checked_domains: ["google-careers-verify.example"],
            explanation: "Conflicts with trusted reference.",
            authenticity_status: "trusted_reference_conflict",
            reference_source_trusted: true,
            domain_provenance: [
              {
                domain: "google-careers-verify.example",
                sources: ["sender_email"],
                category: "conflict_trusted_reference",
              },
            ],
          },
        })}
      />,
    );
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(/conflicts with operator trusted reference despite low fraud risk/i);

    // 4. High + behavioral signals
    rerender(
      <AnalysisResult
        result={makeResult({
          risk_level: "High",
          risk_score: 75,
          detected_signals: [
            {
              family: "credential_theft",
              rule_id: "cred_otp_request",
              severity: "critical",
              reason: "Requests OTP code.",
              redacted_evidence: "send your OTP [REDACTED]",
            },
          ],
          additional_detected_signals: [
            {
              family: "credential_theft",
              rule_id: "cred_password_pin_request",
              severity: "critical",
              reason: "Requests banking password.",
              redacted_evidence: "password: [REDACTED]",
            },
          ],
        })}
      />,
    );
    expect(screen.getByText("High Risk")).toBeInTheDocument();
    expect(screen.getByText(/additional detected signals \(explainability only\)/i)).toBeInTheDocument();
    expect(screen.getByText(/did not add extra risk points/i)).toBeInTheDocument();
    expect(screen.getByText("cred_password_pin_request")).toBeInTheDocument();
  });

  it("renders all seven Phase 10.2 authenticity statuses with safe non-red unverified styling", () => {
    const cases: Array<{ status: AuthenticityDetailStatus; label: RegExp; allowRose: boolean }> = [
      { status: "verified_trusted_reference", label: /^verified trusted reference$/i, allowRose: false },
      { status: "trusted_reference_conflict", label: /^trusted reference conflict$/i, allowRose: true },
      { status: "possible_lexical_match", label: /^possible lexical match$/i, allowRose: false },
      { status: "unverified_lexical_mismatch", label: /^unverified lexical mismatch$/i, allowRose: false },
      { status: "free_email_provider", label: /^free email provider$/i, allowRose: false },
      { status: "insufficient_information", label: /^insufficient information$/i, allowRose: false },
      { status: "not_checked", label: /^not checked$/i, allowRose: false },
    ];
    for (const tc of cases) {
      const { container, unmount } = render(
        <CompanyFindingCard
          companyFindings={{
            claimed_company: tc.status === "not_checked" ? null : "Acme Corp",
            verification_status:
              tc.status === "verified_trusted_reference"
                ? "verified_domain_match"
                : tc.status === "trusted_reference_conflict" || tc.status === "unverified_lexical_mismatch"
                  ? "mismatched"
                  : tc.status === "possible_lexical_match"
                    ? "plausible_domain_match"
                    : tc.status === "free_email_provider"
                      ? "free_email_for_company"
                      : "unknown",
            checked_domains: tc.status === "not_checked" ? [] : ["acme.example"],
            explanation: `Detail for ${tc.status}.`,
            authenticity_status: tc.status,
            reference_source_trusted:
              tc.status === "verified_trusted_reference" || tc.status === "trusted_reference_conflict",
            domain_provenance: [],
          }}
        />,
      );
      expect(screen.getByText(tc.label)).toBeInTheDocument();
      if (!tc.allowRose) {
        expect(container.innerHTML).not.toContain("bg-rose-");
      } else {
        expect(container.innerHTML).toContain("bg-rose-");
      }
      unmount();
    }
  });

  it("groups domain provenance by source and renders inert text only", () => {
    const { container } = render(
      <CompanyFindingCard
        companyFindings={{
          claimed_company: "Northwind Software",
          verification_status: "verified_domain_match",
          checked_domains: ["northwind.example", "jobs.northwind.example"],
          explanation: "Verified against operator registry.",
          authenticity_status: "verified_trusted_reference",
          reference_source_trusted: true,
          domain_provenance: [
            { domain: "northwind.example", sources: ["sender_email"], category: "trusted_match" },
            { domain: "jobs.northwind.example", sources: ["application_url"], category: "trusted_match" },
            { domain: "github.com", sources: ["message_body"], category: "third_party_external" },
          ],
        }}
      />,
    );
    expect(screen.getByText("Sender email")).toBeInTheDocument();
    expect(screen.getByText("Application URL")).toBeInTheDocument();
    expect(screen.getByText("Message body")).toBeInTheDocument();
    expect(screen.getByText("github.com")).toBeInTheDocument();
    expect(screen.getByText("External third party")).toBeInTheDocument();
    expect(container.querySelectorAll("a").length).toBe(0);
  });

  it("renders reconciled score breakdown with overlap and policy adjustments and handles legacy omission", () => {
    const { rerender } = render(
      <AnalysisResult
        result={makeResult({
          risk_level: "Medium",
          risk_score: 59,
          score_breakdown: {
            groups: [
              { group_id: "G1", label: "Direct behavioral signals", points: 45, cap: 45, explanation: "OTP requested." },
              { group_id: "G2", label: "Supporting behavioral tactics", points: 0, cap: 15, explanation: "None." },
              { group_id: "G3", label: "ML text patterns", points: 10, cap: 20, explanation: "Split opinion." },
              { group_id: "G4", label: "URL structural indicators", points: 5, cap: 10, explanation: "userinfo_in_url" },
              { group_id: "G5", label: "Company/domain consistency", points: 10, cap: 10, explanation: "Trusted conflict." },
              { group_id: "G6", label: "Out-of-distribution / uncertainty", points: 0, cap: 0, explanation: "0 points." },
            ],
            raw_group_sum: 70,
            domain_overlap_adjustment: -3,
            raw_total_after_overlap: 67,
            policy_adjustment: -8,
            policy_adjustment_reason: "Capped at 59 (Medium) without two distinct corroborating buckets.",
            final_score: 59,
            note: "Heuristic point breakdown summing to final score.",
          },
        })}
      />,
    );
    expect(screen.getByText(/fraud risk score breakdown \(g1–g6\)/i)).toBeInTheDocument();
    expect(screen.getByText("70 pts")).toBeInTheDocument();
    expect(screen.getByText("-3 pts")).toBeInTheDocument();
    expect(screen.getByText("-8 pts")).toBeInTheDocument();
    expect(screen.getByText(/capped at 59 \(medium\)/i)).toBeInTheDocument();
    expect(screen.getByText("59 / 100")).toBeInTheDocument();

    // Legacy response without score_breakdown renders cleanly
    rerender(<AnalysisResult result={makeResult({ score_breakdown: undefined })} />);
    expect(
      screen.getByText(/detailed group-by-group score breakdown was not returned/i),
    ).toBeInTheDocument();
  });

  it("deduplicates uncertainty notes and lists offline blind spots", () => {
    render(
      <UncertaintyNotice
        unknownPatternCheck={{
          status: "in_distribution",
          raw_word_count: 30,
          in_vocab_features: 22,
          tfidf_oov_rate: 0.25,
          non_latin_ratio: 0.0,
          notes: ["Duplicate note."],
        }}
        uncertaintyNotes={["Duplicate note.", "Unique note."]}
      />,
    );
    expect(screen.getByText(/what could not be checked offline/i)).toBeInTheDocument();
    expect(screen.getAllByText("Duplicate note.")).toHaveLength(1);
    expect(screen.getByText("Unique note.")).toBeInTheDocument();
  });

  it("pluralizes additional explainability match wording in screen-reader announcement for 0, 1, and multiple", () => {
    const extra1 = {
      family: "credential_theft" as const,
      rule_id: "cred_password_pin_request",
      severity: "critical" as const,
      reason: "Requests password.",
      redacted_evidence: "password [REDACTED]",
    };
    const extra2 = {
      family: "upfront_payment" as const,
      rule_id: "pay_crypto_or_payment_app",
      severity: "critical" as const,
      reason: "Requests gift card.",
      redacted_evidence: "gift card",
    };

    const { rerender } = render(
      <AnalysisResult result={makeResult({ additional_detected_signals: [] })} />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      /0 behavioral warning signals detected\.$/i,
    );
    expect(screen.getByRole("status")).not.toHaveTextContent(/additional explainability/i);

    rerender(<AnalysisResult result={makeResult({ additional_detected_signals: [extra1] })} />);
    expect(screen.getByRole("status")).toHaveTextContent(
      /plus 1 additional explainability match\.$/i,
    );

    rerender(
      <AnalysisResult result={makeResult({ additional_detected_signals: [extra1, extra2] })} />,
    );
    expect(screen.getByRole("status")).toHaveTextContent(
      /plus 2 additional explainability matches\.$/i,
    );
  });

  it("keeps MLDetailsPanel summary and metric rows wrappable on narrow viewports", () => {
    const { container } = render(<MLDetailsPanel mlResult={makeResult().ml_result} />);
    const summary = container.querySelector("summary");
    expect(summary).not.toBeNull();
    expect(summary?.className).toContain("flex-wrap");
    const statusPill = screen.getByText(/both models available/i);
    expect(statusPill.className).toContain("whitespace-nowrap");
    const metricRows = container.querySelectorAll("dl > div");
    expect(metricRows.length).toBeGreaterThan(0);
    for (const row of metricRows) {
      expect(row.className).toContain("flex-wrap");
      expect(row.className).toContain("gap-x-3");
    }
  });

  it("uses 7:5 side-by-side layout for ScoreBreakdown and RecommendedActions and adapts SignalsList columns", () => {
    const sig1 = {
      family: "credential_theft" as const,
      rule_id: "cred_otp_request",
      severity: "critical" as const,
      reason: "Requests OTP.",
      redacted_evidence: "OTP [REDACTED]",
    };
    const sig2 = {
      family: "upfront_payment" as const,
      rule_id: "pay_pre_employment_fee",
      severity: "critical" as const,
      reason: "Requests fee.",
      redacted_evidence: "fee $50",
    };

    const { container, rerender } = render(
      <AnalysisResult result={makeResult({ detected_signals: [sig1] })} />,
    );

    const scoreWrapper = screen
      .getByRole("heading", { name: /fraud risk score breakdown/i })
      .closest("section")?.parentElement;
    const actionsWrapper = screen
      .getByRole("heading", { name: /recommended next steps/i })
      .closest("section")?.parentElement;
    expect(scoreWrapper?.className).toContain("xl:col-span-7");
    expect(actionsWrapper?.className).toContain("xl:col-span-5");
    expect(scoreWrapper?.parentElement?.className).toContain("xl:grid-cols-12");

    // Single signal stays full-width (no lg:grid-cols-2)
    const signalsSectionSingle = screen
      .getByRole("heading", { name: /detected behavioral signals/i })
      .closest("section");
    expect(signalsSectionSingle?.querySelector("ul")?.className).not.toContain("lg:grid-cols-2");

    // Multiple signals switch to 2 columns on lg+
    rerender(<AnalysisResult result={makeResult({ detected_signals: [sig1, sig2] })} />);
    const signalsSectionMulti = screen
      .getByRole("heading", { name: /detected behavioral signals/i })
      .closest("section");
    expect(signalsSectionMulti?.querySelector("ul")?.className).toContain("lg:grid-cols-2");
    expect(container.querySelectorAll("li").length).toBeGreaterThanOrEqual(2);
  });
});

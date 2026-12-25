import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import type { AnalyzeResponse, HealthResponse } from "../src/types/api";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeHealth(overrides?: Partial<HealthResponse>): HealthResponse {
  return {
    status: "ok",
    pipeline_ready: true,
    analysis_mode: "operational",
    api_version: "0.1.0",
    startup_status: "ready",
    ml_models_ready: true,
    ...overrides,
  };
}

function makeAnalysis(): AnalyzeResponse {
  return {
    risk_level: "Low",
    risk_score: 5,
    risk_score_note: "Heuristic composite risk score (0-100); not a calibrated fraud probability.",
    ml_result: {
      status: "ok",
      logreg_balanced: {
        score_type: "predict_proba",
        probability_suspicious: 0.2,
        default_threshold: 0.5,
        flagged: false,
        heuristic_contribution: 0.25,
      },
      linear_svc_balanced: {
        score_type: "decision_function",
        decision_margin: -0.6,
        default_threshold: 0.0,
        flagged: false,
        heuristic_contribution: 0.25,
        note: "Raw SVM margin score; NOT a probability.",
      },
      model_agreement: "both_clear",
      top_terms_filtered: [],
      notes: [],
    },
    detected_signals: [],
    url_findings: {
      urls_found_count: 0,
      email_domains_found: [],
      overall_status: "none_found",
      items: [],
    },
    company_findings: {
      claimed_company: null,
      verification_status: "unknown",
      checked_domains: [],
      explanation: "Unknown.",
    },
    unknown_pattern_check: {
      status: "in_distribution",
      raw_word_count: 20,
      in_vocab_features: 15,
      tfidf_oov_rate: 0.25,
      non_latin_ratio: 0.0,
      notes: [],
    },
    explanation: "Assessment summary.",
    recommended_user_actions: [],
    uncertainty_notes: [],
  };
}

describe("Phase 9.3 UI & hooks", () => {
  afterEach(() => {
    window.localStorage.clear();
    window.sessionStorage.clear();
  });

  it("shows loading, degraded, unavailable, and retries health checks", async () => {
    let resolveFirstHealth!: (res: Response) => void;
    const firstHealth = new Promise<Response>((resolve) => {
      resolveFirstHealth = resolve;
    });

    const fetchMock = vi
      .fn<typeof fetch>()
      .mockReturnValueOnce(firstHealth)
      .mockResolvedValueOnce(
        jsonResponse(
          makeHealth({
            status: "unavailable",
            pipeline_ready: false,
            analysis_mode: "unavailable",
            startup_status: "pipeline_init_failed",
            ml_models_ready: false,
          }),
          503,
        ),
      )
      .mockResolvedValueOnce(jsonResponse(makeHealth(), 200));

    render(<App fetchImpl={fetchMock} />);

    // Initial loading state
    expect(screen.getByText(/checking local backend service readiness/i)).toBeInTheDocument();

    // Resolve degraded health
    resolveFirstHealth(
      jsonResponse(
        makeHealth({
          status: "degraded",
          analysis_mode: "degraded",
          ml_models_ready: false,
        }),
        200,
      ),
    );
    await waitFor(() => {
      expect(screen.getByText(/service running in degraded mode/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/one or both ml models are not currently loaded/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/backend status: degraded/i)).toBeInTheDocument();

    // Retry -> 503 unavailable (disables Analyze button)
    fireEvent.click(screen.getByRole("button", { name: /retry check/i }));
    await waitFor(() => {
      expect(screen.getByText(/detection pipeline unavailable/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /analyze offer/i })).toBeDisabled();

    // Retry -> operational (enables Analyze button)
    fireEvent.click(screen.getByRole("button", { name: /retry check/i }));
    await waitFor(() => {
      expect(screen.getByText(/service operational/i)).toBeInTheDocument();
    });
    expect(screen.getByRole("button", { name: /analyze offer/i })).toBeEnabled();
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("shows unreachable state when health fetch fails", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Connection refused"));
    render(<App fetchImpl={fetchMock} />);

    await waitFor(() => {
      expect(screen.getByText(/backend service unreachable/i)).toBeInTheDocument();
    });
    expect(screen.getByLabelText(/backend status: offline/i)).toBeInTheDocument();
  });

  it("validates required message and optional metadata limits inline", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(makeHealth(), 200));
    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    // Blank submit
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/please paste a job or internship offer message/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/offer message/i)).toHaveAttribute("aria-invalid", "true");
    expect(fetchMock).toHaveBeenCalledTimes(1); // Only initial health check

    // Optional metadata over limit
    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Valid offer message." },
    });
    fireEvent.change(screen.getByLabelText(/claimed company/i), {
      target: { value: "x".repeat(501) },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/company name must not exceed 500 characters/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/claimed company/i)).toHaveAttribute("aria-invalid", "true");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("applies all three clearly-labelled fictional presets", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(makeHealth(), 200));
    render(<App fetchImpl={fetchMock} />);

    expect(screen.getByText(/synthetic examples only/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /fictional: ordinary-looking offer/i }));
    expect((screen.getByLabelText(/claimed company/i) as HTMLInputElement).value).toBe(
      "Northwind Software",
    );
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toContain(
      "(Fictional)",
    );
    expect((screen.getByLabelText(/sender email/i) as HTMLInputElement).value).toContain(
      ".example",
    );

    fireEvent.click(screen.getByRole("button", { name: /fictional: upfront-fee offer/i }));
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toMatch(
      /registration fee/i,
    );
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toMatch(
      /send your 6-digit otp/i,
    );

    fireEvent.click(screen.getByRole("button", { name: /fictional: insufficient info/i }));
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toBe(
      "Hiring urgently. DM for details.",
    );
    expect((screen.getByLabelText(/claimed company/i) as HTMLInputElement).value).toBe("");
  });

  it("shows loading state, prevents duplicate submits, clears state, and avoids storage", async () => {
    let resolveAnalyze!: (res: Response) => void;
    const pendingAnalyze = new Promise<Response>((resolve) => {
      resolveAnalyze = resolve;
    });

    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse(makeHealth(), 200))
      .mockReturnValueOnce(pendingAnalyze);

    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Software developer opening with official portal." },
    });

    // Double submit on form synchronously -> only ONE /analyze POST dispatched
    const form = screen.getByLabelText(/offer message/i).closest("form")!;
    fireEvent.submit(form);
    fireEvent.submit(form);

    expect(await screen.findByText(/analyzing…/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /analyzing/i })).toBeDisabled();
    expect(fetchMock).toHaveBeenCalledTimes(2); // 1 health + 1 analyze

    resolveAnalyze(jsonResponse(makeAnalysis(), 200));
    await waitFor(() => {
      expect(screen.getByText(/risk assessment summary/i)).toBeInTheDocument();
    });

    // Zero browser persistence
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);

    // Clear resets form and result
    fireEvent.click(screen.getByRole("button", { name: /^clear$/i }));
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toBe("");
    expect(screen.queryByText(/risk assessment summary/i)).not.toBeInTheDocument();
  });

  it("ignores stale analyze response if user clears mid-request", async () => {
    let resolveAnalyze!: (res: Response) => void;
    const pendingAnalyze = new Promise<Response>((resolve) => {
      resolveAnalyze = resolve;
    });

    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse(makeHealth(), 200))
      .mockReturnValueOnce(pendingAnalyze);

    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Pending offer message." },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/analyzing…/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /^clear$/i }));
    resolveAnalyze(jsonResponse(makeAnalysis(), 200));

    await Promise.resolve();
    expect(screen.queryByText(/risk assessment summary/i)).not.toBeInTheDocument();
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toBe("");
  });

  it("renders distinct friendly API error banners and supports dismiss", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(jsonResponse(makeHealth(), 200))
      .mockResolvedValueOnce(
        jsonResponse({ detail: "Request body exceeds maximum allowed size of 262144 bytes." }, 413),
      )
      .mockResolvedValueOnce(
        jsonResponse(
          {
            detail: {
              message: "Request validation failed.",
              errors: [
                { loc: ["<unexpected_field>"], type: "extra_forbidden", msg: "Extra inputs are not permitted" },
              ],
              truncated: true,
              omitted_count: 5,
            },
          },
          422,
        ),
      )
      .mockResolvedValueOnce(jsonResponse({ detail: "INTERNAL_SECRET_TRACE" }, 500));

    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Valid test offer." },
    });

    // 413
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/message too large \(http 413\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /dismiss error/i }));
    expect(screen.queryByText(/message too large/i)).not.toBeInTheDocument();

    // 422 with truncation
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/please check your input/i)).toBeInTheDocument();
    expect(screen.getByText(/5 truncated/i)).toBeInTheDocument();

    // 500 without leaking secret
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/backend analysis error \(http 500\)/i)).toBeInTheDocument();
    expect(screen.queryByText(/INTERNAL_SECRET_TRACE/)).not.toBeInTheDocument();
  });
});

import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../src/App";
import { ErrorBanner } from "../src/components/ErrorBanner";
import { ServiceStatusBanner } from "../src/components/ServiceStatusBanner";
import { DEMO_PRESETS } from "../src/data/demoPresets";
import { useOfferAnalysis } from "../src/hooks/useOfferAnalysis";
import { ApiClientError } from "../src/lib/apiClient";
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
    expect(screen.getByLabelText(/backend status: degraded/i)).not.toHaveAttribute("role");
    expect(screen.getAllByRole("status")).toHaveLength(1);

    // Retry -> 503 unavailable (disables Analyze button)
    fireEvent.click(screen.getByRole("button", { name: /retry check/i }));
    await waitFor(() => {
      expect(screen.getByText(/detection pipeline unavailable/i)).toBeInTheDocument();
    });
    expect(screen.getAllByRole("alert")).toHaveLength(1);
    expect(screen.queryAllByRole("status")).toHaveLength(0);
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

    // Blank submit focuses required raw_message field
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/please paste a job or internship offer message/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/offer message/i)).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText(/offer message/i)).toHaveFocus();
    expect(fetchMock).toHaveBeenCalledTimes(1); // Only initial health check

    // Optional metadata over limit focuses first invalid field
    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Valid offer message." },
    });
    fireEvent.change(screen.getByLabelText(/claimed company/i), {
      target: { value: "x".repeat(501) },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/company name must not exceed 500 characters/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/claimed company/i)).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText(/claimed company/i)).toHaveFocus();
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Clearing company error and exceeding sender email focuses sender email
    fireEvent.change(screen.getByLabelText(/claimed company/i), { target: { value: "Acme" } });
    fireEvent.change(screen.getByLabelText(/sender email/i), { target: { value: "a".repeat(501) } });
    fireEvent.change(screen.getByLabelText(/application url/i), { target: { value: "u".repeat(2001) } });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/sender email must not exceed 500 characters/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/sender email/i)).toHaveFocus();

    // Typing into another field must NOT steal focus
    const urlInput = screen.getByLabelText(/application url/i);
    urlInput.focus();
    fireEvent.change(screen.getByLabelText(/claimed company/i), { target: { value: "Acme Inc" } });
    expect(urlInput).toHaveFocus();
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
    expect((screen.getByLabelText(/claimed company/i) as HTMLInputElement).value).toBe(
      "Example FastTrack Careers",
    );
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
      expect(screen.getByText(/pillar a — fraud risk/i)).toBeInTheDocument();
    });

    // Zero browser persistence
    expect(window.localStorage.length).toBe(0);
    expect(window.sessionStorage.length).toBe(0);

    // Clear resets form and result
    fireEvent.click(screen.getByRole("button", { name: /^clear$/i }));
    expect((screen.getByLabelText(/offer message/i) as HTMLTextAreaElement).value).toBe("");
    expect(screen.queryByText(/pillar a — fraud risk/i)).not.toBeInTheDocument();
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
    expect(screen.queryByText(/pillar a — fraud risk/i)).not.toBeInTheDocument();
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
      .mockResolvedValueOnce(jsonResponse({ detail: "INTERNAL_SECRET_TRACE" }, 500))
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Too many requests." }), {
          status: 429,
          headers: { "Content-Type": "application/json", "Retry-After": "5" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Too many requests." }), {
          status: 429,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Too many requests." }), {
          status: 429,
          headers: { "Content-Type": "application/json", "Retry-After": "1" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ detail: "Analysis service is temporarily busy." }), {
          status: 503,
          headers: { "Content-Type": "application/json", "Retry-After": "2" },
        }),
      );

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

    // 429 with Retry-After seconds
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/too many requests \(http 429\)/i)).toBeInTheDocument();
    expect(screen.getByText(/wait 5 seconds before trying again/i)).toBeInTheDocument();

    // 429 without Retry-After header
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/wait a moment before trying again/i)).toBeInTheDocument();

    // 429 singular grammar (1 second)
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/wait 1 second before trying again/i)).toBeInTheDocument();

    // 503 with Retry-After hint
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/retry in about 2 seconds/i)).toBeInTheDocument();
  });

  it("aborts active request on clear, applyPreset, and unmount without showing errors", async () => {
    const signals: AbortSignal[] = [];
    const fetchMock = vi.fn<typeof fetch>().mockImplementation((url, init) => {
      if (String(url).includes("/health")) {
        return Promise.resolve(jsonResponse(makeHealth(), 200));
      }
      if (init?.signal) {
        signals.push(init.signal);
      }
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });

    // 1. UI clear() and unmount abort in-flight requests cleanly with zero error banners
    const { unmount } = render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Pending offer message." },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/analyzing…/i)).toBeInTheDocument();
    expect(signals[0].aborted).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: /^clear$/i }));
    expect(signals[0].aborted).toBe(true);
    await Promise.resolve();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.queryByText(/pillar a — fraud risk/i)).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "Third pending offer." },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/analyzing…/i)).toBeInTheDocument();
    expect(signals[1].aborted).toBe(false);
    unmount();
    expect(signals[1].aborted).toBe(true);

    // 2. applyPreset() hook aborts active request and resets an existing result
    const hookSignals: AbortSignal[] = [];
    let callCount = 0;
    const hookFetch = vi.fn<typeof fetch>().mockImplementation((_url, init) => {
      callCount += 1;
      if (init?.signal) {
        hookSignals.push(init.signal);
      }
      if (callCount === 1) {
        return Promise.resolve(jsonResponse(makeAnalysis(), 200));
      }
      return new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => {
          reject(new DOMException("Aborted", "AbortError"));
        });
      });
    });

    const { result } = renderHook(() => useOfferAnalysis({ fetchImpl: hookFetch }));
    act(() => {
      result.current.setField("raw_message", "Initial offer text.");
    });
    await act(async () => {
      await result.current.submit();
    });
    expect(result.current.result).not.toBeNull();

    // applyPreset clears existing result
    act(() => {
      result.current.applyPreset(DEMO_PRESETS[0]);
    });
    expect(result.current.result).toBeNull();
    expect(result.current.values.claimed_company).toBe("Northwind Software");

    // Start pending submit then switch preset -> aborts signal, no apiError
    act(() => {
      void result.current.submit();
    });
    expect(result.current.isSubmitting).toBe(true);
    expect(hookSignals[1].aborted).toBe(false);

    act(() => {
      result.current.applyPreset(DEMO_PRESETS[2]);
    });
    expect(hookSignals[1].aborted).toBe(true);
    expect(result.current.isSubmitting).toBe(false);
    expect(result.current.apiError).toBeNull();
    expect(result.current.values.raw_message).toBe("Hiring urgently. DM for details.");
  });

  it("shows near-byte-limit warning and body_size validation error for expanded JSON payloads", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(makeHealth(), 200));
    render(<App fetchImpl={fetchMock} />);
    await waitFor(() => expect(screen.getByText(/service operational/i)).toBeInTheDocument());

    // Control char \u0001 serializes to "\\u0001" (6 UTF-8 bytes) in JSON while staying 1 code point.
    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "\u0001".repeat(40_000) },
    });
    expect(screen.getByText(/payload size:/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/offer message/i), {
      target: { value: "\u0001".repeat(45_000) },
    });
    fireEvent.click(screen.getByRole("button", { name: /analyze offer/i }));
    expect(await screen.findByText(/exceeds the 262,144-byte limit/i)).toBeInTheDocument();
  });

  it("disables Retry check button while ServiceStatusBanner is checking", () => {
    const { rerender } = render(
      <ServiceStatusBanner
        mode="degraded"
        health={makeHealth({ status: "degraded", analysis_mode: "degraded", ml_models_ready: false })}
        errorMessage={null}
        isChecking={true}
        onRetry={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: /checking…/i })).toBeDisabled();

    rerender(
      <ServiceStatusBanner
        mode="unavailable"
        health={makeHealth({ status: "unavailable", pipeline_ready: false, analysis_mode: "unavailable" })}
        errorMessage={null}
        isChecking={true}
        onRetry={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: /checking…/i })).toBeDisabled();
  });

  it("renders ErrorBanner copy for 415, 503, timeout, network_error, and invalid_response", () => {
    const cases: Array<{ err: ApiClientError; expected: RegExp }> = [
      {
        err: new ApiClientError("unsupported_media_type", "bad ct", { status: 415 }),
        expected: /unsupported request format \(http 415\)/i,
      },
      {
        err: new ApiClientError("service_unavailable", "down", { status: 503 }),
        expected: /detection service unavailable \(http 503\)/i,
      },
      {
        err: new ApiClientError("timeout", "timed out"),
        expected: /request timed out/i,
      },
      {
        err: new ApiClientError("network_error", "offline"),
        expected: /connection error/i,
      },
      {
        err: new ApiClientError("invalid_response", "bad json", { status: 200 }),
        expected: /unexpected backend response/i,
      },
    ];

    for (const tc of cases) {
      const { unmount } = render(<ErrorBanner error={tc.err} onDismiss={vi.fn()} />);
      expect(screen.getByText(tc.expected)).toBeInTheDocument();
      unmount();
    }
  });
});

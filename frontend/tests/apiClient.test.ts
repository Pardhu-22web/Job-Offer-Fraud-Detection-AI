import { describe, expect, it, vi } from "vitest";
import { ApiClientError, analyzeOffer, checkHealth } from "../src/lib/apiClient";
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

function makeAnalysis(overrides?: Partial<AnalyzeResponse>): AnalyzeResponse {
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
      top_terms_filtered: [{ term: "careers", contribution: -0.1, direction: "legitimate" }],
      notes: [],
    },
    detected_signals: [],
    url_findings: {
      urls_found_count: 1,
      email_domains_found: ["northwind.example"],
      overall_status: "no_suspicious_indicators",
      items: [
        {
          domain: "careers.northwind.example",
          scheme: "https",
          status: "no_suspicious_indicators",
          flags: [],
          note: "Offline structural inspection only; no live reputation lookup performed.",
        },
      ],
    },
    company_findings: {
      claimed_company: "Northwind Software",
      verification_status: "plausible_domain_match",
      checked_domains: ["careers.northwind.example"],
      explanation: "Plausible domain match based on lexical comparison only.",
    },
    unknown_pattern_check: {
      status: "in_distribution",
      raw_word_count: 18,
      in_vocab_features: 14,
      tfidf_oov_rate: 0.22,
      non_latin_ratio: 0.0,
      notes: [],
    },
    explanation: "No major suspicious indicators were detected.",
    recommended_user_actions: ["Verify independently via the official company website."],
    uncertainty_notes: ["Offline analysis only."],
    ...overrides,
  };
}

describe("checkHealth", () => {
  it("parses operational HTTP 200 health response", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(makeHealth(), 200));
    const res = await checkHealth({ fetchImpl: fetchMock, baseUrl: "" });
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/health",
      expect.objectContaining({ method: "GET" }),
    );
    expect(res.ok).toBe(true);
    expect(res.httpStatus).toBe(200);
    expect(res.health.status).toBe("ok");
  });

  it("parses degraded HTTP 200 health response", async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(
        jsonResponse(
          makeHealth({ status: "degraded", analysis_mode: "degraded", ml_models_ready: false }),
          200,
        ),
      );
    const res = await checkHealth({ fetchImpl: fetchMock });
    expect(res.ok).toBe(true);
    expect(res.health.status).toBe("degraded");
    expect(res.health.ml_models_ready).toBe(false);
  });

  it("parses valid HealthResponse JSON returned with HTTP 503", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(
      jsonResponse(
        makeHealth({
          status: "unavailable",
          pipeline_ready: false,
          analysis_mode: "unavailable",
          startup_status: "registry_load_failed",
          ml_models_ready: false,
        }),
        503,
      ),
    );
    const res = await checkHealth({ fetchImpl: fetchMock });
    expect(res.ok).toBe(false);
    expect(res.httpStatus).toBe(503);
    expect(res.health.startup_status).toBe("registry_load_failed");
    expect(res.health.pipeline_ready).toBe(false);
  });

  it("rejects malformed JSON, invalid schema, and unexpected statuses", async () => {
    const badJson = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("{not-json", { status: 200 }));
    await expect(checkHealth({ fetchImpl: badJson })).rejects.toMatchObject({
      kind: "invalid_response",
      status: 200,
    });

    const badSchema = vi
      .fn<typeof fetch>()
      .mockResolvedValue(jsonResponse({ status: "weird" }, 503));
    await expect(checkHealth({ fetchImpl: badSchema })).rejects.toMatchObject({
      kind: "invalid_response",
      status: 503,
    });

    const badStatus = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse({}, 502));
    await expect(checkHealth({ fetchImpl: badStatus })).rejects.toMatchObject({
      kind: "http_error",
      status: 502,
    });

    const rateLimited = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Too many requests." }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "12" },
      }),
    );
    await expect(checkHealth({ fetchImpl: rateLimited })).rejects.toMatchObject({
      kind: "rate_limited",
      status: 429,
      retryAfterSeconds: 12,
    });
  });

  it("maps network failures and timeouts cleanly", async () => {
    const netFail = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Failed to fetch"));
    await expect(checkHealth({ fetchImpl: netFail })).rejects.toMatchObject({
      kind: "network_error",
      status: null,
    });

    const hang = vi.fn<typeof fetch>().mockImplementation(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }),
    );
    await expect(checkHealth({ fetchImpl: hang, timeoutMs: 10 })).rejects.toMatchObject({
      kind: "timeout",
      status: null,
    });
  });
});

describe("analyzeOffer", () => {
  it("posts only the four permitted keys and returns typed response", async () => {
    const fetchMock = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(makeAnalysis(), 200));
    const logSpy = vi.spyOn(console, "log").mockImplementation(() => {});

    const secretMessage = "Hiring Python developer. SecretToken_XYZ123";
    const result = await analyzeOffer(
      {
        raw_message: secretMessage,
        claimed_company: "  Northwind Software  ",
        sender_email: "  ",
        application_url: "https://careers.northwind.example/jobs/1",
        ...({ reference_domains: ["evil.example"] } as Record<string, unknown>),
      },
      { fetchImpl: fetchMock, baseUrl: "" },
    );

    expect(result.risk_level).toBe("Low");
    expect(result.ml_result.logreg_balanced?.score_type).toBe("predict_proba");
    expect(result.ml_result.linear_svc_balanced?.score_type).toBe("decision_function");

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("/api/v1/analyze");
    expect(init?.method).toBe("POST");
    const sentBody = JSON.parse(String(init?.body)) as Record<string, unknown>;
    expect(Object.keys(sentBody).sort()).toEqual([
      "application_url",
      "claimed_company",
      "raw_message",
      "sender_email",
    ]);
    expect("reference_domains" in sentBody).toBe(false);
    expect(sentBody.sender_email).toBeNull();
    expect(sentBody.claimed_company).toBe("Northwind Software");
    expect(logSpy).not.toHaveBeenCalled();
    logSpy.mockRestore();
  });

  it("accepts partial and unavailable ML results with nullable fields", async () => {
    const partial = makeAnalysis({
      ml_result: {
        status: "partial",
        logreg_balanced: {
          score_type: "predict_proba",
          probability_suspicious: 0.4,
          default_threshold: 0.5,
          flagged: false,
          heuristic_contribution: 0.5,
        },
        linear_svc_balanced: null,
        model_agreement: null,
        top_terms_filtered: [],
        notes: ["LinearSVC unavailable."],
      },
      company_findings: {
        claimed_company: null,
        verification_status: "unknown",
        checked_domains: [],
        explanation: "Unknown.",
      },
    });
    const fetchPartial = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(partial, 200));
    const resPartial = await analyzeOffer(
      { raw_message: "Internship opening." },
      { fetchImpl: fetchPartial },
    );
    expect(resPartial.ml_result.status).toBe("partial");
    expect(resPartial.ml_result.linear_svc_balanced).toBeNull();
    expect(resPartial.company_findings.claimed_company).toBeNull();

    const unavailable = makeAnalysis({
      ml_result: {
        status: "unavailable",
        logreg_balanced: null,
        linear_svc_balanced: null,
        model_agreement: null,
        top_terms_filtered: [],
        notes: ["ML predictor unavailable."],
      },
    });
    const fetchUnavail = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(unavailable, 200));
    const resUnavail = await analyzeOffer(
      { raw_message: "Internship opening." },
      { fetchImpl: fetchUnavail },
    );
    expect(resUnavail.ml_result.status).toBe("unavailable");
    expect(resUnavail.ml_result.logreg_balanced).toBeNull();
  });

  it("rejects malformed 200 JSON and swapped score_type", async () => {
    const badJson = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response("<html>error</html>", { status: 200 }));
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: badJson }),
    ).rejects.toMatchObject({ kind: "invalid_response", status: 200 });

    const swapped = makeAnalysis();
    swapped.ml_result.logreg_balanced = {
      ...swapped.ml_result.logreg_balanced!,
      score_type: "decision_function" as "predict_proba",
    };
    const fetchSwapped = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(swapped, 200));
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: fetchSwapped }),
    ).rejects.toMatchObject({ kind: "invalid_response", status: 200 });
  });

  it("maps HTTP 413, 415, 422, 500, and 503 distinctly without leaking secrets", async () => {
    const cases: Array<{
      status: number;
      body: unknown;
      expectedKind: ApiClientError["kind"];
      forbiddenText?: string;
    }> = [
      {
        status: 413,
        body: { detail: "Request body exceeds maximum allowed size of 262144 bytes." },
        expectedKind: "payload_too_large",
      },
      {
        status: 415,
        body: { detail: "Unsupported content type. Expected application/json." },
        expectedKind: "unsupported_media_type",
      },
      {
        status: 422,
        body: {
          detail: {
            message: "Request validation failed.",
            errors: [
              { loc: ["<unexpected_field>"], type: "extra_forbidden", msg: "Extra inputs are not permitted" },
            ],
            truncated: true,
            omitted_count: 10,
          },
        },
        expectedKind: "validation_error",
      },
      {
        status: 500,
        body: { detail: "Internal trace with PRIVATE_PATH_SECRET" },
        expectedKind: "server_error",
        forbiddenText: "PRIVATE_PATH_SECRET",
      },
      {
        status: 503,
        body: { detail: "Detection pipeline is unavailable." },
        expectedKind: "service_unavailable",
      },
    ];

    for (const testCase of cases) {
      const fetchMock = vi
        .fn<typeof fetch>()
        .mockResolvedValue(jsonResponse(testCase.body, testCase.status));
      let caught: unknown;
      try {
        await analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: fetchMock });
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(ApiClientError);
      const apiErr = caught as ApiClientError;
      expect(apiErr.kind).toBe(testCase.expectedKind);
      expect(apiErr.status).toBe(testCase.status);
      if (testCase.forbiddenText) {
        expect(apiErr.message).not.toContain(testCase.forbiddenText);
      }
      if (testCase.status === 422) {
        expect(apiErr.validationDetail?.truncated).toBe(true);
        expect(apiErr.validationDetail?.omitted_count).toBe(10);
      }
    }
  });

  it("maps HTTP 429 and 503 Retry-After headers safely", async () => {
    const intHeader = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Too many requests. Please wait before trying again." }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "7" },
      }),
    );
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: intHeader }),
    ).rejects.toMatchObject({
      kind: "rate_limited",
      status: 429,
      retryAfterSeconds: 7,
    });

    const badHeader = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Too many requests." }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "not-a-number" },
      }),
    );
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: badHeader }),
    ).rejects.toMatchObject({
      kind: "rate_limited",
      status: 429,
      retryAfterSeconds: null,
    });

    const dateHeaderValue = new Date(Date.now() + 15_000).toUTCString();
    const dateHeader = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Too many requests." }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": dateHeaderValue },
      }),
    );
    let dateErr: unknown;
    try {
      await analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: dateHeader });
    } catch (err) {
      dateErr = err;
    }
    expect(dateErr).toBeInstanceOf(ApiClientError);
    expect((dateErr as ApiClientError).kind).toBe("rate_limited");
    expect((dateErr as ApiClientError).retryAfterSeconds).toBeGreaterThanOrEqual(1);
    expect((dateErr as ApiClientError).retryAfterSeconds).toBeLessThanOrEqual(20);

    const busy503 = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Analysis service is temporarily busy." }), {
        status: 503,
        headers: { "Content-Type": "application/json", "Retry-After": "1" },
      }),
    );
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: busy503 }),
    ).rejects.toMatchObject({
      kind: "service_unavailable",
      status: 503,
      retryAfterSeconds: 1,
    });

    // Edge cases: 0, negative, float, past date, missing header -> null; huge int -> capped 3600
    for (const invalidVal of ["0", "-5", "1.5", "2099-01-01", new Date(Date.now() - 5_000).toUTCString()]) {
      const f = vi.fn<typeof fetch>().mockResolvedValue(
        new Response(JSON.stringify({ detail: "Too many requests." }), {
          status: 429,
          headers: { "Content-Type": "application/json", "Retry-After": invalidVal },
        }),
      );
      await expect(
        analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: f }),
      ).rejects.toMatchObject({ kind: "rate_limited", retryAfterSeconds: null });
    }

    const huge = vi.fn<typeof fetch>().mockResolvedValue(
      new Response(JSON.stringify({ detail: "Too many requests." }), {
        status: 429,
        headers: { "Content-Type": "application/json", "Retry-After": "999999" },
      }),
    );
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: huge }),
    ).rejects.toMatchObject({ kind: "rate_limited", retryAfterSeconds: 3600 });
  });

  it("handles client validation failure, network failure, and timeout safely", async () => {
    const fetchMock = vi.fn<typeof fetch>();
    await expect(
      analyzeOffer({ raw_message: "   " }, { fetchImpl: fetchMock }),
    ).rejects.toMatchObject({ kind: "validation_error", status: null });
    expect(fetchMock).not.toHaveBeenCalled();

    const secret = "MY_OTP_CODE_987654";
    const netFail = vi.fn<typeof fetch>().mockRejectedValue(new TypeError("Connection refused"));
    try {
      await analyzeOffer({ raw_message: `Message with ${secret}` }, { fetchImpl: netFail });
      expect.unreachable("Should have thrown");
    } catch (err) {
      expect(err).toBeInstanceOf(ApiClientError);
      expect((err as ApiClientError).kind).toBe("network_error");
      expect((err as ApiClientError).message).not.toContain(secret);
    }

    const hang = vi.fn<typeof fetch>().mockImplementation(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }),
    );
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: hang, timeoutMs: 10 }),
    ).rejects.toMatchObject({ kind: "timeout", status: null });
  });

  it("supports external AbortSignal cancellation distinct from timeout and cleans up listeners", async () => {
    // Already-aborted signal fails immediately without calling fetch
    const alreadyAborted = new AbortController();
    alreadyAborted.abort();
    const unusedFetch = vi.fn<typeof fetch>();
    await expect(
      analyzeOffer(
        { raw_message: "Valid offer." },
        { fetchImpl: unusedFetch, signal: alreadyAborted.signal },
      ),
    ).rejects.toMatchObject({ name: "AbortError" });
    expect(unusedFetch).not.toHaveBeenCalled();

    // Mid-flight caller abort throws AbortError (NOT ApiClientError timeout) and cleans up listener
    const controller = new AbortController();
    const removeSpy = vi.spyOn(controller.signal, "removeEventListener");
    const hang = vi.fn<typeof fetch>().mockImplementation(
      (_url, init) =>
        new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        }),
    );

    const promise = analyzeOffer(
      { raw_message: "Valid offer." },
      { fetchImpl: hang, timeoutMs: 5_000, signal: controller.signal },
    );
    controller.abort();

    let caught: unknown;
    try {
      await promise;
    } catch (err) {
      caught = err;
    }
    expect(caught).not.toBeInstanceOf(ApiClientError);
    expect((caught as { name?: string }).name).toBe("AbortError");
    expect(removeSpy).toHaveBeenCalledWith("abort", expect.any(Function));
    removeSpy.mockRestore();
  });

  it("validates Phase 10.2 additive fields and rejects malformed breakdowns", async () => {
    const rich = makeAnalysis({
      risk_score: 45,
      risk_level: "Medium",
      additional_detected_signals: [
        {
          family: "credential_theft",
          rule_id: "cred_password_pin_request",
          severity: "critical",
          reason: "Requests password.",
          redacted_evidence: "password: [REDACTED]",
        },
      ],
      score_breakdown: {
        groups: [
          { group_id: "G1", label: "Direct", points: 45, cap: 45, explanation: "OTP requested." },
          { group_id: "G2", label: "Supporting", points: 0, cap: 15, explanation: "None." },
          { group_id: "G3", label: "ML", points: 0, cap: 20, explanation: "Both clear." },
          { group_id: "G4", label: "URL", points: 0, cap: 10, explanation: "None." },
          { group_id: "G5", label: "Company", points: 0, cap: 10, explanation: "Trusted match." },
          { group_id: "G6", label: "OOD", points: 0, cap: 0, explanation: "Uncertainty only." },
        ],
        raw_group_sum: 45,
        domain_overlap_adjustment: 0,
        raw_total_after_overlap: 45,
        policy_adjustment: 0,
        policy_adjustment_reason: null,
        final_score: 45,
        note: "Heuristic point breakdown; not a calibrated fraud probability.",
      },
      company_findings: {
        claimed_company: "Northwind Software",
        verification_status: "verified_domain_match",
        checked_domains: ["northwind.example"],
        explanation: "Verified against operator-configured reference.",
        authenticity_status: "verified_trusted_reference",
        reference_source_trusted: true,
        domain_provenance: [
          {
            domain: "northwind.example",
            sources: ["sender_email"],
            category: "trusted_match",
          },
          {
            domain: "github.com",
            sources: ["message_body"],
            category: "third_party_external",
          },
        ],
      },
    });
    const okFetch = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(rich, 200));
    const parsed = await analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: okFetch });
    expect(parsed.score_breakdown?.final_score).toBe(45);
    expect(parsed.company_findings.authenticity_status).toBe("verified_trusted_reference");
    expect(parsed.additional_detected_signals?.[0].rule_id).toBe("cred_password_pin_request");

    // Tampered final_score != risk_score must fail runtime validation
    const tampered = {
      ...rich,
      score_breakdown: { ...rich.score_breakdown!, final_score: 50 },
    };
    const badFetch = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(tampered, 200));
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: badFetch }),
    ).rejects.toMatchObject({ kind: "invalid_response" });

    // Invalid authenticity_status must fail runtime validation
    const badAuth = {
      ...rich,
      company_findings: { ...rich.company_findings, authenticity_status: "verified_genuine" },
    };
    const badAuthFetch = vi.fn<typeof fetch>().mockResolvedValue(jsonResponse(badAuth, 200));
    await expect(
      analyzeOffer({ raw_message: "Valid offer." }, { fetchImpl: badAuthFetch }),
    ).rejects.toMatchObject({ kind: "invalid_response" });
  });
});

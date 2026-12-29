/**
 * Typed native-`fetch` API client for the Phase 8 FastAPI backend:
 * - `GET /api/v1/health`
 * - `POST /api/v1/analyze`
 *
 * Guarantees:
 * - Zero third-party HTTP libraries.
 * - `AbortController` timeouts with guaranteed timer cleanup.
 * - Safe JSON parsing and runtime shape validation (no unchecked casts).
 * - Distinct handling for HTTP 413, 415, 422, 500, 503, network, and timeout.
 * - Parses valid `HealthResponse` JSON returned on HTTP 503.
 * - Never logs, persists, or echoes submitted messages or sensitive request data.
 */

import type {
  APIErrorKind,
  AnalyzeFormInput,
  AnalyzeResponse,
  AnalysisMode,
  AuthenticityDetailStatus,
  CompanyVerificationStatus,
  DomainProvenanceCategory,
  DomainProvenanceSource,
  HealthResponse,
  HealthStatus,
  MLStatus,
  ModelAgreement,
  PatternStatus,
  RiskLevel,
  ScoreGroupId,
  SignalFamily,
  SignalSeverity,
  StartupStatus,
  TermDirection,
  URLItemStatus,
  URLOverallStatus,
  ValidationErrorDetail,
  ValidationErrorItem,
} from "../types/api";
import {
  ANALYZE_ENDPOINT,
  DEFAULT_ANALYZE_TIMEOUT_MS,
  DEFAULT_HEALTH_TIMEOUT_MS,
  HEALTH_ENDPOINT,
  buildApiUrl,
} from "./config";
import { MAX_REQUEST_BODY_BYTES, validateAnalyzeInput } from "./validation";

export interface RequestOptions {
  baseUrl?: string | null;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
  signal?: AbortSignal;
}

export interface AnalyzeOptions extends RequestOptions {
  maxBodyBytes?: number;
}

export interface HealthCheckResult {
  ok: boolean;
  httpStatus: number;
  health: HealthResponse;
}

export class ApiClientError extends Error {
  readonly kind: APIErrorKind;
  readonly status: number | null;
  readonly validationDetail?: ValidationErrorDetail;
  readonly retryAfterSeconds: number | null;

  constructor(
    kind: APIErrorKind,
    message: string,
    options?: {
      status?: number | null;
      validationDetail?: ValidationErrorDetail;
      retryAfterSeconds?: number | null;
    },
  ) {
    super(message);
    this.name = "ApiClientError";
    this.kind = kind;
    this.status = options?.status ?? null;
    this.validationDetail = options?.validationDetail;
    this.retryAfterSeconds = options?.retryAfterSeconds ?? null;
  }
}

const HEALTH_STATUSES: ReadonlySet<HealthStatus> = new Set(["ok", "degraded", "unavailable"]);
const ANALYSIS_MODES: ReadonlySet<AnalysisMode> = new Set([
  "operational",
  "degraded",
  "unavailable",
]);
const STARTUP_STATUSES: ReadonlySet<StartupStatus> = new Set([
  "ready",
  "registry_load_failed",
  "pipeline_init_failed",
  "not_initialized",
]);
const RISK_LEVELS: ReadonlySet<RiskLevel> = new Set(["Low", "Medium", "High"]);
const ML_STATUSES: ReadonlySet<MLStatus> = new Set([
  "ok",
  "partial",
  "unavailable",
  "skipped_empty",
]);
const MODEL_AGREEMENTS: ReadonlySet<ModelAgreement> = new Set([
  "both_clear",
  "split_opinion",
  "both_flagged",
]);
const TERM_DIRECTIONS: ReadonlySet<TermDirection> = new Set(["suspicious", "legitimate"]);
const SIGNAL_FAMILIES: ReadonlySet<SignalFamily> = new Set([
  "credential_theft",
  "upfront_payment",
  "unrealistic_offer",
  "pressure_tactics",
  "off_platform_contact",
  "url_structure",
  "company_identity",
]);
const SIGNAL_SEVERITIES: ReadonlySet<SignalSeverity> = new Set([
  "low",
  "medium",
  "high",
  "critical",
]);
const URL_ITEM_STATUSES: ReadonlySet<URLItemStatus> = new Set([
  "no_suspicious_indicators",
  "heuristic_warning",
  "unverified_external_link",
]);
const URL_OVERALL_STATUSES: ReadonlySet<URLOverallStatus> = new Set([
  "none_found",
  "no_suspicious_indicators",
  "heuristic_warning",
]);
const COMPANY_STATUSES: ReadonlySet<CompanyVerificationStatus> = new Set([
  "verified_domain_match",
  "plausible_domain_match",
  "mismatched",
  "free_email_for_company",
  "unknown",
]);
const AUTHENTICITY_DETAIL_STATUSES: ReadonlySet<AuthenticityDetailStatus> = new Set([
  "verified_trusted_reference",
  "trusted_reference_conflict",
  "possible_lexical_match",
  "unverified_lexical_mismatch",
  "free_email_provider",
  "insufficient_information",
  "not_checked",
]);
const DOMAIN_PROVENANCE_SOURCES: ReadonlySet<DomainProvenanceSource> = new Set([
  "sender_email",
  "application_url",
  "message_body",
]);
const DOMAIN_PROVENANCE_CATEGORIES: ReadonlySet<DomainProvenanceCategory> = new Set([
  "trusted_match",
  "conflict_trusted_reference",
  "possible_lexical_match",
  "unverified_mismatch",
  "free_email",
  "third_party_external",
  "unassessed",
]);
const PATTERN_STATUSES: ReadonlySet<PatternStatus> = new Set([
  "in_distribution",
  "borderline_unfamiliar",
  "out_of_distribution",
  "insufficient_text",
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item) => typeof item === "string");
}

function isInSet<T extends string>(value: unknown, allowed: ReadonlySet<T>): value is T {
  return typeof value === "string" && allowed.has(value as T);
}

export function isHealthResponse(value: unknown): value is HealthResponse {
  if (!isRecord(value)) {
    return false;
  }
  const mlReadyValid =
    value.ml_models_ready === undefined ||
    value.ml_models_ready === null ||
    typeof value.ml_models_ready === "boolean";
  return (
    isInSet(value.status, HEALTH_STATUSES) &&
    typeof value.pipeline_ready === "boolean" &&
    isInSet(value.analysis_mode, ANALYSIS_MODES) &&
    typeof value.api_version === "string" &&
    isInSet(value.startup_status, STARTUP_STATUSES) &&
    mlReadyValid
  );
}

function isLogRegScore(value: unknown): boolean {
  if (value === null) {
    return true;
  }
  if (!isRecord(value)) {
    return false;
  }
  return (
    value.score_type === "predict_proba" &&
    isFiniteNumber(value.probability_suspicious) &&
    value.probability_suspicious >= 0 &&
    value.probability_suspicious <= 1 &&
    isFiniteNumber(value.default_threshold) &&
    value.default_threshold >= 0 &&
    value.default_threshold <= 1 &&
    typeof value.flagged === "boolean" &&
    isFiniteNumber(value.heuristic_contribution) &&
    value.heuristic_contribution >= 0 &&
    value.heuristic_contribution <= 1
  );
}

function isLinearSVCScore(value: unknown): boolean {
  if (value === null) {
    return true;
  }
  if (!isRecord(value)) {
    return false;
  }
  return (
    value.score_type === "decision_function" &&
    isFiniteNumber(value.decision_margin) &&
    isFiniteNumber(value.default_threshold) &&
    typeof value.flagged === "boolean" &&
    isFiniteNumber(value.heuristic_contribution) &&
    value.heuristic_contribution >= 0 &&
    value.heuristic_contribution <= 1 &&
    typeof value.note === "string"
  );
}

function isTermAttributionList(value: unknown): boolean {
  if (!Array.isArray(value)) {
    return false;
  }
  return value.every(
    (item) =>
      isRecord(item) &&
      typeof item.term === "string" &&
      isFiniteNumber(item.contribution) &&
      isInSet(item.direction, TERM_DIRECTIONS),
  );
}

function isSignalList(value: unknown): boolean {
  if (!Array.isArray(value)) {
    return false;
  }
  return value.every(
    (item) =>
      isRecord(item) &&
      isInSet(item.family, SIGNAL_FAMILIES) &&
      typeof item.rule_id === "string" &&
      isInSet(item.severity, SIGNAL_SEVERITIES) &&
      typeof item.reason === "string" &&
      typeof item.redacted_evidence === "string",
  );
}

function isUrlFindings(value: unknown): boolean {
  if (!isRecord(value)) {
    return false;
  }
  const itemsValid =
    Array.isArray(value.items) &&
    value.items.every(
      (item) =>
        isRecord(item) &&
        typeof item.domain === "string" &&
        typeof item.scheme === "string" &&
        isInSet(item.status, URL_ITEM_STATUSES) &&
        isStringArray(item.flags) &&
        typeof item.note === "string",
    );
  return (
    typeof value.urls_found_count === "number" &&
    Number.isInteger(value.urls_found_count) &&
    value.urls_found_count >= 0 &&
    isStringArray(value.email_domains_found) &&
    isInSet(value.overall_status, URL_OVERALL_STATUSES) &&
    itemsValid
  );
}

function isDomainProvenanceList(value: unknown): boolean {
  if (!Array.isArray(value)) {
    return false;
  }
  return value.every(
    (item) =>
      isRecord(item) &&
      typeof item.domain === "string" &&
      Array.isArray(item.sources) &&
      item.sources.length > 0 &&
      item.sources.every((src) => isInSet(src, DOMAIN_PROVENANCE_SOURCES)) &&
      isInSet(item.category, DOMAIN_PROVENANCE_CATEGORIES),
  );
}

function isScoreBreakdown(value: unknown, expectedFinalScore: number): boolean {
  if (value === undefined || value === null) {
    return true;
  }
  if (!isRecord(value) || !Array.isArray(value.groups) || value.groups.length !== 6) {
    return false;
  }
  const expectedOrder: ScoreGroupId[] = ["G1", "G2", "G3", "G4", "G5", "G6"];
  let groupSum = 0;
  const groupsValid = value.groups.every((item, idx) => {
    if (
      !isRecord(item) ||
      item.group_id !== expectedOrder[idx] ||
      typeof item.label !== "string" ||
      typeof item.points !== "number" ||
      !Number.isInteger(item.points) ||
      item.points < 0 ||
      typeof item.cap !== "number" ||
      !Number.isInteger(item.cap) ||
      item.cap < 0 ||
      item.points > item.cap ||
      typeof item.explanation !== "string"
    ) {
      return false;
    }
    groupSum += item.points;
    return true;
  });
  return (
    groupsValid &&
    typeof value.raw_group_sum === "number" &&
    Number.isInteger(value.raw_group_sum) &&
    value.raw_group_sum === groupSum &&
    typeof value.domain_overlap_adjustment === "number" &&
    Number.isInteger(value.domain_overlap_adjustment) &&
    value.domain_overlap_adjustment <= 0 &&
    typeof value.raw_total_after_overlap === "number" &&
    Number.isInteger(value.raw_total_after_overlap) &&
    value.raw_total_after_overlap >= 0 &&
    value.raw_group_sum + value.domain_overlap_adjustment === value.raw_total_after_overlap &&
    typeof value.policy_adjustment === "number" &&
    Number.isInteger(value.policy_adjustment) &&
    (value.policy_adjustment_reason === null || typeof value.policy_adjustment_reason === "string") &&
    typeof value.final_score === "number" &&
    Number.isInteger(value.final_score) &&
    value.final_score >= 0 &&
    value.final_score <= 100 &&
    value.raw_total_after_overlap + value.policy_adjustment === value.final_score &&
    value.final_score === expectedFinalScore &&
    typeof value.note === "string"
  );
}

function isCompanyFindings(value: unknown): boolean {
  if (!isRecord(value)) {
    return false;
  }
  const authValid =
    value.authenticity_status === undefined ||
    value.authenticity_status === null ||
    isInSet(value.authenticity_status, AUTHENTICITY_DETAIL_STATUSES);
  const trustedValid =
    value.reference_source_trusted === undefined ||
    typeof value.reference_source_trusted === "boolean";
  const provenanceValid =
    value.domain_provenance === undefined || isDomainProvenanceList(value.domain_provenance);
  return (
    (value.claimed_company === null || typeof value.claimed_company === "string") &&
    isInSet(value.verification_status, COMPANY_STATUSES) &&
    isStringArray(value.checked_domains) &&
    typeof value.explanation === "string" &&
    authValid &&
    trustedValid &&
    provenanceValid
  );
}

function isUnknownPatternCheck(value: unknown): boolean {
  if (!isRecord(value)) {
    return false;
  }
  return (
    isInSet(value.status, PATTERN_STATUSES) &&
    typeof value.raw_word_count === "number" &&
    Number.isInteger(value.raw_word_count) &&
    value.raw_word_count >= 0 &&
    typeof value.in_vocab_features === "number" &&
    Number.isInteger(value.in_vocab_features) &&
    value.in_vocab_features >= 0 &&
    isFiniteNumber(value.tfidf_oov_rate) &&
    value.tfidf_oov_rate >= 0 &&
    value.tfidf_oov_rate <= 1 &&
    isFiniteNumber(value.non_latin_ratio) &&
    value.non_latin_ratio >= 0 &&
    value.non_latin_ratio <= 1 &&
    isStringArray(value.notes)
  );
}

export function isAnalyzeResponse(value: unknown): value is AnalyzeResponse {
  if (!isRecord(value)) {
    return false;
  }
  if (!isRecord(value.ml_result)) {
    return false;
  }
  const ml = value.ml_result;
  const agreementValid =
    ml.model_agreement === null || isInSet(ml.model_agreement, MODEL_AGREEMENTS);

  return (
    isInSet(value.risk_level, RISK_LEVELS) &&
    typeof value.risk_score === "number" &&
    Number.isInteger(value.risk_score) &&
    value.risk_score >= 0 &&
    value.risk_score <= 100 &&
    typeof value.risk_score_note === "string" &&
    isInSet(ml.status, ML_STATUSES) &&
    isLogRegScore(ml.logreg_balanced) &&
    isLinearSVCScore(ml.linear_svc_balanced) &&
    agreementValid &&
    isTermAttributionList(ml.top_terms_filtered) &&
    isStringArray(ml.notes) &&
    isSignalList(value.detected_signals) &&
    (value.additional_detected_signals === undefined ||
      isSignalList(value.additional_detected_signals)) &&
    isScoreBreakdown(value.score_breakdown, value.risk_score) &&
    isUrlFindings(value.url_findings) &&
    isCompanyFindings(value.company_findings) &&
    isUnknownPatternCheck(value.unknown_pattern_check) &&
    typeof value.explanation === "string" &&
    isStringArray(value.recommended_user_actions) &&
    isStringArray(value.uncertainty_notes)
  );
}

async function readJsonSafely(response: Response): Promise<{ ok: true; data: unknown } | { ok: false }> {
  let text: string;
  try {
    text = await response.text();
  } catch {
    return { ok: false };
  }
  if (!text) {
    return { ok: false };
  }
  try {
    return { ok: true, data: JSON.parse(text) as unknown };
  } catch {
    return { ok: false };
  }
}

function extractValidationDetail(body: unknown): ValidationErrorDetail | undefined {
  if (!isRecord(body)) {
    return undefined;
  }
  const detail = body.detail;
  if (typeof detail === "string") {
    return { message: detail, errors: [] };
  }
  if (!isRecord(detail)) {
    return undefined;
  }
  const rawErrors = Array.isArray(detail.errors) ? detail.errors : [];
  const errors: ValidationErrorItem[] = rawErrors
    .filter(isRecord)
    .map((err) => ({
      loc: Array.isArray(err.loc)
        ? err.loc.filter((part): part is string | number => typeof part === "string" || typeof part === "number")
        : [],
      type: typeof err.type === "string" ? err.type : "validation_error",
      msg: typeof err.msg === "string" ? err.msg : "Invalid field value.",
    }));

  const result: ValidationErrorDetail = {
    message: typeof detail.message === "string" ? detail.message : "Request validation failed.",
    errors,
  };
  if (typeof detail.truncated === "boolean") {
    result.truncated = detail.truncated;
  }
  if (typeof detail.omitted_count === "number" && Number.isInteger(detail.omitted_count)) {
    result.omitted_count = detail.omitted_count;
  }
  return result;
}

function extractDetailString(body: unknown, fallback: string): string {
  if (isRecord(body) && typeof body.detail === "string" && body.detail.trim().length > 0) {
    return body.detail;
  }
  return fallback;
}

const HTTP_IMF_FIXDATE_RE =
  /^[A-Za-z]{3},\s+\d{2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{2}:\d{2}:\d{2}\s+GMT$/;

function parseRetryAfterSeconds(headerValue: string | null): number | null {
  if (!headerValue) {
    return null;
  }
  const trimmed = headerValue.trim();
  if (!trimmed) {
    return null;
  }
  if (/^\d+$/.test(trimmed)) {
    const parsed = Number.parseInt(trimmed, 10);
    if (!Number.isFinite(parsed) || parsed < 1) {
      return null;
    }
    return Math.min(parsed, 3600);
  }
  if (!HTTP_IMF_FIXDATE_RE.test(trimmed)) {
    return null;
  }
  const targetMs = Date.parse(trimmed);
  if (!Number.isFinite(targetMs)) {
    return null;
  }
  const deltaSeconds = Math.ceil((targetMs - Date.now()) / 1000);
  if (deltaSeconds < 1) {
    return null;
  }
  return Math.min(deltaSeconds, 3600);
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  fetchImpl: typeof fetch,
  externalSignal?: AbortSignal,
): Promise<Response> {
  if (externalSignal?.aborted) {
    throw new DOMException("The request was cancelled.", "AbortError");
  }

  const controller = new AbortController();
  let timedOut = false;
  const timerId = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const handleExternalAbort = () => {
    controller.abort();
  };
  if (externalSignal) {
    externalSignal.addEventListener("abort", handleExternalAbort, { once: true });
  }

  try {
    return await fetchImpl(url, { ...init, signal: controller.signal });
  } catch (err) {
    const isAbort =
      (err instanceof DOMException && err.name === "AbortError") ||
      (typeof err === "object" && err !== null && "name" in err && err.name === "AbortError");
    if (isAbort) {
      if (timedOut) {
        throw new ApiClientError("timeout", "The request timed out. Please try again.");
      }
      throw new DOMException("The request was cancelled.", "AbortError");
    }
    throw new ApiClientError(
      "network_error",
      "Unable to reach the detection backend. Verify that the server is running.",
    );
  } finally {
    globalThis.clearTimeout(timerId);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", handleExternalAbort);
    }
  }
}

/**
 * Call `GET /api/v1/health`. Parses valid `HealthResponse` JSON on both
 * HTTP 200 (operational/degraded) and HTTP 503 (unavailable).
 */
export async function checkHealth(options?: RequestOptions): Promise<HealthCheckResult> {
  const fetchImpl = options?.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options?.timeoutMs ?? DEFAULT_HEALTH_TIMEOUT_MS;
  const url = buildApiUrl(HEALTH_ENDPOINT, options?.baseUrl);

  const response = await fetchWithTimeout(
    url,
    {
      method: "GET",
      headers: { Accept: "application/json" },
    },
    timeoutMs,
    fetchImpl,
    options?.signal,
  );

  if (response.status === 200 || response.status === 503) {
    const parsed = await readJsonSafely(response);
    if (!parsed.ok || !isHealthResponse(parsed.data)) {
      throw new ApiClientError(
        "invalid_response",
        "The backend returned an invalid health response.",
        { status: response.status },
      );
    }
    return {
      ok: response.status === 200,
      httpStatus: response.status,
      health: parsed.data,
    };
  }

  if (response.status === 429) {
    const retryAfterSeconds = parseRetryAfterSeconds(response.headers.get("Retry-After"));
    const message = retryAfterSeconds
      ? `Too many requests. Please wait ${retryAfterSeconds} second${retryAfterSeconds === 1 ? "" : "s"} before trying again.`
      : "Too many requests. Please wait before trying again.";
    throw new ApiClientError("rate_limited", message, {
      status: 429,
      retryAfterSeconds,
    });
  }

  throw new ApiClientError("http_error", `Unexpected health check status (${response.status}).`, {
    status: response.status,
  });
}

/**
 * Validate input locally and call `POST /api/v1/analyze` with ONLY the four
 * permitted public fields (`reference_domains` is never sent).
 */
export async function analyzeOffer(
  input: AnalyzeFormInput,
  options?: AnalyzeOptions,
): Promise<AnalyzeResponse> {
  const maxBodyBytes = options?.maxBodyBytes ?? MAX_REQUEST_BODY_BYTES;
  const validation = validateAnalyzeInput(input, maxBodyBytes);
  if (!validation.valid) {
    const errors: ValidationErrorItem[] = Object.entries(validation.fieldErrors).map(
      ([field, msg]) => ({
        loc: [field],
        type: "client_validation",
        msg: msg ?? "Invalid field value.",
      }),
    );
    throw new ApiClientError("validation_error", "Please fix the highlighted input fields.", {
      status: null,
      validationDetail: { message: "Request validation failed.", errors },
    });
  }

  const fetchImpl = options?.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options?.timeoutMs ?? DEFAULT_ANALYZE_TIMEOUT_MS;
  const url = buildApiUrl(ANALYZE_ENDPOINT, options?.baseUrl);

  const response = await fetchWithTimeout(
    url,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: validation.bodyJson,
    },
    timeoutMs,
    fetchImpl,
    options?.signal,
  );

  if (response.status === 200) {
    const parsed = await readJsonSafely(response);
    if (!parsed.ok || !isAnalyzeResponse(parsed.data)) {
      throw new ApiClientError(
        "invalid_response",
        "The backend returned an invalid analysis response.",
        { status: 200 },
      );
    }
    return parsed.data;
  }

  const parsedError = await readJsonSafely(response);
  const errorBody = parsedError.ok ? parsedError.data : undefined;

  switch (response.status) {
    case 413:
      throw new ApiClientError(
        "payload_too_large",
        extractDetailString(errorBody, "Request body exceeds the maximum allowed size."),
        { status: 413 },
      );
    case 415:
      throw new ApiClientError(
        "unsupported_media_type",
        extractDetailString(errorBody, "Unsupported request content type."),
        { status: 415 },
      );
    case 422: {
      const validationDetail = extractValidationDetail(errorBody);
      throw new ApiClientError(
        "validation_error",
        validationDetail?.message ?? "Request validation failed.",
        { status: 422, validationDetail },
      );
    }
    case 429: {
      const retryAfterSeconds = parseRetryAfterSeconds(response.headers.get("Retry-After"));
      const fallback = retryAfterSeconds
        ? `Too many requests. Please wait ${retryAfterSeconds} second${retryAfterSeconds === 1 ? "" : "s"} before trying again.`
        : "Too many requests. Please wait before trying again.";
      throw new ApiClientError(
        "rate_limited",
        extractDetailString(errorBody, fallback),
        { status: 429, retryAfterSeconds },
      );
    }
    case 500:
      throw new ApiClientError(
        "server_error",
        "An internal analysis error occurred. Please try again later.",
        { status: 500 },
      );
    case 503: {
      const retryAfterSeconds = parseRetryAfterSeconds(response.headers.get("Retry-After"));
      throw new ApiClientError(
        "service_unavailable",
        "Detection pipeline is currently unavailable.",
        { status: 503, retryAfterSeconds },
      );
    }
    default:
      throw new ApiClientError("http_error", `Unexpected API response status (${response.status}).`, {
        status: response.status,
      });
  }
}

/**
 * Exact TypeScript mirrors of the Phase 8 FastAPI backend contracts:
 * - `src/api/schemas.py` (`AnalyzeRequest`, `AnalyzeResponse`, nested models)
 * - `src/api/routes.py` (`HealthResponse`, sanitized 422 validation errors)
 * - `src/inference/schemas.py` (exact `Literal` union values)
 *
 * Zero `any`, zero invented fields, and `reference_domains` is intentionally
 * excluded from `AnalyzeRequest` to match backend `extra="forbid"`.
 */

export type HealthStatus = "ok" | "degraded" | "unavailable";
export type AnalysisMode = "operational" | "degraded" | "unavailable";
export type StartupStatus =
  | "ready"
  | "registry_load_failed"
  | "pipeline_init_failed"
  | "not_initialized";

export interface HealthResponse {
  status: HealthStatus;
  pipeline_ready: boolean;
  analysis_mode: AnalysisMode;
  api_version: string;
  startup_status: StartupStatus;
  ml_models_ready?: boolean | null;
}

export type MLStatus = "ok" | "partial" | "unavailable" | "skipped_empty";
export type ModelAgreement = "both_clear" | "split_opinion" | "both_flagged";
export type TermDirection = "suspicious" | "legitimate";

export type SignalFamily =
  | "credential_theft"
  | "upfront_payment"
  | "unrealistic_offer"
  | "pressure_tactics"
  | "off_platform_contact"
  | "url_structure"
  | "company_identity";

export type SignalSeverity = "low" | "medium" | "high" | "critical";

export type URLItemStatus =
  | "no_suspicious_indicators"
  | "heuristic_warning"
  | "unverified_external_link";

export type URLOverallStatus =
  | "none_found"
  | "no_suspicious_indicators"
  | "heuristic_warning";

export type CompanyVerificationStatus =
  | "verified_domain_match"
  | "plausible_domain_match"
  | "mismatched"
  | "free_email_for_company"
  | "unknown";

export type AuthenticityDetailStatus =
  | "verified_trusted_reference"
  | "trusted_reference_conflict"
  | "possible_lexical_match"
  | "unverified_lexical_mismatch"
  | "free_email_provider"
  | "insufficient_information"
  | "not_checked";

export type DomainProvenanceSource = "sender_email" | "application_url" | "message_body";

export type DomainProvenanceCategory =
  | "trusted_match"
  | "conflict_trusted_reference"
  | "possible_lexical_match"
  | "unverified_mismatch"
  | "free_email"
  | "third_party_external"
  | "unassessed";

export type ScoreGroupId = "G1" | "G2" | "G3" | "G4" | "G5" | "G6";

export type PatternStatus =
  | "in_distribution"
  | "borderline_unfamiliar"
  | "out_of_distribution"
  | "insufficient_text";

export type RiskLevel = "Low" | "Medium" | "High";

/** Public `POST /api/v1/analyze` request contract (`reference_domains` forbidden). */
export interface AnalyzeRequest {
  raw_message: string;
  claimed_company: string | null;
  sender_email: string | null;
  application_url: string | null;
}

/** Form-level input accepted before trimming/normalizing optional metadata. */
export interface AnalyzeFormInput {
  raw_message: string;
  claimed_company?: string | null;
  sender_email?: string | null;
  application_url?: string | null;
}

export interface LogRegScoreResponse {
  score_type: "predict_proba";
  probability_suspicious: number;
  default_threshold: number;
  flagged: boolean;
  heuristic_contribution: number;
}

export interface LinearSVCScoreResponse {
  score_type: "decision_function";
  decision_margin: number;
  default_threshold: number;
  flagged: boolean;
  heuristic_contribution: number;
  note: string;
}

export interface TermAttributionResponse {
  term: string;
  contribution: number;
  direction: TermDirection;
}

export interface MLResultResponse {
  status: MLStatus;
  logreg_balanced: LogRegScoreResponse | null;
  linear_svc_balanced: LinearSVCScoreResponse | null;
  model_agreement: ModelAgreement | null;
  top_terms_filtered: TermAttributionResponse[];
  notes: string[];
}

export interface DetectedSignalResponse {
  family: SignalFamily;
  rule_id: string;
  severity: SignalSeverity;
  reason: string;
  redacted_evidence: string;
}

export interface URLFindingItemResponse {
  domain: string;
  scheme: string;
  status: URLItemStatus;
  flags: string[];
  note: string;
}

export interface URLFindingResponse {
  urls_found_count: number;
  email_domains_found: string[];
  overall_status: URLOverallStatus;
  items: URLFindingItemResponse[];
}

export interface DomainProvenanceItemResponse {
  domain: string;
  sources: DomainProvenanceSource[];
  category: DomainProvenanceCategory;
}

export interface ScoreGroupBreakdownResponse {
  group_id: ScoreGroupId;
  label: string;
  points: number;
  cap: number;
  explanation: string;
}

export interface ScoreBreakdownResponse {
  groups: ScoreGroupBreakdownResponse[];
  raw_group_sum: number;
  domain_overlap_adjustment: number;
  raw_total_after_overlap: number;
  policy_adjustment: number;
  policy_adjustment_reason: string | null;
  final_score: number;
  note: string;
}

export interface CompanyFindingResponse {
  claimed_company: string | null;
  verification_status: CompanyVerificationStatus;
  checked_domains: string[];
  explanation: string;
  authenticity_status?: AuthenticityDetailStatus | null;
  reference_source_trusted?: boolean;
  domain_provenance?: DomainProvenanceItemResponse[];
}

export interface UnknownPatternResultResponse {
  status: PatternStatus;
  raw_word_count: number;
  in_vocab_features: number;
  tfidf_oov_rate: number;
  non_latin_ratio: number;
  notes: string[];
}

export interface AnalyzeResponse {
  risk_level: RiskLevel;
  risk_score: number;
  risk_score_note: string;
  ml_result: MLResultResponse;
  detected_signals: DetectedSignalResponse[];
  additional_detected_signals?: DetectedSignalResponse[];
  score_breakdown?: ScoreBreakdownResponse | null;
  url_findings: URLFindingResponse;
  company_findings: CompanyFindingResponse;
  unknown_pattern_check: UnknownPatternResultResponse;
  explanation: string;
  recommended_user_actions: string[];
  uncertainty_notes: string[];
}

export interface ValidationErrorItem {
  loc: Array<string | number>;
  type: string;
  msg: string;
}

export interface ValidationErrorDetail {
  message: string;
  errors: ValidationErrorItem[];
  truncated?: boolean;
  omitted_count?: number;
}

export interface APIErrorResponse {
  detail: string | ValidationErrorDetail;
}

export type APIErrorKind =
  | "payload_too_large"
  | "unsupported_media_type"
  | "validation_error"
  | "rate_limited"
  | "server_error"
  | "service_unavailable"
  | "network_error"
  | "timeout"
  | "invalid_response"
  | "http_error";

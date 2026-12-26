"""
Phase 8.3: Strict Pydantic v2 API Request & Response Schemas
------------------------------------------------------------
Defines public HTTP request and response contracts mirroring Phase 7.1's
`PredictionRequest` and `RiskAssessmentResult.to_dict()` exactly.

Guarantees:
- Public requests NEVER expose `reference_domains` (`extra="forbid"`).
- Strict typing (`strict=True`) rejects coerced non-strings and unexpected keys.
- Response models preserve exact field names, nested structures, nullability,
  and the distinction between LogisticRegression `predict_proba` probabilities
  and LinearSVC raw `decision_function` margins.
- Rejects `NaN` / `Inf` floats (`allow_inf_nan=False`).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.inference.schemas import (
    MAX_MESSAGE_CHARS,
    MAX_SHORT_TEXT_CHARS,
    AuthenticityDetailStatus,
    CompanyVerificationStatus,
    DomainProvenanceCategory,
    DomainProvenanceSource,
    MLStatus,
    ModelAgreement,
    PatternStatus,
    PredictionRequest,
    RiskLevel,
    ScoreGroupId,
    SignalFamily,
    SignalSeverity,
    URLItemStatus,
    URLOverallStatus,
)


MAX_APPLICATION_URL_CHARS = 2_000


class AnalyzeRequest(BaseModel):
    """Public request contract for analyzing a single job or internship offer."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    raw_message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    claimed_company: str | None = Field(default=None, max_length=MAX_SHORT_TEXT_CHARS)
    sender_email: str | None = Field(default=None, max_length=MAX_SHORT_TEXT_CHARS)
    application_url: str | None = Field(default=None, max_length=MAX_APPLICATION_URL_CHARS)

    @field_validator("raw_message")
    @classmethod
    def _require_non_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("raw_message must not be empty or whitespace-only.")
        return value

    @field_validator("claimed_company", "sender_email", "application_url")
    @classmethod
    def _blank_optional_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    def to_prediction_request(self) -> PredictionRequest:
        """
        Convert to a Phase 7.1 `PredictionRequest` with `reference_domains=()`.
        Public callers can never inject trusted reference domains.
        """
        return PredictionRequest(
            raw_message=self.raw_message,
            claimed_company=self.claimed_company,
            sender_email=self.sender_email,
            application_url=self.application_url,
            reference_domains=(),
        )


class LogRegScoreResponse(BaseModel):
    """Serialized LogisticRegression (`predict_proba`) output contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    score_type: Literal["predict_proba"]
    probability_suspicious: float = Field(ge=0.0, le=1.0)
    default_threshold: float = Field(ge=0.0, le=1.0)
    flagged: bool
    heuristic_contribution: float = Field(ge=0.0, le=1.0)


class LinearSVCScoreResponse(BaseModel):
    """Serialized LinearSVC raw `decision_function` margin contract (NOT a probability)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    score_type: Literal["decision_function"]
    decision_margin: float
    default_threshold: float
    flagged: bool
    heuristic_contribution: float = Field(ge=0.0, le=1.0)
    note: str


class TermAttributionResponse(BaseModel):
    """Privacy-filtered linear term attribution entry."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    term: str
    contribution: float
    direction: Literal["suspicious", "legitimate"]


class MLResultResponse(BaseModel):
    """Combined ML prediction output preserving nullable and distinct model scores."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    status: MLStatus
    logreg_balanced: LogRegScoreResponse | None = None
    linear_svc_balanced: LinearSVCScoreResponse | None = None
    model_agreement: ModelAgreement | None = None
    top_terms_filtered: list[TermAttributionResponse] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DetectedSignalResponse(BaseModel):
    """Single rule-engine signal with credential-redacted evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    family: SignalFamily
    rule_id: str
    severity: SignalSeverity
    reason: str
    redacted_evidence: str = ""


class URLFindingItemResponse(BaseModel):
    """Offline structural finding for a single extracted URL or domain."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    domain: str
    scheme: str
    status: URLItemStatus
    flags: list[str] = Field(default_factory=list)
    note: str


class URLFindingResponse(BaseModel):
    """Aggregate offline URL and email-domain findings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    urls_found_count: int = Field(ge=0)
    email_domains_found: list[str] = Field(default_factory=list)
    overall_status: URLOverallStatus
    items: list[URLFindingItemResponse] = Field(default_factory=list)


class DomainProvenanceItemResponse(BaseModel):
    """Source provenance and offline classification for an observed domain."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    domain: str
    sources: list[DomainProvenanceSource] = Field(min_length=1)
    category: DomainProvenanceCategory


class ScoreGroupBreakdownResponse(BaseModel):
    """Single scoring group contribution and cap inside the composite risk score."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    group_id: ScoreGroupId
    label: str
    points: int = Field(ge=0)
    cap: int = Field(ge=0)
    explanation: str


class ScoreBreakdownResponse(BaseModel):
    """Reconciled heuristic score breakdown for G1–G6 plus overlap/policy adjustments."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    groups: list[ScoreGroupBreakdownResponse] = Field(min_length=6, max_length=6)
    raw_group_sum: int = Field(ge=0)
    domain_overlap_adjustment: int = Field(le=0)
    raw_total_after_overlap: int = Field(ge=0)
    policy_adjustment: int
    policy_adjustment_reason: str | None = None
    final_score: int = Field(ge=0, le=100)
    note: str


class CompanyFindingResponse(BaseModel):
    """Offline company identity vs. domain comparison result."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    claimed_company: str | None = None
    verification_status: CompanyVerificationStatus
    checked_domains: list[str] = Field(default_factory=list)
    explanation: str
    authenticity_status: AuthenticityDetailStatus | None = None
    reference_source_trusted: bool = False
    domain_provenance: list[DomainProvenanceItemResponse] = Field(default_factory=list)


class UnknownPatternResultResponse(BaseModel):
    """Offline out-of-distribution / familiarity check result (uncertainty only)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    status: PatternStatus
    raw_word_count: int = Field(ge=0)
    in_vocab_features: int = Field(ge=0)
    tfidf_oov_rate: float = Field(ge=0.0, le=1.0)
    non_latin_ratio: float = Field(ge=0.0, le=1.0)
    notes: list[str] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    """Exact Pydantic mirror of Phase 7.1 `RiskAssessmentResult.to_dict()`."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    risk_level: RiskLevel
    risk_score: int = Field(ge=0, le=100)
    risk_score_note: str
    ml_result: MLResultResponse
    detected_signals: list[DetectedSignalResponse]
    additional_detected_signals: list[DetectedSignalResponse] = Field(default_factory=list)
    score_breakdown: ScoreBreakdownResponse | None = None
    url_findings: URLFindingResponse
    company_findings: CompanyFindingResponse
    unknown_pattern_check: UnknownPatternResultResponse
    explanation: str
    recommended_user_actions: list[str]
    uncertainty_notes: list[str]

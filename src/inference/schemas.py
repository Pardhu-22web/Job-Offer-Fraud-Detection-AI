"""
Phase 7.1: Typed Immutable Prediction Schemas & Response Contracts
----------------------------------------------------------------
Defines strict, immutable dataclasses and JSON-serializable `to_dict()`
contracts for the Phase 7 Hybrid Prediction Engine.

Scope:
- Pure data contracts, validation, and sensitive-credential redaction.
- Contains NO ML loading, rule matching, URL parsing, company verification,
  OOD detection, or risk scoring logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal


MLStatus = Literal["ok", "partial", "unavailable", "skipped_empty"]
ModelAgreement = Literal["both_clear", "split_opinion", "both_flagged"]
SignalFamily = Literal[
    "credential_theft",
    "upfront_payment",
    "unrealistic_offer",
    "pressure_tactics",
    "off_platform_contact",
    "url_structure",
    "company_identity",
]
SignalSeverity = Literal["low", "medium", "high", "critical"]
URLItemStatus = Literal[
    "no_suspicious_indicators",
    "heuristic_warning",
    "unverified_external_link",
]
URLOverallStatus = Literal[
    "none_found",
    "no_suspicious_indicators",
    "heuristic_warning",
]
CompanyVerificationStatus = Literal[
    "verified_domain_match",
    "plausible_domain_match",
    "mismatched",
    "free_email_for_company",
    "unknown",
]
AuthenticityDetailStatus = Literal[
    "verified_trusted_reference",
    "trusted_reference_conflict",
    "possible_lexical_match",
    "unverified_lexical_mismatch",
    "free_email_provider",
    "insufficient_information",
    "not_checked",
]
DomainProvenanceSource = Literal["sender_email", "application_url", "message_body"]
DomainProvenanceCategory = Literal[
    "trusted_match",
    "conflict_trusted_reference",
    "possible_lexical_match",
    "unverified_mismatch",
    "free_email",
    "third_party_external",
    "unassessed",
]
ScoreGroupId = Literal["G1", "G2", "G3", "G4", "G5", "G6"]
PatternStatus = Literal[
    "in_distribution",
    "borderline_unfamiliar",
    "out_of_distribution",
    "insufficient_text",
]
RiskLevel = Literal["Low", "Medium", "High"]

VALID_ML_STATUSES: frozenset[str] = frozenset({"ok", "partial", "unavailable", "skipped_empty"})
VALID_MODEL_AGREEMENTS: frozenset[str] = frozenset({"both_clear", "split_opinion", "both_flagged"})
VALID_SIGNAL_FAMILIES: frozenset[str] = frozenset(
    {
        "credential_theft",
        "upfront_payment",
        "unrealistic_offer",
        "pressure_tactics",
        "off_platform_contact",
        "url_structure",
        "company_identity",
    }
)
VALID_SIGNAL_SEVERITIES: frozenset[str] = frozenset({"low", "medium", "high", "critical"})
VALID_URL_ITEM_STATUSES: frozenset[str] = frozenset(
    {
        "no_suspicious_indicators",
        "heuristic_warning",
        "unverified_external_link",
    }
)
VALID_URL_OVERALL_STATUSES: frozenset[str] = frozenset(
    {
        "none_found",
        "no_suspicious_indicators",
        "heuristic_warning",
    }
)
VALID_COMPANY_STATUSES: frozenset[str] = frozenset(
    {
        "verified_domain_match",
        "plausible_domain_match",
        "mismatched",
        "free_email_for_company",
        "unknown",
    }
)
VALID_AUTHENTICITY_DETAIL_STATUSES: frozenset[str] = frozenset(
    {
        "verified_trusted_reference",
        "trusted_reference_conflict",
        "possible_lexical_match",
        "unverified_lexical_mismatch",
        "free_email_provider",
        "insufficient_information",
        "not_checked",
    }
)
VALID_DOMAIN_PROVENANCE_SOURCES: frozenset[str] = frozenset(
    {"sender_email", "application_url", "message_body"}
)
VALID_DOMAIN_PROVENANCE_CATEGORIES: frozenset[str] = frozenset(
    {
        "trusted_match",
        "conflict_trusted_reference",
        "possible_lexical_match",
        "unverified_mismatch",
        "free_email",
        "third_party_external",
        "unassessed",
    }
)
VALID_SCORE_GROUP_IDS: frozenset[str] = frozenset({"G1", "G2", "G3", "G4", "G5", "G6"})
VALID_PATTERN_STATUSES: frozenset[str] = frozenset(
    {
        "in_distribution",
        "borderline_unfamiliar",
        "out_of_distribution",
        "insufficient_text",
    }
)
VALID_RISK_LEVELS: frozenset[str] = frozenset({"Low", "Medium", "High"})
VALID_TERM_DIRECTIONS: frozenset[str] = frozenset({"suspicious", "legitimate"})

MAX_MESSAGE_CHARS = 50_000
MAX_SHORT_TEXT_CHARS = 500
MAX_EVIDENCE_CHARS = 200
MAX_EXPLANATION_CHARS = 2_000
MAX_REFERENCE_DOMAINS = 100

DEFAULT_RISK_SCORE_NOTE = (
    "Heuristic composite risk score (0-100); not a calibrated fraud probability."
)
DEFAULT_SCORE_BREAKDOWN_NOTE = (
    "Heuristic point breakdown summing to the final composite risk score; "
    "not a calibrated fraud probability."
)
DEFAULT_SVM_MARGIN_NOTE = "Raw SVM margin score; NOT a probability."
DEFAULT_URL_OFFLINE_NOTE = (
    "Offline structural inspection only; no live reputation lookup performed."
)

# Sensitive-credential redaction patterns (bounded, non-backtracking).
_KV_SECRET_RE = re.compile(
    r"(?i)(\b(?:password|passwd|pwd|passcode|otp|one[\s-]time\s+password|pin|"
    r"cvv|cvc|secret|api[\s_-]?key|access[\s_-]?token|auth[\s_-]?token|"
    r"verification\s+code|security\s+code|account\s+(?:no|num|number)|"
    r"routing\s+(?:no|num|number)|ifsc|ssn|aadhaar|pan\s+(?:no|num|number))\b"
    r"|\bo[\s.-]+t[\s.-]+p\.?(?!\w))"
    r"(\s*(?:[:=]|is\b)\s*)(\"[^\"\n]{1,256}\"|'[^'\n]{1,256}'|[^\s,;]{2,})"
)
_SPACE_SECRET_RE = re.compile(
    r"(?i)(\b(?:password|passwd|pwd|passcode|otp|one[\s-]time\s+password|"
    r"pin|cvv|cvc|api[\s_-]?key|access[\s_-]?token|auth[\s_-]?token)\b"
    r"|\bo[\s.-]+t[\s.-]+p\.?(?!\w))"
    r"(\s+)(\"[^\"\n]{1,256}\"|'[^'\n]{1,256}'|[^\s,;]{2,})"
)
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]{8,})")
_URL_USERINFO_RE = re.compile(r"(https?://)([^:@/\s]{1,64}:[^@/\s]{1,128})(@)", re.IGNORECASE)
_CARD_OR_LONG_NUM_RE = re.compile(
    r"\b(?:\d{4}[-\s]){3}\d{1,4}\b|\b\d{4}[-\s]\d{6}[-\s]\d{4,5}\b|\b\d{13,19}\b"
)
_OTP_NEAR_DIGITS_RE = re.compile(
    r"(?i)(\bo[\s.-]+t[\s.-]+p\.?(?!\w)|\b(?:otp|passcode|pin|cvv|cvc|code)\b)"
    r"(\s{1,3}(?:number|num|is|was|[:=-])?\s{0,3})(\d{3,10})\b"
)
_SAFE_NON_SECRET_WORDS = frozenset(
    {
        "required",
        "needed",
        "never",
        "not",
        "none",
        "optional",
        "here",
        "your",
        "any",
        "via",
        "from",
        "for",
        "the",
        "and",
        "or",
        "with",
        "without",
        "reset",
        "policy",
        "field",
        "box",
        "entry",
        "verification",
        "protected",
        "encrypted",
        "redacted",
        "[redacted]",
        "***",
    }
)
_SAFE_SPACE_FOLLOW_WORDS = _SAFE_NON_SECRET_WORDS | frozenset(
    {
        "is",
        "was",
        "are",
        "to",
        "in",
        "on",
        "at",
        "of",
        "as",
        "if",
        "when",
        "that",
        "this",
        "has",
        "have",
        "must",
        "should",
        "will",
        "would",
        "can",
        "could",
        "may",
        "sent",
        "received",
        "by",
        "before",
        "after",
        "details",
        "info",
        "information",
        "number",
        "num",
        "code",
        "codes",
        "link",
        "email",
        "sms",
        "text",
        "page",
        "portal",
        "manager",
        "change",
        "update",
        "recovery",
        "strength",
        "check",
        "inside",
        "within",
        "immediately",
        "please",
        "now",
        "today",
        "only",
        "you",
        "we",
        "our",
        "their",
        "anyone",
        "someone",
        "scam",
        "scammers",
        "fraud",
        "otp",
        "pin",
        "cvv",
        "cvc",
        "password",
        "login",
        "bank",
        "banking",
        "card",
        "account",
        "credentials",
        "requirement",
        "requirements",
        "guidance",
        "instructions",
        "setup",
        "creation",
        "rules",
        "format",
    }
)


def _redact_kv_match(match: re.Match[str]) -> str:
    label, sep, val = match.group(1), match.group(2), match.group(3)
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return f"{label}{sep}[REDACTED]"
    if val.lower().strip(".,;:!?()[]\"'") in _SAFE_NON_SECRET_WORDS:
        return match.group(0)
    return f"{label}{sep}[REDACTED]"


def _redact_space_secret_match(match: re.Match[str]) -> str:
    label, sep, val = match.group(1), match.group(2), match.group(3)
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return f"{label}{sep}[REDACTED]"
    cleaned = val.lower().strip(".,;:!?()[]\"'")
    if cleaned in _SAFE_SPACE_FOLLOW_WORDS or cleaned.startswith("[redacted"):
        return match.group(0)
    return f"{label}{sep}[REDACTED]"


def redact_sensitive_text(text: str, max_chars: int | None = None) -> str:
    """Mask passwords, OTP/PIN/CVV values, tokens, URL credentials, and card numbers."""
    out = _URL_USERINFO_RE.sub(r"\1[REDACTED]\3", text)
    out = _BEARER_TOKEN_RE.sub(r"\1[REDACTED]", out)
    out = _KV_SECRET_RE.sub(_redact_kv_match, out)
    out = _SPACE_SECRET_RE.sub(_redact_space_secret_match, out)
    out = _OTP_NEAR_DIGITS_RE.sub(r"\1\2[REDACTED]", out)
    out = _CARD_OR_LONG_NUM_RE.sub("[REDACTED_NUMBER]", out)
    if max_chars is not None and len(out) > max_chars:
        out = out[: max_chars - 1] + "…"
    return out


def _require_non_empty_str(value: Any, name: str, max_chars: int | None = None) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{name} must not be empty.")
    if max_chars is not None and len(cleaned) > max_chars:
        raise ValueError(f"{name} exceeds max length of {max_chars} characters.")
    return cleaned


def _optional_clean_str(value: Any, name: str, max_chars: int = MAX_SHORT_TEXT_CHARS) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        raise ValueError(f"{name} exceeds max length of {max_chars} characters.")
    return cleaned


def _require_enum(value: Any, name: str, allowed: frozenset[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}.")
    return value


def _require_non_neg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int (not bool), got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    low: float | None = None,
    high: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if low is not None and fval < low:
        raise ValueError(f"{name} must be >= {low}, got {fval}.")
    if high is not None and fval > high:
        raise ValueError(f"{name} must be <= {high}, got {fval}.")
    return fval


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def _normalize_str_tuple(
    values: Any,
    name: str,
    max_items: int | None = None,
    redact: bool = False,
) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise ValueError(f"{name} must be a tuple of strings, got {type(values).__name__}.")
    if max_items is not None and len(values) > max_items:
        raise ValueError(f"{name} exceeds max item count of {max_items}.")
    out: list[str] = []
    for idx, item in enumerate(values):
        cleaned = _require_non_empty_str(item, f"{name}[{idx}]")
        out.append(redact_sensitive_text(cleaned) if redact else cleaned)
    return tuple(out)


@dataclass(frozen=True)
class PredictionRequest:
    """Validated user input contract for a single hybrid risk assessment."""

    raw_message: str
    claimed_company: str | None = None
    sender_email: str | None = None
    application_url: str | None = None
    reference_domains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_message",
            _require_non_empty_str(self.raw_message, "raw_message", max_chars=MAX_MESSAGE_CHARS),
        )
        object.__setattr__(
            self,
            "claimed_company",
            _optional_clean_str(self.claimed_company, "claimed_company"),
        )
        object.__setattr__(
            self,
            "sender_email",
            _optional_clean_str(self.sender_email, "sender_email"),
        )
        object.__setattr__(
            self,
            "application_url",
            _optional_clean_str(self.application_url, "application_url", max_chars=2_000),
        )
        object.__setattr__(
            self,
            "reference_domains",
            _normalize_str_tuple(
                self.reference_domains,
                "reference_domains",
                max_items=MAX_REFERENCE_DOMAINS,
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize request metadata safely without exposing raw credentials."""
        return {
            "raw_message_length": len(self.raw_message),
            "redacted_message": redact_sensitive_text(self.raw_message),
            "claimed_company": self.claimed_company,
            "sender_email": redact_sensitive_text(self.sender_email) if self.sender_email else None,
            "application_url": (
                redact_sensitive_text(self.application_url) if self.application_url else None
            ),
            "reference_domains": list(self.reference_domains),
        }


@dataclass(frozen=True)
class LogRegScore:
    """Structured output for LogisticRegression (`predict_proba`)."""

    probability_suspicious: float
    flagged: bool
    heuristic_contribution: float
    default_threshold: float = 0.5
    score_type: str = "predict_proba"

    def __post_init__(self) -> None:
        if self.score_type != "predict_proba":
            raise ValueError(f"LogRegScore.score_type must be 'predict_proba', got {self.score_type!r}.")
        object.__setattr__(
            self,
            "probability_suspicious",
            _require_finite_float(self.probability_suspicious, "probability_suspicious", 0.0, 1.0),
        )
        object.__setattr__(
            self,
            "default_threshold",
            _require_finite_float(self.default_threshold, "default_threshold", 0.0, 1.0),
        )
        object.__setattr__(self, "flagged", _require_bool(self.flagged, "flagged"))
        object.__setattr__(
            self,
            "heuristic_contribution",
            _require_finite_float(self.heuristic_contribution, "heuristic_contribution", 0.0, 1.0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_type": self.score_type,
            "probability_suspicious": self.probability_suspicious,
            "default_threshold": self.default_threshold,
            "flagged": self.flagged,
            "heuristic_contribution": self.heuristic_contribution,
        }


@dataclass(frozen=True)
class LinearSVCScore:
    """Structured output for LinearSVC (`decision_function` margin, NOT probability)."""

    decision_margin: float
    flagged: bool
    heuristic_contribution: float
    default_threshold: float = 0.0
    score_type: str = "decision_function"
    note: str = DEFAULT_SVM_MARGIN_NOTE

    def __post_init__(self) -> None:
        if self.score_type != "decision_function":
            raise ValueError(
                f"LinearSVCScore.score_type must be 'decision_function', got {self.score_type!r}."
            )
        object.__setattr__(
            self,
            "decision_margin",
            _require_finite_float(self.decision_margin, "decision_margin"),
        )
        object.__setattr__(
            self,
            "default_threshold",
            _require_finite_float(self.default_threshold, "default_threshold"),
        )
        object.__setattr__(self, "flagged", _require_bool(self.flagged, "flagged"))
        object.__setattr__(
            self,
            "heuristic_contribution",
            _require_finite_float(self.heuristic_contribution, "heuristic_contribution", 0.0, 1.0),
        )
        object.__setattr__(self, "note", _require_non_empty_str(self.note, "note"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "score_type": self.score_type,
            "decision_margin": self.decision_margin,
            "default_threshold": self.default_threshold,
            "flagged": self.flagged,
            "heuristic_contribution": self.heuristic_contribution,
            "note": self.note,
        }


@dataclass(frozen=True)
class TermAttribution:
    """Privacy-filtered linear feature attribution token."""

    term: str
    contribution: float
    direction: Literal["suspicious", "legitimate"]

    def __post_init__(self) -> None:
        cleaned = redact_sensitive_text(_require_non_empty_str(self.term, "term", max_chars=120))
        object.__setattr__(self, "term", cleaned)
        object.__setattr__(
            self,
            "contribution",
            _require_finite_float(self.contribution, "contribution"),
        )
        _require_enum(self.direction, "direction", VALID_TERM_DIRECTIONS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "term": self.term,
            "contribution": self.contribution,
            "direction": self.direction,
        }


@dataclass(frozen=True)
class MLResult:
    """Combined ML prediction contract preserving separate probability vs. margin outputs."""

    status: MLStatus
    logreg_balanced: LogRegScore | None = None
    linear_svc_balanced: LinearSVCScore | None = None
    model_agreement: ModelAgreement | None = None
    top_terms_filtered: tuple[TermAttribution, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_enum(self.status, "status", VALID_ML_STATUSES)
        if self.logreg_balanced is not None and not isinstance(self.logreg_balanced, LogRegScore):
            raise ValueError("logreg_balanced must be a LogRegScore or None.")
        if self.linear_svc_balanced is not None and not isinstance(self.linear_svc_balanced, LinearSVCScore):
            raise ValueError("linear_svc_balanced must be a LinearSVCScore or None.")
        if not isinstance(self.top_terms_filtered, tuple) or not all(
            isinstance(t, TermAttribution) for t in self.top_terms_filtered
        ):
            raise ValueError("top_terms_filtered must be a tuple of TermAttribution.")
        object.__setattr__(self, "notes", _normalize_str_tuple(self.notes, "notes", redact=True))

        if self.status == "ok":
            if self.logreg_balanced is None and self.linear_svc_balanced is None:
                raise ValueError("MLResult with status='ok' requires at least one model score.")
            if self.logreg_balanced is not None and self.linear_svc_balanced is not None:
                if self.model_agreement is None:
                    raise ValueError(
                        "model_agreement is required when both model scores are present."
                    )
                _require_enum(self.model_agreement, "model_agreement", VALID_MODEL_AGREEMENTS)
            elif self.model_agreement is not None:
                _require_enum(self.model_agreement, "model_agreement", VALID_MODEL_AGREEMENTS)
        elif self.status == "partial":
            has_lr = self.logreg_balanced is not None
            has_svc = self.linear_svc_balanced is not None
            if has_lr == has_svc:
                raise ValueError(
                    "MLResult with status='partial' requires exactly one available model score."
                )
            if self.model_agreement is not None:
                raise ValueError("model_agreement must be None when status='partial'.")
        else:
            if self.model_agreement is not None:
                raise ValueError(f"model_agreement must be None when status={self.status!r}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "logreg_balanced": self.logreg_balanced.to_dict() if self.logreg_balanced else None,
            "linear_svc_balanced": (
                self.linear_svc_balanced.to_dict() if self.linear_svc_balanced else None
            ),
            "model_agreement": self.model_agreement,
            "top_terms_filtered": [t.to_dict() for t in self.top_terms_filtered],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class DetectedSignal:
    """Single rule-based or heuristic risk signal with credential-masked evidence."""

    family: SignalFamily
    rule_id: str
    severity: SignalSeverity
    reason: str
    redacted_evidence: str = ""

    def __post_init__(self) -> None:
        _require_enum(self.family, "family", VALID_SIGNAL_FAMILIES)
        object.__setattr__(self, "rule_id", _require_non_empty_str(self.rule_id, "rule_id", 100))
        _require_enum(self.severity, "severity", VALID_SIGNAL_SEVERITIES)
        reason = _require_non_empty_str(self.reason, "reason", max_chars=MAX_EXPLANATION_CHARS)
        object.__setattr__(self, "reason", redact_sensitive_text(reason))
        if not isinstance(self.redacted_evidence, str):
            raise ValueError("redacted_evidence must be a string.")
        scrubbed = redact_sensitive_text(self.redacted_evidence.strip(), max_chars=MAX_EVIDENCE_CHARS)
        object.__setattr__(self, "redacted_evidence", scrubbed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "reason": self.reason,
            "redacted_evidence": self.redacted_evidence,
        }


@dataclass(frozen=True)
class URLFindingItem:
    """Offline structural finding for a single extracted URL or domain."""

    domain: str
    scheme: str
    status: URLItemStatus
    flags: tuple[str, ...] = ()
    note: str = DEFAULT_URL_OFFLINE_NOTE

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "domain",
            redact_sensitive_text(_require_non_empty_str(self.domain, "domain", max_chars=253)),
        )
        if not isinstance(self.scheme, str):
            raise ValueError("scheme must be a string.")
        object.__setattr__(self, "scheme", self.scheme.strip().lower())
        _require_enum(self.status, "status", VALID_URL_ITEM_STATUSES)
        object.__setattr__(self, "flags", _normalize_str_tuple(self.flags, "flags", redact=True))
        object.__setattr__(
            self,
            "note",
            redact_sensitive_text(_require_non_empty_str(self.note, "note", max_chars=MAX_SHORT_TEXT_CHARS)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "scheme": self.scheme,
            "status": self.status,
            "flags": list(self.flags),
            "note": self.note,
        }


@dataclass(frozen=True)
class URLFinding:
    """Aggregate offline URL and email-domain inspection contract."""

    urls_found_count: int
    overall_status: URLOverallStatus
    email_domains_found: tuple[str, ...] = ()
    items: tuple[URLFindingItem, ...] = ()

    def __post_init__(self) -> None:
        count = _require_non_neg_int(self.urls_found_count, "urls_found_count")
        _require_enum(self.overall_status, "overall_status", VALID_URL_OVERALL_STATUSES)
        object.__setattr__(
            self,
            "email_domains_found",
            _normalize_str_tuple(self.email_domains_found, "email_domains_found", redact=True),
        )
        if not isinstance(self.items, tuple) or not all(
            isinstance(item, URLFindingItem) for item in self.items
        ):
            raise ValueError("items must be a tuple of URLFindingItem.")
        if count < len(self.items):
            raise ValueError("urls_found_count cannot be less than len(items).")
        if self.overall_status == "none_found" and (count > 0 or len(self.items) > 0):
            raise ValueError("overall_status cannot be 'none_found' when URLs are present.")
        if self.overall_status == "heuristic_warning" and count == 0 and not self.email_domains_found:
            raise ValueError(
                "overall_status='heuristic_warning' requires at least one URL or email domain."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "urls_found_count": self.urls_found_count,
            "email_domains_found": list(self.email_domains_found),
            "overall_status": self.overall_status,
            "items": [item.to_dict() for item in self.items],
        }


@dataclass(frozen=True)
class DomainProvenanceItem:
    """Source provenance and offline classification for a single observed domain."""

    domain: str
    sources: tuple[DomainProvenanceSource, ...]
    category: DomainProvenanceCategory

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "domain",
            redact_sensitive_text(_require_non_empty_str(self.domain, "domain", max_chars=253)),
        )
        if not isinstance(self.sources, tuple) or not self.sources:
            raise ValueError("sources must be a non-empty tuple of DomainProvenanceSource.")
        for idx, src in enumerate(self.sources):
            _require_enum(src, f"sources[{idx}]", VALID_DOMAIN_PROVENANCE_SOURCES)
        _require_enum(self.category, "category", VALID_DOMAIN_PROVENANCE_CATEGORIES)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "sources": list(self.sources),
            "category": self.category,
        }


@dataclass(frozen=True)
class ScoreGroupBreakdown:
    """Single scoring group's contribution and cap inside the composite heuristic score."""

    group_id: ScoreGroupId
    label: str
    points: int
    cap: int
    explanation: str

    def __post_init__(self) -> None:
        _require_enum(self.group_id, "group_id", VALID_SCORE_GROUP_IDS)
        object.__setattr__(self, "label", _require_non_empty_str(self.label, "label", max_chars=120))
        cap = _require_non_neg_int(self.cap, "cap")
        pts = _require_non_neg_int(self.points, "points")
        if pts > cap:
            raise ValueError(f"{self.group_id} points ({pts}) cannot exceed cap ({cap}).")
        exp = _require_non_empty_str(self.explanation, "explanation", max_chars=MAX_SHORT_TEXT_CHARS)
        object.__setattr__(self, "explanation", redact_sensitive_text(exp))

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "label": self.label,
            "points": self.points,
            "cap": self.cap,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class ScoreBreakdown:
    """Reconciled heuristic score breakdown for G1–G6 plus overlap/policy adjustments."""

    groups: tuple[ScoreGroupBreakdown, ...]
    raw_group_sum: int
    domain_overlap_adjustment: int
    raw_total_after_overlap: int
    policy_adjustment: int
    final_score: int
    policy_adjustment_reason: str | None = None
    note: str = DEFAULT_SCORE_BREAKDOWN_NOTE

    def __post_init__(self) -> None:
        if not isinstance(self.groups, tuple) or not all(
            isinstance(g, ScoreGroupBreakdown) for g in self.groups
        ):
            raise ValueError("groups must be a tuple of ScoreGroupBreakdown.")
        if tuple(g.group_id for g in self.groups) != ("G1", "G2", "G3", "G4", "G5", "G6"):
            raise ValueError("groups must contain G1 through G6 in exact order.")
        raw_sum = _require_non_neg_int(self.raw_group_sum, "raw_group_sum")
        if sum(g.points for g in self.groups) != raw_sum:
            raise ValueError("raw_group_sum must equal sum of group points.")
        if isinstance(self.domain_overlap_adjustment, bool) or not isinstance(
            self.domain_overlap_adjustment, int
        ):
            raise ValueError("domain_overlap_adjustment must be an int.")
        if self.domain_overlap_adjustment > 0:
            raise ValueError("domain_overlap_adjustment must be <= 0.")
        after_overlap = _require_non_neg_int(
            self.raw_total_after_overlap, "raw_total_after_overlap"
        )
        if raw_sum + self.domain_overlap_adjustment != after_overlap:
            raise ValueError(
                "raw_total_after_overlap must equal raw_group_sum + domain_overlap_adjustment."
            )
        if isinstance(self.policy_adjustment, bool) or not isinstance(self.policy_adjustment, int):
            raise ValueError("policy_adjustment must be an int.")
        final = _require_non_neg_int(self.final_score, "final_score")
        if final > 100:
            raise ValueError(f"final_score must be in [0, 100], got {final}.")
        if after_overlap + self.policy_adjustment != final:
            raise ValueError(
                "final_score must equal raw_total_after_overlap + policy_adjustment."
            )
        object.__setattr__(
            self,
            "policy_adjustment_reason",
            _optional_clean_str(self.policy_adjustment_reason, "policy_adjustment_reason"),
        )
        object.__setattr__(
            self,
            "note",
            _require_non_empty_str(self.note, "note", MAX_SHORT_TEXT_CHARS),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "groups": [g.to_dict() for g in self.groups],
            "raw_group_sum": self.raw_group_sum,
            "domain_overlap_adjustment": self.domain_overlap_adjustment,
            "raw_total_after_overlap": self.raw_total_after_overlap,
            "policy_adjustment": self.policy_adjustment,
            "policy_adjustment_reason": self.policy_adjustment_reason,
            "final_score": self.final_score,
            "note": self.note,
        }


@dataclass(frozen=True)
class CompanyFinding:
    """Company identity vs. domain comparison contract."""

    verification_status: CompanyVerificationStatus
    explanation: str
    claimed_company: str | None = None
    checked_domains: tuple[str, ...] = ()
    authenticity_status: AuthenticityDetailStatus | None = None
    reference_source_trusted: bool = False
    domain_provenance: tuple[DomainProvenanceItem, ...] = ()

    def __post_init__(self) -> None:
        _require_enum(self.verification_status, "verification_status", VALID_COMPANY_STATUSES)
        object.__setattr__(
            self,
            "claimed_company",
            _optional_clean_str(self.claimed_company, "claimed_company"),
        )
        object.__setattr__(
            self,
            "checked_domains",
            _normalize_str_tuple(self.checked_domains, "checked_domains", redact=True),
        )
        exp = _require_non_empty_str(self.explanation, "explanation", max_chars=MAX_EXPLANATION_CHARS)
        object.__setattr__(self, "explanation", redact_sensitive_text(exp))
        if self.authenticity_status is not None:
            _require_enum(
                self.authenticity_status,
                "authenticity_status",
                VALID_AUTHENTICITY_DETAIL_STATUSES,
            )
        object.__setattr__(
            self,
            "reference_source_trusted",
            _require_bool(self.reference_source_trusted, "reference_source_trusted"),
        )
        if not isinstance(self.domain_provenance, tuple) or not all(
            isinstance(item, DomainProvenanceItem) for item in self.domain_provenance
        ):
            raise ValueError("domain_provenance must be a tuple of DomainProvenanceItem.")

        if self.verification_status != "unknown":
            if self.claimed_company is None:
                raise ValueError(
                    f"claimed_company is required when verification_status={self.verification_status!r}."
                )
            if not self.checked_domains:
                raise ValueError(
                    f"checked_domains must be non-empty when verification_status={self.verification_status!r}."
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claimed_company": self.claimed_company,
            "verification_status": self.verification_status,
            "checked_domains": list(self.checked_domains),
            "explanation": self.explanation,
            "authenticity_status": self.authenticity_status,
            "reference_source_trusted": self.reference_source_trusted,
            "domain_provenance": [item.to_dict() for item in self.domain_provenance],
        }


@dataclass(frozen=True)
class UnknownPatternResult:
    """Out-of-distribution / unfamiliar-text assessment contract."""

    status: PatternStatus
    raw_word_count: int
    in_vocab_features: int
    tfidf_oov_rate: float
    non_latin_ratio: float
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_enum(self.status, "status", VALID_PATTERN_STATUSES)
        _require_non_neg_int(self.raw_word_count, "raw_word_count")
        _require_non_neg_int(self.in_vocab_features, "in_vocab_features")
        object.__setattr__(
            self,
            "tfidf_oov_rate",
            _require_finite_float(self.tfidf_oov_rate, "tfidf_oov_rate", 0.0, 1.0),
        )
        object.__setattr__(
            self,
            "non_latin_ratio",
            _require_finite_float(self.non_latin_ratio, "non_latin_ratio", 0.0, 1.0),
        )
        object.__setattr__(self, "notes", _normalize_str_tuple(self.notes, "notes", redact=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "raw_word_count": self.raw_word_count,
            "in_vocab_features": self.in_vocab_features,
            "tfidf_oov_rate": self.tfidf_oov_rate,
            "non_latin_ratio": self.non_latin_ratio,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class RiskAssessmentResult:
    """Top-level structured response returned by the Phase 7 Hybrid Prediction Engine."""

    risk_level: RiskLevel
    risk_score: int
    ml_result: MLResult
    url_findings: URLFinding
    company_findings: CompanyFinding
    unknown_pattern_check: UnknownPatternResult
    explanation: str
    detected_signals: tuple[DetectedSignal, ...] = ()
    additional_detected_signals: tuple[DetectedSignal, ...] = ()
    score_breakdown: ScoreBreakdown | None = None
    recommended_user_actions: tuple[str, ...] = field(default_factory=tuple)
    uncertainty_notes: tuple[str, ...] = field(default_factory=tuple)
    risk_score_note: str = DEFAULT_RISK_SCORE_NOTE

    def __post_init__(self) -> None:
        _require_enum(self.risk_level, "risk_level", VALID_RISK_LEVELS)
        score = _require_non_neg_int(self.risk_score, "risk_score")
        if score > 100:
            raise ValueError(f"risk_score must be in [0, 100], got {score}.")
        if not isinstance(self.ml_result, MLResult):
            raise ValueError("ml_result must be an MLResult instance.")
        if not isinstance(self.url_findings, URLFinding):
            raise ValueError("url_findings must be a URLFinding instance.")
        if not isinstance(self.company_findings, CompanyFinding):
            raise ValueError("company_findings must be a CompanyFinding instance.")
        if not isinstance(self.unknown_pattern_check, UnknownPatternResult):
            raise ValueError("unknown_pattern_check must be an UnknownPatternResult instance.")
        if not isinstance(self.detected_signals, tuple) or not all(
            isinstance(s, DetectedSignal) for s in self.detected_signals
        ):
            raise ValueError("detected_signals must be a tuple of DetectedSignal.")
        if not isinstance(self.additional_detected_signals, tuple) or not all(
            isinstance(s, DetectedSignal) for s in self.additional_detected_signals
        ):
            raise ValueError("additional_detected_signals must be a tuple of DetectedSignal.")
        if self.score_breakdown is not None:
            if not isinstance(self.score_breakdown, ScoreBreakdown):
                raise ValueError("score_breakdown must be a ScoreBreakdown instance or None.")
            if self.score_breakdown.final_score != score:
                raise ValueError(
                    f"score_breakdown.final_score ({self.score_breakdown.final_score}) "
                    f"must equal risk_score ({score})."
                )
        exp = _require_non_empty_str(self.explanation, "explanation", max_chars=MAX_EXPLANATION_CHARS)
        object.__setattr__(self, "explanation", redact_sensitive_text(exp))
        object.__setattr__(
            self,
            "recommended_user_actions",
            _normalize_str_tuple(
                self.recommended_user_actions,
                "recommended_user_actions",
                redact=True,
            ),
        )
        object.__setattr__(
            self,
            "uncertainty_notes",
            _normalize_str_tuple(
                self.uncertainty_notes,
                "uncertainty_notes",
                redact=True,
            ),
        )
        object.__setattr__(
            self,
            "risk_score_note",
            _require_non_empty_str(self.risk_score_note, "risk_score_note", MAX_SHORT_TEXT_CHARS),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete nested assessment into a JSON-safe dictionary."""
        return {
            "risk_level": self.risk_level,
            "risk_score": self.risk_score,
            "risk_score_note": self.risk_score_note,
            "ml_result": self.ml_result.to_dict(),
            "detected_signals": [s.to_dict() for s in self.detected_signals],
            "additional_detected_signals": [
                s.to_dict() for s in self.additional_detected_signals
            ],
            "score_breakdown": (
                self.score_breakdown.to_dict() if self.score_breakdown is not None else None
            ),
            "url_findings": self.url_findings.to_dict(),
            "company_findings": self.company_findings.to_dict(),
            "unknown_pattern_check": self.unknown_pattern_check.to_dict(),
            "explanation": self.explanation,
            "recommended_user_actions": list(self.recommended_user_actions),
            "uncertainty_notes": list(self.uncertainty_notes),
        }

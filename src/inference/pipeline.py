"""
Phase 7.6: Main Offline Hybrid Detection Pipeline
-------------------------------------------------
Orchestrates the existing Phase 7.1–7.5 components into a single deterministic,
fault-isolated offline job/internship offer analysis pipeline:

1. Input validation (`PredictionRequest` or safe empty-string handling)
2. `HybridMLPredictor` (`ml_predictor.py`) — loaded once and reused
3. `detect_fraud_signals` (`rule_engine.py`)
4. `analyze_urls` (`url_analyzer.py`)
5. `verify_company_identity` (`company_verifier.py`) — using operator-configured
   trusted reference domains ONLY (never caller-supplied `reference_domains`)
6. `OODDetector` (`ood_detector.py`) — loaded once and reused
7. `assess_risk` (`risk_assessor.py`)

Security & reliability guarantees:
- Strictly offline (zero network/DNS/HTTP calls).
- Arbitrary `PredictionRequest.reference_domains` are NEVER passed to
  `verify_company_identity()` as trusted references; they are recorded only as
  unverified caller-supplied hints.
- `reference_source_trusted=True` is set ONLY when the operator-configured
  `trusted_reference_domains` registry supplies at least one valid non-free
  domain used for verification.
- Each component runs inside an isolated exception boundary recording only
  component name + `type(exc).__name__` (never raw message text or secrets).
- Never accesses training data or reserved test fold 0.
"""

from __future__ import annotations

import re
from typing import Mapping

from src.inference.company_verifier import verify_company_identity
from src.inference.ml_predictor import HybridMLPredictor
from src.inference.ood_detector import OODDetector
from src.inference.risk_assessor import assess_risk
from src.inference.rule_engine import detect_fraud_signals
from src.inference.schemas import (
    MAX_MESSAGE_CHARS,
    CompanyFinding,
    DetectedSignal,
    MLResult,
    PredictionRequest,
    RiskAssessmentResult,
    UnknownPatternResult,
    URLFinding,
)
from src.inference.url_analyzer import analyze_urls


_WS_RE = re.compile(r"\s+")
_NON_HOST_PLACEHOLDERS: frozenset[str] = frozenset(
    {"invalid-url", "oversized-url", "javascript-uri", "data-uri"}
)

# Conservative free-webmail exclusion for validating operator registry entries
# without importing private internals from `company_verifier.py`.
_FREE_WEBMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "googlemail.com",
        "yahoo.com",
        "yahoo.co.in",
        "yahoo.co.uk",
        "ymail.com",
        "outlook.com",
        "hotmail.com",
        "live.com",
        "msn.com",
        "icloud.com",
        "me.com",
        "mac.com",
        "aol.com",
        "proton.me",
        "protonmail.com",
        "rediffmail.com",
        "mail.com",
        "gmx.com",
        "yandex.com",
        "fastmail.com",
    }
)


def _normalize_company_key(name: str) -> str:
    return _WS_RE.sub(" ", name.strip().lower())


def _is_usable_non_free_domain(domain: str) -> bool:
    cleaned = domain.strip().lower().rstrip(".")
    if not cleaned or "." not in cleaned or " " in cleaned or "/" in cleaned or "@" in cleaned:
        return False
    if cleaned in _FREE_WEBMAIL_DOMAINS:
        return False
    if any(cleaned.endswith(f".{free}") for free in _FREE_WEBMAIL_DOMAINS):
        return False
    return True


def _sanitize_operator_registry(
    registry: Mapping[str, tuple[str, ...]] | None,
) -> dict[str, tuple[str, ...]]:
    """Validate and normalize an operator-configured trusted domain registry."""
    if registry is None:
        return {}
    if not isinstance(registry, Mapping):
        raise ValueError(
            f"trusted_reference_domains must be a mapping or None, got {type(registry).__name__}."
        )
    sanitized: dict[str, tuple[str, ...]] = {}
    for company, domains in registry.items():
        if not isinstance(company, str) or not company.strip():
            raise ValueError("trusted_reference_domains keys must be non-empty strings.")
        if not isinstance(domains, (tuple, list)):
            raise ValueError(
                "trusted_reference_domains values must be tuples/lists of domain strings."
            )
        valid_domains: list[str] = []
        seen: set[str] = set()
        for dom in domains:
            if not isinstance(dom, str):
                raise ValueError("trusted_reference_domains entries must be strings.")
            norm = dom.strip().lower().rstrip(".")
            if _is_usable_non_free_domain(norm) and norm not in seen:
                seen.add(norm)
                valid_domains.append(norm)
        if valid_domains:
            sanitized[_normalize_company_key(company)] = tuple(valid_domains)
    return sanitized


def _host_matches_any_reference(host: str, refs: tuple[str, ...]) -> bool:
    norm = host.strip().lower().rstrip(".")
    for ref in refs:
        if norm == ref or norm.endswith(f".{ref}"):
            return True
    return False


def _extract_verified_domains_for_company(url_findings: URLFinding) -> tuple[str, ...]:
    """Collect sanitized non-placeholder URL and email domains for company verification."""
    out: list[str] = []
    seen: set[str] = set()
    for item in url_findings.items:
        dom = item.domain.strip().lower().rstrip(".")
        if dom and dom not in _NON_HOST_PLACEHOLDERS and dom not in seen:
            seen.add(dom)
            out.append(dom)
    for dom in url_findings.email_domains_found:
        norm = dom.strip().lower().rstrip(".")
        if norm and norm not in _NON_HOST_PLACEHOLDERS and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return tuple(out)


class HybridDetectionPipeline:
    """
    Main offline orchestration pipeline combining Phase 7.2–7.5 detectors and
    Phase 7.6 `assess_risk()` with per-component failure isolation.
    """

    def __init__(
        self,
        *,
        ml_predictor: HybridMLPredictor | None = None,
        ood_detector: OODDetector | None = None,
        trusted_reference_domains: Mapping[str, tuple[str, ...]] | None = None,
    ) -> None:
        self._ml_predictor = ml_predictor
        self._ood_detector = ood_detector
        self._trusted_registry = _sanitize_operator_registry(trusted_reference_domains)

    @classmethod
    def from_approved_baselines(
        cls,
        *,
        strict: bool = False,
        trusted_reference_domains: Mapping[str, tuple[str, ...]] | None = None,
    ) -> "HybridDetectionPipeline":
        """
        Load approved Phase 5.2 baseline models and OOD vocabulary ONCE and
        reuse them across subsequent `analyze()` calls.
        """
        predictor = HybridMLPredictor()
        try:
            predictor.load_models(strict=strict)
        except Exception:
            if strict:
                raise
            predictor = HybridMLPredictor()

        ood = OODDetector.from_approved_baseline()
        return cls(
            ml_predictor=predictor,
            ood_detector=ood,
            trusted_reference_domains=trusted_reference_domains,
        )

    def _lookup_trusted_references(self, claimed_company: str | None) -> tuple[str, ...]:
        if not claimed_company or not self._trusted_registry:
            return ()
        return self._trusted_registry.get(_normalize_company_key(claimed_company), ())

    def analyze(self, request: PredictionRequest | str) -> RiskAssessmentResult:
        """
        Analyze a recruitment offer offline and return an immutable
        `RiskAssessmentResult`.

        - Accepts a validated `PredictionRequest` or a raw `str`.
        - Empty/whitespace `str` returns a safe `Low` (score `0`) result with
          `insufficient_text` and explicit non-genuine caveat (does not raise).
        - Oversized `str` (`> MAX_MESSAGE_CHARS`) raises `ValueError` without
          echoing raw message text or credentials.
        """
        if isinstance(request, PredictionRequest):
            req = request
        elif isinstance(request, str):
            if len(request) > MAX_MESSAGE_CHARS:
                raise ValueError(
                    f"raw_message exceeds maximum allowed length of {MAX_MESSAGE_CHARS} characters."
                )
            if not request.strip():
                return assess_risk(
                    ml_result=MLResult(
                        status="skipped_empty",
                        notes=("Empty message input; ML scoring skipped.",),
                    ),
                    detected_signals=(),
                    url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                    company_findings=CompanyFinding(
                        verification_status="unknown",
                        explanation="Unverified: no message or company domain evidence was provided.",
                    ),
                    unknown_pattern_check=UnknownPatternResult(
                        status="insufficient_text",
                        raw_word_count=0,
                        in_vocab_features=0,
                        tfidf_oov_rate=1.0,
                        non_latin_ratio=0.0,
                        notes=(
                            "Message text is empty or whitespace-only; unable to assess familiarity.",
                            "Unfamiliarity reflects uncertainty only and never independently increases or implies fraud suspicion.",
                        ),
                    ),
                    reference_source_trusted=False,
                )
            req = PredictionRequest(raw_message=request)
        else:
            raise TypeError(
                f"request must be PredictionRequest or str, got {type(request).__name__}."
            )

        incomplete_components: list[str] = []
        extra_notes: list[str] = []

        # 1. ML Predictor (reused instance; never logs raw text on error).
        if self._ml_predictor is None:
            ml_result = MLResult(
                status="unavailable",
                notes=("ML predictor is not configured in this pipeline instance.",),
            )
        else:
            try:
                ml_result = self._ml_predictor.predict(req.raw_message)
            except Exception as exc:
                incomplete_components.append(f"ml_predictor ({type(exc).__name__})")
                ml_result = MLResult(
                    status="unavailable",
                    notes=(f"ML predictor failed safely ({type(exc).__name__}).",),
                )

        # 2. Rule Engine.
        try:
            detected_signals: tuple[DetectedSignal, ...] = detect_fraud_signals(req.raw_message)
        except Exception as exc:
            incomplete_components.append(f"rule_engine ({type(exc).__name__})")
            detected_signals = ()

        # 3. URL Analyzer (runs before Company Verifier for body-domain handoff).
        try:
            url_findings = analyze_urls(
                req.raw_message,
                application_url=req.application_url,
                sender_email=req.sender_email,
            )
        except Exception as exc:
            incomplete_components.append(f"url_analyzer ({type(exc).__name__})")
            url_findings = URLFinding(urls_found_count=0, overall_status="none_found")

        # 4. Company Verifier — operator-configured trusted registry ONLY.
        operator_refs = self._lookup_trusted_references(req.claimed_company)
        reference_source_trusted = bool(operator_refs)
        if req.reference_domains:
            if reference_source_trusted:
                extra_notes.append(
                    "Caller-supplied reference_domains were ignored in favor of the "
                    "operator-configured trusted reference registry."
                )
            else:
                extra_notes.append(
                    "Caller-supplied reference_domains were treated as unverified hints only "
                    "and were NOT passed as trusted references."
                )

        extracted_domains = _extract_verified_domains_for_company(url_findings)
        try:
            company_findings = verify_company_identity(
                req.claimed_company,
                sender_email=req.sender_email,
                application_url=req.application_url,
                domains=extracted_domains,
                reference_domains=operator_refs,
            )
        except Exception as exc:
            incomplete_components.append(f"company_verifier ({type(exc).__name__})")
            reference_source_trusted = False
            company_findings = CompanyFinding(
                claimed_company=req.claimed_company,
                verification_status="unknown",
                explanation=f"Unverified: company verification failed safely ({type(exc).__name__}).",
            )

        # 5. OOD Detector (uncertainty only; contributes exact 0 fraud-risk points).
        if self._ood_detector is None:
            incomplete_components.append("ood_detector (unconfigured)")
            unknown_pattern_check = UnknownPatternResult(
                status="borderline_unfamiliar",
                raw_word_count=0,
                in_vocab_features=0,
                tfidf_oov_rate=1.0,
                non_latin_ratio=0.0,
                notes=(
                    "OOD detector is not configured in this pipeline instance.",
                    "Unfamiliarity reflects uncertainty only and never independently increases or implies fraud suspicion.",
                ),
            )
        else:
            try:
                unknown_pattern_check = self._ood_detector.assess(req.raw_message)
            except Exception as exc:
                incomplete_components.append(f"ood_detector ({type(exc).__name__})")
                unknown_pattern_check = UnknownPatternResult(
                    status="borderline_unfamiliar",
                    raw_word_count=0,
                    in_vocab_features=0,
                    tfidf_oov_rate=1.0,
                    non_latin_ratio=0.0,
                    notes=(
                        f"OOD detector failed safely ({type(exc).__name__}).",
                        "Unfamiliarity reflects uncertainty only and never independently increases or implies fraud suspicion.",
                    ),
                )

        mismatched_company_domains: tuple[str, ...] | None = None
        if (
            company_findings.verification_status == "mismatched"
            and reference_source_trusted
            and operator_refs
        ):
            unmatched = tuple(
                d
                for d in company_findings.checked_domains
                if _is_usable_non_free_domain(d)
                and not _host_matches_any_reference(d, operator_refs)
            )
            if unmatched:
                mismatched_company_domains = unmatched

        return assess_risk(
            ml_result=ml_result,
            detected_signals=detected_signals,
            url_findings=url_findings,
            company_findings=company_findings,
            unknown_pattern_check=unknown_pattern_check,
            reference_source_trusted=reference_source_trusted,
            mismatched_company_domains=mismatched_company_domains,
            extra_uncertainty_notes=tuple(extra_notes),
            incomplete_components=tuple(incomplete_components),
        )

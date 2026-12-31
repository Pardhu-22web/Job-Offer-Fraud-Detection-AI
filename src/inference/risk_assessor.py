"""
Phase 7.6: Deterministic Heuristic Risk Assessor
--------------------------------------------------
Combines outputs from the five independent Phase 7.2–7.5 components into a
single immutable Phase 7.1 `RiskAssessmentResult`.

Approved scoring groups (total max = 100):
- G1 Direct behavioral evidence (`credential_theft`, `upfront_payment`): max 45
- G2 Supporting behavioral tactics (`unrealistic_offer`, `pressure_tactics`,
  `off_platform_contact`): max 15
- G3 ML text patterns (`logreg_balanced`, `linear_svc_balanced`): max 20
- G4 URL structural indicators (`url_findings.items`): max 10
- G5 Company/domain consistency (`company_findings`): max 10
- G6 Unknown-pattern / OOD (`unknown_pattern_check`): ALWAYS 0 (uncertainty only)

Key invariants:
- `risk_score` is a hand-chosen heuristic score (0-100), NOT a calibrated
  fraud probability.
- Risk-level boundaries: 0-29 Low, 30-59 Medium, 60-100 High.
- Single direct family establishes a minimum Medium score of 45, never
  automatically High.
- Dual direct families (`credential_theft` + `upfront_payment`) qualify for High.
- Single direct family qualifies for High ONLY with >= 2 provenance-distinct
  qualifying non-G1 buckets AND `raw_total >= 60`. `G3` (ML) and unverified
  lexical `G5` (`reference_source_trusted=False`) NEVER qualify as corroboration
  buckets.
- Same-domain or dot-bounded subdomain overlap between flagged URLs (`G4`) and
  mismatched company domains (`G5`) collapses into a single `shared_domain`
  bucket capped at `min(12, G4_raw + G5_raw)`.
- `free_email_for_company` contributes exact 0 points.
- `OOD` / `insufficient_text` contributes exact 0 points.
- Zero network access, pure stateless deterministic synthesis.
"""

from __future__ import annotations

from typing import Iterable

from src.inference.schemas import (
    DEFAULT_RISK_SCORE_NOTE,
    DEFAULT_SCORE_BREAKDOWN_NOTE,
    CompanyFinding,
    DetectedSignal,
    MLResult,
    RiskAssessmentResult,
    RiskLevel,
    ScoreBreakdown,
    ScoreGroupBreakdown,
    UnknownPatternResult,
    URLFinding,
)


DIRECT_FAMILIES: frozenset[str] = frozenset({"credential_theft", "upfront_payment"})
SUPPORTING_FAMILIES: frozenset[str] = frozenset(
    {"unrealistic_offer", "pressure_tactics", "off_platform_contact"}
)

_SEVERITY_RANK: dict[str, int] = {
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}
_SUPPORTING_SEVERITY_POINTS: dict[str, int] = {
    "low": 3,
    "medium": 5,
    "high": 8,
    "critical": 10,
}

_G1_CAP = 45
_G2_CAP = 15
_G3_CAP = 20
_G4_CAP = 10
_G5_TRUSTED_MISMATCH_POINTS = 10
_G5_UNVERIFIED_MISMATCH_POINTS = 7
_SHARED_DOMAIN_CAP = 12
_MEDIUM_MIN = 30
_MEDIUM_MAX = 59
_HIGH_MIN = 60

_HIGH_URL_FLAGS: frozenset[str] = frozenset(
    {"userinfo_in_url", "obfuscated_numeric_ip", "mixed_script_host", "non_standard_scheme"}
)
_MEDIUM_URL_FLAGS: frozenset[str] = frozenset(
    {
        "ip_address_host",
        "punycode_idn",
        "non_ascii_host",
        "encoded_host_chars",
        "excessive_subdomains",
        "embedded_domain_in_subdomain",
        "double_slash_redirect_pattern",
        "sensitive_query_params",
        "malformed_url",
    }
)
_LOW_URL_FLAGS: frozenset[str] = frozenset(
    {
        "insecure_http",
        "url_shortener",
        "unusual_port",
        "hyphen_dense_host",
        "unusually_long_url",
    }
)
_NON_HOST_PLACEHOLDERS: frozenset[str] = frozenset(
    {"invalid-url", "oversized-url", "javascript-uri", "data-uri"}
)

# Minimum bucket thresholds for provenance-distinct High-risk corroboration.
_BUCKET_G2_MIN = 5
_BUCKET_G4_MIN = 5
_BUCKET_G5_TRUSTED_MIN = 10
_BUCKET_SHARED_DOMAIN_MIN = 7


def _normalize_host(value: str) -> str:
    return value.strip().lower().rstrip(".")


def _domains_overlap(a: str, b: str) -> bool:
    """Exact hostname or dot-bounded subdomain match."""
    left = _normalize_host(a)
    right = _normalize_host(b)
    if not left or not right:
        return False
    return left == right or left.endswith(f".{right}") or right.endswith(f".{left}")


def _dedupe_signals_by_family(
    signals: Iterable[DetectedSignal],
) -> dict[str, DetectedSignal]:
    """Keep at most one highest-severity signal per family deterministically."""
    best: dict[str, DetectedSignal] = {}
    for sig in signals:
        existing = best.get(sig.family)
        if existing is None:
            best[sig.family] = sig
        elif _SEVERITY_RANK[sig.severity] > _SEVERITY_RANK[existing.severity]:
            best[sig.family] = sig
        elif (
            _SEVERITY_RANK[sig.severity] == _SEVERITY_RANK[existing.severity]
            and sig.rule_id < existing.rule_id
        ):
            best[sig.family] = sig
    return best


def _score_ml(ml_result: MLResult) -> tuple[int, bool]:
    """Return `(g3_points, any_model_flagged)` using mean heuristic band (no double-counting)."""
    if ml_result.status in {"unavailable", "skipped_empty"}:
        return 0, False

    bands: list[float] = []
    any_flagged = False
    if ml_result.logreg_balanced is not None:
        bands.append(ml_result.logreg_balanced.heuristic_contribution)
        any_flagged = any_flagged or ml_result.logreg_balanced.flagged
    if ml_result.linear_svc_balanced is not None:
        bands.append(ml_result.linear_svc_balanced.heuristic_contribution)
        any_flagged = any_flagged or ml_result.linear_svc_balanced.flagged

    if not bands:
        return 0, False
    mean_band = sum(bands) / len(bands)
    points = max(0, min(_G3_CAP, round(mean_band * _G3_CAP)))
    return points, any_flagged


def _url_flag_points(flag: str) -> int:
    if flag in _HIGH_URL_FLAGS:
        return 5
    if flag in _MEDIUM_URL_FLAGS:
        return 3
    if flag in _LOW_URL_FLAGS:
        return 2
    return 0


def _score_urls(url_findings: URLFinding) -> tuple[int, tuple[str, ...], set[str]]:
    """
    Return `(g4_raw, distinct_sorted_flags, flagged_hostnames)`.
    Distinct flags are counted once across all URLs (never multiplied by URL count).
    """
    distinct_flags: set[str] = set()
    flagged_hosts: set[str] = set()

    for item in url_findings.items:
        distinct_flags.update(item.flags)
        if item.status == "heuristic_warning":
            host = _normalize_host(item.domain)
            if host and host not in _NON_HOST_PLACEHOLDERS:
                flagged_hosts.add(host)

    raw = sum(_url_flag_points(flag) for flag in distinct_flags)
    return min(_G4_CAP, raw), tuple(sorted(distinct_flags)), flagged_hosts


def _find_overlapping_domains(
    flagged_hosts: set[str],
    company_findings: CompanyFinding,
    mismatched_domains: tuple[str, ...] | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """
    Determine whether URL structural warnings and company mismatch originate
    from the same hostname / dot-bounded subdomain(s).

    Returns `(all_mismatched_overlap, overlapping_domain_labels)`:
    - When a distinct non-overlapping mismatched corporate domain exists (e.g.,
      mismatched sender email `other.example` alongside a flagged body URL
      `evil-login.example`), returns `False` so provenance stays distinct.
    - When every mismatched corporate domain overlaps a flagged URL host,
      returns `True` so `G4` and `G5` collapse into one `shared_domain` bucket.
    """
    if company_findings.verification_status != "mismatched" or not flagged_hosts:
        return False, ()

    if mismatched_domains is not None:
        raw_candidates: Iterable[str] = mismatched_domains
    elif company_findings.domain_provenance:
        raw_candidates = [
            p.domain
            for p in company_findings.domain_provenance
            if p.category in {"conflict_trusted_reference", "unverified_mismatch"}
        ]
    else:
        raw_candidates = company_findings.checked_domains

    candidates = [
        _normalize_host(d)
        for d in raw_candidates
        if _normalize_host(d)
    ]
    if not candidates:
        return False, ()

    overlapping: set[str] = set()
    has_distinct_company_domain = False
    for norm_c in candidates:
        matched_u = [u for u in flagged_hosts if _domains_overlap(u, norm_c)]
        if matched_u:
            for u_host in matched_u:
                overlapping.add(u_host if len(u_host) <= len(norm_c) else norm_c)
        else:
            has_distinct_company_domain = True

    if overlapping and not has_distinct_company_domain:
        return True, tuple(sorted(overlapping))
    return False, tuple(sorted(overlapping))


def _dedupe_preserve_order(items: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


def assess_risk(
    *,
    ml_result: MLResult,
    detected_signals: tuple[DetectedSignal, ...],
    additional_detected_signals: tuple[DetectedSignal, ...] = (),
    url_findings: URLFinding,
    company_findings: CompanyFinding,
    unknown_pattern_check: UnknownPatternResult,
    reference_source_trusted: bool = False,
    mismatched_company_domains: tuple[str, ...] | None = None,
    extra_uncertainty_notes: tuple[str, ...] = (),
    incomplete_components: tuple[str, ...] = (),
) -> RiskAssessmentResult:
    """
    Deterministically synthesize component outputs into a Phase 7.1
    `RiskAssessmentResult`.

    Parameters
    ----------
    reference_source_trusted:
        Must be `True` ONLY when `company_findings` was evaluated against an
        operator-configured trusted non-free domain registry. Caller-supplied
        `PredictionRequest.reference_domains` must never set this flag.
    """
    if not isinstance(ml_result, MLResult):
        raise TypeError(f"ml_result must be MLResult, got {type(ml_result).__name__}.")
    if not isinstance(url_findings, URLFinding):
        raise TypeError(f"url_findings must be URLFinding, got {type(url_findings).__name__}.")
    if not isinstance(company_findings, CompanyFinding):
        raise TypeError(f"company_findings must be CompanyFinding, got {type(company_findings).__name__}.")
    if not isinstance(unknown_pattern_check, UnknownPatternResult):
        raise TypeError(
            f"unknown_pattern_check must be UnknownPatternResult, got {type(unknown_pattern_check).__name__}."
        )
    if not isinstance(detected_signals, tuple) or not all(
        isinstance(s, DetectedSignal) for s in detected_signals
    ):
        raise TypeError("detected_signals must be a tuple of DetectedSignal.")
    if not isinstance(additional_detected_signals, tuple) or not all(
        isinstance(s, DetectedSignal) for s in additional_detected_signals
    ):
        raise TypeError("additional_detected_signals must be a tuple of DetectedSignal.")

    best_by_family = _dedupe_signals_by_family(detected_signals)
    ordered_signals = tuple(
        sorted(
            best_by_family.values(),
            key=lambda s: (-_SEVERITY_RANK[s.severity], s.family, s.rule_id),
        )
    )
    primary_rule_keys = {(s.family, s.rule_id) for s in ordered_signals}
    deduped_secondary: dict[tuple[str, str], DetectedSignal] = {}
    for sig in additional_detected_signals:
        key = (sig.family, sig.rule_id)
        if key in primary_rule_keys:
            continue
        existing_sec = deduped_secondary.get(key)
        if existing_sec is None or (
            _SEVERITY_RANK[sig.severity] > _SEVERITY_RANK[existing_sec.severity]
        ):
            deduped_secondary[key] = sig
    ordered_secondary_signals = tuple(
        sorted(
            deduped_secondary.values(),
            key=lambda s: (-_SEVERITY_RANK[s.severity], s.family, s.rule_id),
        )
    )

    # G1: Direct behavioral evidence (cap 45; single family establishes Medium floor of 45).
    g1_families = sorted(f for f in best_by_family if f in DIRECT_FAMILIES)
    dual_direct = ("credential_theft" in best_by_family) and ("upfront_payment" in best_by_family)
    g1_score = _G1_CAP if g1_families else 0

    # G2: Supporting behavioral tactics (cap 15).
    g2_signals = [best_by_family[f] for f in sorted(best_by_family) if f in SUPPORTING_FAMILIES]
    g2_score = min(_G2_CAP, sum(_SUPPORTING_SEVERITY_POINTS[s.severity] for s in g2_signals))

    # G3: ML text patterns (cap 20; correlated TF-IDF models combined by mean; NOT a bucket).
    g3_score, ml_any_flagged = _score_ml(ml_result)

    # G4: URL structural indicators (cap 10; distinct flags counted once).
    g4_raw, distinct_url_flags, flagged_hosts = _score_urls(url_findings)

    # G5: Company/domain consistency (cap 10; free email = 0).
    if company_findings.verification_status == "mismatched":
        g5_raw = _G5_TRUSTED_MISMATCH_POINTS if reference_source_trusted else _G5_UNVERIFIED_MISMATCH_POINTS
    else:
        g5_raw = 0

    # Exact hostname / dot-bounded subdomain overlap rule between G4 and G5.
    has_domain_overlap, overlapping_domains = _find_overlapping_domains(
        flagged_hosts,
        company_findings,
        mismatched_domains=mismatched_company_domains,
    )
    if has_domain_overlap:
        g4_g5_effective = min(_SHARED_DOMAIN_CAP, g4_raw + g5_raw)
    else:
        g4_g5_effective = g4_raw + g5_raw

    # G6: OOD / unknown-pattern check strictly contributes ZERO fraud-risk points.
    raw_total = g1_score + g2_score + g3_score + g4_g5_effective

    # Provenance-distinct non-G1 corroboration buckets (G3 and unverified G5 excluded).
    qualifying_buckets: set[str] = set()
    if g2_score >= _BUCKET_G2_MIN:
        qualifying_buckets.add("message_text_tactics")
    if has_domain_overlap:
        if g4_g5_effective >= _BUCKET_SHARED_DOMAIN_MIN:
            qualifying_buckets.add("shared_domain")
    else:
        if g4_raw >= _BUCKET_G4_MIN:
            qualifying_buckets.add("url_structure")
        if reference_source_trusted and g5_raw == _BUCKET_G5_TRUSTED_MIN:
            qualifying_buckets.add("trusted_company_mismatch")

    capped_for_corroboration = False
    dual_direct_floor_applied = False
    no_direct_cap_applied = False

    if dual_direct:
        if raw_total < _HIGH_MIN:
            dual_direct_floor_applied = True
        risk_score = min(100, max(_HIGH_MIN, raw_total))
        risk_level: RiskLevel = "High"
    elif len(g1_families) == 1:
        if len(qualifying_buckets) >= 2 and raw_total >= _HIGH_MIN:
            risk_score = min(100, raw_total)
            risk_level = "High"
        else:
            if raw_total >= _HIGH_MIN:
                capped_for_corroboration = True
            risk_score = min(_MEDIUM_MAX, max(_G1_CAP, raw_total))
            risk_level = "Medium"
    else:
        if raw_total > 55:
            no_direct_cap_applied = True
        risk_score = min(55, raw_total)
        risk_level = "Medium" if risk_score >= _MEDIUM_MIN else "Low"

    # Build reconciled score breakdown directly from actual scoring variables.
    raw_group_sum = g1_score + g2_score + g3_score + g4_raw + g5_raw
    domain_overlap_adjustment = g4_g5_effective - (g4_raw + g5_raw)
    raw_total_after_overlap = raw_group_sum + domain_overlap_adjustment
    policy_adjustment = risk_score - raw_total_after_overlap
    if policy_adjustment == 0:
        policy_adjustment_reason: str | None = None
    elif dual_direct_floor_applied:
        policy_adjustment_reason = (
            f"High-risk policy floor ({_HIGH_MIN}) applied because both direct abuse families were detected."
        )
    elif capped_for_corroboration:
        policy_adjustment_reason = (
            f"Score capped at {_MEDIUM_MAX} (Medium) because a single direct rule requires at least "
            "two provenance-distinct non-G1 corroborating buckets for High risk."
        )
    elif no_direct_cap_applied:
        policy_adjustment_reason = (
            "Score capped at 55 (Medium) because no direct behavioral abuse family was detected."
        )
    elif raw_total_after_overlap > 100:
        policy_adjustment_reason = "Score capped at maximum composite score of 100."
    else:
        policy_adjustment_reason = "Final score adjusted by approved risk policy."

    g1_exp = (
        f"Direct abuse family detected ({', '.join(g1_families)}); establishes minimum Medium score of {_G1_CAP}."
        if g1_families
        else "No direct credential-theft or upfront-payment demands detected."
    )
    g2_exp = (
        f"Supporting tactic signal(s) detected ({', '.join(s.family for s in g2_signals)})."
        if g2_signals
        else "No supporting behavioral tactic signals detected."
    )
    if ml_result.status == "unavailable":
        g3_exp = "ML models unavailable; contributed 0 points."
    elif ml_result.status == "skipped_empty":
        g3_exp = "ML scoring skipped for empty/non-analyzable text; contributed 0 points."
    elif ml_result.status == "partial":
        g3_exp = "Partial ML result (single model available); mapped via hand-chosen heuristic band."
    elif ml_result.model_agreement == "both_clear":
        g3_exp = (
            "Both ML models remained below default suspicious thresholds "
            "(heuristic band contribution only; not strong evidence)."
        )
    elif ml_result.model_agreement == "split_opinion":
        g3_exp = (
            "Correlated ML models disagreed (one above threshold, one below); "
            "mean hand-chosen heuristic band applied."
        )
    elif ml_result.model_agreement == "both_flagged":
        g3_exp = (
            "Both correlated ML models exceeded default suspicious thresholds; "
            "mean hand-chosen heuristic band applied (not independent confirmation)."
        )
    else:
        g3_exp = "ML heuristic band contribution applied."

    if unknown_pattern_check.status == "insufficient_text" and g3_score > 0:
        g3_exp += " Available text is insufficient for a reliable ML assessment."

    g4_exp = (
        f"Offline URL structural indicator(s) present ({', '.join(distinct_url_flags)}); "
        "do not prove URLs are malicious."
        if distinct_url_flags
        else "No offline URL structural warning indicators detected."
    )
    if company_findings.verification_status == "mismatched":
        g5_exp = (
            "Corporate domain conflicts with operator-configured trusted reference domain(s)."
            if reference_source_trusted
            else "Unverified lexical domain mismatch (no trusted operator reference registry)."
        )
    elif company_findings.verification_status == "free_email_for_company":
        g5_exp = "Free email provider used; contributes 0 risk points (not proof of fraud)."
    elif company_findings.verification_status == "verified_domain_match":
        g5_exp = "Matched operator-configured trusted reference domain(s); contributes 0 risk points."
    elif company_findings.verification_status == "plausible_domain_match":
        g5_exp = "Lexically plausible domain (not independently verified); contributes 0 risk points."
    else:
        g5_exp = "Insufficient or unprovided company/domain information; contributes 0 risk points."

    score_breakdown = ScoreBreakdown(
        groups=(
            ScoreGroupBreakdown("G1", "Direct behavioral signals", g1_score, _G1_CAP, g1_exp),
            ScoreGroupBreakdown("G2", "Supporting behavioral tactics", g2_score, _G2_CAP, g2_exp),
            ScoreGroupBreakdown("G3", "ML text patterns", g3_score, _G3_CAP, g3_exp),
            ScoreGroupBreakdown("G4", "URL structural indicators", g4_raw, _G4_CAP, g4_exp),
            ScoreGroupBreakdown("G5", "Company/domain consistency", g5_raw, _G5_TRUSTED_MISMATCH_POINTS, g5_exp),
            ScoreGroupBreakdown(
                "G6",
                "Out-of-distribution / uncertainty",
                0,
                0,
                f"Familiarity status '{unknown_pattern_check.status}' reflects uncertainty only and always contributes 0 risk points.",
            ),
        ),
        raw_group_sum=raw_group_sum,
        domain_overlap_adjustment=domain_overlap_adjustment,
        raw_total_after_overlap=raw_total_after_overlap,
        policy_adjustment=policy_adjustment,
        policy_adjustment_reason=policy_adjustment_reason,
        final_score=risk_score,
        note=DEFAULT_SCORE_BREAKDOWN_NOTE,
    )

    # --- Build explanation, protective actions, and uncertainty notes ---
    explanation_parts: list[str] = [
        f"Heuristic assessment: {risk_level} risk (score {risk_score}/100; not a calibrated fraud probability)."
    ]
    actions: list[str] = []
    uncertainty_notes: list[str] = [
        "Risk score is a hand-chosen heuristic indicator (0-100), not a calibrated fraud probability."
    ]

    if g1_families:
        explanation_parts.append(
            f"Direct behavioral evidence detected ({', '.join(g1_families)})."
        )
        if "credential_theft" in best_by_family:
            actions.append(
                "Do not share OTPs, passwords, PINs, CVVs, or banking credentials in response to this offer."
            )
        if "upfront_payment" in best_by_family:
            actions.append(
                "Do not pay registration, training, security, verification, or equipment fees before employment."
            )
        if dual_direct:
            if dual_direct_floor_applied:
                explanation_parts.append(
                    "Both direct abuse families were detected together, meeting the High-risk policy floor (60)."
                )
            else:
                bucket_note = (
                    f" Additional non-G1 corroborating evidence: {', '.join(sorted(qualifying_buckets))}."
                    if qualifying_buckets
                    else ""
                )
                explanation_parts.append(
                    f"Both direct abuse families were detected together (score {risk_score}/100, High risk).{bucket_note}"
                )
        elif risk_level == "High":
            explanation_parts.append(
                "Corroborated by at least two provenance-distinct non-G1 evidence buckets "
                f"({', '.join(sorted(qualifying_buckets))})."
            )
        elif capped_for_corroboration:
            explanation_parts.append(
                "Score capped at 59 (Medium) because High risk with a single direct rule "
                "requires at least two provenance-distinct non-G1 corroborating buckets "
                "(ML text patterns and unverified lexical mismatches do not qualify)."
            )
    elif g2_signals:
        explanation_parts.append(
            "Supporting behavioral tactic cues detected ("
            + ", ".join(s.family for s in g2_signals)
            + ") without direct credential or payment demands."
        )

    is_insufficient_text = unknown_pattern_check.status == "insufficient_text"
    if g3_score > 0:
        if is_insufficient_text:
            explanation_parts.append(
                f"Available text is insufficient for a reliable ML assessment "
                f"(ML heuristic band contributed {g3_score} point(s); do not treat as strong evidence)."
            )
            uncertainty_notes.append(
                "Short/insufficient text limits ML reliability; ML scores should not be treated as strong evidence."
            )
        elif not g1_families and not g2_signals and g4_g5_effective == 0:
            if ml_result.status == "partial":
                explanation_parts.append(
                    f"Partial/degraded ML check (single model available) contributed {g3_score} heuristic "
                    "point(s), with no explicit behavioral demands detected; ML alone cannot exceed Low risk."
                )
            elif ml_result.model_agreement == "both_clear":
                explanation_parts.append(
                    f"Both ML models remained below their suspicious thresholds "
                    f"(low-band heuristic score contributed {g3_score} point(s)); "
                    "no explicit behavioral demands were detected."
                )
            elif ml_result.model_agreement == "split_opinion":
                explanation_parts.append(
                    f"The two correlated ML models disagreed (one above threshold, one below; "
                    f"{g3_score} heuristic point(s)), and no explicit behavioral demands were detected; "
                    "ML alone cannot exceed Low risk."
                )
            else:
                explanation_parts.append(
                    "Both correlated ML models exceeded their suspicious thresholds, though no "
                    "explicit behavioral demands were detected; ML alone cannot exceed Low risk."
                )
        uncertainty_notes.append(
            "ML scores come from correlated word-only TF-IDF baseline models "
            "(class-weighted LR probability and raw LinearSVC margin) and are not "
            "calibrated real-world fraud probabilities."
        )
    elif ml_result.status == "ok" and ml_result.model_agreement == "both_clear" and not g1_families and not g2_signals and g4_g5_effective == 0:
        explanation_parts.append(
            "Both ML models remained below their suspicious thresholds (0 ML heuristic points)."
        )

    if ordered_secondary_signals:
        uncertainty_notes.append(
            "Additional matched rules within already-flagged families are listed for transparency "
            "and do not add extra risk points or count as independent corroboration."
        )

    if distinct_url_flags:
        explanation_parts.append(
            f"Offline URL structural warning indicator(s) present ({', '.join(distinct_url_flags)}); "
            "structural indicators do not prove a URL is malicious."
        )
        actions.append(
            "Avoid entering personal or login details through unverified links; navigate directly to the employer's official site."
        )

    if company_findings.verification_status == "mismatched":
        if reference_source_trusted:
            explanation_parts.append(
                "Observed corporate domain(s) conflict with the operator-configured trusted reference domain(s)."
            )
        else:
            explanation_parts.append(
                "Observed corporate domain(s) showed an unverified mismatch (no operator-trusted reference registry confirmed the association)."
            )
            uncertainty_notes.append(
                "Company mismatch was not checked against an operator-trusted reference registry "
                "(scored as unverified mismatch: 7 points; excluded from High-risk corroboration)."
            )
        actions.append(
            "Independently verify the recruiter and role through the company's official website or HR directory."
        )
    elif company_findings.verification_status == "free_email_for_company":
        uncertainty_notes.append(
            "Free email provider domain contributed 0 risk points; free webmail alone is not proof of fraud."
        )
        actions.append(
            "Verify the sender's identity independently because free email providers cannot establish corporate ownership."
        )

    if has_domain_overlap:
        shown_domains = ", ".join(overlapping_domains[:5])
        suffix = "…" if len(overlapping_domains) > 5 else ""
        note = (
            f"URL structural warnings and company mismatch share domain(s) ({shown_domains}{suffix}); "
            f"combined domain evidence capped at {_SHARED_DOMAIN_CAP} points and counted as one bucket."
        )
        explanation_parts.append(note)
        uncertainty_notes.append(note)

    # Surface conflicts explicitly without canceling direct harm.
    if g1_families and (
        company_findings.verification_status == "verified_domain_match"
        or (ml_result.status in {"ok", "partial"} and not ml_any_flagged)
    ):
        conflict_reasons: list[str] = []
        if ml_result.status in {"ok", "partial"} and not ml_any_flagged:
            conflict_reasons.append("ML text patterns did not flag the message")
        if company_findings.verification_status == "verified_domain_match":
            conflict_reasons.append("domain matched operator-configured trusted references")
        explanation_parts.append(
            "Conflict noted: " + " and ".join(conflict_reasons)
            + ", but direct behavioral evidence is never reduced (impersonated or compromised accounts remain possible)."
        )

    # OOD / short-text uncertainty-only handling (always 0 risk points).
    if unknown_pattern_check.status == "insufficient_text":
        uncertainty_notes.append(
            "Insufficient text to assess distribution familiarity reliably (contributes 0 risk points)."
        )
    elif unknown_pattern_check.status == "borderline_unfamiliar":
        uncertainty_notes.append(
            "Message appears partially unfamiliar relative to training data (contributes 0 risk points; uncertainty only)."
        )
    elif unknown_pattern_check.status == "out_of_distribution":
        uncertainty_notes.append(
            "Message is highly unfamiliar / out-of-distribution relative to English-dominant training data "
            "(contributes 0 risk points; uncertainty only, not evidence of fraud)."
        )

    # Component availability and incomplete-analysis warnings.
    incomplete_list = list(_dedupe_preserve_order(incomplete_components))
    if ml_result.status == "unavailable":
        incomplete_list.append("ml_predictor (unavailable)")
    elif ml_result.status == "partial":
        incomplete_list.append("ml_predictor (partial: single model)")
    elif ml_result.status == "skipped_empty":
        uncertainty_notes.append("ML scoring was skipped because no analyzable text remained.")

    if incomplete_list:
        joined = ", ".join(_dedupe_preserve_order(incomplete_list))
        explanation_parts.append(
            f"Incomplete analysis: {joined}. Missing or failed checks are never treated as evidence the offer is genuine."
        )
        uncertainty_notes.append(
            f"Incomplete automated analysis ({joined}); treat this result conservatively."
        )

    if risk_level == "Low":
        if risk_score == 0 and (
            incomplete_list or unknown_pattern_check.status == "insufficient_text"
        ):
            explanation_parts.append(
                "A score of 0 reflects limited or incomplete evidence, NOT proof that the offer is genuine."
            )
        elif not g1_families and not g2_signals and g3_score == 0 and g4_g5_effective == 0:
            explanation_parts.append(
                "No strong behavioral risk indicators were detected; Low risk does not guarantee the offer is genuine."
            )
        actions.append(
            "Verify the job listing directly on the employer's official careers page before sharing sensitive details."
        )
    elif risk_level == "Medium":
        actions.append(
            "Pause and verify the company, recruiter, and job posting through official channels before proceeding."
        )
    else:
        actions.append(
            "Do not send money or sensitive credentials; report or verify the offer through official employer channels."
        )

    if extra_uncertainty_notes:
        uncertainty_notes.extend(extra_uncertainty_notes)

    return RiskAssessmentResult(
        risk_level=risk_level,
        risk_score=risk_score,
        ml_result=ml_result,
        detected_signals=ordered_signals,
        additional_detected_signals=ordered_secondary_signals,
        score_breakdown=score_breakdown,
        url_findings=url_findings,
        company_findings=company_findings,
        unknown_pattern_check=unknown_pattern_check,
        explanation=" ".join(explanation_parts),
        recommended_user_actions=_dedupe_preserve_order(actions),
        uncertainty_notes=_dedupe_preserve_order(uncertainty_notes),
        risk_score_note=DEFAULT_RISK_SCORE_NOTE,
    )

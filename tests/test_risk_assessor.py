"""
Unit tests for Phase 7.6 deterministic heuristic risk assessor.
"""

import ast
import json
from pathlib import Path
import unittest

from src.inference.risk_assessor import assess_risk
from src.inference.schemas import (
    CompanyFinding,
    DetectedSignal,
    DomainProvenanceItem,
    LinearSVCScore,
    LogRegScore,
    MLResult,
    UnknownPatternResult,
    URLFinding,
    URLFindingItem,
)


def _ml(lr_band: float | None = 0.0, svc_band: float | None = 0.0, status: str = "ok") -> MLResult:
    if status in {"unavailable", "skipped_empty"}:
        return MLResult(status=status, notes=("test",))  # type: ignore[arg-type]
    lr = (
        LogRegScore(
            probability_suspicious=0.8 if lr_band >= 0.8 else 0.2,
            flagged=lr_band >= 0.8,
            heuristic_contribution=lr_band,
        )
        if lr_band is not None
        else None
    )
    svc = (
        LinearSVCScore(
            decision_margin=1.2 if svc_band >= 0.8 else -1.0,
            flagged=svc_band >= 0.8,
            heuristic_contribution=svc_band,
        )
        if svc_band is not None
        else None
    )
    if status == "partial":
        return MLResult(status="partial", logreg_balanced=lr, linear_svc_balanced=svc)
    agreement = (
        "both_flagged"
        if (lr and svc and lr.flagged and svc.flagged)
        else "both_clear"
        if (lr and svc and not lr.flagged and not svc.flagged)
        else "split_opinion"
    )
    return MLResult(
        status="ok",
        logreg_balanced=lr,
        linear_svc_balanced=svc,
        model_agreement=agreement,
    )


def _clean_url() -> URLFinding:
    return URLFinding(
        urls_found_count=1,
        overall_status="no_suspicious_indicators",
        items=(URLFindingItem(domain="careers.acme.com", scheme="https", status="no_suspicious_indicators"),),
    )


def _url_with_flags(domain: str, flags: tuple[str, ...]) -> URLFinding:
    return URLFinding(
        urls_found_count=1,
        overall_status="heuristic_warning",
        items=(
            URLFindingItem(
                domain=domain,
                scheme="https",
                status="heuristic_warning",
                flags=flags,
            ),
        ),
    )


def _company(status: str = "verified_domain_match", domains: tuple[str, ...] = ("acme.com",)) -> CompanyFinding:
    if status == "unknown":
        return CompanyFinding(verification_status="unknown", explanation="Unknown.")
    return CompanyFinding(
        claimed_company="Acme Corp",
        verification_status=status,  # type: ignore[arg-type]
        checked_domains=domains,
        explanation="Test company finding.",
    )


def _ood(status: str = "in_distribution") -> UnknownPatternResult:
    return UnknownPatternResult(
        status=status,  # type: ignore[arg-type]
        raw_word_count=50 if status != "insufficient_text" else 3,
        in_vocab_features=40 if status == "in_distribution" else 0,
        tfidf_oov_rate=0.1 if status == "in_distribution" else 1.0,
        non_latin_ratio=0.0,
    )


def _sig(family: str, rule_id: str, severity: str) -> DetectedSignal:
    return DetectedSignal(
        family=family,  # type: ignore[arg-type]
        rule_id=rule_id,
        severity=severity,  # type: ignore[arg-type]
        reason=f"Test {family} signal.",
    )


def _assert_level_matches_score(tc: unittest.TestCase, score: int, level: str) -> None:
    if score <= 29:
        tc.assertEqual(level, "Low", f"score={score}")
    elif score <= 59:
        tc.assertEqual(level, "Medium", f"score={score}")
    else:
        tc.assertEqual(level, "High", f"score={score}")


class TestRiskAssessorScoringAndBoundaries(unittest.TestCase):
    def test_clean_offer_scores_zero_low_with_non_genuine_caveat(self) -> None:
        res = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("verified_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=True,
        )
        self.assertEqual(res.risk_score, 0)
        self.assertEqual(res.risk_level, "Low")
        self.assertIn("not guarantee the offer is genuine", res.explanation.lower())
        _assert_level_matches_score(self, res.risk_score, res.risk_level)

    def test_single_direct_signal_floors_at_45_medium_with_conflict_and_advice(self) -> None:
        for fam, rid in (
            ("credential_theft", "cred_otp_request"),
            ("upfront_payment", "pay_pre_employment_fee"),
        ):
            res = assess_risk(
                ml_result=_ml(0.0, 0.0),
                detected_signals=(_sig(fam, rid, "critical"),),
                url_findings=_clean_url(),
                company_findings=_company("verified_domain_match"),
                unknown_pattern_check=_ood("in_distribution"),
                reference_source_trusted=True,
            )
            self.assertEqual(res.risk_score, 45, fam)
            self.assertEqual(res.risk_level, "Medium", fam)
            self.assertIn("conflict noted", res.explanation.lower(), fam)
            self.assertTrue(len(res.recommended_user_actions) >= 2, fam)
            _assert_level_matches_score(self, res.risk_score, res.risk_level)

    def test_dual_direct_families_qualify_for_high_60(self) -> None:
        res = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(
                _sig("credential_theft", "cred_otp_request", "critical"),
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
            ),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("insufficient_text"),
        )
        self.assertEqual(res.risk_score, 60)
        self.assertEqual(res.risk_level, "High")
        _assert_level_matches_score(self, res.risk_score, res.risk_level)

    def test_provenance_corroboration_excludes_g2_plus_g3_and_g3_plus_g4(self) -> None:
        # G1=45 + G2=5 + G3=16 (raw=66) -> ONLY message_text_tactics qualifies -> capped at 59 Medium
        res_g2_g3 = assess_risk(
            ml_result=_ml(0.80, 0.80),
            detected_signals=(
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
                _sig("pressure_tactics", "pressure_urgent_action_deadline", "medium"),
            ),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_g2_g3.risk_score, 59)
        self.assertEqual(res_g2_g3.risk_level, "Medium")
        self.assertIn("capped at 59", res_g2_g3.explanation.lower())

        # G1=45 + G3=16 + G4=5 (raw=66) -> ONLY url_structure qualifies -> capped at 59 Medium
        res_g3_g4 = assess_risk(
            ml_result=_ml(0.80, 0.80),
            detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
            url_findings=_url_with_flags("evil.example", ("userinfo_in_url",)),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_g3_g4.risk_score, 59)
        self.assertEqual(res_g3_g4.risk_level, "Medium")
        self.assertIn("capped at 59", res_g3_g4.explanation.lower())

        # G1=45 + G2=15 alone (raw=60) -> capped at 59 Medium
        res_g2_max = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(
                _sig("credential_theft", "cred_otp_request", "critical"),
                _sig("unrealistic_offer", "offer_guaranteed_selection", "high"),
                _sig("pressure_tactics", "pressure_urgent_action_deadline", "medium"),
                _sig("off_platform_contact", "contact_move_off_platform", "medium"),
            ),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_g2_max.risk_score, 59)
        self.assertEqual(res_g2_max.risk_level, "Medium")

        # G1=45 + G3=20 alone (raw=65) -> capped at 59 Medium
        res_g3_max = assess_risk(
            ml_result=_ml(1.0, 1.0),
            detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_g3_max.risk_score, 59)
        self.assertEqual(res_g3_max.risk_level, "Medium")

    def test_domain_overlap_exact_subdomain_distinct_and_lookalikes(self) -> None:
        # 1. Exact domain overlap: evil.example vs evil.example -> shared_domain capped at 12
        res_exact = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
            url_findings=_url_with_flags(
                "evil.example",
                ("userinfo_in_url", "sensitive_query_params", "unusual_port"),
            ),
            company_findings=_company("mismatched", ("evil.example",)),
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=True,
        )
        self.assertEqual(res_exact.risk_score, 57)  # 45 + min(12, 10 + 10)
        self.assertEqual(res_exact.risk_level, "Medium")
        self.assertIn("capped at 12", res_exact.explanation.lower())

        # 2. Dot-bounded subdomain overlap (both directions) -> shared_domain capped at 12
        for url_dom, comp_dom in (
            ("jobs.evil.example", "evil.example"),
            ("evil.example", "hr.evil.example"),
        ):
            res_sub = assess_risk(
                ml_result=_ml(0.0, 0.0),
                detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
                url_findings=_url_with_flags(
                    url_dom,
                    ("userinfo_in_url", "sensitive_query_params", "unusual_port"),
                ),
                company_findings=_company("mismatched", (comp_dom,)),
                unknown_pattern_check=_ood("in_distribution"),
                reference_source_trusted=True,
            )
            self.assertEqual(res_sub.risk_score, 57, (url_dom, comp_dom))
            self.assertEqual(res_sub.risk_level, "Medium", (url_dom, comp_dom))

        # 3. Non-dot-bounded lookalikes & distinct domains do NOT overlap
        for url_dom, comp_dom in (
            ("not-evil.example", "evil.example"),
            ("myevil.example", "evil.example"),
            ("evil.example.attacker.org", "evil.example"),
            ("evil-login.example", "other-sender.example"),
        ):
            res_dist = assess_risk(
                ml_result=_ml(0.0, 0.0),
                detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
                url_findings=_url_with_flags(url_dom, ("userinfo_in_url",)),  # G4=5
                company_findings=_company("mismatched", (comp_dom,)),  # G5=10 trusted
                unknown_pattern_check=_ood("in_distribution"),
                reference_source_trusted=True,
            )
            self.assertEqual(res_dist.risk_score, 60, (url_dom, comp_dom))
            self.assertEqual(res_dist.risk_level, "High", (url_dom, comp_dom))
            self.assertIn("url_structure", res_dist.explanation)
            self.assertIn("trusted_company_mismatch", res_dist.explanation)

        # 4. Untrusted reference mismatch (G5=7) does NOT qualify for corroboration bucket
        res_untrusted = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(_sig("upfront_payment", "pay_pre_employment_fee", "critical"),),
            url_findings=_url_with_flags("evil-login.example", ("userinfo_in_url",)),  # G4=5
            company_findings=_company("mismatched", ("other-sender.example",)),  # G5=7 untrusted
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=False,
        )
        self.assertEqual(res_untrusted.risk_score, 57)  # 45 + 5 + 7
        self.assertEqual(res_untrusted.risk_level, "Medium")
        self.assertIn("unverified mismatch", res_untrusted.explanation.lower())

    def test_ml_only_capped_at_20_low_and_partial_ml_handled(self) -> None:
        res_both = assess_risk(
            ml_result=_ml(1.0, 1.0),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("verified_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=True,
        )
        self.assertEqual(res_both.risk_score, 20)
        self.assertEqual(res_both.risk_level, "Low")
        self.assertEqual(res_both.ml_result.logreg_balanced.score_type, "predict_proba")  # type: ignore[union-attr]
        self.assertEqual(res_both.ml_result.linear_svc_balanced.score_type, "decision_function")  # type: ignore[union-attr]

        res_partial = assess_risk(
            ml_result=_ml(1.0, None, status="partial"),
            detected_signals=(),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_partial.risk_score, 20)
        self.assertEqual(res_partial.risk_level, "Low")
        self.assertIn("incomplete analysis", res_partial.explanation.lower())

    def test_free_email_ood_short_and_weak_signals_never_reach_high(self) -> None:
        # Free email = 0 pts
        res_free = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("free_email_for_company", ("gmail.com",)),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_free.risk_score, 0)
        self.assertEqual(res_free.risk_level, "Low")
        self.assertIn("not proof of fraud", " ".join(res_free.uncertainty_notes).lower())

        # OOD / insufficient_text = 0 pts
        for status in ("borderline_unfamiliar", "out_of_distribution", "insufficient_text"):
            res_ood = assess_risk(
                ml_result=_ml(0.0, 0.0),
                detected_signals=(),
                url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                company_findings=_company("unknown"),
                unknown_pattern_check=_ood(status),
            )
            self.assertEqual(res_ood.risk_score, 0, status)
            self.assertEqual(res_ood.risk_level, "Low", status)

        # Max non-G1 signals (G2=15 + G3=20 + G4=10 + G5=10 distinct = 55) stays Medium, NEVER High
        res_max_non_g1 = assess_risk(
            ml_result=_ml(1.0, 1.0),
            detected_signals=(
                _sig("unrealistic_offer", "offer_guaranteed_selection", "high"),
                _sig("pressure_tactics", "pressure_urgent_action_deadline", "medium"),
                _sig("off_platform_contact", "contact_move_off_platform", "medium"),
            ),
            url_findings=_url_with_flags(
                "evil-link.example",
                ("userinfo_in_url", "sensitive_query_params", "unusual_port"),
            ),
            company_findings=_company("mismatched", ("other-sender.example",)),
            unknown_pattern_check=_ood("out_of_distribution"),
            reference_source_trusted=True,
        )
        self.assertEqual(res_max_non_g1.risk_score, 55)
        self.assertEqual(res_max_non_g1.risk_level, "Medium")
        _assert_level_matches_score(self, res_max_non_g1.risk_score, res_max_non_g1.risk_level)

        # Repeated identical URLs do NOT multiply G4 beyond distinct flag weight
        repeated_http = URLFinding(
            urls_found_count=5,
            overall_status="heuristic_warning",
            items=tuple(
                URLFindingItem(
                    domain=f"site{i}.example",
                    scheme="http",
                    status="heuristic_warning",
                    flags=("insecure_http",),
                )
                for i in range(5)
            ),
        )
        res_rep = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=repeated_http,
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res_rep.risk_score, 2)
        self.assertEqual(res_rep.risk_level, "Low")

    def test_g1_plus_g2_plus_g4_plus_g3_reaches_high_at_60(self) -> None:
        # G1=45 + G2=5 + G4=5 + G3=5 = 60 with 2 distinct buckets {message_text_tactics, url_structure}
        res = assess_risk(
            ml_result=_ml(0.25, 0.25),
            detected_signals=(
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
                _sig("pressure_tactics", "pressure_urgent_action_deadline", "medium"),
            ),
            url_findings=_url_with_flags("evil.example", ("userinfo_in_url",)),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res.risk_score, 60)
        self.assertEqual(res.risk_level, "High")

    def test_determinism_incomplete_analysis_redaction_and_no_network_imports(self) -> None:
        res1 = assess_risk(
            ml_result=_ml(status="unavailable"),
            detected_signals=(),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("borderline_unfamiliar"),
            incomplete_components=("url_analyzer (RuntimeError)",),
        )
        res2 = assess_risk(
            ml_result=_ml(status="unavailable"),
            detected_signals=(),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("borderline_unfamiliar"),
            incomplete_components=("url_analyzer (RuntimeError)",),
        )
        self.assertEqual(res1, res2)
        self.assertEqual(res1.risk_score, 0)
        self.assertEqual(res1.risk_level, "Low")
        self.assertIn("incomplete analysis", res1.explanation.lower())
        self.assertIn("not proof that the offer is genuine", res1.explanation.lower())
        self.assertTrue(json.dumps(res1.to_dict()))

        src = Path("src/inference/risk_assessor.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {"socket", "urllib.request", "http", "requests", "httpx", "ssl"}
        imported = {
            a.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for a in node.names
        } | {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        }
        self.assertEqual(imported & forbidden, set())

    def test_shortener_non_malicious_wording_and_secret_redaction_defense(self) -> None:
        shortener_url = URLFinding(
            urls_found_count=1,
            overall_status="heuristic_warning",
            items=(
                URLFindingItem(
                    domain="bit.ly",
                    scheme="https",
                    status="heuristic_warning",
                    flags=("url_shortener",),
                    note=(
                        "Offline structural inspection only; no live reputation lookup performed. "
                        "Structural warning indicators do not prove a URL is malicious."
                    ),
                ),
            ),
        )
        res = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=shortener_url,
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(res.risk_score, 2)
        self.assertEqual(res.risk_level, "Low")
        low_exp = res.explanation.lower()
        self.assertIn("do not prove a url is malicious", low_exp)
        without_disclaimer = low_exp.replace("do not prove a url is malicious", "")
        self.assertNotIn("is malicious", without_disclaimer)
        self.assertNotIn("confirmed malicious", without_disclaimer)
        self.assertNotIn("known malicious", without_disclaimer)

        # Defense-in-depth redaction across explanation, signals, and extra notes
        leaky_sig = DetectedSignal(
            family="credential_theft",
            rule_id="cred_otp_request",
            severity="critical",
            reason="Demands password=AssessorSecret99 and OTP 654321",
            redacted_evidence="Send card 4111-2222-3333-4444 and OTP 654321",
        )
        res_redacted = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(leaky_sig,),
            url_findings=shortener_url,
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
            extra_uncertainty_notes=("password=ExtraNoteSecret88 card 3056-930902-5904",),
        )
        payload = json.dumps(res_redacted.to_dict())
        for secret in (
            "AssessorSecret99",
            "ExtraNoteSecret88",
            "654321",
            "4111-2222-3333-4444",
            "3056-930902-5904",
        ):
            self.assertNotIn(secret, payload)

    def test_50_distinct_flagged_urls_stay_capped_and_deterministic(self) -> None:
        many_urls = URLFinding(
            urls_found_count=50,
            overall_status="heuristic_warning",
            items=tuple(
                URLFindingItem(
                    domain=f"sub{i}.example.org",
                    scheme="http",
                    status="heuristic_warning",
                    flags=("insecure_http", "url_shortener"),
                )
                for i in range(50)
            ),
        )
        r1 = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=many_urls,
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        r2 = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=many_urls,
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(r1, r2)
        # Only 2 distinct flags (insecure_http: 2 + url_shortener: 2 = 4), never multiplied by 50
        self.assertEqual(r1.risk_score, 4)
        self.assertEqual(r1.risk_level, "Low")

    def test_score_breakdown_reconciles_across_overlap_floors_and_caps(self) -> None:
        # 1. Normal additive case
        r_norm = assess_risk(
            ml_result=_ml(0.25, 0.25),  # G3=5
            detected_signals=(_sig("pressure_tactics", "p1", "medium"),),  # G2=5
            url_findings=_url_with_flags("bad.example", ("url_shortener",)),  # G4=2
            company_findings=_company("mismatched", ("other.example",)),  # G5=7 (unverified)
            unknown_pattern_check=_ood("in_distribution"),
        )
        sb = r_norm.score_breakdown
        self.assertIsNotNone(sb)
        assert sb is not None
        self.assertEqual([g.group_id for g in sb.groups], ["G1", "G2", "G3", "G4", "G5", "G6"])
        self.assertEqual([g.cap for g in sb.groups], [45, 15, 20, 10, 10, 0])
        self.assertEqual([g.points for g in sb.groups], [0, 5, 5, 2, 7, 0])
        self.assertEqual(sb.domain_overlap_adjustment, 0)
        self.assertEqual(sb.policy_adjustment, 0)
        self.assertEqual(sb.final_score, r_norm.risk_score)
        self.assertIn("not a calibrated fraud probability", sb.note.lower())

        # 2. Shared domain overlap adjustment (G4=5 + G5=10 -> capped at 12, adj=-3)
        r_overlap = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=_url_with_flags("evil.example", ("userinfo_in_url",)),
            company_findings=_company("mismatched", ("evil.example",)),
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=True,
        )
        assert r_overlap.score_breakdown is not None
        self.assertEqual(r_overlap.score_breakdown.raw_group_sum, 15)
        self.assertEqual(r_overlap.score_breakdown.domain_overlap_adjustment, -3)
        self.assertEqual(r_overlap.score_breakdown.raw_total_after_overlap, 12)
        self.assertEqual(r_overlap.score_breakdown.policy_adjustment, 0)
        self.assertEqual(r_overlap.score_breakdown.final_score, 12)

        # 3. Dual-direct floor adjustment (+15 to reach 60 High)
        r_dual = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(
                _sig("credential_theft", "cred_otp_request", "critical"),
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
            ),
            url_findings=_clean_url(),
            company_findings=_company("verified_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        assert r_dual.score_breakdown is not None
        self.assertEqual(r_dual.score_breakdown.raw_group_sum, 45)
        self.assertEqual(r_dual.score_breakdown.policy_adjustment, 15)
        self.assertEqual(r_dual.score_breakdown.final_score, 60)
        self.assertIsNotNone(r_dual.score_breakdown.policy_adjustment_reason)

        # 4. Single-direct corroboration cap (45 + 20 = 65 -> capped at 59, adj=-6)
        r_cap = assess_risk(
            ml_result=_ml(1.0, 1.0),
            detected_signals=(_sig("credential_theft", "cred_otp_request", "critical"),),
            url_findings=_clean_url(),
            company_findings=_company("verified_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        assert r_cap.score_breakdown is not None
        self.assertEqual(r_cap.score_breakdown.raw_group_sum, 65)
        self.assertEqual(r_cap.score_breakdown.policy_adjustment, -6)
        self.assertEqual(r_cap.score_breakdown.final_score, 59)

    def test_secondary_signals_do_not_increase_score_or_corroboration(self) -> None:
        r = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(_sig("credential_theft", "cred_otp_request", "critical"),),
            additional_detected_signals=(
                _sig("credential_theft", "cred_password_pin_request", "critical"),
                _sig("credential_theft", "cred_otp_request", "critical"),  # duplicate of primary ignored
            ),
            url_findings=_clean_url(),
            company_findings=_company("verified_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        # Still single direct family (45 Medium), NOT dual-direct (60 High)
        self.assertEqual(r.risk_score, 45)
        self.assertEqual(r.risk_level, "Medium")
        self.assertEqual([s.rule_id for s in r.detected_signals], ["cred_otp_request"])
        self.assertEqual([s.rule_id for s in r.additional_detected_signals], ["cred_password_pin_request"])
        self.assertIn("do not add extra risk points", " ".join(r.uncertainty_notes).lower())

    def test_both_clear_ml_and_short_text_explanations(self) -> None:
        # Low-band both_clear (LR=0.25, SVC=0.25 -> G3=5) must NOT claim suspicious similarity
        r_clear = assess_risk(
            ml_result=_ml(0.25, 0.25),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("plausible_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        exp_low = r_clear.explanation.lower()
        self.assertIn("below their suspicious thresholds", exp_low)
        self.assertNotIn("similarity to suspicious training examples", exp_low)

        # Split opinion reflects disagreement
        r_split = assess_risk(
            ml_result=_ml(0.8, 0.0),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("plausible_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertIn("disagreed", r_split.explanation.lower())

        # Partial / degraded ML
        r_partial = assess_risk(
            ml_result=_ml(0.8, None, status="partial"),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("plausible_domain_match"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertIn("partial/degraded", r_partial.explanation.lower())

        # Short/insufficient text with ML score adds uncertainty caveat without adding points
        r_short = assess_risk(
            ml_result=_ml(0.8, 0.0),
            detected_signals=(),
            url_findings=_clean_url(),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("insufficient_text"),
        )
        self.assertEqual(r_short.risk_score, 8)  # G3=round(0.4*20)=8; OOD adds 0
        self.assertIn("insufficient for a reliable ml assessment", r_short.explanation.lower())
        self.assertIn("do not treat as strong evidence", r_short.explanation.lower())
        assert r_short.score_breakdown is not None
        self.assertEqual(r_short.score_breakdown.groups[5].points, 0)

    def test_dual_direct_without_floor_explanation_matches_actual_buckets(self) -> None:
        # G1=45 (dual direct) + G2=8 (1 qualifying bucket) + G3=13 + G4=2 + G5=7 = 75 High (no floor)
        r_dual = assess_risk(
            ml_result=_ml(0.8, 0.5),
            detected_signals=(
                _sig("credential_theft", "cred_otp_request", "critical"),
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
                _sig("unrealistic_offer", "offer_guaranteed_selection", "high"),
            ),
            url_findings=_url_with_flags("pay-confirm.example", ("insecure_http",)),
            company_findings=_company("mismatched", ("pay-confirm.example",)),
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=False,
        )
        self.assertEqual(r_dual.risk_level, "High")
        self.assertEqual(r_dual.risk_score, 75)
        exp = r_dual.explanation
        self.assertIn("Both direct abuse families were detected together", exp)
        self.assertNotIn("at least two provenance-distinct non-G1 evidence buckets", exp)
        self.assertIn("message_text_tactics", exp)
        assert r_dual.score_breakdown is not None
        self.assertEqual(r_dual.score_breakdown.final_score, 75)
        self.assertEqual(r_dual.score_breakdown.policy_adjustment, 0)

        # Dual direct with 0 qualifying buckets and raw_total >= 60 via ML only (45 + 16 = 61)
        r_dual_ml_only = assess_risk(
            ml_result=_ml(0.8, 0.8),
            detected_signals=(
                _sig("credential_theft", "cred_otp_request", "critical"),
                _sig("upfront_payment", "pay_pre_employment_fee", "critical"),
            ),
            url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
            company_findings=_company("unknown"),
            unknown_pattern_check=_ood("in_distribution"),
        )
        self.assertEqual(r_dual_ml_only.risk_level, "High")
        self.assertEqual(r_dual_ml_only.risk_score, 61)
        self.assertIn("Both direct abuse families were detected together", r_dual_ml_only.explanation)
        self.assertNotIn("at least two provenance-distinct", r_dual_ml_only.explanation)
        self.assertNotIn("Additional non-G1 corroborating evidence", r_dual_ml_only.explanation)

    def test_m2_overlap_uses_domain_provenance_and_preserves_legacy_empty_provenance(self) -> None:
        # 1. Direct assess_risk() with populated provenance (no mismatched_company_domains arg)
        #    excludes possible_lexical_match and free_email so overlap collapses to 12.
        cf_prov = CompanyFinding(
            claimed_company="Acme Corp",
            verification_status="mismatched",
            checked_domains=("acme.com", "gmail.com", "evil.example"),
            authenticity_status="unverified_lexical_mismatch",
            reference_source_trusted=False,
            domain_provenance=(
                DomainProvenanceItem(
                    domain="acme.com",
                    sources=("sender_email",),
                    category="possible_lexical_match",
                ),
                DomainProvenanceItem(
                    domain="gmail.com",
                    sources=("message_body",),
                    category="free_email",
                ),
                DomainProvenanceItem(
                    domain="evil.example",
                    sources=("application_url",),
                    category="unverified_mismatch",
                ),
            ),
            explanation="Unverified mismatch on evil.example.",
        )
        res_prov = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=_url_with_flags("evil.example", ("insecure_http", "userinfo_in_url")),
            company_findings=cf_prov,
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=False,
        )
        assert res_prov.score_breakdown is not None
        self.assertEqual(res_prov.score_breakdown.groups[3].points, 7)
        self.assertEqual(res_prov.score_breakdown.groups[4].points, 7)
        self.assertEqual(res_prov.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_prov.risk_score, 12)

        # 2. Populated provenance with NO mismatch-category items does NOT classify
        #    every checked domain as a mismatch.
        cf_no_mismatch_cat = CompanyFinding(
            claimed_company="Acme Corp",
            verification_status="mismatched",
            checked_domains=("acme.com", "evil.example"),
            authenticity_status="unverified_lexical_mismatch",
            reference_source_trusted=False,
            domain_provenance=(
                DomainProvenanceItem(
                    domain="acme.com",
                    sources=("sender_email",),
                    category="possible_lexical_match",
                ),
                DomainProvenanceItem(
                    domain="evil.example",
                    sources=("application_url",),
                    category="unassessed",
                ),
            ),
            explanation="Synthetic inconsistent provenance.",
        )
        res_no_mismatch_cat = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=_url_with_flags("evil.example", ("insecure_http", "userinfo_in_url")),
            company_findings=cf_no_mismatch_cat,
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=False,
        )
        assert res_no_mismatch_cat.score_breakdown is not None
        self.assertEqual(res_no_mismatch_cat.score_breakdown.domain_overlap_adjustment, 0)
        self.assertEqual(res_no_mismatch_cat.risk_score, 14)

        # 3. Legacy/synthetic CompanyFinding with empty domain_provenance retains fallback
        cf_legacy = _company("mismatched", ("evil.example",))
        res_legacy = assess_risk(
            ml_result=_ml(0.0, 0.0),
            detected_signals=(),
            url_findings=_url_with_flags("evil.example", ("insecure_http", "userinfo_in_url")),
            company_findings=cf_legacy,
            unknown_pattern_check=_ood("in_distribution"),
            reference_source_trusted=False,
        )
        assert res_legacy.score_breakdown is not None
        self.assertEqual(res_legacy.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_legacy.risk_score, 12)


if __name__ == "__main__":
    unittest.main()

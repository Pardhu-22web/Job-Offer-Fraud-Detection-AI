"""
Unit tests for Phase 7.1 immutable prediction schemas and response contracts.
"""

from dataclasses import FrozenInstanceError
import json
import unittest

from src.inference.schemas import (
    MAX_MESSAGE_CHARS,
    CompanyFinding,
    DetectedSignal,
    LinearSVCScore,
    LogRegScore,
    MLResult,
    PredictionRequest,
    RiskAssessmentResult,
    TermAttribution,
    UnknownPatternResult,
    URLFinding,
    URLFindingItem,
    redact_sensitive_text,
)


def _sample_ml_result() -> MLResult:
    return MLResult(
        status="ok",
        logreg_balanced=LogRegScore(
            probability_suspicious=0.72,
            flagged=True,
            heuristic_contribution=1.0,
        ),
        linear_svc_balanced=LinearSVCScore(
            decision_margin=0.45,
            flagged=True,
            heuristic_contribution=0.8,
        ),
        model_agreement="both_flagged",
        top_terms_filtered=(
            TermAttribution(term="registration fee", contribution=0.32, direction="suspicious"),
        ),
        notes=("Text-only baseline scores.",),
    )


def _sample_result() -> RiskAssessmentResult:
    return RiskAssessmentResult(
        risk_level="High",
        risk_score=82,
        ml_result=_sample_ml_result(),
        detected_signals=(
            DetectedSignal(
                family="upfront_payment",
                rule_id="pay_reg_fee",
                severity="high",
                reason="Requests an upfront registration fee.",
                redacted_evidence="Pay registration fee of $50 today.",
            ),
        ),
        url_findings=URLFinding(
            urls_found_count=1,
            email_domains_found=("gmail.com",),
            overall_status="heuristic_warning",
            items=(
                URLFindingItem(
                    domain="bit.ly",
                    scheme="https",
                    status="heuristic_warning",
                    flags=("url_shortener",),
                ),
            ),
        ),
        company_findings=CompanyFinding(
            claimed_company="Acme Corp",
            verification_status="free_email_for_company",
            checked_domains=("gmail.com",),
            explanation="Message claims Acme Corp but uses a free email provider.",
        ),
        unknown_pattern_check=UnknownPatternResult(
            status="in_distribution",
            raw_word_count=120,
            in_vocab_features=95,
            tfidf_oov_rate=0.28,
            non_latin_ratio=0.0,
        ),
        explanation="Multiple independent risk signals detected.",
        recommended_user_actions=("Do not pay any upfront fee.",),
        uncertainty_notes=("Heuristic score; not a guaranteed fraud determination.",),
    )


class TestHybridSchemasValidAndImmutable(unittest.TestCase):
    def test_valid_construction_and_immutability(self) -> None:
        req = PredictionRequest(
            raw_message="We are hiring a Python developer. Apply via careers page.",
            claimed_company="Acme Corp",
            sender_email="hr@acme.example",
            application_url="https://acme.example/jobs/1",
            reference_domains=("acme.example",),
        )
        with self.assertRaises(FrozenInstanceError):
            req.raw_message = "changed"  # type: ignore[misc]

        res = _sample_result()
        with self.assertRaises(FrozenInstanceError):
            res.risk_score = 10  # type: ignore[misc]

    def test_nested_json_serialization(self) -> None:
        res = _sample_result()
        payload = res.to_dict()
        expected_keys = {
            "risk_level",
            "risk_score",
            "risk_score_note",
            "ml_result",
            "detected_signals",
            "additional_detected_signals",
            "score_breakdown",
            "url_findings",
            "company_findings",
            "unknown_pattern_check",
            "explanation",
            "recommended_user_actions",
            "uncertainty_notes",
        }
        self.assertEqual(set(payload.keys()), expected_keys)
        encoded = json.dumps(payload)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["risk_level"], "High")
        self.assertEqual(decoded["risk_score"], 82)
        self.assertEqual(decoded["ml_result"]["logreg_balanced"]["score_type"], "predict_proba")
        self.assertEqual(decoded["ml_result"]["linear_svc_balanced"]["score_type"], "decision_function")
        self.assertIn("NOT a probability", decoded["ml_result"]["linear_svc_balanced"]["note"])
        self.assertEqual(decoded["url_findings"]["items"][0]["domain"], "bit.ly")
        self.assertEqual(decoded["company_findings"]["verification_status"], "free_email_for_company")
        self.assertEqual(decoded["company_findings"]["reference_source_trusted"], False)
        self.assertIsNone(decoded["company_findings"]["authenticity_status"])
        self.assertEqual(decoded["company_findings"]["domain_provenance"], [])
        self.assertEqual(decoded["additional_detected_signals"], [])
        self.assertIsNone(decoded["score_breakdown"])
        self.assertEqual(decoded["unknown_pattern_check"]["status"], "in_distribution")


class TestHybridSchemasValidation(unittest.TestCase):
    def test_prediction_request_validation(self) -> None:
        with self.assertRaises(ValueError):
            PredictionRequest(raw_message="   ")
        with self.assertRaises(ValueError):
            PredictionRequest(raw_message="x" * (MAX_MESSAGE_CHARS + 1))
        with self.assertRaises(ValueError):
            PredictionRequest(raw_message="Valid text", reference_domains=["acme.com"])  # type: ignore[arg-type]
        req = PredictionRequest(raw_message="Valid text", claimed_company="  ")
        self.assertIsNone(req.claimed_company)

    def test_ml_score_and_result_validation(self) -> None:
        # LogReg probability must be in [0, 1]
        with self.assertRaises(ValueError):
            LogRegScore(probability_suspicious=1.2, flagged=True, heuristic_contribution=0.5)
        with self.assertRaises(ValueError):
            LogRegScore(probability_suspicious=float("nan"), flagged=False, heuristic_contribution=0.0)
        with self.assertRaises(ValueError):
            LogRegScore(
                probability_suspicious=0.5,
                flagged=True,
                heuristic_contribution=0.5,
                score_type="decision_function",
            )

        # LinearSVC allows negative / >1 margins, rejects NaN/inf and wrong score_type
        ok_svc = LinearSVCScore(decision_margin=-1.8, flagged=False, heuristic_contribution=0.0)
        self.assertEqual(ok_svc.decision_margin, -1.8)
        with self.assertRaises(ValueError):
            LinearSVCScore(decision_margin=float("inf"), flagged=True, heuristic_contribution=1.0)
        with self.assertRaises(ValueError):
            LinearSVCScore(
                decision_margin=0.2,
                flagged=True,
                heuristic_contribution=0.8,
                score_type="predict_proba",
            )

        # MLResult validation
        with self.assertRaises(ValueError):
            MLResult(status="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MLResult(status="ok")  # missing model scores
        with self.assertRaises(ValueError):
            MLResult(
                status="ok",
                logreg_balanced=LogRegScore(0.7, True, 1.0),
                linear_svc_balanced=LinearSVCScore(0.5, True, 1.0),
                model_agreement=None,  # required when both present
            )
        with self.assertRaises(ValueError):
            MLResult(status="unavailable", model_agreement="both_clear")
        # Partial status requires exactly one model score and no model_agreement
        partial_ok = MLResult(
            status="partial",
            logreg_balanced=LogRegScore(0.4, False, 0.5),
            notes=("Only one model available.",),
        )
        self.assertEqual(partial_ok.status, "partial")
        with self.assertRaises(ValueError):
            MLResult(status="partial")
        with self.assertRaises(ValueError):
            MLResult(
                status="partial",
                logreg_balanced=LogRegScore(0.4, False, 0.5),
                linear_svc_balanced=LinearSVCScore(-0.1, False, 0.5),
            )
        with self.assertRaises(ValueError):
            MLResult(
                status="partial",
                logreg_balanced=LogRegScore(0.4, False, 0.5),
                model_agreement="both_clear",
            )

    def test_signal_url_company_ood_and_risk_validation(self) -> None:
        with self.assertRaises(ValueError):
            DetectedSignal(family="unknown_family", rule_id="r1", severity="high", reason="x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DetectedSignal(family="upfront_payment", rule_id="", severity="high", reason="x")
        with self.assertRaises(ValueError):
            URLFindingItem(domain="bad.example", scheme="https", status="malicious")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            URLFinding(urls_found_count=1, overall_status="none_found")
        with self.assertRaises(ValueError):
            URLFinding(urls_found_count=0, overall_status="heuristic_warning")
        with self.assertRaises(ValueError):
            CompanyFinding(verification_status="mismatched", explanation="Mismatch.")
        with self.assertRaises(ValueError):
            UnknownPatternResult(
                status="in_distribution",
                raw_word_count=50,
                in_vocab_features=40,
                tfidf_oov_rate=1.5,
                non_latin_ratio=0.0,
            )
        with self.assertRaises(ValueError):
            RiskAssessmentResult(
                risk_level="Extreme",  # type: ignore[arg-type]
                risk_score=80,
                ml_result=_sample_ml_result(),
                url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                company_findings=CompanyFinding(verification_status="unknown", explanation="Unknown."),
                unknown_pattern_check=UnknownPatternResult("in_distribution", 50, 40, 0.2, 0.0),
                explanation="Summary.",
            )
        with self.assertRaises(ValueError):
            RiskAssessmentResult(
                risk_level="High",
                risk_score=101,
                ml_result=_sample_ml_result(),
                url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                company_findings=CompanyFinding(verification_status="unknown", explanation="Unknown."),
                unknown_pattern_check=UnknownPatternResult("in_distribution", 50, 40, 0.2, 0.0),
                explanation="Summary.",
            )
        with self.assertRaises(ValueError):
            RiskAssessmentResult(
                risk_level="Low",
                risk_score=True,  # type: ignore[arg-type]
                ml_result=_sample_ml_result(),
                url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                company_findings=CompanyFinding(verification_status="unknown", explanation="Unknown."),
                unknown_pattern_check=UnknownPatternResult("in_distribution", 50, 40, 0.2, 0.0),
                explanation="Summary.",
            )

        # ScoreBreakdown enforces exact group ordering, cap bounds, and final_score reconciliation
        from src.inference.schemas import ScoreBreakdown, ScoreGroupBreakdown

        valid_groups = (
            ScoreGroupBreakdown("G1", "Direct", 45, 45, "Direct demand."),
            ScoreGroupBreakdown("G2", "Supporting", 0, 15, "None."),
            ScoreGroupBreakdown("G3", "ML", 0, 20, "None."),
            ScoreGroupBreakdown("G4", "URL", 0, 10, "None."),
            ScoreGroupBreakdown("G5", "Company", 0, 10, "None."),
            ScoreGroupBreakdown("G6", "OOD", 0, 0, "Uncertainty only."),
        )
        sb = ScoreBreakdown(
            groups=valid_groups,
            raw_group_sum=45,
            domain_overlap_adjustment=0,
            raw_total_after_overlap=45,
            policy_adjustment=0,
            final_score=45,
        )
        self.assertEqual(sb.final_score, 45)
        with self.assertRaises(ValueError):
            ScoreGroupBreakdown("G4", "URL", 11, 10, "Over cap.")
        with self.assertRaises(ValueError):
            ScoreBreakdown(
                groups=valid_groups,
                raw_group_sum=45,
                domain_overlap_adjustment=0,
                raw_total_after_overlap=45,
                policy_adjustment=5,
                final_score=45,  # mismatch
            )
        with self.assertRaises(ValueError):
            RiskAssessmentResult(
                risk_level="Low",
                risk_score=10,  # does not match sb.final_score=45
                ml_result=_sample_ml_result(),
                score_breakdown=sb,
                url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
                company_findings=CompanyFinding(verification_status="unknown", explanation="Unknown."),
                unknown_pattern_check=UnknownPatternResult("in_distribution", 50, 40, 0.2, 0.0),
                explanation="Summary.",
            )


class TestCredentialRedaction(unittest.TestCase):
    def test_masks_sensitive_credentials_and_preserves_safe_phrases(self) -> None:
        raw = (
            "password: MySecret!99 otp is 482913 PIN=7741 CVV: 842 "
            "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 "
            "https://user:pass123@example.com/login card 4111-1111-1111-1234"
        )
        redacted = redact_sensitive_text(raw)
        for secret in (
            "MySecret!99",
            "482913",
            "7741",
            "842",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "user:pass123",
            "4111-1111-1111-1234",
        ):
            self.assertNotIn(secret, redacted)

        safe = "We never ask for OTP verification code and no password is required."
        self.assertEqual(redact_sensitive_text(safe), safe)
        self.assertEqual(
            redact_sensitive_text("See our password reset policy for guidance."),
            "See our password reset policy for guidance.",
        )
        pw_space = redact_sensitive_text("Please send your password MyRealPassword99 for payroll.")
        self.assertNotIn("MyRealPassword99", pw_space)
        self.assertIn("[REDACTED]", pw_space)

        # Second review security regressions: Amex 4-6-5, quoted multi-word pw,
        # >128-char unspaced pw, and spaced O T P + digits.
        amex = redact_sensitive_text("Pay with Amex 3782-822463-10005 today.")
        self.assertNotIn("3782", amex)
        self.assertNotIn("822463", amex)
        self.assertNotIn("10005", amex)
        self.assertIn("[REDACTED_NUMBER]", amex)

        quoted_pw = redact_sensitive_text('Send your password "My Secret 99" for payroll.')
        self.assertNotIn("My Secret 99", quoted_pw)
        self.assertNotIn("Secret", quoted_pw)
        self.assertIn("[REDACTED]", quoted_pw)

        long_pw = "X" * 260
        long_redacted = redact_sensitive_text(f"share your password {long_pw} today.")
        self.assertNotIn("XXXX", long_redacted)
        self.assertIn("[REDACTED]", long_redacted)

        spaced_otp = redact_sensitive_text("Please share your O T P 482913 to verify.")
        self.assertNotIn("482913", spaced_otp)
        self.assertIn("[REDACTED]", spaced_otp)

        # Third review regressions: Diners Club 4-6-4 card, O-T-P / O.T.P. variants,
        # and preserving ordinary salary/date numbers and existing card formats.
        diners = redact_sensitive_text("Pay registration fee using card 3056-930902-5904 today.")
        self.assertEqual(diners, "Pay registration fee using card [REDACTED_NUMBER] today.")
        diners_sp = redact_sensitive_text("Card 3056 930902 5904 charged.")
        self.assertEqual(diners_sp, "Card [REDACTED_NUMBER] charged.")
        visa_contig = redact_sensitive_text("Card 4111222233334444 on file.")
        self.assertEqual(visa_contig, "Card [REDACTED_NUMBER] on file.")
        ordinary = "Salary is $85,000 - $110,000 per year; start date 2026-12-24."
        self.assertEqual(redact_sensitive_text(ordinary), ordinary)

        for variant in (
            "Please share your O-T-P 482913 to verify.",
            "Please share your O.T.P. 482913 to verify.",
            "Please share your O-T-P: 482913 to verify.",
            "Please share your O.T.P.: 482913 to verify.",
            "Please share your O.T.P. is 482913 to verify.",
            "Please share your OTP 482913 to verify.",
        ):
            masked = redact_sensitive_text(variant)
            self.assertNotIn("482913", masked, variant)
            self.assertIn("[REDACTED]", masked, variant)

        safe_otp = "Never share your O.T.P. with anyone. O-T-P reset policy applies."
        self.assertEqual(redact_sensitive_text(safe_otp), safe_otp)

    def test_serialized_request_and_response_never_leak_credentials(self) -> None:
        req = PredictionRequest(
            raw_message="Send your password=TopSecret42 and OTP 993812 immediately."
        )
        req_json = json.dumps(req.to_dict())
        self.assertNotIn("TopSecret42", req_json)
        self.assertNotIn("993812", req_json)

        sig = DetectedSignal(
            family="credential_theft",
            rule_id="cred_otp",
            severity="critical",
            reason="Asks for password=TopSecret42 and OTP 993812",
            redacted_evidence="Please reply with otp 993812 and cvv: 321",
        )
        sig_json = json.dumps(sig.to_dict())
        self.assertNotIn("TopSecret42", sig_json)
        self.assertNotIn("993812", sig_json)
        self.assertNotIn("321", sig_json)


if __name__ == "__main__":
    unittest.main()

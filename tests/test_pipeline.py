"""
Integration tests for Phase 7.6 offline HybridDetectionPipeline.
"""

import ast
import json
from pathlib import Path
import time
import unittest
from unittest.mock import MagicMock, patch

from src.inference.ml_predictor import ALLOWED_MODEL_PATHS
from src.inference.ood_detector import OODDetector
from src.inference.pipeline import HybridDetectionPipeline
from src.inference.schemas import (
    MAX_MESSAGE_CHARS,
    LinearSVCScore,
    LogRegScore,
    MLResult,
    PredictionRequest,
    RiskAssessmentResult,
)


def _mock_ml(lr_band: float = 0.0, svc_band: float = 0.0) -> MagicMock:
    predictor = MagicMock()
    predictor.predict.return_value = MLResult(
        status="ok",
        logreg_balanced=LogRegScore(
            probability_suspicious=0.85 if lr_band >= 0.8 else 0.15,
            flagged=lr_band >= 0.8,
            heuristic_contribution=lr_band,
        ),
        linear_svc_balanced=LinearSVCScore(
            decision_margin=1.2 if svc_band >= 0.8 else -1.1,
            flagged=svc_band >= 0.8,
            heuristic_contribution=svc_band,
        ),
        model_agreement=(
            "both_flagged"
            if (lr_band >= 0.8 and svc_band >= 0.8)
            else "both_clear"
            if (lr_band < 0.8 and svc_band < 0.8)
            else "split_opinion"
        ),
    )
    return predictor


def _synth_ood() -> OODDetector:
    vocab = {
        "we", "are", "hiring", "experienced", "software", "engineer", "to",
        "join", "our", "remote", "product", "team", "building", "reliable",
        "backend", "services", "with", "python", "and", "apply", "online", "today",
    }
    return OODDetector(vocabulary=vocab, ngram_range=(1, 2))


class TestHybridDetectionPipeline(unittest.TestCase):
    def test_clean_offer_with_operator_trusted_registry(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Acme Corp": ("acme.com",)},
        )
        req = PredictionRequest(
            raw_message=(
                "We are hiring an experienced software engineer to join our remote product team, "
                "building reliable backend services with Python and apply online today at "
                "https://careers.acme.com/jobs/42."
            ),
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
        )
        res = pipe.analyze(req)
        self.assertIsInstance(res, RiskAssessmentResult)
        self.assertEqual(res.risk_score, 0)
        self.assertEqual(res.risk_level, "Low")
        self.assertEqual(res.company_findings.verification_status, "verified_domain_match")
        self.assertTrue(json.dumps(res.to_dict()))

    def test_caller_supplied_reference_domains_never_trusted(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains=None,  # empty operator registry
        )
        req = PredictionRequest(
            raw_message=(
                "Please pay a registration fee of $50 at "
                "https://user:SecretPw99@evil-login.example/pay today."
            ),
            claimed_company="Acme Corp",
            sender_email="hr@other-sender.example",
            # Caller attempts to supply "trusted" reference domains
            reference_domains=("acme.com",),
        )
        res = pipe.analyze(req)
        # G1=45 + G4=5 (userinfo_in_url) + G5=7 (unverified mismatch, NOT 10) = 57 Medium
        self.assertEqual(res.risk_score, 57)
        self.assertEqual(res.risk_level, "Medium")
        notes = " ".join(res.uncertainty_notes).lower()
        self.assertIn("unverified hints only", notes)
        self.assertNotIn("SecretPw99", json.dumps(res.to_dict()))

        # With operator-configured trusted registry, same distinct-domain case hits High (60)
        pipe_trusted = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Acme Corp": ("acme.com",)},
        )
        res_trusted = pipe_trusted.analyze(req)
        self.assertEqual(res_trusted.risk_score, 60)
        self.assertEqual(res_trusted.risk_level, "High")

        # When sender matches trusted reference and ONLY the flagged body URL mismatches,
        # G4 and G5 share the same domain -> shared_domain bucket capped at 12 (57 Medium).
        req_same_only = PredictionRequest(
            raw_message=(
                "Please pay a registration fee of $50 at "
                "https://user:SecretPw99@evil-login.example/pay today."
            ),
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
        )
        res_same_only = pipe_trusted.analyze(req_same_only)
        self.assertEqual(res_same_only.risk_score, 57)
        self.assertEqual(res_same_only.risk_level, "Medium")
        self.assertIn("capped at 12", res_same_only.explanation.lower())

    def test_operator_registry_rejects_free_webmail_and_handles_absent_company(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={
                "Free Only Corp": ("gmail.com",),
                "Other Corp": ("other.example",),
            },
        )
        req = PredictionRequest(
            raw_message="Please pay a registration fee of $50 at https://user:pw@bad.example/pay.",
            claimed_company="Free Only Corp",
            sender_email="hr@different.example",
        )
        res = pipe.analyze(req)
        # gmail.com stripped from operator registry -> untrusted mismatch (G5=7, no bucket)
        self.assertEqual(res.risk_score, 57)
        self.assertEqual(res.risk_level, "Medium")

        # Claimed company not present in non-empty operator registry -> untrusted mismatch
        req2 = PredictionRequest(
            raw_message="Please pay a registration fee of $50 at https://user:pw@bad.example/pay.",
            claimed_company="Acme Corp",
            sender_email="hr@different.example",
        )
        res2 = pipe.analyze(req2)
        self.assertEqual(res2.risk_score, 57)
        self.assertEqual(res2.risk_level, "Medium")

    def test_body_domain_handoff_and_empty_oversized_invalid_inputs(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Acme Corp": ("acme.com",)},
        )
        res = pipe.analyze(
            PredictionRequest(
                raw_message="Apply now at https://evil.example/apply for our role.",
                claimed_company="Acme Corp",
            )
        )
        self.assertEqual(res.company_findings.verification_status, "mismatched")
        self.assertIn("evil.example", res.company_findings.checked_domains)

        # Empty / whitespace string returns Low (score 0) safely without raising
        empty_res = pipe.analyze("   \n\t ")
        self.assertEqual(empty_res.risk_score, 0)
        self.assertEqual(empty_res.risk_level, "Low")
        self.assertEqual(empty_res.ml_result.status, "skipped_empty")
        self.assertEqual(empty_res.unknown_pattern_check.status, "insufficient_text")
        self.assertIn("not proof that the offer is genuine", empty_res.explanation.lower())

        # Oversized string raises ValueError without leaking secret content
        secret = "SECRET_OTP_778899"
        with self.assertRaises(ValueError) as ctx:
            pipe.analyze(secret + ("a" * MAX_MESSAGE_CHARS))
        self.assertNotIn(secret, str(ctx.exception))

        with self.assertRaises(TypeError):
            pipe.analyze(12345)  # type: ignore[arg-type]

    def test_per_component_failure_isolation_and_no_secret_leakage(self) -> None:
        secret = "LEAK_ME_NOT_998877"
        raw = f"Password={secret} OTP 445566 normal hiring message."

        # Each component crashing in isolation leaves remaining components intact
        for target_patch, expected_marker in (
            ("src.inference.pipeline.detect_fraud_signals_detailed", "rule_engine (RuntimeError)"),
            ("src.inference.pipeline.analyze_urls", "url_analyzer (RuntimeError)"),
            ("src.inference.pipeline.verify_company_identity", "company_verifier (RuntimeError)"),
        ):
            pipe = HybridDetectionPipeline(
                ml_predictor=_mock_ml(0.0, 0.0),
                ood_detector=_synth_ood(),
            )
            with patch(target_patch, side_effect=RuntimeError(f"boom {secret}")):
                res = pipe.analyze(raw)
            payload = json.dumps(res.to_dict())
            self.assertIn(expected_marker, payload)
            self.assertIn("incomplete analysis", res.explanation.lower())
            self.assertNotIn(secret, payload)
            self.assertNotIn("445566", payload)

        # ML predictor & OOD detector crashing in isolation
        broken_ml = MagicMock()
        broken_ml.predict.side_effect = RuntimeError(f"ml boom {secret}")
        broken_ood = MagicMock()
        broken_ood.assess.side_effect = RuntimeError(f"ood boom {secret}")
        pipe_broken = HybridDetectionPipeline(ml_predictor=broken_ml, ood_detector=broken_ood)
        res_broken = pipe_broken.analyze(raw)
        payload = json.dumps(res_broken.to_dict())
        self.assertEqual(res_broken.ml_result.status, "unavailable")
        self.assertIn("ml_predictor (RuntimeError)", payload)
        self.assertIn("ood_detector (RuntimeError)", payload)
        self.assertNotIn(secret, payload)
        self.assertNotIn("445566", payload)

    def test_no_network_imports_and_live_baseline_smoke(self) -> None:
        src = Path("src/inference/pipeline.py").read_text(encoding="utf-8")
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

        if not all(p.is_file() for p in ALLOWED_MODEL_PATHS.values()):
            self.skipTest(
                "Approved baseline .joblib artifacts not present locally; "
                "network-import check passed, skipping live-baseline smoke test."
            )

        # Live smoke test loading approved Phase 5.2 baselines once and reusing them
        pipe = HybridDetectionPipeline.from_approved_baselines(strict=False)
        res_clean = pipe.analyze(
            "We are looking for a motivated software engineer to join our engineering team "
            "building web applications with Python and SQL. Competitive salary and benefits."
        )
        res_scam = pipe.analyze(
            "Congratulations! Share your OTP 482913 and pay a registration fee of $50 "
            "via bitcoin within 2 hours to secure your guaranteed job selection."
        )
        self.assertIsInstance(res_clean, RiskAssessmentResult)
        self.assertEqual(res_scam.risk_level, "High")
        self.assertGreaterEqual(res_scam.risk_score, 60)
        self.assertNotIn("482913", json.dumps(res_scam.to_dict()))
        self.assertTrue(json.dumps(res_clean.to_dict()))

    def test_max_length_50k_adversarial_messages_bounded_and_clean(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
        )
        # Generous 5.0s bound guards against quadratic/catastrophic regex blowup
        # without introducing flaky micro-benchmark failures across machines.
        max_allowed_seconds = 5.0
        adversarial_cases = [
            (
                "and_pay_repeat",
                (("never pay fee and pay registration fee ") * 1_400)[:MAX_MESSAGE_CHARS],
                (),
            ),
            (
                "url_fragment_repeat",
                (("https://evil.example:8080/x?a=1&b=2#fragSecret ") * 1_200)[:MAX_MESSAGE_CHARS],
                ("fragSecret",),
            ),
            (
                "long_secret_repeat",
                (("share password=" + ("S" * 400) + " otp=482913 ") * 120)[:MAX_MESSAGE_CHARS],
                ("SSSS", "482913"),
            ),
            (
                "non_latin_50k",
                ("日本語テキストテスト" * 5_000)[:MAX_MESSAGE_CHARS],
                (),
            ),
        ]
        for label, text, forbidden in adversarial_cases:
            self.assertEqual(len(text), MAX_MESSAGE_CHARS, label)
            t0 = time.perf_counter()
            res = pipe.analyze(text)
            elapsed = time.perf_counter() - t0
            self.assertLess(
                elapsed,
                max_allowed_seconds,
                f"{label} exceeded catastrophic-regression bound ({elapsed:.3f}s >= {max_allowed_seconds}s)",
            )
            self.assertIsInstance(res, RiskAssessmentResult, label)
            payload = json.dumps(res.to_dict())
            for secret in forbidden:
                self.assertNotIn(secret, payload, f"{label} leaked {secret!r}")
            if label == "non_latin_50k":
                self.assertEqual(res.unknown_pattern_check.status, "out_of_distribution")
                self.assertEqual(res.risk_score, 0)
                self.assertEqual(res.risk_level, "Low")

    def test_ipv6_idn_punycode_and_shortener_pipeline_safety(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
        )

        # 1. IPv6 compressed + expanded dedup + userinfo/port/query/fragment redaction
        ipv6_msg = (
            "Apply at https://[2001:0db8:0000:0000::1]:8443/login?otp=991122&password=Ipv6Secret99#fragIpv6 "
            "or https://[2001:db8::1]:8443/login "
            "or https://user:LoopSecret77@[::1]:8080/verify#loopFrag"
        )
        res_ipv6 = pipe.analyze(ipv6_msg)
        self.assertEqual(res_ipv6.url_findings.urls_found_count, 2)
        by_dom = {item.domain: item for item in res_ipv6.url_findings.items}
        self.assertIn("2001:db8::1", by_dom)
        self.assertIn("::1", by_dom)
        self.assertIn("ip_address_host", by_dom["2001:db8::1"].flags)
        self.assertIn("sensitive_query_params", by_dom["2001:db8::1"].flags)
        self.assertIn("unusual_port", by_dom["2001:db8::1"].flags)
        self.assertIn("userinfo_in_url", by_dom["::1"].flags)
        self.assertIn("ip_address_host", by_dom["::1"].flags)
        ipv6_json = json.dumps(res_ipv6.to_dict())
        for leaked in ("991122", "Ipv6Secret99", "fragIpv6", "LoopSecret77", "loopFrag", "8443", "8080"):
            self.assertNotIn(leaked, ipv6_json)

        # 2. Punycode, mixed-script homograph, pure IDN, and malformed punycode
        idn_msg = (
            "Check https://xn--pple-43d.com/login, "
            "https://pаypal.example/verify, "
            "https://xn--bcher-kva.example/jobs, "
            "and https://xn--invalid---label.example/."
        )
        res_idn = pipe.analyze(idn_msg)
        idn_by_dom = {item.domain: item for item in res_idn.url_findings.items}
        self.assertIn("punycode_idn", idn_by_dom["xn--pple-43d.com"].flags)
        self.assertIn("mixed_script_host", idn_by_dom["xn--pple-43d.com"].flags)
        self.assertEqual(idn_by_dom["xn--bcher-kva.example"].flags, ("punycode_idn",))
        self.assertIn("malformed_url", idn_by_dom["xn--invalid---label.example"].flags)
        unicode_item = next(
            i for i in res_idn.url_findings.items if "xn--" not in i.domain
        )
        self.assertIn("non_ascii_host", unicode_item.flags)
        self.assertIn("mixed_script_host", unicode_item.flags)
        self.assertIn("do not prove a url is malicious", res_idn.explanation.lower())

        # 3. URL shortener warning never claims the destination is malicious
        res_short = pipe.analyze("Apply using https://bit.ly/3AbCdEf or https://tinyurl.com/offer123.")
        self.assertEqual(res_short.risk_score, 2)
        self.assertEqual(res_short.risk_level, "Low")
        short_exp = res_short.explanation.lower()
        self.assertIn("do not prove a url is malicious", short_exp)
        without_disclaimer = short_exp.replace("do not prove a url is malicious", "")
        self.assertNotIn("is malicious", without_disclaimer)
        self.assertNotIn("confirmed malicious", without_disclaimer)
        self.assertNotIn("known malicious", without_disclaimer)
        for item in res_short.url_findings.items:
            self.assertIn("url_shortener", item.flags)
            self.assertIn("do not prove a url is malicious", item.note.lower())

    def test_body_external_links_and_shorteners_do_not_pollute_company_identity(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
        )

        # 1. Legitimate developer/social/docs/meeting links in body with matching sender
        req_social = PredictionRequest(
            raw_message=(
                "Hello, Northwind Software is hiring a Python Engineer. Review our SDK at "
                "https://github.com/northwind-software, our page at "
                "https://linkedin.com/company/northwind, the JD at "
                "https://docs.google.com/document/d/123, and our call link https://zoom.us/j/999."
            ),
            claimed_company="Northwind Software",
            sender_email="careers@northwind.example",
            application_url="https://careers.northwind.example/jobs/1",
        )
        res_social = pipe.analyze(req_social)
        self.assertEqual(res_social.company_findings.verification_status, "plausible_domain_match")
        self.assertEqual(
            res_social.company_findings.checked_domains,
            ("northwind.example", "careers.northwind.example"),
        )
        self.assertEqual(res_social.risk_score, 0)
        # All body links were still inspected by url_analyzer
        url_domains = {item.domain for item in res_social.url_findings.items}
        self.assertTrue(
            {"careers.northwind.example", "github.com", "linkedin.com", "docs.google.com", "zoom.us"}
            <= url_domains
        )

        # 2. Body-only shortened URL alongside matching sender flags URL only (no G4+G5 double-count)
        req_short = PredictionRequest(
            raw_message=(
                "Please confirm your interview slot at https://bit.ly/3xExampleJobOffer today."
            ),
            claimed_company="Northwind Software",
            sender_email="hr@northwind.example",
        )
        res_short = pipe.analyze(req_short)
        self.assertEqual(res_short.company_findings.verification_status, "plausible_domain_match")
        self.assertEqual(res_short.company_findings.checked_domains, ("northwind.example",))
        self.assertEqual(res_short.url_findings.overall_status, "heuristic_warning")
        self.assertIn("url_shortener", res_short.url_findings.items[0].flags)
        self.assertEqual(res_short.risk_score, 2)  # G4=2 only (no G5=7 mismatch)

        # 3. Body-only shortener with NO explicit sender/application URL stays unknown for company
        res_short_only = pipe.analyze(
            PredictionRequest(
                raw_message="Apply via https://bit.ly/3xExampleOnly.",
                claimed_company="Northwind Software",
            )
        )
        self.assertEqual(res_short_only.company_findings.verification_status, "unknown")
        self.assertEqual(res_short_only.url_findings.overall_status, "heuristic_warning")
        self.assertEqual(res_short_only.risk_score, 2)

        # 4. Suspicious unrecognized body-only domain IS still forwarded to company verifier
        res_susp_body = pipe.analyze(
            PredictionRequest(
                raw_message="Complete your application at https://evil-phish-portal.example/apply.",
                claimed_company="Northwind Software",
            )
        )
        self.assertEqual(res_susp_body.company_findings.verification_status, "mismatched")
        self.assertIn("evil-phish-portal.example", res_susp_body.company_findings.checked_domains)
        self.assertEqual(res_susp_body.risk_score, 7)

    def test_embedded_brand_subdomain_and_regional_free_webmail_in_pipeline(self) -> None:
        pipe_empty = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
        )
        # Impersonation subdomain triggers heuristic warning inside existing G4 cap
        res_imp = pipe_empty.analyze(
            PredictionRequest(
                raw_message="Confirm details at our portal below.",
                claimed_company="Google",
                sender_email="hr@google-careers-verify.example",
                application_url="https://google.com.hr-verify.example/accept",
            )
        )
        self.assertEqual(res_imp.url_findings.overall_status, "heuristic_warning")
        self.assertIn("embedded_domain_in_subdomain", res_imp.url_findings.items[0].flags)
        self.assertEqual(res_imp.company_findings.verification_status, "mismatched")
        # Distinct domains: G4=3 (embedded_domain_in_subdomain) + G5=7 (unverified mismatch) = 10
        self.assertEqual(res_imp.risk_score, 10)
        self.assertEqual(res_imp.risk_level, "Low")

        # Regional free webmail yields free_email_for_company (0 risk points)
        for regional in ("outlook.in", "gmail.co.uk", "yahoo.com.au", "hotmail.co.uk", "protonmail.ch"):
            res_web = pipe_empty.analyze(
                PredictionRequest(
                    raw_message="Hello, Kestrel Bio is hiring a Python intern.",
                    claimed_company="Kestrel Bio",
                    sender_email=f"hiring@{regional}",
                )
            )
            self.assertEqual(res_web.company_findings.verification_status, "free_email_for_company", regional)
            self.assertEqual(res_web.risk_score, 0, regional)

        # Operator registry rejects all five regional free-webmail providers
        pipe_reg = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={
                "Regional Free Corp": (
                    "gmail.co.uk",
                    "yahoo.com.au",
                    "outlook.in",
                    "hotmail.co.uk",
                    "protonmail.ch",
                )
            },
        )
        res_reg_stripped = pipe_reg.analyze(
            PredictionRequest(
                raw_message="Please pay a registration fee of $50 at https://user:pw@bad.example/pay.",
                claimed_company="Regional Free Corp",
                sender_email="hr@other.example",
            )
        )
        # All free refs stripped -> untrusted mismatch (G5=7, no bucket -> 57 Medium, NOT 60 High)
        self.assertEqual(res_reg_stripped.risk_score, 57)
        self.assertEqual(res_reg_stripped.risk_level, "Medium")

    def test_phase10_2_structured_explainability_end_to_end(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Northwind Software": ("northwind.example",)},
        )
        req = PredictionRequest(
            raw_message=(
                "Please reply with your banking password: SecretPw123 and share your 6-digit "
                "OTP 482913 immediately. Review our repo at https://github.com/northwind."
            ),
            claimed_company="Northwind Software",
            sender_email="careers@northwind.example",
            application_url="https://jobs.northwind.example/role/1",
        )
        res = pipe.analyze(req)
        self.assertEqual(res.risk_score, 45)
        self.assertEqual(res.risk_level, "Medium")
        self.assertEqual([s.rule_id for s in res.detected_signals], ["cred_otp_request"])
        self.assertEqual(
            [s.rule_id for s in res.additional_detected_signals],
            ["cred_password_pin_request"],
        )
        self.assertEqual(res.company_findings.authenticity_status, "verified_trusted_reference")
        self.assertTrue(res.company_findings.reference_source_trusted)
        prov = {p.domain: p for p in res.company_findings.domain_provenance}
        self.assertEqual(prov["northwind.example"].sources, ("sender_email",))
        self.assertEqual(prov["jobs.northwind.example"].sources, ("application_url",))
        self.assertEqual(prov["github.com"].sources, ("message_body",))
        self.assertEqual(prov["github.com"].category, "third_party_external")
        assert res.score_breakdown is not None
        self.assertEqual(res.score_breakdown.final_score, 45)
        payload = json.dumps(res.to_dict())
        self.assertNotIn("SecretPw123", payload)
        self.assertNotIn("482913", payload)

    def test_m1_backslash_authority_blocked_end_to_end(self) -> None:
        pipe = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Acme Corp": ("acme.com",)},
        )
        res = pipe.analyze(
            PredictionRequest(
                raw_message="Please apply at the provided link.",
                claimed_company="Acme Corp",
                application_url=r"https://evil.com\@acme.com/login",
            )
        )
        self.assertEqual(res.company_findings.verification_status, "unknown")
        self.assertEqual(res.company_findings.authenticity_status, "insufficient_information")
        self.assertEqual(res.company_findings.checked_domains, ())
        self.assertEqual(res.url_findings.items[0].domain, "invalid-url")
        self.assertIn("malformed_url", res.url_findings.items[0].flags)
        self.assertIn("userinfo_in_url", res.url_findings.items[0].flags)
        self.assertNotIn("verified_domain_match", json.dumps(res.to_dict()))

    def test_m2_same_domain_overlap_and_distinct_domains_in_pipeline(self) -> None:
        pipe_untrusted = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
        )
        pipe_trusted = HybridDetectionPipeline(
            ml_predictor=_mock_ml(0.0, 0.0),
            ood_detector=_synth_ood(),
            trusted_reference_domains={"Acme Corp": ("acme.com",)},
        )

        # 1. Matching sender + flagged mismatched application URL (untrusted): capped at 12
        res_untrusted_overlap = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Apply using the link below.",
                claimed_company="Acme Corp",
                sender_email="hr@acme.com",
                application_url="http://user:pass@totally-unrelated.example/apply",
            )
        )
        assert res_untrusted_overlap.score_breakdown is not None
        self.assertEqual(res_untrusted_overlap.score_breakdown.groups[3].points, 7)
        self.assertEqual(res_untrusted_overlap.score_breakdown.groups[4].points, 7)
        self.assertEqual(res_untrusted_overlap.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_untrusted_overlap.risk_score, 12)

        # 2. Matching sender without mismatched application domain (trusted & untrusted)
        for p in (pipe_untrusted, pipe_trusted):
            res_match = p.analyze(
                PredictionRequest(
                    raw_message="Apply on our official site.",
                    claimed_company="Acme Corp",
                    sender_email="hr@acme.com",
                    application_url="https://jobs.acme.com/apply",
                )
            )
            assert res_match.score_breakdown is not None
            self.assertEqual(res_match.score_breakdown.groups[4].points, 0)
            self.assertEqual(res_match.score_breakdown.domain_overlap_adjustment, 0)

        # 3. Trusted reference: matching sender + flagged mismatched app URL -> capped at 12
        res_trusted_overlap = pipe_trusted.analyze(
            PredictionRequest(
                raw_message="Apply using the link below.",
                claimed_company="Acme Corp",
                sender_email="hr@acme.com",
                application_url="http://user:pass@evil.example/apply",
            )
        )
        assert res_trusted_overlap.score_breakdown is not None
        self.assertEqual(res_trusted_overlap.score_breakdown.groups[3].points, 7)
        self.assertEqual(res_trusted_overlap.score_breakdown.groups[4].points, 10)
        self.assertEqual(res_trusted_overlap.score_breakdown.domain_overlap_adjustment, -5)
        self.assertEqual(res_trusted_overlap.risk_score, 12)

        # 4. Trusted reference: distinct mismatched sender + flagged URL -> no collapse
        res_trusted_distinct = pipe_trusted.analyze(
            PredictionRequest(
                raw_message="Apply using the link below.",
                claimed_company="Acme Corp",
                sender_email="hr@other.example",
                application_url="https://user:pass@evil.example/apply",
            )
        )
        assert res_trusted_distinct.score_breakdown is not None
        self.assertEqual(res_trusted_distinct.score_breakdown.domain_overlap_adjustment, 0)
        self.assertEqual(res_trusted_distinct.risk_score, 15)

        # 5. Free email + flagged mismatched corporate domain (untrusted) -> capped at 12
        res_free_plus_mismatch = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Apply using the link below.",
                claimed_company="Acme Corp",
                sender_email="hr@gmail.com",
                application_url="http://user:pass@evil.example/apply",
            )
        )
        assert res_free_plus_mismatch.score_breakdown is not None
        self.assertEqual(res_free_plus_mismatch.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_free_plus_mismatch.risk_score, 12)

        # 6. Missing sender (only app URL) and missing app URL (only sender)
        res_app_only = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Apply using the link below.",
                claimed_company="Acme Corp",
                application_url="http://user:pass@evil.example/apply",
            )
        )
        assert res_app_only.score_breakdown is not None
        self.assertEqual(res_app_only.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_app_only.risk_score, 12)

        res_sender_only = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Reply to this message.",
                claimed_company="Acme Corp",
                sender_email="hr@evil.example",
            )
        )
        assert res_sender_only.score_breakdown is not None
        self.assertEqual(res_sender_only.score_breakdown.groups[3].points, 0)
        self.assertEqual(res_sender_only.score_breakdown.groups[4].points, 7)
        self.assertEqual(res_sender_only.score_breakdown.domain_overlap_adjustment, 0)
        self.assertEqual(res_sender_only.risk_score, 7)

        # 7. Multiple distinct domains: matching + unflagged mismatched + flagged mismatched
        #    keeps independent mismatch evidence separate (adj=0)
        res_multi_distinct = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Contact hr@other-sender.example for questions.",
                claimed_company="Acme Corp",
                sender_email="hr@acme.com",
                application_url="http://user:pass@evil-login.example/apply",
            )
        )
        assert res_multi_distinct.score_breakdown is not None
        self.assertEqual(res_multi_distinct.score_breakdown.domain_overlap_adjustment, 0)
        self.assertEqual(res_multi_distinct.risk_score, 14)

        # 8. Multiple mismatched domains where ALL overlap flagged URLs -> capped at 12
        res_multi_all_flagged = pipe_untrusted.analyze(
            PredictionRequest(
                raw_message="Visit http://evil-one.example/info for details.",
                claimed_company="Acme Corp",
                sender_email="hr@acme.com",
                application_url="http://user:pass@evil-two.example/apply",
            )
        )
        assert res_multi_all_flagged.score_breakdown is not None
        self.assertEqual(res_multi_all_flagged.score_breakdown.domain_overlap_adjustment, -2)
        self.assertEqual(res_multi_all_flagged.risk_score, 12)


if __name__ == "__main__":
    unittest.main()

"""
Unit tests for Phase 7.4 offline company identity & domain verifier.
"""

import ast
import json
from pathlib import Path
import unittest

from src.inference.company_verifier import verify_company_identity
from src.inference.schemas import CompanyFinding


class TestCompanyVerifier(unittest.TestCase):
    def test_verified_only_with_trusted_reference_domains(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="careers@acme.com",
            application_url="https://jobs.acme.com/role/123",
            reference_domains=("acme.com",),
        )
        self.assertIsInstance(res, CompanyFinding)
        self.assertEqual(res.verification_status, "verified_domain_match")
        self.assertEqual(res.checked_domains, ("acme.com", "jobs.acme.com"))
        payload = json.dumps(res.to_dict())
        self.assertNotIn("careers@", payload)
        self.assertIn("Offline check only", res.explanation)
        self.assertIn("trusted, non-free reference domain", res.explanation)

    def test_mixed_reference_domains_ignore_free_email_and_support_non_latin_with_ref(self) -> None:
        res_mixed = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
            reference_domains=("gmail.com", "acme.com"),
        )
        self.assertEqual(res_mixed.verification_status, "verified_domain_match")
        self.assertIn("trusted, non-free reference domain", res_mixed.explanation)

        # Free email sender still fails to verify even when mixed references include gmail.com
        res_free_sender = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@gmail.com",
            reference_domains=("gmail.com", "acme.com"),
        )
        self.assertEqual(res_free_sender.verification_status, "free_email_for_company")
        self.assertIn("not proof of fraud", res_free_sender.explanation.lower())

        # Non-Latin name remains unknown without refs, but verifies with explicit trusted ref
        res_intl_unverified = verify_company_identity(
            claimed_company="ソニー株式会社",
            sender_email="careers@sony.co.jp",
        )
        self.assertEqual(res_intl_unverified.verification_status, "unknown")

        res_intl_verified = verify_company_identity(
            claimed_company="ソニー株式会社",
            sender_email="careers@sony.co.jp",
            reference_domains=("sony.co.jp",),
        )
        self.assertEqual(res_intl_verified.verification_status, "verified_domain_match")

    def test_subdomain_spoofing_and_lookalike_rejected_against_reference(self) -> None:
        for bad_url in (
            "https://acme.com.evil.example/login",
            "https://evil-acme.com/jobs",
            "https://myacme.com/careers",
        ):
            res = verify_company_identity(
                claimed_company="Acme Corp",
                application_url=bad_url,
                reference_domains=("acme.com",),
            )
            self.assertEqual(res.verification_status, "mismatched", bad_url)

    def test_free_email_in_reference_domains_never_verifies(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="owner@gmail.com",
            reference_domains=("gmail.com",),
        )
        self.assertNotEqual(res.verification_status, "verified_domain_match")
        self.assertEqual(res.verification_status, "free_email_for_company")
        self.assertIn("not proof of fraud", res.explanation.lower())

    def test_plausible_lexical_match_without_reference_never_claims_verified(self) -> None:
        cases = [
            ("Acme Corp", "hr@acme.com"),
            ("Blue Horizon Technologies Ltd", "jobs@bluehorizon.co.uk"),
            ("Blue Horizon Inc", "jobs@blue-horizon.example"),
            ("International Business Machines", "talent@ibm.com"),
            ("Tata Consultancy Services Ltd", "careers@tcs.com"),
        ]
        for company, email in cases:
            res = verify_company_identity(claimed_company=company, sender_email=email)
            self.assertEqual(res.verification_status, "plausible_domain_match", (company, email))
            self.assertIn("not independently verified", res.explanation.lower())
            self.assertIn("does not prove", res.explanation.lower())

    def test_lookalike_compound_domain_not_marked_plausible(self) -> None:
        for domain in ("acme-hr-login-verify.example", "acme.com.evil.example", "evil-acme.example"):
            res = verify_company_identity(claimed_company="Acme Corp", domains=(domain,))
            self.assertEqual(res.verification_status, "mismatched", domain)

    def test_mismatch_includes_third_party_recruiter_caveat(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="recruiter@unrelated-staffing.example",
        )
        self.assertEqual(res.verification_status, "mismatched")
        self.assertIn("third-party recruiter", res.explanation.lower())

    def test_mixed_matching_and_conflicting_corporate_domain_flags_mismatch(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
            application_url="https://other-site.example/pay",
            reference_domains=("acme.com",),
        )
        self.assertEqual(res.verification_status, "mismatched")
        self.assertIn("other-site.example", res.explanation)

    def test_free_email_never_treated_as_proof_of_fraud(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="founder@gmail.com",
        )
        self.assertEqual(res.verification_status, "free_email_for_company")
        self.assertIn("not proof of fraud", res.explanation.lower())

        # Free email alongside trusted reference still produces free_email_for_company
        res_ref = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@outlook.com",
            reference_domains=("acme.com",),
        )
        self.assertEqual(res_ref.verification_status, "free_email_for_company")
        self.assertIn("not proof of fraud", res_ref.explanation.lower())

        # Regional consumer webmail providers classify identically as free email (never mismatched)
        for regional in (
            "gmail.co.uk",
            "yahoo.com.au",
            "outlook.in",
            "hotmail.co.uk",
            "protonmail.ch",
        ):
            res_reg = verify_company_identity(
                claimed_company="Kestrel Bio",
                sender_email=f"hiring@{regional}",
            )
            self.assertEqual(res_reg.verification_status, "free_email_for_company", regional)
            self.assertIn("not proof of fraud", res_reg.explanation.lower())

            res_reg_ref = verify_company_identity(
                claimed_company="Kestrel Bio",
                sender_email=f"hiring@{regional}",
                reference_domains=("kestrelbio.example",),
            )
            self.assertEqual(res_reg_ref.verification_status, "free_email_for_company", regional)
            self.assertIn("not proof of fraud", res_reg_ref.explanation.lower())

    def test_unverified_when_missing_malformed_or_non_comparable(self) -> None:
        self.assertEqual(
            verify_company_identity(claimed_company=None, sender_email="hr@acme.com").verification_status,
            "unknown",
        )
        self.assertEqual(
            verify_company_identity(claimed_company="Acme Corp").verification_status,
            "unknown",
        )
        # Malformed / IP-only / missing '@' inputs yield unknown without echoing secrets
        malformed = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="not-an-email-SECRET123",
            application_url="http://192.168.1.1/login?otp=999999",
        )
        self.assertEqual(malformed.verification_status, "unknown")
        payload = json.dumps(malformed.to_dict())
        self.assertNotIn("SECRET123", payload)
        self.assertNotIn("999999", payload)

        # Purely generic or non-Latin company names yield unknown (not false mismatch)
        self.assertEqual(
            verify_company_identity(
                claimed_company="Global Solutions Ltd",
                sender_email="hr@somecompany.example",
            ).verification_status,
            "unknown",
        )
        self.assertEqual(
            verify_company_identity(
                claimed_company="ソニー株式会社",
                sender_email="careers@sony.co.jp",
            ).verification_status,
            "unknown",
        )

    def test_redaction_and_input_validation(self) -> None:
        res = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="secret_user@acme.com",
            application_url="https://user:Pass123@jobs.acme.com/apply?password=MyPassword99#frag",
            reference_domains=("acme.com",),
        )
        payload = json.dumps(res.to_dict())
        for leaked in ("secret_user", "Pass123", "MyPassword99", "frag"):
            self.assertNotIn(leaked, payload)

        with self.assertRaises(ValueError):
            verify_company_identity(claimed_company=123)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_company_identity(claimed_company="Acme", domains="acme.com")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            verify_company_identity(
                claimed_company="Acme",
                reference_domains=tuple(f"d{i}.example" for i in range(101)),
            )

    def test_no_network_or_ml_imports(self) -> None:
        src = Path("src/inference/company_verifier.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {
            "socket",
            "urllib.request",
            "http",
            "requests",
            "httpx",
            "ssl",
            "sklearn",
            "joblib",
            "numpy",
            "src.inference.url_analyzer",
            "src.inference.ml_predictor",
            "src.inference.rule_engine",
        }
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertEqual(imported & forbidden, set())


if __name__ == "__main__":
    unittest.main()

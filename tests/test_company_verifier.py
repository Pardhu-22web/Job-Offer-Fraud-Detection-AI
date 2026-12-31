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

    def test_backslash_authority_confusion_never_matches_trusted_reference(self) -> None:
        # Must NOT return verified_domain_match for backslash-in-authority URLs/emails
        for kwargs in (
            {"application_url": r"https://evil.com\@acme.com/login"},
            {"application_url": r"https://acme.com\@evil.com/login"},
            {"application_url": r"HTTPS://EVIL.COM\@ACME.COM/login"},
            {"application_url": r"evil.com\@acme.com/login"},
            {"application_url": r"https://evil.com\foo"},
            {"sender_email": r"evil.com\@acme.com"},
            {"sender_email": r"user\name@acme.com"},
        ):
            res = verify_company_identity(
                claimed_company="Acme Corp",
                reference_domains=("acme.com",),
                **kwargs,
            )
            self.assertEqual(res.verification_status, "unknown", kwargs)
            self.assertEqual(res.authenticity_status, "insufficient_information", kwargs)
            self.assertEqual(res.checked_domains, (), kwargs)

        # Legitimate URL, ordinary userinfo, and backslashes in path/query remain accepted
        for ok_url in (
            "https://acme.com/login",
            "https://user:pass@acme.com/login",
            r"https://acme.com/path\to\file",
            r"https://acme.com/login?next=a\b",
            r"acme.com/path\to\file",
        ):
            res_ok = verify_company_identity(
                claimed_company="Acme Corp",
                application_url=ok_url,
                reference_domains=("acme.com",),
            )
            self.assertEqual(res_ok.verification_status, "verified_domain_match", ok_url)
            self.assertEqual(res_ok.checked_domains, ("acme.com",), ok_url)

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

    def test_structured_authenticity_status_and_domain_provenance(self) -> None:
        # 1. Trusted reference match with merged sender + body source provenance
        r_verified = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="careers@acme.com",
            application_url="https://jobs.acme.com/apply/1",
            body_domains=("acme.com",),
            excluded_body_domains=("github.com", "bit.ly"),
            reference_domains=("acme.com",),
        )
        self.assertEqual(r_verified.authenticity_status, "verified_trusted_reference")
        self.assertTrue(r_verified.reference_source_trusted)
        by_dom = {p.domain: p for p in r_verified.domain_provenance}
        self.assertEqual(by_dom["acme.com"].sources, ("sender_email", "message_body"))
        self.assertEqual(by_dom["acme.com"].category, "trusted_match")
        self.assertEqual(by_dom["jobs.acme.com"].sources, ("application_url",))
        self.assertEqual(by_dom["jobs.acme.com"].category, "trusted_match")
        self.assertEqual(by_dom["github.com"].sources, ("message_body",))
        self.assertEqual(by_dom["github.com"].category, "third_party_external")
        self.assertEqual(by_dom["bit.ly"].category, "third_party_external")
        # Excluded third-party hosts stay out of checked_domains
        self.assertNotIn("github.com", r_verified.checked_domains)
        self.assertNotIn("bit.ly", r_verified.checked_domains)

        # 2. Trusted reference conflict vs unverified lexical mismatch
        r_conflict = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
            application_url="https://evil.example/pay",
            reference_domains=("acme.com",),
        )
        self.assertEqual(r_conflict.authenticity_status, "trusted_reference_conflict")
        self.assertTrue(r_conflict.reference_source_trusted)
        conflict_map = {p.domain: p for p in r_conflict.domain_provenance}
        self.assertEqual(conflict_map["acme.com"].category, "trusted_match")
        self.assertEqual(conflict_map["evil.example"].category, "conflict_trusted_reference")

        r_lex_mismatch = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@other.example",
        )
        self.assertEqual(r_lex_mismatch.authenticity_status, "unverified_lexical_mismatch")
        self.assertFalse(r_lex_mismatch.reference_source_trusted)
        self.assertEqual(r_lex_mismatch.domain_provenance[0].category, "unverified_mismatch")

        # 3. Lexical match is NEVER marked trusted
        r_lex_match = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@acme.com",
        )
        self.assertEqual(r_lex_match.authenticity_status, "possible_lexical_match")
        self.assertFalse(r_lex_match.reference_source_trusted)
        self.assertEqual(r_lex_match.domain_provenance[0].category, "possible_lexical_match")

        # 4. Free email provider, insufficient info, and not_checked
        r_free = verify_company_identity(
            claimed_company="Acme Corp",
            sender_email="hr@outlook.in",
        )
        self.assertEqual(r_free.authenticity_status, "free_email_provider")
        self.assertFalse(r_free.reference_source_trusted)
        self.assertEqual(r_free.domain_provenance[0].category, "free_email")

        r_no_dom = verify_company_identity(claimed_company="Acme Corp")
        self.assertEqual(r_no_dom.authenticity_status, "insufficient_information")

        r_non_latin = verify_company_identity(
            claimed_company="ソニー株式会社",
            sender_email="careers@sony.co.jp",
        )
        self.assertEqual(r_non_latin.authenticity_status, "insufficient_information")
        self.assertEqual(r_non_latin.domain_provenance[0].category, "unassessed")

        r_not_checked = verify_company_identity(
            claimed_company=None,
            sender_email="hr@acme.com",
        )
        self.assertEqual(r_not_checked.authenticity_status, "not_checked")
        self.assertEqual(r_not_checked.domain_provenance[0].category, "unassessed")


if __name__ == "__main__":
    unittest.main()

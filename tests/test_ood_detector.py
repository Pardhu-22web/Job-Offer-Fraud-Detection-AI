"""
Unit tests for Phase 7.5 offline OOD / unknown-pattern detector.
"""

import ast
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from src.inference.ood_detector import (
    MAX_ANALYZED_TOKENS,
    OODDetector,
    detect_unknown_pattern,
)
from src.inference.schemas import MAX_MESSAGE_CHARS, UnknownPatternResult


_SYNTHETIC_VOCAB: dict[str, int] = {
    "we": 0,
    "are": 1,
    "hiring": 2,
    "experienced": 3,
    "software": 4,
    "engineer": 5,
    "to": 6,
    "join": 7,
    "our": 8,
    "remote": 9,
    "product": 10,
    "team": 11,
    "responsibilities": 12,
    "include": 13,
    "building": 14,
    "reliable": 15,
    "backend": 16,
    "services": 17,
    "python": 18,
    "and": 19,
    "collaborating": 20,
    "with": 21,
    "designers": 22,
    "apply": 23,
    "online": 24,
    "today": 25,
    "software engineer": 26,
    "backend services": 27,
    "product team": 28,
}


class TestOODDetectorSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = OODDetector(vocabulary=_SYNTHETIC_VOCAB, ngram_range=(1, 2))

    def test_empty_non_string_and_html_only_are_insufficient(self) -> None:
        for bad in (None, 123, ["job offer"], "", "   \n\t ", "<p><br/></p><div></div>"):
            res = self.detector.assess(bad)
            self.assertIsInstance(res, UnknownPatternResult)
            self.assertEqual(res.status, "insufficient_text")
            self.assertEqual(res.raw_word_count, 0)
            self.assertEqual(res.in_vocab_features, 0)
            self.assertIn("uncertainty only", " ".join(res.notes).lower())

    def test_url_email_phone_only_and_very_short_messages_are_insufficient(self) -> None:
        contact_only_cases = {
            "url_only": (
                "https://a.example/jobs https://b.example/apply "
                "https://c.example/role https://d.example/career www.e.example/open"
            ),
            "email_only": (
                "hr@acme.example jobs@beta.example careers@gamma.example "
                "talent@delta.example recruiter@mail.acme.co.uk"
            ),
            "bare_domain_only": (
                "acme.example beta.example gamma.example delta.example "
                "epsilon.example zeta.example eta.example theta.example "
                "bit.ly/abc t.co/xyz tinyurl.com/abcd acme.example/jobs"
            ),
            "phone_only": (
                "+1 (555) 123-4567 +91 98765 43210 555-234-5678 9876543210 "
                "+44 20 7946 0958 +1-800-555-0199"
            ),
            "mixed_contact": (
                "https://acme.example/apply acme.example/jobs b.example/role "
                "hr@acme.example jobs@beta.example +91 98765 43210 www.gamma.example "
                "192.168.1.10/login mailto:talent@delta.example"
            ),
        }
        for label, text in contact_only_cases.items():
            res = self.detector.assess(text)
            self.assertEqual(res.status, "insufficient_text", label)
            self.assertEqual(res.raw_word_count, 0, label)
            self.assertEqual(res.in_vocab_features, 0, label)
            self.assertIn("uncertainty only", " ".join(res.notes).lower(), label)

        # Contact info mixed with meaningful recruitment prose still undergoes normal OOD analysis
        mixed_with_prose = (
            "We are hiring an experienced software engineer to join our remote product team. "
            "Responsibilities include building reliable backend services with Python and "
            "collaborating with designers. Apply at acme.example/jobs, "
            "https://careers.acme.example/apply, email hr@acme.example, or call +91 98765 43210."
        )
        res_prose = self.detector.assess(mixed_with_prose)
        self.assertEqual(res_prose.status, "in_distribution")
        self.assertGreaterEqual(res_prose.raw_word_count, 20)
        self.assertGreaterEqual(res_prose.in_vocab_features, 5)

        short = self.detector.assess("We are hiring a Python engineer.")
        self.assertEqual(short.status, "insufficient_text")
        self.assertLess(short.raw_word_count, 8)
        self.assertTrue(any("insufficient lexical text" in n.lower() for n in short.notes))

        # Missing space after period between capitalized words is NOT misclassified as bare domain
        prose_missing_space = (
            "We are hiring an experienced software engineer.Join our remote product team. "
            "Building reliable backend services with Python.Collaborating with designers today."
        )
        res_missing_space = self.detector.assess(prose_missing_space)
        self.assertEqual(res_missing_space.status, "in_distribution")

    def test_familiar_in_distribution_message(self) -> None:
        msg = (
            "We are hiring an experienced software engineer to join our remote product team. "
            "Responsibilities include building reliable backend services with Python and "
            "collaborating with designers. Apply online today."
        )
        res = self.detector.assess(msg)
        self.assertEqual(res.status, "in_distribution")
        self.assertGreaterEqual(res.raw_word_count, 20)
        self.assertGreaterEqual(res.in_vocab_features, 5)
        self.assertLess(res.tfidf_oov_rate, 0.35)
        self.assertEqual(res.non_latin_ratio, 0.0)
        joined = " ".join(res.notes).lower()
        self.assertIn("not proof of legitimacy", joined)
        self.assertIn("uncertainty only", joined)
        self.assertTrue(json.dumps(res.to_dict()))

    def test_borderline_unfamiliar_cases(self) -> None:
        # 1. Short (8-19 words) message even with high vocab coverage -> borderline
        short_in_vocab = (
            "We are hiring experienced software engineer to join our remote product team today"
        )
        res_short = self.detector.assess(short_in_vocab)
        self.assertEqual(res_short.status, "borderline_unfamiliar")
        self.assertTrue(any("short message" in n.lower() for n in res_short.notes))

        # 2. Moderate OOV rate (~40-50%) -> borderline
        mixed_oov = (
            "We are hiring software engineer to join our remote product team "
            "quantumflux hyperledger zorbtronix nebulaforge velociraptor cryptomesh "
            "astrolith chronosynth megavortex prismalord"
        )
        res_mod = self.detector.assess(mixed_oov)
        self.assertEqual(res_mod.status, "borderline_unfamiliar")
        self.assertGreaterEqual(res_mod.tfidf_oov_rate, 0.35)
        self.assertLess(res_mod.tfidf_oov_rate, 0.65)
        self.assertTrue(any("moderate out-of-vocabulary" in n.lower() for n in res_mod.notes))

        # 3. Repeated in-vocab token -> low diversity triggers borderline
        repetitive = " ".join(["hiring", "software"] * 15)
        res_rep = self.detector.assess(repetitive)
        self.assertEqual(res_rep.status, "borderline_unfamiliar")
        self.assertTrue(any("low lexical diversity" in n.lower() for n in res_rep.notes))

        # 4. Moderate non-Latin ratio (15%-49%) -> borderline
        mod_non_latin = (
            "We are hiring an experienced software engineer to join our remote product team "
            "for Python backend services. 仕事内容開発担当募集東京リモートワーク可能。"
        )
        res_script = self.detector.assess(mod_non_latin)
        self.assertEqual(res_script.status, "borderline_unfamiliar")
        self.assertGreaterEqual(res_script.non_latin_ratio, 0.15)
        self.assertLess(res_script.non_latin_ratio, 0.50)

        # Very short non-Latin snippet remains insufficient_text
        self.assertEqual(self.detector.assess("こんにちは").status, "insufficient_text")

    def test_highly_unfamiliar_high_oov_and_non_latin(self) -> None:
        # High OOV English-script jargon
        unseen = " ".join(f"zxqtoken{i}" for i in range(30))
        res_oov = self.detector.assess(unseen)
        self.assertEqual(res_oov.status, "out_of_distribution")
        self.assertEqual(res_oov.in_vocab_features, 0)
        self.assertEqual(res_oov.tfidf_oov_rate, 1.0)
        self.assertTrue(any("high out-of-vocabulary" in n.lower() for n in res_oov.notes))
        self.assertIn("uncertainty only", " ".join(res_oov.notes).lower())
        # Never emits fraud words as a verdict or risk score
        payload = res_oov.to_dict()
        for forbidden_key in ("risk_score", "risk_level", "is_fraud", "fraud_probability"):
            self.assertNotIn(forbidden_key, payload)

        # Predominantly non-Latin script
        japanese = (
            "私たちは優秀なソフトウェアエンジニアを募集しています。"
            "リモートワークが可能で、バックエンド開発を担当します。"
        )
        res_jp = self.detector.assess(japanese)
        self.assertEqual(res_jp.status, "out_of_distribution")
        self.assertGreaterEqual(res_jp.non_latin_ratio, 0.50)
        self.assertTrue(any("non-latin script" in n.lower() for n in res_jp.notes))

    def test_missing_vocabulary_fails_safely_to_uncertainty(self) -> None:
        no_vocab = OODDetector(vocabulary=None, vocab_load_error="FileNotFoundError")
        msg = (
            "We are hiring an experienced software engineer to join our remote product team. "
            "Responsibilities include building reliable backend services with Python today."
        )
        res = no_vocab.assess(msg)
        self.assertEqual(res.status, "borderline_unfamiliar")
        self.assertEqual(res.in_vocab_features, 0)
        self.assertTrue(any("unavailable" in n.lower() for n in res.notes))

        with patch("src.inference.ml_predictor.load_approved_pipeline", side_effect=FileNotFoundError("missing")):
            fallback = OODDetector.from_approved_baseline()
            self.assertFalse(fallback.has_vocabulary)
            res_fb = fallback.assess(msg)
            self.assertEqual(res_fb.status, "borderline_unfamiliar")
            self.assertIn("uncertainty only", " ".join(res_fb.notes).lower())

        # Simulate optional ML stack import failure (ImportError)
        with patch.dict("sys.modules", {"src.inference.ml_predictor": None}):
            fallback_imp = OODDetector.from_approved_baseline()
            self.assertFalse(fallback_imp.has_vocabulary)
            res_imp = fallback_imp.assess(msg)
            self.assertEqual(res_imp.status, "borderline_unfamiliar")
            self.assertTrue(any("ModuleNotFoundError" in n or "ImportError" in n for n in res_imp.notes))
            self.assertIn("uncertainty only", " ".join(res_imp.notes).lower())

    def test_exact_token_cap_boundary(self) -> None:
        # Exactly MAX_ANALYZED_TOKENS (2,000) must NOT be marked truncated.
        exact_msg = " ".join(["software", "engineer", "python", "backend"] * (MAX_ANALYZED_TOKENS // 4))
        res_exact = self.detector.assess(exact_msg)
        self.assertEqual(res_exact.raw_word_count, MAX_ANALYZED_TOKENS)
        self.assertFalse(
            any("exceeded token analysis cap" in n.lower() for n in res_exact.notes),
            res_exact.notes,
        )

        # MAX_ANALYZED_TOKENS + 1 (2,001) MUST be marked truncated while capping count at 2,000.
        over_msg = exact_msg + " today"
        res_over = self.detector.assess(over_msg)
        self.assertEqual(res_over.raw_word_count, MAX_ANALYZED_TOKENS)
        self.assertTrue(
            any("exceeded token analysis cap" in n.lower() for n in res_over.notes),
            res_over.notes,
        )

    def test_oversized_input_and_adversarial_performance(self) -> None:
        secret = "SECRET_OTP_998877"
        with self.assertRaises(ValueError) as ctx:
            self.detector.assess(secret + ("a" * MAX_MESSAGE_CHARS))
        self.assertNotIn(secret, str(ctx.exception))

        # 50k repetitive tokens capped safely at MAX_ANALYZED_TOKENS
        big_msg = ("software engineer " * 2_800)[:MAX_MESSAGE_CHARS]
        t0 = time.perf_counter()
        res = self.detector.assess(big_msg)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5)
        self.assertEqual(res.raw_word_count, MAX_ANALYZED_TOKENS)
        self.assertTrue(any("cap" in n.lower() for n in res.notes))

        # 50k mixed punctuation / non-Latin adversarial input
        mixed_big = ("!" * 15_000) + ("あ" * 15_000) + ("word " * 3_500)
        t0 = time.perf_counter()
        res2 = self.detector.assess(mixed_big[:MAX_MESSAGE_CHARS])
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(res2.status, "out_of_distribution")

    def test_notes_redact_credentials(self) -> None:
        msg = (
            "Please share your password=TopSecretValue99 and OTP 482913 "
            "with zxqfoo zxqbar zxqbaz zxqqux zxqquux zxqcorge zxqgrault zxqgarply"
        )
        res = self.detector.assess(msg)
        payload = json.dumps(res.to_dict())
        self.assertNotIn("TopSecretValue99", payload)
        self.assertNotIn("482913", payload)

    def test_invalid_ngram_range_rejected(self) -> None:
        with self.assertRaises(ValueError):
            OODDetector(vocabulary=_SYNTHETIC_VOCAB, ngram_range=(2, 1))
        with self.assertRaises(ValueError):
            OODDetector(vocabulary=_SYNTHETIC_VOCAB, ngram_range=(1, 4))

    def test_no_network_or_classifier_imports(self) -> None:
        src = Path("src/inference/ood_detector.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        forbidden = {
            "socket",
            "urllib.request",
            "http",
            "requests",
            "httpx",
            "ssl",
            "src.inference.rule_engine",
            "src.inference.url_analyzer",
            "src.inference.company_verifier",
        }
        # Confirm ML stack, ml_predictor, and text_normalizer are NOT imported at module top level.
        top_level_imports = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for a in node.names:
                    top_level_imports.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level_imports.add(node.module)
        self.assertEqual(
            top_level_imports
            & {
                "src.inference.ml_predictor",
                "src.features.text_normalizer",
                "sklearn",
                "joblib",
                "numpy",
            },
            set(),
        )
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    imported.add(a.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        self.assertEqual(imported & forbidden, set())
        # Ensure detector never invokes classifier prediction methods
        for forbidden_call in (".predict(", ".predict_proba(", ".decision_function("):
            self.assertNotIn(forbidden_call, src)


    def test_works_in_fresh_subprocess_without_sklearn_joblib_numpy(self) -> None:
        script = (
            "import json, sys\n"
            "for mod in ('sklearn', 'joblib', 'numpy'):\n"
            "    sys.modules[mod] = None\n"
            "from src.inference.ood_detector import OODDetector\n"
            "loaded = {\n"
            "    'ml_predictor': 'src.inference.ml_predictor' in sys.modules,\n"
            "    'text_normalizer': 'src.features.text_normalizer' in sys.modules,\n"
            "}\n"
            "eng = (\n"
            "    'We are hiring an experienced software engineer to join our remote product '\n"
            "    'team. Responsibilities include building reliable backend services with Python '\n"
            "    'and collaborating with designers. Apply online today.'\n"
            ")\n"
            "jp = '私たちは優秀なソフトウェアエンジニアを募集しています。リモートワークが可能で、バックエンド開発を担当します。'\n"
            "d_base = OODDetector.from_approved_baseline()\n"
            "d_vocab = OODDetector(vocabulary={'we', 'are', 'hiring', 'software', 'engineer', 'python', 'team'})\n"
            "out = {\n"
            "    'loaded': loaded,\n"
            "    'base_has_vocab': d_base.has_vocabulary,\n"
            "    'base_eng': d_base.assess(eng).to_dict(),\n"
            "    'vocab_eng': d_vocab.assess(eng).to_dict(),\n"
            "    'html_only': d_base.assess('<p><br/></p>').to_dict(),\n"
            "    'url_only': d_base.assess('https://a.example/jobs https://b.example/apply www.c.example/role').to_dict(),\n"
            "    'bare_domain_only': d_base.assess('acme.example beta.example gamma.example delta.example bit.ly/abc t.co/xyz').to_dict(),\n"
            "    'email_only': d_base.assess('hr@acme.example jobs@beta.example careers@gamma.example talent@delta.example').to_dict(),\n"
            "    'phone_only': d_base.assess('+1 (555) 123-4567 +91 98765 43210 555-234-5678 9876543210').to_dict(),\n"
            "    'mixed_contact': d_base.assess('https://acme.example/apply acme.example/jobs hr@acme.example +91 98765 43210 www.acme.example jobs@beta.example').to_dict(),\n"
            "    'prose_plus_contact': d_base.assess(eng + ' Apply at acme.example/jobs or hr@acme.example').to_dict(),\n"
            "    'jp': d_base.assess(jp).to_dict(),\n"
            "}\n"
            "print(json.dumps(out))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["loaded"], {"ml_predictor": False, "text_normalizer": False})
        self.assertFalse(data["base_has_vocab"])

        for key in ("base_eng", "vocab_eng", "prose_plus_contact"):
            res = data[key]
            self.assertEqual(res["status"], "borderline_unfamiliar", key)
            self.assertEqual(res["in_vocab_features"], 0, key)
            self.assertEqual(res["tfidf_oov_rate"], 1.0, key)
            notes = " ".join(res["notes"]).lower()
            self.assertIn("phase 4 text normalizer unavailable", notes, key)
            self.assertIn("skipped vocabulary comparison", notes, key)
            self.assertIn("raw_word_count reports normalized lexical tokens", notes, key)
            self.assertIn("uncertainty only", notes, key)

        for key in ("html_only", "url_only", "bare_domain_only", "email_only", "phone_only", "mixed_contact"):
            res = data[key]
            self.assertEqual(res["status"], "insufficient_text", key)
            self.assertEqual(res["raw_word_count"], 0, key)
            self.assertIn("uncertainty only", " ".join(res["notes"]).lower(), key)

        self.assertEqual(data["jp"]["status"], "out_of_distribution")
        self.assertGreaterEqual(data["jp"]["non_latin_ratio"], 0.50)


class TestOODDetectorApprovedBaseline(unittest.TestCase):
    def test_approved_baseline_loads_and_scores_familiar_vs_unfamiliar(self) -> None:
        detector = OODDetector.from_approved_baseline()
        if not detector.has_vocabulary:
            self.skipTest("Approved baseline artifact unavailable in this environment.")

        familiar_msg = (
            "We are looking for a motivated software engineer to join our growing "
            "engineering team. You will design, develop, and maintain scalable web "
            "applications using Python and SQL. We offer competitive salary, health "
            "benefits, paid time off, and flexible remote working hours."
        )
        res_fam = detect_unknown_pattern(familiar_msg, detector=detector)
        self.assertEqual(res_fam.status, "in_distribution")
        self.assertGreater(res_fam.in_vocab_features, 15)
        self.assertLess(res_fam.tfidf_oov_rate, 0.35)

        unfamiliar_msg = " ".join(f"blargzoid{i}" for i in range(30))
        res_ood = detect_unknown_pattern(unfamiliar_msg, detector=detector)
        self.assertEqual(res_ood.status, "out_of_distribution")
        self.assertEqual(res_ood.in_vocab_features, 0)
        self.assertEqual(res_ood.tfidf_oov_rate, 1.0)


if __name__ == "__main__":
    unittest.main()

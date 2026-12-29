"""
Unit and integration tests for Phase 7.2 safe ML Predictor.
"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.inference import ml_predictor
from src.inference.ml_predictor import (
    ALLOWED_MODEL_PATHS,
    HybridMLPredictor,
    load_approved_pipeline,
    validate_loaded_pipeline,
)
from src.inference.schemas import (
    LinearSVCScore,
    LogRegScore,
    MAX_MESSAGE_CHARS,
    MLResult,
    PredictionRequest,
)


def _fit_synthetic_pair() -> tuple[Pipeline, Pipeline, int]:
    X_fit = [
        "software engineer python backend api cloud team",
        "backend developer microservices python linux team",
        "senior analyst financial planning reporting office",
        "urgent cash bonus instant wire transfer remote",
        "easy money quick earn urgent bonus payment",
        "registration fee security deposit guaranteed job",
    ]
    y_fit = np.array([0, 0, 0, 1, 1, 1])
    lr_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2))),
            ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
        ]
    ).fit(X_fit, y_fit)
    svc_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2))),
            ("clf", LinearSVC(class_weight="balanced", random_state=42)),
        ]
    ).fit(X_fit, y_fit)
    vocab_size = len(lr_pipe.named_steps["tfidf"].vocabulary_)
    return lr_pipe, svc_pipe, vocab_size


def _write_test_manifest(tmp_dir: Path, lr_path: Path, svc_path: Path, *, vocab_size: int = 50_000) -> Path:
    def _entry(p: Path, default_name: str) -> dict:
        if p.is_file():
            raw = p.read_bytes()
            return {
                "filename": default_name,
                "size_bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
        return {
            "filename": default_name,
            "size_bytes": 1,
            "sha256": "0" * 64,
        }

    manifest_path = tmp_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "baseline_phase": "5.2",
                "provenance": {
                    "metrics_report": "reports/phase5_2_baseline_metrics.json",
                    "split_summary_input_sha256": "219efaca4cfdf16bd02a1044fa5eedfd783810b092a818cd496606def0cdcae7",
                    "expected_vocab_size": vocab_size,
                },
                "verified_runtime_versions": {
                    "python": "3.14.2",
                    "scikit-learn": "1.10.0",
                    "joblib": "1.6.0",
                    "numpy": "2.5.5",
                },
                "artifacts": {
                    "logreg_balanced": _entry(lr_path, "logreg_balanced.joblib"),
                    "linear_svc_balanced": _entry(svc_path, "linear_svc_balanced.joblib"),
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest_path


class TestAllowlistAndValidation(unittest.TestCase):
    def test_rejects_user_supplied_and_non_allowlisted_paths(self) -> None:
        for bad_name in (
            "dummy_most_frequent",
            "logreg_default",
            "../models/baselines/logreg_balanced.joblib",
            "C:/evil/model.joblib",
            "not_a_model",
            "",
        ):
            with self.assertRaises(ValueError):
                load_approved_pipeline(bad_name)

    def test_path_escape_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "logreg_balanced.joblib"
            outside.write_bytes(b"fake")
            with patch.dict(ml_predictor.ALLOWED_MODEL_PATHS, {"logreg_balanced": outside}):
                with self.assertRaises(ValueError):
                    load_approved_pipeline("logreg_balanced")

    def test_missing_artifact_fails_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            missing_lr = tmp_dir / "logreg_balanced.joblib"
            missing_svc = tmp_dir / "linear_svc_balanced.joblib"
            _write_test_manifest(tmp_dir, missing_lr, missing_svc)
            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": missing_lr, "linear_svc_balanced": missing_svc},
                ),
            ):
                with self.assertRaises(FileNotFoundError):
                    load_approved_pipeline("logreg_balanced")

                pred = HybridMLPredictor()
                pred.load_models(strict=False)
                self.assertFalse(pred.is_ready)
                res = pred.predict("Software engineer hiring Python developer.")
                self.assertEqual(res.status, "unavailable")
                self.assertIsNone(res.logreg_balanced)
                self.assertIsNone(res.linear_svc_balanced)

    def test_validates_pipeline_structure_fitted_state_and_dims(self) -> None:
        lr_pipe, svc_pipe, vocab_size = _fit_synthetic_pair()

        # Valid
        _, got_dim = validate_loaded_pipeline(lr_pipe, "logreg_balanced", expected_vocab_size=vocab_size)
        self.assertEqual(got_dim, vocab_size)
        validate_loaded_pipeline(svc_pipe, "linear_svc_balanced", expected_vocab_size=vocab_size)

        # Not a Pipeline
        with self.assertRaises(TypeError):
            validate_loaded_pipeline("not_a_pipeline", "logreg_balanced", expected_vocab_size=vocab_size)

        # Missing step
        with self.assertRaises(ValueError):
            validate_loaded_pipeline(
                Pipeline([("tfidf", lr_pipe.named_steps["tfidf"])]),
                "logreg_balanced",
                expected_vocab_size=vocab_size,
            )

        # Unfitted pipeline
        unfitted = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
        with self.assertRaises(Exception):
            validate_loaded_pipeline(unfitted, "logreg_balanced", expected_vocab_size=vocab_size)

        # Wrong analyzer (char_wb)
        char_pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(analyzer="char_wb")),
                ("clf", LogisticRegression()),
            ]
        ).fit(["legit python engineer", "scam urgent cash fee"], [0, 1])
        with self.assertRaises(ValueError):
            validate_loaded_pipeline(
                char_pipe,
                "logreg_balanced",
                expected_vocab_size=len(char_pipe.named_steps["tfidf"].vocabulary_),
            )

        # Wrong vocab size
        with self.assertRaises(ValueError):
            validate_loaded_pipeline(lr_pipe, "logreg_balanced", expected_vocab_size=vocab_size + 5)

        # Swapped model type (LinearSVC lacks predict_proba)
        with self.assertRaises(TypeError):
            validate_loaded_pipeline(svc_pipe, "logreg_balanced", expected_vocab_size=vocab_size)

        # Mismatched coef_ dimension
        class _BadCoefPipe(LogisticRegression):
            pass

        bad_clf = LogisticRegression().fit([[0.0, 1.0], [1.0, 0.0]], [0, 1])
        bad_pipe = Pipeline([("tfidf", lr_pipe.named_steps["tfidf"]), ("clf", bad_clf)])
        with self.assertRaises(ValueError):
            validate_loaded_pipeline(bad_pipe, "logreg_balanced", expected_vocab_size=vocab_size)


class TestPredictorExecutionAndSafety(unittest.TestCase):
    def test_synthetic_prediction_schema_empty_invalid_and_no_secret_leak(self) -> None:
        lr_pipe, svc_pipe, vocab_size = _fit_synthetic_pair()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path = tmp_dir / "logreg_balanced.joblib"
            svc_path = tmp_dir / "linear_svc_balanced.joblib"
            joblib.dump(lr_pipe, lr_path)
            joblib.dump(svc_pipe, svc_path)
            _write_test_manifest(tmp_dir, lr_path, svc_path, vocab_size=vocab_size)

            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
            ):
                predictor = HybridMLPredictor(expected_vocab_size=vocab_size)
                predictor.load_models(strict=True)
                self.assertTrue(predictor.is_ready)

                # Valid suspicious-like message
                req = PredictionRequest(
                    raw_message="Urgent cash bonus wire money quick earn registration fee!"
                )
                res = predictor.predict_from_request(req)
                self.assertIsInstance(res, MLResult)
                self.assertEqual(res.status, "ok")
                self.assertIsInstance(res.logreg_balanced, LogRegScore)
                self.assertIsInstance(res.linear_svc_balanced, LinearSVCScore)
                self.assertEqual(res.logreg_balanced.score_type, "predict_proba")
                self.assertEqual(res.linear_svc_balanced.score_type, "decision_function")
                self.assertIn("NOT a probability", res.linear_svc_balanced.note)
                self.assertGreaterEqual(res.logreg_balanced.probability_suspicious, 0.0)
                self.assertLessEqual(res.logreg_balanced.probability_suspicious, 1.0)
                self.assertIn(res.model_agreement, {"both_clear", "split_opinion", "both_flagged"})
                joined_notes = " ".join(res.notes)
                self.assertIn("NOT a calibrated real-world fraud probability", joined_notes)
                self.assertIn("hand-chosen heuristic bands", joined_notes)
                self.assertIn("correlated models", joined_notes)
                self.assertIn("NOT independent confirmation", joined_notes)

                # Strict `>` threshold boundary checks (matching scikit-learn predict())
                def _exact_boundary(est, X):
                    if hasattr(est, "predict_proba"):
                        return np.array([0.5]), "predict_proba"
                    return np.array([0.0]), "decision_function"

                with patch.object(ml_predictor, "get_continuous_scores", side_effect=_exact_boundary):
                    boundary_res = predictor.predict("Valid posting text at exact boundary.")
                    self.assertEqual(boundary_res.status, "ok")
                    assert boundary_res.logreg_balanced is not None
                    assert boundary_res.linear_svc_balanced is not None
                    self.assertFalse(boundary_res.logreg_balanced.flagged)
                    self.assertFalse(boundary_res.linear_svc_balanced.flagged)
                    self.assertEqual(boundary_res.model_agreement, "both_clear")

                def _just_above_boundary(est, X):
                    if hasattr(est, "predict_proba"):
                        return np.array([0.5 + 1e-6]), "predict_proba"
                    return np.array([1e-6]), "decision_function"

                with patch.object(ml_predictor, "get_continuous_scores", side_effect=_just_above_boundary):
                    above_res = predictor.predict("Valid posting text just above boundary.")
                    self.assertEqual(above_res.status, "ok")
                    assert above_res.logreg_balanced is not None
                    assert above_res.linear_svc_balanced is not None
                    self.assertTrue(above_res.logreg_balanced.flagged)
                    self.assertTrue(above_res.linear_svc_balanced.flagged)
                    self.assertEqual(above_res.model_agreement, "both_flagged")

                # Partial runtime failure preserves valid LogReg prediction without leaking secret
                secret = "TOP_SECRET_OTP_987654_PASSWORD_ABC"

                def _svc_fails(est, X):
                    if isinstance(est.named_steps["clf"], LinearSVC):
                        raise RuntimeError(f"svc boom {secret}")
                    return np.array([0.65]), "predict_proba"

                with patch.object(ml_predictor, "get_continuous_scores", side_effect=_svc_fails):
                    partial_rt = predictor.predict(f"Legit role password={secret}")
                    self.assertEqual(partial_rt.status, "partial")
                    self.assertIsNotNone(partial_rt.logreg_balanced)
                    self.assertIsNone(partial_rt.linear_svc_balanced)
                    self.assertIsNone(partial_rt.model_agreement)
                    rt_json = json.dumps(partial_rt.to_dict())
                    self.assertNotIn(secret, rt_json)
                    self.assertIn("Partial ML result", " ".join(partial_rt.notes))
                    self.assertIn("linear_svc_balanced prediction failed safely", " ".join(partial_rt.notes))

                # Empty, whitespace, HTML-only, and non-string inputs
                for empty_in in ("", "   \n\t ", "<div><br></div>", None, 12345):
                    er = predictor.predict(empty_in)
                    self.assertEqual(er.status, "skipped_empty")
                    self.assertIsNone(er.logreg_balanced)
                    self.assertIsNone(er.linear_svc_balanced)

                # Oversized message raises without leaking content
                with self.assertRaises(ValueError) as ctx:
                    predictor.predict(secret + ("a" * MAX_MESSAGE_CHARS))
                self.assertNotIn(secret, str(ctx.exception))

                # Both models failing at runtime returns unavailable without leaking secret content
                with patch.object(
                    ml_predictor,
                    "get_continuous_scores",
                    side_effect=RuntimeError(f"boom {secret}"),
                ):
                    err_res = predictor.predict(f"Legit role password={secret}")
                    self.assertEqual(err_res.status, "unavailable")
                    serialized = json.dumps(err_res.to_dict())
                    self.assertNotIn(secret, serialized)

    def test_partial_load_failure_matches_partial_runtime_status(self) -> None:
        lr_pipe, _, vocab_size = _fit_synthetic_pair()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path = tmp_dir / "logreg_balanced.joblib"
            svc_missing = tmp_dir / "linear_svc_balanced.joblib"
            joblib.dump(lr_pipe, lr_path)
            _write_test_manifest(tmp_dir, lr_path, svc_missing, vocab_size=vocab_size)

            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_missing},
                ),
            ):
                predictor = HybridMLPredictor(expected_vocab_size=vocab_size)
                predictor.load_models(strict=False)
                self.assertFalse(predictor.is_ready)
                self.assertEqual(predictor.loaded_models, ("logreg_balanced",))

                res = predictor.predict("Software engineer hiring Python backend developer.")
                self.assertEqual(res.status, "partial")
                self.assertIsNotNone(res.logreg_balanced)
                self.assertIsNone(res.linear_svc_balanced)
                self.assertIsNone(res.model_agreement)
                joined = " ".join(res.notes)
                self.assertIn("linear_svc_balanced unavailable", joined)
                self.assertIn("Partial ML result", joined)
                self.assertIn("NOT a calibrated real-world fraud probability", joined)
                self.assertIn("hand-chosen heuristic bands", joined)

    def test_real_approved_baselines_load_and_predict_distinct_types(self) -> None:
        if not all(p.is_file() for p in ALLOWED_MODEL_PATHS.values()):
            self.skipTest("Approved Phase 5.2 baseline artifacts not present locally.")

        predictor = HybridMLPredictor()
        predictor.load_models(strict=True)
        self.assertTrue(predictor.is_ready)
        self.assertEqual(predictor.loaded_models, ("linear_svc_balanced", "logreg_balanced"))

        # Check legitimate-looking message
        legit_res = predictor.predict(
            "Senior Software Engineer working on Python backend APIs with our engineering team. "
            "Competitive salary, health benefits, and collaborative office environment."
        )
        self.assertEqual(legit_res.status, "ok")
        assert legit_res.logreg_balanced is not None and legit_res.linear_svc_balanced is not None
        self.assertGreaterEqual(legit_res.logreg_balanced.probability_suspicious, 0.0)
        self.assertLessEqual(legit_res.logreg_balanced.probability_suspicious, 1.0)
        self.assertEqual(legit_res.linear_svc_balanced.score_type, "decision_function")
        # Raw SVM margin on clearly legit posting should be negative (not bounded to [0, 1])
        self.assertLess(legit_res.linear_svc_balanced.decision_margin, 0.0)
        payload = legit_res.to_dict()
        encoded = json.dumps(payload)
        self.assertIn("NOT a probability", encoded)
        self.assertEqual(payload["top_terms_filtered"], [])

        # Confirm normalization uses Phase 4 normalize_text (not a duplicate implementation)
        with patch.object(ml_predictor, "normalize_text", wraps=ml_predictor.normalize_text) as spy_norm:
            predictor.predict("Simple job posting description for testing.")
            spy_norm.assert_called_once()
            _, kwargs = spy_norm.call_args
            self.assertEqual(kwargs.get("mode"), "balanced")


if __name__ == "__main__":
    unittest.main()

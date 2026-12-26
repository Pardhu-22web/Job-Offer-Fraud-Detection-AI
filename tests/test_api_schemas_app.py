"""
Unit tests for Phase 8.3 strict Pydantic API schemas and FastAPI app factory.
"""

import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.app import create_app
from src.api.config import APISettings
from src.api.schemas import AnalyzeRequest, AnalyzeResponse
from src.inference.pipeline import HybridDetectionPipeline
from src.inference.schemas import MAX_MESSAGE_CHARS, MAX_SHORT_TEXT_CHARS


class TestAnalyzeRequestSchema(unittest.TestCase):
    def test_valid_minimal_and_full_request_conversion(self) -> None:
        minimal = AnalyzeRequest(raw_message="We are hiring a Python engineer.")
        self.assertIsNone(minimal.claimed_company)
        pred_min = minimal.to_prediction_request()
        self.assertEqual(pred_min.reference_domains, ())

        full = AnalyzeRequest(
            raw_message="Apply at https://careers.example.com/jobs/1",
            claimed_company="  Example Corp  ",
            sender_email="  hr@example.com  ",
            application_url="  https://careers.example.com/jobs/1  ",
        )
        self.assertEqual(full.claimed_company, "Example Corp")
        self.assertEqual(full.sender_email, "hr@example.com")
        self.assertEqual(full.application_url, "https://careers.example.com/jobs/1")
        pred_full = full.to_prediction_request()
        self.assertEqual(pred_full.reference_domains, ())

    def test_blank_optional_fields_become_none(self) -> None:
        req = AnalyzeRequest(
            raw_message="Valid message text.",
            claimed_company="   ",
            sender_email="",
            application_url="\t",
        )
        self.assertIsNone(req.claimed_company)
        self.assertIsNone(req.sender_email)
        self.assertIsNone(req.application_url)

    def test_rejects_invalid_and_unexpected_fields(self) -> None:
        bad_payloads = [
            {},
            {"raw_message": ""},
            {"raw_message": "   \n\t "},
            {"raw_message": "a" * (MAX_MESSAGE_CHARS + 1)},
            {"raw_message": 12345},
            {"raw_message": "Valid", "claimed_company": "x" * (MAX_SHORT_TEXT_CHARS + 1)},
            {"raw_message": "Valid", "sender_email": "x" * (MAX_SHORT_TEXT_CHARS + 1)},
            {"raw_message": "Valid", "application_url": "x" * 2_001},
            {"raw_message": "Valid", "reference_domains": ["acme.com"]},
            {"raw_message": "Valid", "unknown_extra_field": "nope"},
        ]
        for payload in bad_payloads:
            with self.assertRaises(ValidationError, msg=str(payload)[:100]):
                AnalyzeRequest.model_validate(payload)


class TestAnalyzeResponseSchema(unittest.TestCase):
    def test_matches_live_pipeline_output_and_nullable_empty_result(self) -> None:
        pipe = HybridDetectionPipeline.from_approved_baselines(strict=False)

        # Full live result with distinct LR probability vs LinearSVC margin
        live_dict = pipe.analyze(
            AnalyzeRequest(
                raw_message=(
                    "Please pay a $50 registration fee and share your OTP 482913 "
                    "within 2 hours at https://user:pass@evil-login.example/pay."
                ),
                claimed_company="Acme Corp",
                sender_email="hr@other-sender.example",
            ).to_prediction_request()
        ).to_dict()
        parsed_live = AnalyzeResponse.model_validate(live_dict)
        self.assertEqual(parsed_live.model_dump(), live_dict)
        if parsed_live.ml_result.logreg_balanced is not None:
            self.assertEqual(parsed_live.ml_result.logreg_balanced.score_type, "predict_proba")
        if parsed_live.ml_result.linear_svc_balanced is not None:
            self.assertEqual(parsed_live.ml_result.linear_svc_balanced.score_type, "decision_function")
            self.assertIn("NOT a probability", parsed_live.ml_result.linear_svc_balanced.note)

        # Empty/nullable result (logreg_balanced, linear_svc_balanced, model_agreement, claimed_company all None)
        empty_dict = pipe.analyze("   ").to_dict()
        parsed_empty = AnalyzeResponse.model_validate(empty_dict)
        self.assertEqual(parsed_empty.model_dump(), empty_dict)
        self.assertIsNone(parsed_empty.ml_result.logreg_balanced)
        self.assertIsNone(parsed_empty.ml_result.linear_svc_balanced)
        self.assertIsNone(parsed_empty.ml_result.model_agreement)
        self.assertIsNone(parsed_empty.company_findings.claimed_company)

    def test_rejects_partial_drift_swapped_score_type_and_non_finite_floats(self) -> None:
        base_dict = {
            "risk_level": "Low",
            "risk_score": 10,
            "risk_score_note": "Heuristic composite risk score (0-100); not a calibrated fraud probability.",
            "ml_result": {
                "status": "partial",
                "logreg_balanced": {
                    "score_type": "predict_proba",
                    "probability_suspicious": 0.4,
                    "default_threshold": 0.5,
                    "flagged": False,
                    "heuristic_contribution": 0.5,
                },
                "linear_svc_balanced": None,
                "model_agreement": None,
                "top_terms_filtered": [],
                "notes": [],
            },
            "detected_signals": [],
            "url_findings": {
                "urls_found_count": 0,
                "email_domains_found": [],
                "overall_status": "none_found",
                "items": [],
            },
            "company_findings": {
                "claimed_company": None,
                "verification_status": "unknown",
                "checked_domains": [],
                "explanation": "Unknown.",
            },
            "unknown_pattern_check": {
                "status": "in_distribution",
                "raw_word_count": 25,
                "in_vocab_features": 20,
                "tfidf_oov_rate": 0.2,
                "non_latin_ratio": 0.0,
                "notes": [],
            },
            "explanation": "Test explanation.",
            "recommended_user_actions": [],
            "uncertainty_notes": [],
        }
        # Valid partial response passes
        self.assertEqual(AnalyzeResponse.model_validate(base_dict).ml_result.status, "partial")

        # Extra top-level field rejected
        with_extra = dict(base_dict)
        with_extra["unexpected"] = True
        with self.assertRaises(ValidationError):
            AnalyzeResponse.model_validate(with_extra)

        # Swapped score_type rejected
        swapped = json.loads(json.dumps(base_dict))
        swapped["ml_result"]["logreg_balanced"]["score_type"] = "decision_function"
        with self.assertRaises(ValidationError):
            AnalyzeResponse.model_validate(swapped)

        # NaN float rejected
        non_finite = json.loads(json.dumps(base_dict))
        non_finite["ml_result"]["logreg_balanced"]["probability_suspicious"] = float("nan")
        with self.assertRaises(ValidationError):
            AnalyzeResponse.model_validate(non_finite)

        # Invalid authenticity_status rejected
        bad_auth = json.loads(json.dumps(base_dict))
        bad_auth["company_findings"]["authenticity_status"] = "definitely_real"
        with self.assertRaises(ValidationError):
            AnalyzeResponse.model_validate(bad_auth)

        # Extra field inside score_breakdown rejected
        bad_sb = json.loads(json.dumps(base_dict))
        bad_sb["score_breakdown"] = {
            "groups": [
                {"group_id": f"G{i}", "label": "x", "points": 0, "cap": c, "explanation": "x"}
                for i, c in ((1, 45), (2, 15), (3, 20), (4, 10), (5, 10), (6, 0))
            ],
            "raw_group_sum": 0,
            "domain_overlap_adjustment": 0,
            "raw_total_after_overlap": 0,
            "policy_adjustment": 10,
            "policy_adjustment_reason": None,
            "final_score": 10,
            "note": "ok",
            "unexpected": True,
        }
        with self.assertRaises(ValidationError):
            AnalyzeResponse.model_validate(bad_sb)


class TestAppFactoryAndLifespan(unittest.TestCase):
    def test_create_app_does_not_load_models_until_lifespan_startup(self) -> None:
        settings = APISettings(trusted_registry_path=Path("C:/operator/trusted.json"))
        mock_pipeline = MagicMock(spec=HybridDetectionPipeline)
        mock_factory = MagicMock(return_value=mock_pipeline)
        mock_registry = {"example corp": ("example.com",)}
        mock_reg_loader = MagicMock(return_value=mock_registry)

        app = create_app(
            settings=settings,
            pipeline_factory=mock_factory,
            registry_loader=mock_reg_loader,
        )
        self.assertIsInstance(app, FastAPI)
        # Before lifespan runs, neither loader nor factory was called.
        mock_reg_loader.assert_not_called()
        mock_factory.assert_not_called()
        self.assertIsNone(app.state.pipeline)

        with TestClient(app):
            mock_reg_loader.assert_called_once_with(settings.trusted_registry_path)
            mock_factory.assert_called_once_with(
                strict=False,
                trusted_reference_domains=mock_registry,
            )
            self.assertIs(app.state.pipeline, mock_pipeline)
            self.assertIsNone(app.state.startup_error)
            self.assertEqual(app.state.registry_entry_count, 1)

    def test_injected_pipeline_skips_disk_loading(self) -> None:
        injected = MagicMock(spec=HybridDetectionPipeline)
        mock_factory = MagicMock()
        mock_reg_loader = MagicMock()
        app = create_app(
            settings=APISettings(),
            pipeline=injected,
            pipeline_factory=mock_factory,
            registry_loader=mock_reg_loader,
        )
        with TestClient(app):
            self.assertIs(app.state.pipeline, injected)
            mock_factory.assert_not_called()
            mock_reg_loader.assert_not_called()

    def test_startup_failures_do_not_leak_sensitive_paths_or_details(self) -> None:
        secret_path = "C:/secret/private_models/logreg_balanced.joblib"

        # Registry load failure
        app_reg_fail = create_app(
            settings=APISettings(trusted_registry_path=Path(secret_path)),
            registry_loader=MagicMock(side_effect=ValueError(f"bad file at {secret_path}")),
            pipeline_factory=MagicMock(),
        )
        with TestClient(app_reg_fail):
            self.assertIsNone(app_reg_fail.state.pipeline)
            self.assertEqual(app_reg_fail.state.startup_error, "registry_load_failed:ValueError")
            self.assertNotIn(secret_path, app_reg_fail.state.startup_error)

        # Pipeline init failure
        app_pipe_fail = create_app(
            settings=APISettings(),
            registry_loader=MagicMock(return_value={}),
            pipeline_factory=MagicMock(side_effect=RuntimeError(f"cannot read {secret_path}")),
        )
        with TestClient(app_pipe_fail):
            self.assertIsNone(app_pipe_fail.state.pipeline)
            self.assertEqual(app_pipe_fail.state.startup_error, "pipeline_init_failed:RuntimeError")
            self.assertNotIn(secret_path, app_pipe_fail.state.startup_error)

    def test_docs_toggle_and_v1_routes_registered(self) -> None:
        mock_pipeline = MagicMock(spec=HybridDetectionPipeline)
        app_no_docs = create_app(
            settings=APISettings(api_docs_enabled=False),
            pipeline=mock_pipeline,
        )
        self.assertIsNone(app_no_docs.docs_url)
        self.assertIsNone(app_no_docs.redoc_url)
        self.assertIsNone(app_no_docs.openapi_url)

        with TestClient(app_no_docs) as client:
            self.assertEqual(client.get("/docs").status_code, 404)
            self.assertEqual(client.get("/redoc").status_code, 404)
            self.assertEqual(client.get("/openapi.json").status_code, 404)
            self.assertEqual(client.get("/api/v1/health").status_code, 200)
            # Route exists and rejects empty body with 422 (not 404).
            self.assertEqual(
                client.post(
                    "/api/v1/analyze",
                    content=b"{}",
                    headers={"Content-Type": "application/json"},
                ).status_code,
                422,
            )


if __name__ == "__main__":
    unittest.main()

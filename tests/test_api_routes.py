"""
Unit tests for Phase 8.4 versioned FastAPI endpoints (`/api/v1/health`, `/api/v1/analyze`).
"""

import json
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.config import APISettings
from src.api.routes import MAX_VALIDATION_ERRORS
from src.inference.ml_predictor import ALLOWED_MODEL_PATHS, HybridMLPredictor
from src.inference.ood_detector import OODDetector
from src.inference.pipeline import HybridDetectionPipeline
from src.inference.schemas import (
    CompanyFinding,
    LinearSVCScore,
    LogRegScore,
    MLResult,
    PredictionRequest,
    RiskAssessmentResult,
    UnknownPatternResult,
    URLFinding,
)


def _make_sample_result(
    *,
    ml_status: str = "ok",
    risk_level: str = "Low",
    risk_score: int = 10,
    claimed_company: str | None = "Example Corp",
) -> RiskAssessmentResult:
    if ml_status == "ok":
        ml_result = MLResult(
            status="ok",
            logreg_balanced=LogRegScore(
                probability_suspicious=0.25,
                flagged=False,
                heuristic_contribution=0.25,
            ),
            linear_svc_balanced=LinearSVCScore(
                decision_margin=-0.5,
                flagged=False,
                heuristic_contribution=0.25,
            ),
            model_agreement="both_clear",
        )
    elif ml_status == "partial":
        ml_result = MLResult(
            status="partial",
            logreg_balanced=LogRegScore(
                probability_suspicious=0.45,
                flagged=False,
                heuristic_contribution=0.5,
            ),
            linear_svc_balanced=None,
            model_agreement=None,
            notes=("LinearSVC unavailable during prediction.",),
        )
    else:
        ml_result = MLResult(
            status="unavailable",
            notes=("ML predictor unavailable.",),
        )

    return RiskAssessmentResult(
        risk_level=risk_level,  # type: ignore[arg-type]
        risk_score=risk_score,
        ml_result=ml_result,
        url_findings=URLFinding(urls_found_count=0, overall_status="none_found"),
        company_findings=CompanyFinding(
            claimed_company=claimed_company,
            verification_status="unknown",
            explanation="Unverified: no trusted company reference configured.",
        ),
        unknown_pattern_check=UnknownPatternResult(
            status="in_distribution",
            raw_word_count=20,
            in_vocab_features=16,
            tfidf_oov_rate=0.2,
            non_latin_ratio=0.0,
        ),
        explanation="Offline heuristic assessment summary.",
        recommended_user_actions=("Verify independently through official company channels.",),
        uncertainty_notes=("Offline analysis only.",),
    )


class TestHealthEndpoint(unittest.TestCase):
    def test_health_fails_closed_when_readiness_attributes_missing_or_unknown(self) -> None:
        # Stub/mock without internal readiness attributes -> degraded (never fails open to "ok")
        mock_pipeline = MagicMock(spec=HybridDetectionPipeline)
        app_mock = create_app(settings=APISettings(), pipeline=mock_pipeline)
        with TestClient(app_mock) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                resp.json(),
                {
                    "status": "degraded",
                    "pipeline_ready": True,
                    "analysis_mode": "degraded",
                    "api_version": "0.1.0",
                    "startup_status": "ready",
                    "ml_models_ready": None,
                },
            )

        # Unknown/non-bool is_ready state on _ml_predictor -> degraded, ml_models_ready=None
        class _UnknownML:
            is_ready = "maybe"

        class _UnknownPipe:
            _ml_predictor = _UnknownML()
            _ood_detector = OODDetector(vocabulary=["hiring"])

        app_unknown = create_app(settings=APISettings(), pipeline=_UnknownPipe())  # type: ignore[arg-type]
        with TestClient(app_unknown) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "degraded")
            self.assertEqual(body["analysis_mode"], "degraded")
            self.assertIsNone(body["ml_models_ready"])

    def test_health_degraded_for_incomplete_real_pipeline_components(self) -> None:
        # Unloaded ML predictor + vocabulary-less OOD -> degraded
        unloaded_ml = HybridMLPredictor()
        degraded_pipe = HybridDetectionPipeline(
            ml_predictor=unloaded_ml,
            ood_detector=OODDetector(vocabulary=["hiring"]),
        )
        app_degraded = create_app(settings=APISettings(), pipeline=degraded_pipe)
        with TestClient(app_degraded) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "degraded")
            self.assertTrue(body["pipeline_ready"])
            self.assertEqual(body["analysis_mode"], "degraded")
            self.assertEqual(body["ml_models_ready"], False)

        # Missing ML predictor on real pipeline -> degraded
        no_ml_pipe = HybridDetectionPipeline(
            ml_predictor=None,
            ood_detector=OODDetector(vocabulary=["hiring"]),
        )
        app_no_ml = create_app(settings=APISettings(), pipeline=no_ml_pipe)
        with TestClient(app_no_ml) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "degraded")
            self.assertEqual(resp.json()["ml_models_ready"], False)

        # Loaded ML predictor but missing/empty OOD vocabulary -> degraded (ml_models_ready=True)
        ready_ml = MagicMock(spec=HybridMLPredictor)
        ready_ml.is_ready = True
        no_ood_vocab_pipe = HybridDetectionPipeline(
            ml_predictor=ready_ml,
            ood_detector=OODDetector(vocabulary=None),
        )
        app_no_vocab = create_app(settings=APISettings(), pipeline=no_ood_vocab_pipe)
        with TestClient(app_no_vocab) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "degraded")
            self.assertEqual(body["analysis_mode"], "degraded")
            self.assertEqual(body["ml_models_ready"], True)

        # Loaded ML predictor with ood_detector=None -> degraded
        no_ood_pipe = HybridDetectionPipeline(ml_predictor=ready_ml, ood_detector=None)
        app_no_ood = create_app(settings=APISettings(), pipeline=no_ood_pipe)
        with TestClient(app_no_ood) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "degraded")
            self.assertEqual(resp.json()["ml_models_ready"], True)

    def test_health_503_when_pipeline_missing_or_startup_failed_without_leaks(self) -> None:
        secret_path = "C:/private/operator/trusted_registry.json"
        app_reg_fail = create_app(
            settings=APISettings(),
            registry_loader=MagicMock(side_effect=ValueError(f"bad registry at {secret_path}")),
            pipeline_factory=MagicMock(),
        )
        with TestClient(app_reg_fail) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 503)
            body = resp.json()
            self.assertEqual(body["status"], "unavailable")
            self.assertFalse(body["pipeline_ready"])
            self.assertEqual(body["analysis_mode"], "unavailable")
            self.assertEqual(body["startup_status"], "registry_load_failed")
            self.assertEqual(body["ml_models_ready"], False)
            self.assertNotIn(secret_path, resp.text)
            self.assertNotIn("ValueError", resp.text)

        # Pipeline init failure via /api/v1/health
        app_pipe_fail = create_app(
            settings=APISettings(),
            registry_loader=MagicMock(return_value={}),
            pipeline_factory=MagicMock(side_effect=RuntimeError(f"cannot load {secret_path}")),
        )
        with TestClient(app_pipe_fail) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 503)
            body = resp.json()
            self.assertEqual(body["status"], "unavailable")
            self.assertEqual(body["startup_status"], "pipeline_init_failed")
            self.assertNotIn(secret_path, resp.text)
            self.assertNotIn("RuntimeError", resp.text)

        # Explicitly missing pipeline (e.g., before startup / cleared state)
        app_missing = create_app(settings=APISettings(), pipeline=MagicMock(spec=HybridDetectionPipeline))
        app_missing.state.pipeline = None
        client_no_lifespan = TestClient(app_missing)
        resp = client_no_lifespan.get("/api/v1/health")
        self.assertEqual(resp.status_code, 503)
        self.assertEqual(resp.json()["startup_status"], "not_initialized")
        self.assertFalse(resp.json()["pipeline_ready"])


class TestAnalyzeEndpoint(unittest.TestCase):
    def test_valid_analyze_calls_pipeline_once_and_blocks_reference_injection(self) -> None:
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        pipeline.analyze.return_value = _make_sample_result(ml_status="ok")
        app = create_app(settings=APISettings(), pipeline=pipeline)

        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/analyze",
                json={
                    "raw_message": "We are hiring a backend software engineer.",
                    "claimed_company": "  Example Corp  ",
                    "sender_email": "hr@example.com",
                    "application_url": "https://careers.example.com/jobs/1",
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["risk_level"], "Low")
            self.assertEqual(body["risk_score"], 10)
            self.assertIn("not a calibrated fraud probability", body["risk_score_note"])
            self.assertEqual(body["ml_result"]["logreg_balanced"]["score_type"], "predict_proba")
            self.assertEqual(body["ml_result"]["linear_svc_balanced"]["score_type"], "decision_function")
            self.assertIn("NOT a probability", body["ml_result"]["linear_svc_balanced"]["note"])

            pipeline.analyze.assert_called_once()
            arg = pipeline.analyze.call_args.args[0]
            self.assertIsInstance(arg, PredictionRequest)
            self.assertEqual(arg.reference_domains, ())
            self.assertEqual(arg.claimed_company, "Example Corp")

    def test_partial_and_nullable_results_serialize_cleanly(self) -> None:
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        pipeline.analyze.return_value = _make_sample_result(
            ml_status="partial",
            claimed_company=None,
        )
        app = create_app(settings=APISettings(), pipeline=pipeline)

        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/analyze",
                json={"raw_message": "Software internship opening."},
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["ml_result"]["status"], "partial")
            self.assertIsNotNone(body["ml_result"]["logreg_balanced"])
            self.assertIsNone(body["ml_result"]["linear_svc_balanced"])
            self.assertIsNone(body["ml_result"]["model_agreement"])
            self.assertIsNone(body["company_findings"]["claimed_company"])

    def test_validation_errors_return_422_without_echoing_sensitive_input(self) -> None:
        secret = "SUPER_SECRET_OTP_948271_DO_NOT_ECHO"
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        app = create_app(settings=APISettings(), pipeline=pipeline)

        with TestClient(app) as client:
            # Public reference_domains rejected
            r_ref = client.post(
                "/api/v1/analyze",
                json={
                    "raw_message": f"Valid message with {secret}",
                    "reference_domains": ["acme.com"],
                },
            )
            self.assertEqual(r_ref.status_code, 422)
            self.assertNotIn(secret, r_ref.text)
            self.assertNotIn('"input"', r_ref.text)

            # Normal validation error keeps known field loc and omits input/ctx
            r_blank = client.post("/api/v1/analyze", json={"raw_message": "   \n\t  "})
            self.assertEqual(r_blank.status_code, 422)
            blank_detail = r_blank.json()["detail"]
            self.assertEqual(blank_detail["errors"][0]["loc"], ["raw_message"])
            self.assertNotIn('"input"', r_blank.text)
            self.assertNotIn('"ctx"', r_blank.text)
            self.assertNotIn("truncated", blank_detail)

            # Empty raw_message rejected
            r_empty = client.post("/api/v1/analyze", json={"raw_message": ""})
            self.assertEqual(r_empty.status_code, 422)
            self.assertNotIn('"input"', r_empty.text)

            # Non-string raw_message rejected
            r_type = client.post("/api/v1/analyze", json={"raw_message": 123456})
            self.assertEqual(r_type.status_code, 422)
            self.assertNotIn("123456", r_type.text)
            self.assertNotIn('"input"', r_type.text)
            self.assertNotIn('"ctx"', r_type.text)

            # Error-list amplification + arbitrary caller-supplied key name redaction
            secret_key = "SECRET_KEY_TOKEN_ABC123"
            many_keys = {"raw_message": "Valid offer.", secret_key: "x"}
            for idx in range(1_000):
                many_keys[f"extra_key_{idx}"] = idx
            r_many = client.post("/api/v1/analyze", json=many_keys)
            self.assertEqual(r_many.status_code, 422)
            self.assertNotIn(secret_key, r_many.text)
            self.assertNotIn("extra_key_0", r_many.text)
            self.assertNotIn('"input"', r_many.text)
            self.assertNotIn('"ctx"', r_many.text)
            many_detail = r_many.json()["detail"]
            self.assertEqual(len(many_detail["errors"]), MAX_VALIDATION_ERRORS)
            self.assertTrue(many_detail["truncated"])
            self.assertEqual(many_detail["omitted_count"], 1_001 - MAX_VALIDATION_ERRORS)
            self.assertEqual(many_detail["errors"][0]["loc"], ["<unexpected_field>"])

            # Malformed JSON, duplicate keys, NaN constant, and non-UTF8 bytes
            for raw_bytes in (
                f'{{"raw_message": "{secret}'.encode("utf-8"),
                b'{"raw_message": "a", "raw_message": "b"}',
                b'{"raw_message": NaN}',
                b"\xff\xfe\x00\x01",
                b"",
            ):
                r_bad = client.post(
                    "/api/v1/analyze",
                    content=raw_bytes,
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(r_bad.status_code, 422)
                self.assertNotIn(secret, r_bad.text)

            pipeline.analyze.assert_not_called()

    def test_content_type_and_docs_routes_unaffected(self) -> None:
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        # Disable rate limiting here so 13+ content-type cases can run on one app instance.
        app = create_app(
            settings=APISettings(api_docs_enabled=True, rate_limit_enabled=False),
            pipeline=pipeline,
        )

        with TestClient(app) as client:
            for ct in (
                None,
                "text/plain",
                "application/x-www-form-urlencoded",
                "multipart/form-data; boundary=abc",
                "application/json; charset=latin-1",
                'application/json; charset="utf-8',
                'application/json; charset=utf-8"',
                'application/json; charset="',
                "application/json; charset=utf-8; charset=latin-1",
                "application/json-patch+json",
            ):
                headers = {} if ct is None else {"Content-Type": ct}
                resp = client.post("/api/v1/analyze", content=b'{"raw_message":"hi"}', headers=headers)
                self.assertEqual(resp.status_code, 415, msg=f"content-type={ct!r}")

            # Duplicate Content-Type headers rejected with 415
            r_dup_ct = client.post(
                "/api/v1/analyze",
                content=b'{"raw_message":"hi"}',
                headers=[
                    ("Content-Type", "application/json"),
                    ("Content-Type", "text/plain"),
                ],
            )
            self.assertEqual(r_dup_ct.status_code, 415)

            # Explicit UTF-8 JSON charset (unquoted and properly quoted) is allowed
            pipeline.analyze.return_value = _make_sample_result()
            for valid_ct in (
                "application/json; charset=utf-8",
                'application/json; charset="UTF-8"',
            ):
                r_utf8 = client.post(
                    "/api/v1/analyze",
                    content=json.dumps({"raw_message": "Hiring engineer."}).encode("utf-8"),
                    headers={"Content-Type": valid_ct},
                )
                self.assertEqual(r_utf8.status_code, 200, msg=f"content-type={valid_ct!r}")

            # Docs & OpenAPI routes are unaffected and include AnalyzeRequest schema
            self.assertEqual(client.get("/docs").status_code, 200)
            openapi = client.get("/openapi.json")
            self.assertEqual(openapi.status_code, 200)
            paths = openapi.json()["paths"]
            self.assertIn("/api/v1/health", paths)
            self.assertIn("/api/v1/analyze", paths)
            req_schema = paths["/api/v1/analyze"]["post"]["requestBody"]["content"]["application/json"]["schema"]
            self.assertIn("raw_message", req_schema["properties"])
            self.assertNotIn("reference_domains", req_schema["properties"])

    def test_oversized_and_multibyte_utf8_body_returns_413(self) -> None:
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        # Disable rate limiting here so 12+ body-size boundary cases can run on one app instance.
        settings = APISettings(max_request_body_bytes=1_024, rate_limit_enabled=False)
        app = create_app(settings=settings, pipeline=pipeline)

        with TestClient(app) as client:
            # ASCII body over 1,024 bytes -> 413
            oversized_ascii = json.dumps({"raw_message": "a" * 1_100}).encode("utf-8")
            self.assertGreater(len(oversized_ascii), 1_024)
            r_ascii = client.post(
                "/api/v1/analyze",
                content=oversized_ascii,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_ascii.status_code, 413)

            # Multibyte UTF-8: 300 emoji chars < 1,024 characters, but > 1,200 UTF-8 bytes -> 413
            emoji_text = "😀" * 300
            self.assertLess(len(emoji_text), 1_024)
            multibyte_body = json.dumps({"raw_message": emoji_text}, ensure_ascii=False).encode("utf-8")
            self.assertGreater(len(multibyte_body), 1_024)
            r_utf8 = client.post(
                "/api/v1/analyze",
                content=multibyte_body,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_utf8.status_code, 413)

            # True streamed/chunked body (no Content-Length) exceeding limit -> 413
            def _chunked_stream():
                for _ in range(4):
                    yield b"x" * 400

            r_chunked = client.post(
                "/api/v1/analyze",
                content=_chunked_stream(),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_chunked.status_code, 413)

            # Spoofed small Content-Length with oversized body -> still 413
            r_spoofed = client.post(
                "/api/v1/analyze",
                content=oversized_ascii,
                headers={"Content-Type": "application/json", "Content-Length": "10"},
            )
            self.assertEqual(r_spoofed.status_code, 413)

            # Oversized Content-Length header with empty/small body -> 413 without reading stream
            r_big_cl = client.post(
                "/api/v1/analyze",
                content=b"{}",
                headers={"Content-Type": "application/json", "Content-Length": "999999"},
            )
            self.assertEqual(r_big_cl.status_code, 413)

            # Invalid Content-Length headers (non-numeric, negative, signed, conflicting dup) -> 422
            for bad_cl in ("abc", "-1", "+10"):
                r_bad_len = client.post(
                    "/api/v1/analyze",
                    content=b'{"raw_message":"hi"}',
                    headers={"Content-Type": "application/json", "Content-Length": bad_cl},
                )
                self.assertEqual(r_bad_len.status_code, 422, msg=f"content-length={bad_cl!r}")

            # Non-ASCII digit (latin-1 '²' -> isdigit() True, isascii() False) via direct ASGI call
            import asyncio

            async def _send_non_ascii_cl() -> int:
                sent_body = False
                statuses: list[int] = []

                async def receive() -> dict:
                    nonlocal sent_body
                    if not sent_body:
                        sent_body = True
                        return {"type": "http.request", "body": b'{"raw_message":"hi"}', "more_body": False}
                    return {"type": "http.disconnect"}

                async def send(msg: dict) -> None:
                    if msg["type"] == "http.response.start":
                        statuses.append(msg["status"])

                scope = {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": "/api/v1/analyze",
                    "raw_path": b"/api/v1/analyze",
                    "query_string": b"",
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", b"\xb2"),
                    ],
                }
                await app(scope, receive, send)
                return statuses[0]

            self.assertEqual(asyncio.run(_send_non_ascii_cl()), 422)

            r_dup_cl = client.post(
                "/api/v1/analyze",
                content=b'{"raw_message":"hi"}',
                headers=[
                    ("Content-Type", "application/json"),
                    ("Content-Length", "20"),
                    ("Content-Length", "25"),
                ],
            )
            self.assertEqual(r_dup_cl.status_code, 422)

            pipeline.analyze.assert_not_called()

            # Exact max_bytes boundary succeeds (ASCII)
            pipeline.analyze.return_value = _make_sample_result()
            prefix = b'{"raw_message":"'
            suffix = b'"}'
            exact_body = prefix + b"a" * (1_024 - len(prefix) - len(suffix)) + suffix
            self.assertEqual(len(exact_body), 1_024)
            r_exact = client.post(
                "/api/v1/analyze",
                content=exact_body,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_exact.status_code, 200)
            pipeline.analyze.assert_called_once()

            # Exact max_bytes boundary succeeds (multibyte UTF-8: 4-byte emoji + ASCII pad)
            pad_budget = 1_024 - len(prefix) - len(suffix)
            emoji_count = pad_budget // 4
            ascii_pad = pad_budget % 4
            exact_utf8_msg = ("😀" * emoji_count) + ("a" * ascii_pad)
            exact_utf8_body = json.dumps(
                {"raw_message": exact_utf8_msg},
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            self.assertEqual(len(exact_utf8_body), 1_024)
            self.assertLess(len(exact_utf8_msg), 1_024)
            r_exact_utf8 = client.post(
                "/api/v1/analyze",
                content=exact_utf8_body,
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r_exact_utf8.status_code, 200)

            # Unrelated route is not intercepted by /analyze content-type/size checks
            r_404 = client.post(
                "/api/v1/does-not-exist",
                content=b"plain text",
                headers={"Content-Type": "text/plain"},
            )
            self.assertEqual(r_404.status_code, 404)

    def test_uninitialized_pipeline_and_startup_error_return_503(self) -> None:
        app = create_app(settings=APISettings(), pipeline=MagicMock(spec=HybridDetectionPipeline))
        app.state.pipeline = None
        client = TestClient(app)
        resp = client.post("/api/v1/analyze", json={"raw_message": "Valid offer text."})
        self.assertEqual(resp.status_code, 503)
        self.assertNotIn("Valid offer text.", resp.text)

        # Startup error must also block /analyze even if pipeline is non-None
        app_err = create_app(settings=APISettings(), pipeline=MagicMock(spec=HybridDetectionPipeline))
        app_err.state.pipeline = MagicMock(spec=HybridDetectionPipeline)
        app_err.state.startup_error = "pipeline_init_failed:RuntimeError"
        resp_err = TestClient(app_err).post("/api/v1/analyze", json={"raw_message": "Valid offer text."})
        self.assertEqual(resp_err.status_code, 503)
        self.assertNotIn("RuntimeError", resp_err.text)

    def test_response_schema_validation_failure_returns_safe_500(self) -> None:
        secret = "INTERNAL_MODEL_DUMP_SECRET_99"
        bad_result = MagicMock()
        bad_result.to_dict.return_value = {"unexpected_secret": secret, "risk_score": 999}
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        pipeline.analyze.return_value = bad_result
        app = create_app(settings=APISettings(), pipeline=pipeline)

        with self.assertLogs("src.api.routes", level="ERROR") as log_ctx:
            with TestClient(app) as client:
                resp = client.post("/api/v1/analyze", json={"raw_message": "Valid offer text."})
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.json(), {"detail": "Internal analysis error."})
        self.assertNotIn(secret, resp.text)
        self.assertNotIn(secret, "\n".join(log_ctx.output))

    def test_internal_exception_returns_500_without_leaking_message_or_secret(self) -> None:
        secret = "PRIVATE_USER_PASSWORD_XYZ789"
        pipeline = MagicMock(spec=HybridDetectionPipeline)
        pipeline.analyze.side_effect = RuntimeError(f"boom exposing {secret} and C:/secret/model.joblib")
        app = create_app(settings=APISettings(), pipeline=pipeline)

        with self.assertLogs("src.api.routes", level="ERROR") as log_ctx:
            with TestClient(app) as client:
                resp = client.post(
                    "/api/v1/analyze",
                    json={"raw_message": f"Offer mentioning {secret}"},
                )
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.json(), {"detail": "Internal analysis error."})
        self.assertNotIn(secret, resp.text)
        self.assertNotIn("RuntimeError", resp.text)
        self.assertNotIn("model.joblib", resp.text)

        joined_logs = "\n".join(log_ctx.output)
        self.assertIn("RuntimeError", joined_logs)
        self.assertNotIn(secret, joined_logs)
        self.assertNotIn("model.joblib", joined_logs)

    def test_real_pipeline_smoke_test_end_to_end(self) -> None:
        if not all(p.is_file() for p in ALLOWED_MODEL_PATHS.values()):
            self.skipTest(
                "Approved baseline .joblib artifacts not present locally; "
                "skipping real-pipeline API smoke test."
            )
        real_pipe = HybridDetectionPipeline.from_approved_baselines(strict=False)
        app = create_app(settings=APISettings(), pipeline=real_pipe)
        with TestClient(app) as client:
            health = client.get("/api/v1/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")
            self.assertTrue(health.json()["ml_models_ready"])

            resp = client.post(
                "/api/v1/analyze",
                json={
                    "raw_message": (
                        "Please pay a $50 registration fee and send your OTP 991122 "
                        "via WhatsApp immediately."
                    ),
                    "claimed_company": "Acme Corp",
                },
            )
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["risk_level"], "High")
            self.assertNotIn("991122", resp.text)


if __name__ == "__main__":
    unittest.main()

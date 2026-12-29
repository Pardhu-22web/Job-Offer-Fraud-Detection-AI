"""
Unit and integration tests for Phase 10.8A model artifact integrity
verification and `FAIL_ON_DEGRADED_STARTUP` behavior.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.config import APISettings
from src.inference import ml_predictor
from src.inference.ml_predictor import (
    ALLOWED_MODEL_PATHS,
    HybridMLPredictor,
    load_approved_pipeline,
    load_model_manifest,
)
from src.inference.ood_detector import OODDetector
from src.inference.pipeline import HybridDetectionPipeline


def _build_manifest_dict(
    lr_bytes: bytes,
    svc_bytes: bytes,
    *,
    vocab_size: int = 50_000,
) -> dict:
    return {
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
            "logreg_balanced": {
                "filename": "logreg_balanced.joblib",
                "size_bytes": len(lr_bytes),
                "sha256": hashlib.sha256(lr_bytes).hexdigest(),
            },
            "linear_svc_balanced": {
                "filename": "linear_svc_balanced.joblib",
                "size_bytes": len(svc_bytes),
                "sha256": hashlib.sha256(svc_bytes).hexdigest(),
            },
        },
    }


def _write_temp_env(tmp_dir: Path, lr_bytes: bytes, svc_bytes: bytes) -> tuple[Path, Path, Path]:
    lr_path = tmp_dir / "logreg_balanced.joblib"
    svc_path = tmp_dir / "linear_svc_balanced.joblib"
    manifest_path = tmp_dir / "manifest.json"
    lr_path.write_bytes(lr_bytes)
    svc_path.write_bytes(svc_bytes)
    manifest_path.write_text(
        json.dumps(_build_manifest_dict(lr_bytes, svc_bytes)),
        encoding="utf-8",
    )
    return lr_path, svc_path, manifest_path


class TestModelArtifactIntegrity(unittest.TestCase):
    def test_approved_real_artifacts_pass_manifest_and_load(self) -> None:
        if not all(p.is_file() for p in ALLOWED_MODEL_PATHS.values()):
            self.skipTest("Approved baseline .joblib artifacts not present locally.")
        specs = load_model_manifest()
        self.assertEqual(set(specs.keys()), {"logreg_balanced", "linear_svc_balanced"})

        lr_pipe, lr_dim = load_approved_pipeline("logreg_balanced")
        svc_pipe, svc_dim = load_approved_pipeline("linear_svc_balanced")
        self.assertIsNotNone(lr_pipe)
        self.assertIsNotNone(svc_pipe)
        self.assertEqual(lr_dim, 50_000)
        self.assertEqual(svc_dim, 50_000)

    def test_one_byte_modification_rejected_before_joblib_load(self) -> None:
        orig_lr = b"approved-logreg-bytes-0123456789"
        orig_svc = b"approved-svc-bytes-0123456789"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path, svc_path, _ = _write_temp_env(tmp_dir, orig_lr, orig_svc)
            # Flip exactly one byte without changing size.
            tampered = bytearray(orig_lr)
            tampered[0] ^= 0xFF
            lr_path.write_bytes(bytes(tampered))

            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertIn("digest mismatch", str(ctx.exception))
                self.assertNotIn(str(tmp_dir), str(ctx.exception))

    def test_size_mismatch_and_missing_file_rejected_before_joblib_load(self) -> None:
        orig_lr = b"approved-logreg-bytes"
        orig_svc = b"approved-svc-bytes"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path, svc_path, _ = _write_temp_env(tmp_dir, orig_lr, orig_svc)

            # Padded file -> size mismatch
            lr_path.write_bytes(orig_lr + b"X")
            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertIn("size mismatch", str(ctx.exception))
                self.assertNotIn(str(tmp_dir), str(ctx.exception))

            # Missing file -> FileNotFoundError
            lr_path.unlink()
            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(FileNotFoundError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertNotIn(str(tmp_dir), str(ctx.exception))

    def test_strict_manifest_schema_rejections(self) -> None:
        lr_bytes = b"lr-data"
        svc_bytes = b"svc-data"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path, svc_path, manifest_path = _write_temp_env(tmp_dir, lr_bytes, svc_bytes)
            base_manifest = _build_manifest_dict(lr_bytes, svc_bytes)

            def _assert_rejected(content: str, *, expected_exc=ValueError) -> None:
                manifest_path.write_text(content, encoding="utf-8")
                with (
                    patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                    patch.dict(
                        ml_predictor.ALLOWED_MODEL_PATHS,
                        {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                    ),
                    patch.object(ml_predictor.joblib, "load") as mock_load,
                ):
                    with self.assertRaises(expected_exc) as ctx:
                        load_approved_pipeline("logreg_balanced")
                    mock_load.assert_not_called()
                    self.assertNotIn(str(tmp_dir), str(ctx.exception))

            # Missing manifest
            manifest_path.unlink()
            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(FileNotFoundError):
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()

            # Duplicate JSON key
            _assert_rejected(
                json.dumps(base_manifest)[:-1] + ', "schema_version": 1}'
            )
            # Malformed JSON
            _assert_rejected("{not-valid-json")

            # Wrong schema_version / bool / float schema_version
            bad_ver = dict(base_manifest, schema_version=2)
            _assert_rejected(json.dumps(bad_ver))
            bool_ver = dict(base_manifest, schema_version=True)
            _assert_rejected(json.dumps(bool_ver))
            float_ver = dict(base_manifest, schema_version=1.0)
            _assert_rejected(json.dumps(float_ver))

            # Non-standard JSON constant (NaN)
            _assert_rejected(
                json.dumps(base_manifest).replace('"schema_version": 1', '"schema_version": NaN', 1)
            )

            # Unexpected top-level field
            extra_top = dict(base_manifest, unexpected="evil")
            _assert_rejected(json.dumps(extra_top))

            # Unknown model entry in artifacts
            extra_model = json.loads(json.dumps(base_manifest))
            extra_model["artifacts"]["dummy_most_frequent"] = {
                "filename": "dummy_most_frequent.joblib",
                "size_bytes": 10,
                "sha256": "0" * 64,
            }
            _assert_rejected(json.dumps(extra_model))

            # Unexpected / traversal filename
            bad_filename = json.loads(json.dumps(base_manifest))
            bad_filename["artifacts"]["logreg_balanced"]["filename"] = "../evil.joblib"
            _assert_rejected(json.dumps(bad_filename))

            # Extra field inside artifact entry
            extra_entry_field = json.loads(json.dumps(base_manifest))
            extra_entry_field["artifacts"]["logreg_balanced"]["extra"] = 1
            _assert_rejected(json.dumps(extra_entry_field))

            # Uppercase / malformed / trailing-newline sha256
            bad_sha = json.loads(json.dumps(base_manifest))
            bad_sha["artifacts"]["logreg_balanced"]["sha256"] = bad_sha["artifacts"]["logreg_balanced"]["sha256"].upper()
            _assert_rejected(json.dumps(bad_sha))
            nl_sha = json.loads(json.dumps(base_manifest))
            nl_sha["artifacts"]["logreg_balanced"]["sha256"] = nl_sha["artifacts"]["logreg_balanced"]["sha256"] + "\n"
            _assert_rejected(json.dumps(nl_sha))

            # Bool size_bytes
            bool_size = json.loads(json.dumps(base_manifest))
            bool_size["artifacts"]["logreg_balanced"]["size_bytes"] = True
            _assert_rejected(json.dumps(bool_size))

    def test_read_oserror_does_not_leak_absolute_path(self) -> None:
        lr_bytes = b"lr-oserror-test"
        svc_bytes = b"svc-oserror-test"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            lr_path, svc_path, _ = _write_temp_env(tmp_dir, lr_bytes, svc_bytes)
            with (
                patch.object(ml_predictor, "BASELINES_DIR", tmp_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_path, "linear_svc_balanced": svc_path},
                ),
                patch.object(
                    ml_predictor.os,
                    "open",
                    side_effect=PermissionError(f"denied {lr_path}"),
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertNotIn(str(tmp_dir), str(ctx.exception))

    def test_rejects_symlinks_for_manifest_and_model_artifact(self) -> None:
        lr_bytes = b"lr-symlink-test"
        svc_bytes = b"svc-symlink-test"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outside = tmp_dir / "outside"
            outside.mkdir()
            real_lr = outside / "real_lr.joblib"
            real_lr.write_bytes(lr_bytes)
            real_manifest = outside / "real_manifest.json"
            real_manifest.write_text(
                json.dumps(_build_manifest_dict(lr_bytes, svc_bytes)),
                encoding="utf-8",
            )

            model_dir = tmp_dir / "baselines"
            model_dir.mkdir()
            lr_link = model_dir / "logreg_balanced.joblib"
            svc_path = model_dir / "linear_svc_balanced.joblib"
            svc_path.write_bytes(svc_bytes)
            manifest_link = model_dir / "manifest.json"

            try:
                os.symlink(real_manifest, manifest_link)
            except (OSError, NotImplementedError):
                # Fallback when Windows lacks symlink privilege: verify lstat/is_symlink check.
                with (
                    patch.object(ml_predictor, "BASELINES_DIR", model_dir),
                    patch.object(Path, "is_symlink", return_value=True),
                    patch.object(ml_predictor.joblib, "load") as mock_load,
                ):
                    with self.assertRaises(ValueError) as ctx:
                        load_model_manifest(model_dir)
                    mock_load.assert_not_called()
                    self.assertIn("symbolic link", str(ctx.exception))
                return

            with (
                patch.object(ml_predictor, "BASELINES_DIR", model_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_link, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertIn("symbolic link", str(ctx.exception))

            manifest_link.unlink()
            manifest_link.write_text(
                json.dumps(_build_manifest_dict(lr_bytes, svc_bytes)),
                encoding="utf-8",
            )
            os.symlink(real_lr, lr_link)
            with (
                patch.object(ml_predictor, "BASELINES_DIR", model_dir),
                patch.dict(
                    ml_predictor.ALLOWED_MODEL_PATHS,
                    {"logreg_balanced": lr_link, "linear_svc_balanced": svc_path},
                ),
                patch.object(ml_predictor.joblib, "load") as mock_load,
            ):
                with self.assertRaises(ValueError) as ctx:
                    load_approved_pipeline("logreg_balanced")
                mock_load.assert_not_called()
                self.assertIn("symbolic link", str(ctx.exception))

    def test_runtime_versions_are_informational_only(self) -> None:
        lr_bytes = b"lr-info-only"
        svc_bytes = b"svc-info-only"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            _write_temp_env(tmp_dir, lr_bytes, svc_bytes)
            manifest_path = tmp_dir / "manifest.json"
            data = _build_manifest_dict(lr_bytes, svc_bytes)
            data["verified_runtime_versions"]["scikit-learn"] = "9.9.9-info"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")

            # Strict schema passes and does NOT reject differing informational version strings.
            specs = load_model_manifest(tmp_dir)
            self.assertIn("logreg_balanced", specs)


class TestFailOnDegradedStartup(unittest.TestCase):
    def test_default_false_preserves_degraded_and_503_startup_behavior(self) -> None:
        degraded_pipe = HybridDetectionPipeline(
            ml_predictor=HybridMLPredictor(),
            ood_detector=OODDetector(vocabulary=["hiring"]),
        )
        app_deg = create_app(
            settings=APISettings(fail_on_degraded_startup=False),
            pipeline=degraded_pipe,
        )
        with TestClient(app_deg) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "degraded")

        app_reg_fail = create_app(
            settings=APISettings(fail_on_degraded_startup=False),
            registry_loader=MagicMock(side_effect=ValueError("bad registry")),
            pipeline_factory=MagicMock(),
        )
        with TestClient(app_reg_fail) as client:
            self.assertEqual(client.get("/api/v1/health").status_code, 503)

    def test_true_aborts_startup_on_registry_init_or_degraded_pipeline(self) -> None:
        secret = "C:/private/secret_registry.json"

        # 1. Registry failure aborts startup without leaking path.
        app_reg = create_app(
            settings=APISettings(fail_on_degraded_startup=True),
            registry_loader=MagicMock(side_effect=ValueError(f"bad {secret}")),
            pipeline_factory=MagicMock(),
        )
        with self.assertRaises(RuntimeError) as ctx_reg:
            with TestClient(app_reg):
                pass
        self.assertNotIn(secret, str(ctx_reg.exception))

        # 2. Pipeline init failure passes strict=True and aborts startup.
        mock_factory = MagicMock(side_effect=ValueError(f"corrupt {secret}"))
        app_init = create_app(
            settings=APISettings(fail_on_degraded_startup=True),
            registry_loader=MagicMock(return_value={}),
            pipeline_factory=mock_factory,
        )
        with self.assertRaises(RuntimeError) as ctx_init:
            with TestClient(app_init):
                pass
        mock_factory.assert_called_once_with(strict=True, trusted_reference_domains={})
        self.assertNotIn(secret, str(ctx_init.exception))

        # 3. Degraded returned pipeline (unloaded ML) aborts startup.
        degraded_pipe = HybridDetectionPipeline(
            ml_predictor=HybridMLPredictor(),
            ood_detector=OODDetector(vocabulary=["hiring"]),
        )
        app_deg_factory = create_app(
            settings=APISettings(fail_on_degraded_startup=True),
            registry_loader=MagicMock(return_value={}),
            pipeline_factory=MagicMock(return_value=degraded_pipe),
        )
        with self.assertRaises(RuntimeError):
            with TestClient(app_deg_factory):
                pass

        # 4. Degraded injected pipeline (missing OOD vocab) aborts startup.
        ready_ml = MagicMock()
        ready_ml.is_ready = True
        no_vocab_pipe = HybridDetectionPipeline(
            ml_predictor=ready_ml,
            ood_detector=OODDetector(vocabulary=None),
        )
        app_no_vocab = create_app(
            settings=APISettings(fail_on_degraded_startup=True),
            pipeline=no_vocab_pipe,
        )
        with self.assertRaises(RuntimeError):
            with TestClient(app_no_vocab):
                pass

        # 5. Healthy pipeline starts normally even when flag is True.
        healthy_pipe = HybridDetectionPipeline(
            ml_predictor=ready_ml,
            ood_detector=OODDetector(vocabulary=["hiring"]),
        )
        app_ok = create_app(
            settings=APISettings(fail_on_degraded_startup=True),
            pipeline=healthy_pipe,
        )
        with TestClient(app_ok) as client:
            resp = client.get("/api/v1/health")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["status"], "ok")


if __name__ == "__main__":
    unittest.main()

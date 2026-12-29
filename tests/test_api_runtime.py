"""
Unit tests for Phase 8.5 local Uvicorn launcher (`src/api/main.py`).
"""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from src.api import main as api_main


class TestAPIRuntimeLauncher(unittest.TestCase):
    def test_import_does_not_load_models_or_create_fastapi_app(self) -> None:
        self.assertFalse(hasattr(api_main, "app"))

        probe = (
            "import joblib, sys; "
            "joblib.load = lambda *a, **k: (_ for _ in ()).throw(AssertionError('joblib.load called')); "
            "import src.api.main as m; "
            "assert not hasattr(m, 'app'), 'module-level app found'; "
            "assert 'fastapi' not in sys.modules, 'fastapi imported eagerly'; "
            "assert 'src.inference.pipeline' not in sys.modules, 'pipeline imported eagerly'; "
            "print('OK')"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            completed.returncode,
            0,
            msg=f"stdout={completed.stdout!r} stderr={completed.stderr!r}",
        )
        self.assertEqual(completed.stdout.strip(), "OK")

    def test_main_calls_uvicorn_run_with_factory_and_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch("src.api.main.uvicorn.run") as mock_run:
                api_main.main()
        mock_run.assert_called_once_with(
            "src.api.app:create_app",
            factory=True,
            host="127.0.0.1",
            port=8000,
            proxy_headers=False,
        )

    def test_main_respects_custom_host_and_port_env_vars(self) -> None:
        with patch.dict(
            os.environ,
            {"API_HOST": "0.0.0.0", "API_PORT": "9090"},
            clear=True,
        ):
            with patch("src.api.main.uvicorn.run") as mock_run:
                api_main.main()
        mock_run.assert_called_once_with(
            "src.api.app:create_app",
            factory=True,
            host="0.0.0.0",
            port=9090,
            proxy_headers=False,
        )

    def test_main_propagates_config_validation_errors(self) -> None:
        with patch.dict(os.environ, {"API_PORT": "not-a-port"}, clear=True):
            with patch("src.api.main.uvicorn.run") as mock_run:
                with self.assertRaises(ValueError):
                    api_main.main()
        mock_run.assert_not_called()

        with patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": "*"}, clear=True):
            with patch("src.api.main.uvicorn.run") as mock_run:
                with self.assertRaises(ValueError):
                    api_main.main()
        mock_run.assert_not_called()


if __name__ == "__main__":
    unittest.main()

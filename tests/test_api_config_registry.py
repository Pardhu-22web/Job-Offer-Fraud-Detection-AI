"""
Unit tests for Phase 8.2 API configuration and operator trusted registry loader.
"""

from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import tempfile
import unittest

from src.api.config import (
    DEFAULT_ANALYZE_RATE_LIMIT_BURST,
    DEFAULT_ANALYZE_RATE_LIMIT_RPM,
    DEFAULT_API_DOCS_ENABLED,
    DEFAULT_API_HOST,
    DEFAULT_API_PORT,
    DEFAULT_CORS_ALLOWED_ORIGINS,
    DEFAULT_FAIL_ON_DEGRADED_STARTUP,
    DEFAULT_HEALTH_RATE_LIMIT_BURST,
    DEFAULT_HEALTH_RATE_LIMIT_RPM,
    DEFAULT_HSTS_ENABLED,
    DEFAULT_MAX_CONCURRENT_ANALYSES,
    DEFAULT_MAX_REQUEST_BODY_BYTES,
    DEFAULT_RATE_LIMIT_ENABLED,
    DEFAULT_RATE_LIMIT_MAX_CLIENTS,
    DEFAULT_TRUSTED_PROXY_CIDRS,
    APISettings,
    load_api_settings,
)
from src.api.registry import load_trusted_reference_registry
from src.inference.pipeline import HybridDetectionPipeline


class TestAPIConfig(unittest.TestCase):
    def test_defaults_and_immutability(self) -> None:
        settings = load_api_settings({})
        self.assertIsInstance(settings, APISettings)
        self.assertEqual(settings.api_host, DEFAULT_API_HOST)
        self.assertEqual(settings.api_port, DEFAULT_API_PORT)
        self.assertEqual(settings.cors_allowed_origins, DEFAULT_CORS_ALLOWED_ORIGINS)
        self.assertEqual(settings.max_request_body_bytes, DEFAULT_MAX_REQUEST_BODY_BYTES)
        self.assertEqual(settings.max_request_body_bytes, 262_144)
        self.assertIsNone(settings.trusted_registry_path)
        self.assertEqual(settings.api_docs_enabled, DEFAULT_API_DOCS_ENABLED)
        self.assertEqual(settings.fail_on_degraded_startup, DEFAULT_FAIL_ON_DEGRADED_STARTUP)
        self.assertFalse(settings.fail_on_degraded_startup)
        self.assertEqual(settings.rate_limit_enabled, DEFAULT_RATE_LIMIT_ENABLED)
        self.assertEqual(settings.analyze_rate_limit_rpm, DEFAULT_ANALYZE_RATE_LIMIT_RPM)
        self.assertEqual(settings.analyze_rate_limit_burst, DEFAULT_ANALYZE_RATE_LIMIT_BURST)
        self.assertEqual(settings.health_rate_limit_rpm, DEFAULT_HEALTH_RATE_LIMIT_RPM)
        self.assertEqual(settings.health_rate_limit_burst, DEFAULT_HEALTH_RATE_LIMIT_BURST)
        self.assertEqual(settings.rate_limit_max_clients, DEFAULT_RATE_LIMIT_MAX_CLIENTS)
        self.assertEqual(settings.max_concurrent_analyses, DEFAULT_MAX_CONCURRENT_ANALYSES)
        self.assertEqual(settings.trusted_proxy_cidrs, DEFAULT_TRUSTED_PROXY_CIDRS)
        self.assertEqual(settings.trusted_proxy_cidrs, ())
        self.assertEqual(settings.hsts_enabled, DEFAULT_HSTS_ENABLED)
        self.assertFalse(settings.hsts_enabled)
        with self.assertRaises(FrozenInstanceError):
            settings.api_port = 9000  # type: ignore[misc]

    def test_custom_valid_settings_and_ignores_legacy_model_path(self) -> None:
        settings = load_api_settings(
            {
                "API_HOST": "0.0.0.0",
                "API_PORT": "8080",
                "CORS_ALLOWED_ORIGINS": "http://localhost:5173, https://App.Example.com/ , http://localhost:5173",
                "MAX_REQUEST_BODY_BYTES": "131072",
                "TRUSTED_REGISTRY_PATH": "trusted.json",
                "API_DOCS_ENABLED": "false",
                "FAIL_ON_DEGRADED_STARTUP": "true",
                "RATE_LIMIT_ENABLED": "false",
                "ANALYZE_RATE_LIMIT_RPM": "60",
                "ANALYZE_RATE_LIMIT_BURST": "15",
                "HEALTH_RATE_LIMIT_RPM": "240",
                "HEALTH_RATE_LIMIT_BURST": "40",
                "RATE_LIMIT_MAX_CLIENTS": "5000",
                "MAX_CONCURRENT_ANALYSES": "4",
                "TRUSTED_PROXY_CIDRS": "127.0.0.1/32, 10.0.0.5/8, 10.0.0.0/8, ::ffff:192.0.2.1/128",
                "HSTS_ENABLED": "true",
                "MODEL_ARTIFACT_PATH": "C:/evil/arbitrary_model.joblib",
            }
        )
        self.assertEqual(settings.api_host, "0.0.0.0")
        self.assertEqual(settings.api_port, 8080)
        self.assertEqual(
            settings.cors_allowed_origins,
            ("http://localhost:5173", "https://app.example.com"),
        )
        self.assertEqual(settings.max_request_body_bytes, 131_072)
        self.assertIsInstance(settings.trusted_registry_path, Path)
        self.assertFalse(settings.api_docs_enabled)
        self.assertTrue(settings.fail_on_degraded_startup)
        self.assertFalse(settings.rate_limit_enabled)
        self.assertEqual(settings.analyze_rate_limit_rpm, 60)
        self.assertEqual(settings.analyze_rate_limit_burst, 15)
        self.assertEqual(settings.health_rate_limit_rpm, 240)
        self.assertEqual(settings.health_rate_limit_burst, 40)
        self.assertEqual(settings.rate_limit_max_clients, 5000)
        self.assertEqual(settings.max_concurrent_analyses, 4)
        self.assertEqual(settings.trusted_proxy_cidrs, ("127.0.0.1/32", "10.0.0.0/8", "192.0.2.1/32"))
        self.assertTrue(settings.hsts_enabled)
        self.assertFalse(hasattr(settings, "model_artifact_path"))

    def test_invalid_config_values_raise(self) -> None:
        invalid_envs = [
            {"API_HOST": "127.0.0.1 evil"},
            {"API_HOST": "http://127.0.0.1"},
            {"API_HOST": "127.0.0.1/path"},
            {"API_HOST": "localhost:8000"},
            {"API_HOST": "[::1]"},
            {"API_HOST": "-badhost"},
            {"API_HOST": "badhost-"},
            {"API_HOST": "a..b"},
            {"API_PORT": "0"},
            {"API_PORT": "65536"},
            {"API_PORT": "abc"},
            {"API_PORT": "-5"},
            {"API_PORT": "\u0668\u0660\u0668\u0660"},  # Arabic-Indic digits
            {"MAX_REQUEST_BODY_BYTES": "512"},
            {"MAX_REQUEST_BODY_BYTES": "99999999"},
            {"MAX_REQUEST_BODY_BYTES": "huge"},
            {"MAX_REQUEST_BODY_BYTES": "\u0661\u0660\u0662\u0664"},  # Arabic-Indic digits
            {"CORS_ALLOWED_ORIGINS": "*"},
            {"CORS_ALLOWED_ORIGINS": "https://*.example.com"},
            {"CORS_ALLOWED_ORIGINS": "https://example.com:0"},
            {"CORS_ALLOWED_ORIGINS": "https://example.com:"},
            {"CORS_ALLOWED_ORIGINS": "https://[::1]:"},
            {"CORS_ALLOWED_ORIGINS": "https://example.com:65536"},
            {"CORS_ALLOWED_ORIGINS": "ftp://example.com"},
            {"CORS_ALLOWED_ORIGINS": "https://example.com/path"},
            {"CORS_ALLOWED_ORIGINS": "https://example.com?a=1"},
            {"CORS_ALLOWED_ORIGINS": "https://user:pass@example.com"},
            {"CORS_ALLOWED_ORIGINS": "http://localhost:5173,"},
            {"API_DOCS_ENABLED": "maybe"},
            {"FAIL_ON_DEGRADED_STARTUP": "maybe"},
            {"RATE_LIMIT_ENABLED": "maybe"},
            {"HSTS_ENABLED": "maybe"},
            {"ANALYZE_RATE_LIMIT_RPM": "0"},
            {"ANALYZE_RATE_LIMIT_RPM": "6001"},
            {"ANALYZE_RATE_LIMIT_RPM": "\u0663\u0660"},
            {"ANALYZE_RATE_LIMIT_BURST": "0"},
            {"HEALTH_RATE_LIMIT_RPM": "0"},
            {"HEALTH_RATE_LIMIT_BURST": "1001"},
            {"RATE_LIMIT_MAX_CLIENTS": "99"},
            {"MAX_CONCURRENT_ANALYSES": "0"},
            {"MAX_CONCURRENT_ANALYSES": "65"},
            {"TRUSTED_PROXY_CIDRS": "0.0.0.0/0"},
            {"TRUSTED_PROXY_CIDRS": "::/0"},
            {"TRUSTED_PROXY_CIDRS": "::ffff:0:0/96"},
            {"TRUSTED_PROXY_CIDRS": "not-a-cidr"},
            {"TRUSTED_PROXY_CIDRS": "10.0.0.0/8,"},
            {"TRUSTED_REGISTRY_PATH": "bad\x00path.json"},
        ]
        for env in invalid_envs:
            with self.assertRaises(ValueError, msg=str(env)):
                load_api_settings(env)

        with self.assertRaises(ValueError):
            APISettings(api_port=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            APISettings(max_request_body_bytes=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            APISettings(max_concurrent_analyses=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            APISettings(analyze_rate_limit_rpm=True)  # type: ignore[arg-type]

        # Valid IPv4, bare IPv6, and DNS hostnames + IPv6 CORS origin accepted
        ipv6_settings = load_api_settings(
            {
                "API_HOST": "::1",
                "CORS_ALLOWED_ORIGINS": "https://[::1]:5173, https://app.example.com:443",
            }
        )
        self.assertEqual(ipv6_settings.api_host, "::1")
        self.assertEqual(
            ipv6_settings.cors_allowed_origins,
            ("https://[::1]:5173", "https://app.example.com:443"),
        )
        self.assertEqual(load_api_settings({"API_HOST": "api.internal.example"}).api_host, "api.internal.example")
        self.assertEqual(load_api_settings({"API_HOST": "127.0.0.1"}).api_host, "127.0.0.1")

    def test_dotenv_not_auto_loaded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("API_PORT=9999\n", encoding="utf-8")
            settings = load_api_settings({})
            self.assertEqual(settings.api_port, DEFAULT_API_PORT)


class TestTrustedRegistryLoader(unittest.TestCase):
    def test_empty_or_unconfigured_returns_empty_dict(self) -> None:
        self.assertEqual(load_trusted_reference_registry(None), {})
        self.assertEqual(load_trusted_reference_registry(""), {})
        self.assertEqual(load_trusted_reference_registry("   "), {})

    def test_valid_registry_loads_normalizes_and_integrates_with_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            reg_path = Path(tmp) / "registry.json"
            reg_path.write_text(
                json.dumps(
                    {
                        "  Example   Corp ": ["EXAMPLE.COM.", "careers.example.com", "example.com"],
                        "example corp": ["jobs.example.com"],
                    }
                ),
                encoding="utf-8",
            )
            registry = load_trusted_reference_registry(reg_path)
            self.assertEqual(
                registry,
                {"example corp": ("example.com", "careers.example.com", "jobs.example.com")},
            )
            # Confirm direct shape compatibility with HybridDetectionPipeline
            pipe = HybridDetectionPipeline(trusted_reference_domains=registry)
            self.assertIsNotNone(pipe)

    def test_missing_or_directory_or_oversized_registry_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                load_trusted_reference_registry(tmp_path / "does_not_exist.json")
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(tmp_path)

            big_file = tmp_path / "big.json"
            big_file.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(big_file, max_file_bytes=1)

    def test_malformed_json_and_invalid_structures_raise(self) -> None:
        bad_payloads = [
            "{not valid json",
            '["example.com"]',
            '{"": ["example.com"]}',
            '{"Example Corp": "example.com"}',
            '{"Example Corp": []}',
            '{"Example Corp": [123]}',
            '{"Acme": ["acme.com"], "Acme": ["evil.com"]}',  # exact duplicate JSON key
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, content in enumerate(bad_payloads):
                p = Path(tmp) / f"bad_{idx}.json"
                p.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError, msg=content):
                    load_trusted_reference_registry(p)

            # Invalid UTF-8 bytes
            bad_utf8 = Path(tmp) / "bad_utf8.json"
            bad_utf8.write_bytes(b"\xff\xfe{}")
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(bad_utf8)

            # UTF-8 BOM is rejected cleanly by strict UTF-8 JSON parsing
            bom = Path(tmp) / "bom.json"
            bom.write_bytes(b'\xef\xbb\xbf{"Acme": ["acme.com"]}')
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(bom)

            # Max company count boundary
            too_many_cos = Path(tmp) / "many_cos.json"
            too_many_cos.write_text(
                json.dumps({f"Corp{i}": [f"c{i}.example.com"] for i in range(4)}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(too_many_cos, max_companies=3)

            # Max domains per company (single and merged case-variant keys)
            merged_over = Path(tmp) / "merged_over.json"
            merged_over.write_text(
                json.dumps(
                    {
                        "Acme": [f"d{i}.example.com" for i in range(30)],
                        "acme": [f"e{i}.example.com" for i in range(30)],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_trusted_reference_registry(merged_over)

            # Valid punycode IDN domain still accepted
            puny = Path(tmp) / "puny.json"
            puny.write_text(json.dumps({"IDN Corp": ["xn--pple-43d.com"]}), encoding="utf-8")
            self.assertEqual(
                load_trusted_reference_registry(puny),
                {"idn corp": ("xn--pple-43d.com",)},
            )

    def test_invalid_and_free_webmail_domains_rejected(self) -> None:
        bad_domains = [
            "",
            "example.com\n",
            "example.com\t",
            "https://example.com",
            "example.com/path",
            "example.com:8080",
            "example.com?a=1",
            "hr@example.com",
            "*.example.com",
            "localhost",
            "192.168.1.1",
            "-bad.example.com",
            "bad-.example.com",
            "example.123",
            "gmail.com",
            "gmail.co.uk",
            "hotmail.co.uk",
            "yahoo.com.au",
            "outlook.in",
            "protonmail.ch",
            "mail.outlook.com",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, dom in enumerate(bad_domains):
                p = Path(tmp) / f"dom_{idx}.json"
                p.write_text(json.dumps({"Example Corp": [dom]}), encoding="utf-8")
                with self.assertRaises(ValueError, msg=dom):
                    load_trusted_reference_registry(p)

    def test_free_webmail_parity_across_registry_verifier_and_pipeline(self) -> None:
        from src.inference.company_verifier import _is_free_email_domain
        from src.inference.domain_constants import FREE_WEBMAIL_DOMAINS, is_free_webmail_domain
        from src.inference.pipeline import _is_usable_non_free_domain

        regional_providers = (
            "gmail.co.uk",
            "yahoo.com.au",
            "outlook.in",
            "hotmail.co.uk",
            "protonmail.ch",
        )
        for dom in regional_providers:
            self.assertIn(dom, FREE_WEBMAIL_DOMAINS, dom)

        with tempfile.TemporaryDirectory() as tmp:
            for idx, dom in enumerate(sorted(FREE_WEBMAIL_DOMAINS) + ["mail.outlook.in", "sub.gmail.co.uk"]):
                self.assertTrue(is_free_webmail_domain(dom), dom)
                self.assertTrue(_is_free_email_domain(dom), dom)
                self.assertFalse(_is_usable_non_free_domain(dom), dom)
                p = Path(tmp) / f"parity_{idx}.json"
                p.write_text(json.dumps({"Example Corp": [dom]}), encoding="utf-8")
                with self.assertRaises(ValueError, msg=dom):
                    load_trusted_reference_registry(p)

    def test_fastapi_stack_imports_under_current_python(self) -> None:
        for mod_name in ("fastapi", "uvicorn", "pydantic", "starlette", "httpx"):
            mod = __import__(mod_name)
            self.assertTrue(hasattr(mod, "__version__"), mod_name)


if __name__ == "__main__":
    unittest.main()

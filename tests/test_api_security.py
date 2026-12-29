"""
Unit and integration tests for Phase 10.7 API security hardening (H1 + H2).
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.config import APISettings
from src.api.security import (
    RateLimitRule,
    TokenBucketRateLimiter,
    parse_trusted_proxy_networks,
    resolve_client_key,
)
from src.inference.pipeline import HybridDetectionPipeline
from tests.test_api_routes import _make_sample_result


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _asgi_request(
    app,
    *,
    method: str,
    path: str,
    client: tuple[str, int] | None = ("198.51.100.10", 54321),
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"",
    root_path: str = "",
) -> tuple[int, dict[str, str], bytes]:
    req_headers = list(headers or [])
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            for k, v in message.get("headers", ()):
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "root_path": root_path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": req_headers,
        "client": client,
        "server": ("testserver", 80),
    }
    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


class TestClientIPResolution(unittest.TestCase):
    def test_ignores_forwarded_headers_without_trusted_proxy(self) -> None:
        scope = {
            "client": ("198.51.100.5", 40000),
            "headers": [
                (b"x-forwarded-for", b"203.0.113.9"),
                (b"x-real-ip", b"203.0.113.10"),
                (b"forwarded", b"for=203.0.113.11"),
            ],
        }
        self.assertEqual(resolve_client_key(scope, ()), "ip4:198.51.100.5")

    def test_ignores_forwarded_headers_from_untrusted_peer(self) -> None:
        trusted = parse_trusted_proxy_networks(("10.0.0.0/8",))
        scope = {
            "client": ("198.51.100.5", 40000),
            "headers": [(b"x-forwarded-for", b"203.0.113.9")],
        }
        self.assertEqual(resolve_client_key(scope, trusted), "ip4:198.51.100.5")

    def test_trusted_proxy_walks_right_to_left_and_fails_closed(self) -> None:
        trusted = parse_trusted_proxy_networks(("10.0.0.0/8", "172.16.0.0/12"))

        # Spoofed left-most value must be ignored; first untrusted from right wins.
        scope_spoofed = {
            "client": ("10.1.2.3", 50000),
            "headers": [(b"x-forwarded-for", b"1.1.1.1, 203.0.113.42, 172.16.5.4")],
        }
        self.assertEqual(resolve_client_key(scope_spoofed, trusted), "ip4:203.0.113.42")

        # Multiple X-Forwarded-For header lines joined in order.
        scope_multi = {
            "client": ("10.1.2.3", 50000),
            "headers": [
                (b"x-forwarded-for", b"1.2.3.4"),
                (b"x-forwarded-for", b"203.0.113.88, 10.9.9.9"),
            ],
        }
        self.assertEqual(resolve_client_key(scope_multi, trusted), "ip4:203.0.113.88")

        # Malformed hop fails closed to direct peer IP.
        scope_bad = {
            "client": ("10.1.2.3", 50000),
            "headers": [(b"x-forwarded-for", b"203.0.113.42, not-an-ip, 172.16.0.1")],
        }
        self.assertEqual(resolve_client_key(scope_bad, trusted), "ip4:10.1.2.3")

        # All hops trusted falls back to direct peer IP.
        scope_all_trusted = {
            "client": ("10.1.2.3", 50000),
            "headers": [(b"x-forwarded-for", b"172.16.1.1, 10.0.0.2")],
        }
        self.assertEqual(resolve_client_key(scope_all_trusted, trusted), "ip4:10.1.2.3")

    def test_ipv4_mapped_ipv6_and_ipv6_prefix_and_missing_client(self) -> None:
        trusted = parse_trusted_proxy_networks(("127.0.0.0/8",))
        scope_mapped = {
            "client": ("::ffff:127.0.0.1", 50000),
            "headers": [(b"x-forwarded-for", b"::ffff:203.0.113.7")],
        }
        self.assertEqual(resolve_client_key(scope_mapped, trusted), "ip4:203.0.113.7")

        # Two addresses within the same /64 share one bucket.
        k1 = resolve_client_key({"client": ("2001:db8:abcd:0001::1", 50000)}, ())
        k2 = resolve_client_key({"client": ("2001:db8:abcd:0001::ffff", 50000)}, ())
        k3 = resolve_client_key({"client": ("2001:db8:abcd:0002::1", 50000)}, ())
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)

        # Missing or non-IP client falls back to shared "unknown" bucket.
        self.assertEqual(resolve_client_key({"client": None}, ()), "unknown")
        self.assertEqual(resolve_client_key({"client": ("not-an-ip", 1)}, ()), "unknown")

    def test_rejects_zone_id_on_ipv4_and_xff_and_normalizes_mapped_proxy_cidr(self) -> None:
        # Direct IPv4 peer with % suffix must NOT parse as valid IPv4.
        self.assertEqual(
            resolve_client_key({"client": ("198.51.100.5%eth0", 50000)}, ()),
            "unknown",
        )
        # Trusted proxy CIDR specified in IPv4-mapped IPv6 form matches unwrapped IPv4 peer.
        mapped_trusted = parse_trusted_proxy_networks(("::ffff:127.0.0.1/128",))
        scope_ok = {
            "client": ("127.0.0.1", 50000),
            "headers": [(b"x-forwarded-for", b"203.0.113.5")],
        }
        self.assertEqual(resolve_client_key(scope_ok, mapped_trusted), "ip4:203.0.113.5")

        # XFF hops with % suffixes (IPv4 or IPv6) fail closed to direct peer IP.
        scope_bad_v4 = {
            "client": ("127.0.0.1", 50000),
            "headers": [(b"x-forwarded-for", b"203.0.113.5%garbage")],
        }
        self.assertEqual(resolve_client_key(scope_bad_v4, mapped_trusted), "ip4:127.0.0.1")
        scope_bad_v6 = {
            "client": ("127.0.0.1", 50000),
            "headers": [(b"x-forwarded-for", b"fe80::1%eth0")],
        }
        self.assertEqual(resolve_client_key(scope_bad_v6, mapped_trusted), "ip4:127.0.0.1")


class TestTokenBucketRateLimiter(unittest.TestCase):
    def test_burst_refill_and_retry_after(self) -> None:
        clock = _FakeClock()
        limiter = TokenBucketRateLimiter(
            rules=(RateLimitRule(name="analyze", rpm=30, burst=2),),
            clock=clock,
        )
        self.assertTrue(limiter.check("analyze", "c1").allowed)
        self.assertTrue(limiter.check("analyze", "c1").allowed)

        denied = limiter.check("analyze", "c1")
        self.assertFalse(denied.allowed)
        self.assertEqual(denied.retry_after_seconds, 2)  # 30 rpm => 1 token every 2s

        # Other client unaffected.
        self.assertTrue(limiter.check("analyze", "c2").allowed)

        # Advance 1.5s -> still denied with Retry-After: 1
        clock.advance(1.5)
        still_denied = limiter.check("analyze", "c1")
        self.assertFalse(still_denied.allowed)
        self.assertEqual(still_denied.retry_after_seconds, 1)

        # Advance 0.5s -> 1 token refilled
        clock.advance(0.5)
        self.assertTrue(limiter.check("analyze", "c1").allowed)

    def test_bounded_memory_eviction_and_separate_policies(self) -> None:
        clock = _FakeClock()
        limiter = TokenBucketRateLimiter(
            rules=(
                RateLimitRule(name="analyze", rpm=60, burst=2),
                RateLimitRule(name="health", rpm=60, burst=2),
            ),
            max_clients=3,
            clock=clock,
        )
        for i in range(10):
            limiter.check("analyze", f"ip4:198.51.100.{i}")
        self.assertLessEqual(limiter.bucket_size("analyze"), 3)

        # Separate policy bucket unaffected by analyze churn.
        self.assertTrue(limiter.check("health", "ip4:198.51.100.1").allowed)
        self.assertEqual(limiter.bucket_size("health"), 1)

    def test_clock_rollback_does_not_grant_extra_refill(self) -> None:
        clock = _FakeClock(start=200.0)
        limiter = TokenBucketRateLimiter(
            rules=(RateLimitRule(name="analyze", rpm=30, burst=1),),
            clock=clock,
        )
        self.assertTrue(limiter.check("analyze", "c1").allowed)
        self.assertFalse(limiter.check("analyze", "c1").allowed)
        # Simulate backwards clock jump then return to 200.0 -> still denied (no free refill).
        clock.advance(-10.0)
        self.assertFalse(limiter.check("analyze", "c1").allowed)
        clock.advance(10.0)
        self.assertFalse(limiter.check("analyze", "c1").allowed)
        # Wait full 2.0s refill interval -> admitted again.
        clock.advance(2.0)
        self.assertTrue(limiter.check("analyze", "c1").allowed)


class TestRateLimitAndSecurityMiddleware(unittest.TestCase):
    def _make_app(
        self,
        *,
        settings: APISettings | None = None,
        clock: _FakeClock | None = None,
        pipeline: HybridDetectionPipeline | None = None,
    ):
        resolved_settings = settings or APISettings(
            cors_allowed_origins=("http://localhost:5173",),
            analyze_rate_limit_rpm=30,
            analyze_rate_limit_burst=2,
            health_rate_limit_rpm=60,
            health_rate_limit_burst=2,
        )
        limiter = TokenBucketRateLimiter(
            rules=(
                RateLimitRule(
                    name="analyze",
                    rpm=resolved_settings.analyze_rate_limit_rpm,
                    burst=resolved_settings.analyze_rate_limit_burst,
                ),
                RateLimitRule(
                    name="health",
                    rpm=resolved_settings.health_rate_limit_rpm,
                    burst=resolved_settings.health_rate_limit_burst,
                ),
            ),
            max_clients=resolved_settings.rate_limit_max_clients,
            clock=clock or time.monotonic,
        )
        if pipeline is None:
            pipeline = MagicMock(spec=HybridDetectionPipeline)
            pipeline.analyze.return_value = _make_sample_result()
        app = create_app(settings=resolved_settings, pipeline=pipeline, rate_limiter=limiter)
        # Raw ASGI helper bypasses FastAPI lifespan, so mirror initialized state.
        app.state.pipeline = pipeline
        return app, pipeline

    def _assert_base_security_headers(self, headers: dict[str, str], *, hsts: bool = False) -> None:
        self.assertEqual(headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(headers.get("x-frame-options"), "DENY")
        self.assertEqual(headers.get("referrer-policy"), "no-referrer")
        self.assertEqual(headers.get("permissions-policy"), "camera=(), microphone=(), geolocation=()")
        self.assertEqual(headers.get("x-permitted-cross-domain-policies"), "none")
        self.assertNotIn("cross-origin-resource-policy", headers)
        if hsts:
            self.assertEqual(
                headers.get("strict-transport-security"),
                "max-age=31536000; includeSubDomains",
            )
        else:
            self.assertNotIn("strict-transport-security", headers)

    def test_analyze_429_preserves_cors_and_security_headers_and_skips_pipeline(self) -> None:
        clock = _FakeClock()
        app, pipeline = self._make_app(clock=clock)
        body = json.dumps({"raw_message": "Software engineer role."}).encode("utf-8")
        req_headers = [
            (b"content-type", b"application/json"),
            (b"origin", b"http://localhost:5173"),
        ]

        async def _run():
            # Preflight OPTIONS must NOT consume analyze quota and must have security headers.
            opt_status, opt_headers, _ = await _asgi_request(
                app,
                method="OPTIONS",
                path="/api/v1/analyze",
                headers=[
                    (b"origin", b"http://localhost:5173"),
                    (b"access-control-request-method", b"POST"),
                    (b"access-control-request-headers", b"content-type"),
                ],
            )
            self.assertEqual(opt_status, 200)
            self._assert_base_security_headers(opt_headers)

            # First 2 requests succeed (burst=2).
            for _ in range(2):
                st, hdrs, _ = await _asgi_request(
                    app, method="POST", path="/api/v1/analyze", headers=req_headers, body=body
                )
                self.assertEqual(st, 200)
                self._assert_base_security_headers(hdrs)
                self.assertEqual(hdrs.get("cache-control"), "no-store")
                self.assertEqual(hdrs.get("pragma"), "no-cache")
                self.assertEqual(hdrs.get("content-security-policy"), "default-src 'none'; frame-ancestors 'none'")

            # 3rd request (including trailing-slash path) is rejected with 429 before body/pipeline.
            st_429, hdrs_429, raw_429 = await _asgi_request(
                app,
                method="POST",
                path="/api/v1/analyze/",
                headers=req_headers + [(b"x-forwarded-for", b"203.0.113.99")],  # spoof attempt ignored
                body=b"x" * 1_000_000,
            )
            self.assertEqual(st_429, 429)
            self._assert_base_security_headers(hdrs_429)
            self.assertEqual(hdrs_429.get("cache-control"), "no-store")
            self.assertEqual(hdrs_429.get("pragma"), "no-cache")
            self.assertEqual(hdrs_429.get("access-control-allow-origin"), "http://localhost:5173")
            self.assertIn("Retry-After", hdrs_429.get("access-control-expose-headers", ""))
            self.assertGreaterEqual(int(hdrs_429["retry-after"]), 1)
            self.assertEqual(
                json.loads(raw_429),
                {"detail": "Too many requests. Please wait before trying again."},
            )
            self.assertNotIn("198.51.100.10", raw_429.decode("utf-8"))

            # Health remains accessible even when analyze quota is exhausted.
            st_h, hdrs_h, _ = await _asgi_request(app, method="GET", path="/api/v1/health")
            self.assertEqual(st_h, 200)
            self._assert_base_security_headers(hdrs_h)
            self.assertEqual(hdrs_h.get("cache-control"), "no-store")

        asyncio.run(_run())
        self.assertEqual(pipeline.analyze.call_count, 2)

    def test_health_rate_limit_independent_and_unmatched_routes_not_limited(self) -> None:
        clock = _FakeClock()
        app, _ = self._make_app(clock=clock)

        async def _run():
            for _ in range(2):
                st, _, _ = await _asgi_request(app, method="GET", path="/api/v1/health")
                self.assertEqual(st, 200)
            st_429, hdrs_429, _ = await _asgi_request(app, method="GET", path="/api/v1/health")
            self.assertEqual(st_429, 429)
            self._assert_base_security_headers(hdrs_429)
            self.assertGreaterEqual(int(hdrs_429["retry-after"]), 1)

            # Unrelated 404 route is not rate-limited but still carries security headers.
            for _ in range(5):
                st_404, hdrs_404, _ = await _asgi_request(app, method="GET", path="/api/v1/unknown")
                self.assertEqual(st_404, 404)
                self._assert_base_security_headers(hdrs_404)
                self.assertEqual(hdrs_404.get("cache-control"), "no-store")

        asyncio.run(_run())

    def test_security_headers_on_error_statuses_docs_and_hsts_opt_in(self) -> None:
        app, pipeline = self._make_app(
            settings=APISettings(
                api_docs_enabled=True,
                hsts_enabled=True,
                max_request_body_bytes=1_024,
                analyze_rate_limit_burst=20,
                health_rate_limit_burst=20,
            )
        )
        with TestClient(app) as client:
            # 415
            r415 = client.post("/api/v1/analyze", content=b"hi", headers={"Content-Type": "text/plain"})
            self.assertEqual(r415.status_code, 415)
            self._assert_base_security_headers({k.lower(): v for k, v in r415.headers.items()}, hsts=True)
            self.assertEqual(r415.headers.get("cache-control"), "no-store")

            # 413
            r413 = client.post(
                "/api/v1/analyze",
                content=b'{"raw_message":"' + b"a" * 1_100 + b'"}',
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(r413.status_code, 413)
            self._assert_base_security_headers({k.lower(): v for k, v in r413.headers.items()}, hsts=True)
            self.assertEqual(r413.headers.get("cache-control"), "no-store")

            # 422
            r422 = client.post("/api/v1/analyze", json={})
            self.assertEqual(r422.status_code, 422)
            self._assert_base_security_headers({k.lower(): v for k, v in r422.headers.items()}, hsts=True)
            self.assertEqual(r422.headers.get("cache-control"), "no-store")

            # 500
            pipeline.analyze.side_effect = RuntimeError("boom")
            r500 = client.post("/api/v1/analyze", json={"raw_message": "Valid offer."})
            self.assertEqual(r500.status_code, 500)
            self._assert_base_security_headers({k.lower(): v for k, v in r500.headers.items()}, hsts=True)
            self.assertEqual(r500.headers.get("cache-control"), "no-store")

            # 503 unavailable
            app.state.pipeline = None
            r503 = client.get("/api/v1/health")
            self.assertEqual(r503.status_code, 503)
            self._assert_base_security_headers({k.lower(): v for k, v in r503.headers.items()}, hsts=True)
            self.assertEqual(r503.headers.get("cache-control"), "no-store")

            # Docs HTML uses docs-compatible CSP (not default-src 'none')
            r_docs = client.get("/docs")
            self.assertEqual(r_docs.status_code, 200)
            docs_headers = {k.lower(): v for k, v in r_docs.headers.items()}
            self._assert_base_security_headers(docs_headers, hsts=True)
            self.assertIn("cdn.jsdelivr.net", docs_headers.get("content-security-policy", ""))
            self.assertNotIn("default-src 'none'", docs_headers.get("content-security-policy", ""))

            # OpenAPI JSON uses strict API CSP
            r_openapi = client.get("/openapi.json")
            self.assertEqual(r_openapi.status_code, 200)
            self.assertEqual(
                r_openapi.headers.get("content-security-policy"),
                "default-src 'none'; frame-ancestors 'none'",
            )

            # ReDoc HTML + 405 Method Not Allowed also get expected headers.
            r_redoc = client.get("/redoc")
            self.assertEqual(r_redoc.status_code, 200)
            self.assertIn("cdn.jsdelivr.net", r_redoc.headers.get("content-security-policy", ""))
            r_405 = client.get("/api/v1/analyze")
            self.assertEqual(r_405.status_code, 405)
            self._assert_base_security_headers({k.lower(): v for k, v in r_405.headers.items()}, hsts=True)
            self.assertEqual(r_405.headers.get("cache-control"), "no-store")

    def test_root_path_cannot_bypass_rate_limit_or_break_docs_csp(self) -> None:
        clock = _FakeClock()
        app, pipeline = self._make_app(
            settings=APISettings(
                api_docs_enabled=True,
                analyze_rate_limit_rpm=30,
                analyze_rate_limit_burst=1,
                health_rate_limit_rpm=60,
                health_rate_limit_burst=1,
            ),
            clock=clock,
        )
        body = json.dumps({"raw_message": "Software engineer role."}).encode("utf-8")
        req_headers = [(b"content-type", b"application/json")]

        async def _run():
            # Exhaust analyze via normal path.
            st1, _, _ = await _asgi_request(
                app, method="POST", path="/api/v1/analyze", headers=req_headers, body=body
            )
            self.assertEqual(st1, 200)
            # Same endpoint via root_path prefix MUST still be rate-limited (429).
            st2, hdr2, _ = await _asgi_request(
                app,
                method="POST",
                path="/proxy/api/v1/analyze",
                root_path="/proxy",
                headers=req_headers,
                body=body,
            )
            self.assertEqual(st2, 429)
            self._assert_base_security_headers(hdr2)

            # Same for health.
            h1, _, _ = await _asgi_request(app, method="GET", path="/api/v1/health")
            self.assertEqual(h1, 200)
            h2, _, _ = await _asgi_request(
                app, method="GET", path="/proxy/api/v1/health", root_path="/proxy"
            )
            self.assertEqual(h2, 429)

            # Docs under root_path still receive docs-compatible CSP.
            d_st, d_hdr, _ = await _asgi_request(
                app, method="GET", path="/proxy/docs", root_path="/proxy"
            )
            self.assertEqual(d_st, 200)
            self.assertIn("cdn.jsdelivr.net", d_hdr.get("content-security-policy", ""))
            self.assertNotIn("default-src 'none'", d_hdr.get("content-security-policy", ""))

        asyncio.run(_run())
        self.assertEqual(pipeline.analyze.call_count, 1)

    def test_concurrency_saturation_returns_503_keeps_health_up_and_releases_on_error(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        def _blocking_analyze(_req):
            entered.set()
            release.wait(timeout=5.0)
            return _make_sample_result()

        pipeline = MagicMock(spec=HybridDetectionPipeline)
        pipeline.analyze.side_effect = _blocking_analyze

        app, _ = self._make_app(
            settings=APISettings(
                max_concurrent_analyses=1,
                analyze_rate_limit_burst=20,
                health_rate_limit_burst=20,
            ),
            pipeline=pipeline,
        )

        with TestClient(app) as client:
            first_result: dict[str, int] = {}

            def _worker():
                resp = client.post("/api/v1/analyze", json={"raw_message": "First offer."})
                first_result["status"] = resp.status_code

            t = threading.Thread(target=_worker)
            t.start()
            self.assertTrue(entered.wait(timeout=5.0))

            try:
                # Saturated analyze fails fast with 503 + Retry-After: 1
                busy = client.post("/api/v1/analyze", json={"raw_message": "Second offer."})
                self.assertEqual(busy.status_code, 503)
                self.assertEqual(busy.headers.get("retry-after"), "1")
                self.assertEqual(busy.headers.get("cache-control"), "no-store")
                self.assertEqual(busy.headers.get("x-content-type-options"), "nosniff")

                # Health stays reachable while analysis concurrency is saturated.
                health = client.get("/api/v1/health")
                self.assertEqual(health.status_code, 200)
            finally:
                release.set()
                t.join(timeout=5.0)

            self.assertEqual(first_result.get("status"), 200)

            # Semaphore must be released after an exception too.
            pipeline.analyze.side_effect = RuntimeError("failure")
            r_err = client.post("/api/v1/analyze", json={"raw_message": "Failing offer."})
            self.assertEqual(r_err.status_code, 500)

            pipeline.analyze.side_effect = None
            pipeline.analyze.return_value = _make_sample_result()
            r_ok = client.post("/api/v1/analyze", json={"raw_message": "Recovered offer."})
            self.assertEqual(r_ok.status_code, 200)

    def test_unhandled_500_exception_includes_security_headers_without_duplicates(self) -> None:
        secret = "UNHANDLED_INTERNAL_SECRET_777"

        class _BoomML:
            @property
            def is_ready(self) -> bool:
                raise RuntimeError(f"boom {secret}")

        class _BoomPipe:
            _ml_predictor = _BoomML()
            _ood_detector = MagicMock(has_vocabulary=True)

        # 1. Default (HSTS disabled) via real FastAPI TestClient.
        app_default, _ = self._make_app(
            settings=APISettings(hsts_enabled=False, health_rate_limit_burst=10),
            pipeline=_BoomPipe(),  # type: ignore[arg-type]
        )
        with self.assertLogs("src.api.app", level="ERROR") as log_ctx:
            with TestClient(app_default, raise_server_exceptions=False) as client:
                resp = client.get("/api/v1/health")
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.json(), {"detail": "Internal server error."})
        self.assertNotIn(secret, resp.text)
        self.assertNotIn("RuntimeError", resp.text)
        self.assertIn("RuntimeError", "\n".join(log_ctx.output))
        self.assertNotIn(secret, "\n".join(log_ctx.output))
        self._assert_base_security_headers({k.lower(): v for k, v in resp.headers.items()}, hsts=False)
        self.assertEqual(resp.headers.get("cache-control"), "no-store")
        self.assertEqual(resp.headers.get("pragma"), "no-cache")
        self.assertEqual(
            resp.headers.get("content-security-policy"),
            "default-src 'none'; frame-ancestors 'none'",
        )

        # 2. Raw ASGI check with HSTS enabled to confirm ZERO duplicate header names.
        app_hsts, _ = self._make_app(
            settings=APISettings(hsts_enabled=True, health_rate_limit_burst=10),
            pipeline=_BoomPipe(),  # type: ignore[arg-type]
        )

        async def _run_raw() -> list[tuple[bytes, bytes]]:
            captured_headers: list[tuple[bytes, bytes]] = []
            captured_status = 0

            async def receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(message):
                nonlocal captured_status
                if message["type"] == "http.response.start":
                    captured_status = message["status"]
                    captured_headers.extend(message.get("headers", ()))

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "https",
                "path": "/api/v1/health",
                "root_path": "",
                "raw_path": b"/api/v1/health",
                "query_string": b"",
                "headers": [],
                "client": ("198.51.100.10", 54321),
                "server": ("testserver", 443),
            }
            with self.assertRaises(RuntimeError):
                await app_hsts(scope, receive, send)
            self.assertEqual(captured_status, 500)
            return captured_headers

        raw_headers = asyncio.run(_run_raw())
        lower_names = [k.decode("latin-1").lower() for k, _ in raw_headers]
        self.assertEqual(len(lower_names), len(set(lower_names)), msg=f"Duplicate headers: {lower_names}")
        header_map = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in raw_headers}
        self._assert_base_security_headers(header_map, hsts=True)
        self.assertEqual(header_map.get("cache-control"), "no-store")
        self.assertEqual(header_map.get("pragma"), "no-cache")
        self.assertEqual(
            header_map.get("content-security-policy"),
            "default-src 'none'; frame-ancestors 'none'",
        )


if __name__ == "__main__":
    unittest.main()

"""
Phase 10.7: API Security Hardening (H1 + H2)
--------------------------------------------
Pure-ASGI middleware and stdlib-only rate limiting for the FastAPI backend:

- `resolve_client_key`: Proxy-safe client IP resolution. Never trusts
  `X-Forwarded-For` (or any forwarded header) unless the direct peer IP
  belongs to an explicitly configured `TRUSTED_PROXY_CIDRS` allowlist.
  Walks `X-Forwarded-For` right-to-left and fails closed on malformed hops.
- `TokenBucketRateLimiter`: Thread-safe, per-policy, bounded-memory token
  bucket limiter using `time.monotonic()` with LRU eviction of stale entries.
- `RateLimitMiddleware`: Pure-ASGI middleware enforcing separate limits on
  `POST /api/v1/analyze` and `GET /api/v1/health` before request bodies are
  streamed or parsed. Must sit *inside* `CORSMiddleware` so `OPTIONS`
  preflights skip quota checks and HTTP 429 responses receive CORS headers.
- `SecurityHeadersMiddleware`: Pure-ASGI middleware setting defensive HTTP
  security headers and `Cache-Control: no-store` on API/error responses while
  preserving Swagger/ReDoc docs compatibility and cross-origin `fetch()` CORS.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import ipaddress
import math
import threading
import time
from typing import Any, Callable


IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IPNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network
ASGIApp = Callable[[dict[str, Any], Callable[..., Any], Callable[..., Any]], Any]

_RATE_LIMIT_BODY = b'{"detail":"Too many requests. Please wait before trying again."}'

_API_CSP = b"default-src 'none'; frame-ancestors 'none'"
_DOCS_CSP = (
    b"default-src 'self'; "
    b"script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    b"style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    b"img-src 'self' data: https://fastapi.tiangolo.com; "
    b"font-src 'self' https://cdn.jsdelivr.net; "
    b"frame-ancestors 'none'"
)
_PERMISSIONS_POLICY = b"camera=(), microphone=(), geolocation=()"
_HSTS_VALUE = b"max-age=31536000; includeSubDomains"
_DOCS_HTML_PATHS: frozenset[str] = frozenset({"/docs", "/redoc", "/docs/oauth2-redirect"})


@dataclass(frozen=True)
class RateLimitRule:
    """Rate-limit parameters for one logical endpoint policy."""

    name: str
    rpm: int
    burst: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RateLimitRule.name must be non-empty.")
        if self.rpm < 1:
            raise ValueError("RateLimitRule.rpm must be >= 1.")
        if self.burst < 1:
            raise ValueError("RateLimitRule.burst must be >= 1.")

    @property
    def refill_per_sec(self) -> float:
        return self.rpm / 60.0


@dataclass(frozen=True)
class RateLimitDecision:
    """Result of checking one request against a rate-limit bucket."""

    allowed: bool
    retry_after_seconds: int = 0


_IPV4_MAPPED_V6_NETWORK = ipaddress.IPv6Network("::ffff:0:0/96")


def parse_trusted_proxy_networks(cidrs: tuple[str, ...]) -> tuple[IPNetwork, ...]:
    """Parse canonical CIDR strings into immutable `ipaddress` networks."""
    networks: list[IPNetwork] = []
    for cidr in cidrs:
        network: IPNetwork = ipaddress.ip_network(cidr, strict=False)
        if isinstance(network, ipaddress.IPv6Network) and network.subnet_of(_IPV4_MAPPED_V6_NETWORK):
            mapped_v4 = network.network_address.ipv4_mapped
            if mapped_v4 is not None:
                network = ipaddress.IPv4Network((mapped_v4, network.prefixlen - 96), strict=False)
        networks.append(network)
    return tuple(networks)


def _parse_ip(raw: str | None, *, allow_zone_id: bool = False) -> IPAddress | None:
    """Parse a bare IPv4/IPv6 string and unwrap IPv4-mapped IPv6 addresses."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if "%" in cleaned:
        # Only allow zone identifiers for direct IPv6 peer literals, never IPv4 or XFF.
        if not allow_zone_id or ":" not in cleaned:
            return None
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped
    return addr


def _is_trusted_proxy(addr: IPAddress, trusted_networks: tuple[IPNetwork, ...]) -> bool:
    return any(addr in network for network in trusted_networks)


def _bucket_key_for_ip(addr: IPAddress) -> str:
    """Canonical rate-limit bucket key (IPv4 /32, IPv6 /64 prefix)."""
    if isinstance(addr, ipaddress.IPv4Address):
        return f"ip4:{addr}"
    prefix = ipaddress.IPv6Network((addr, 64), strict=False).network_address
    return f"ip6:{prefix}/64"


def _extract_xff_hops(scope: dict[str, Any]) -> list[str]:
    """Return ordered comma-separated hop tokens across all `X-Forwarded-For` headers."""
    raw_headers = scope.get("headers") or ()
    values: list[str] = []
    for name, value in raw_headers:
        if isinstance(name, (bytes, bytearray)) and name.lower() == b"x-forwarded-for":
            try:
                decoded = bytes(value).decode("latin-1")
            except Exception:
                return []
            values.extend(decoded.split(","))
    return [item.strip() for item in values]


def resolve_client_key(
    scope: dict[str, Any],
    trusted_networks: tuple[IPNetwork, ...] = (),
) -> str:
    """
    Resolve a non-spoofable rate-limit client key from an ASGI HTTP scope.

    - Ignores `X-Forwarded-For` / `X-Real-IP` / `Forwarded` completely unless
      the direct peer IP matches `trusted_networks`.
    - When the direct peer is trusted, walks `X-Forwarded-For` right-to-left
      and picks the first valid IP outside `trusted_networks`. Fails closed to
      the direct peer IP if any encountered hop is malformed or all hops are
      trusted proxies.
    - Missing or non-IP direct peers map to a shared `"unknown"` bucket so
      arbitrary host strings can never bypass limits or inflate memory.
    """
    client = scope.get("client")
    peer_raw: str | None = None
    if isinstance(client, (tuple, list)) and client and isinstance(client[0], str):
        peer_raw = client[0]

    peer_ip = _parse_ip(peer_raw, allow_zone_id=True)
    if peer_ip is None:
        return "unknown"

    if not trusted_networks or not _is_trusted_proxy(peer_ip, trusted_networks):
        return _bucket_key_for_ip(peer_ip)

    hops = _extract_xff_hops(scope)
    if not hops:
        return _bucket_key_for_ip(peer_ip)

    for token in reversed(hops):
        hop_ip = _parse_ip(token, allow_zone_id=False)
        if hop_ip is None:
            # Fail closed on malformed hop rather than skipping into spoofable data.
            return _bucket_key_for_ip(peer_ip)
        if not _is_trusted_proxy(hop_ip, trusted_networks):
            return _bucket_key_for_ip(hop_ip)

    return _bucket_key_for_ip(peer_ip)


class TokenBucketRateLimiter:
    """
    Thread-safe, bounded-memory per-policy token bucket rate limiter.

    Uses `time.monotonic()` by default and supports an injectable clock for
    deterministic testing. Each policy maintains its own LRU-bounded
    `OrderedDict` so churn on one endpoint cannot evict another endpoint's
    tracking state.
    """

    def __init__(
        self,
        rules: tuple[RateLimitRule, ...],
        *,
        max_clients: int = 10_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_clients < 1:
            raise ValueError("max_clients must be >= 1.")
        self._rules: dict[str, RateLimitRule] = {rule.name: rule for rule in rules}
        self._buckets: dict[str, OrderedDict[str, tuple[float, float]]] = {
            rule.name: OrderedDict() for rule in rules
        }
        self._locks: dict[str, threading.Lock] = {
            rule.name: threading.Lock() for rule in rules
        }
        self._max_clients = max_clients
        self._clock = clock

    def bucket_size(self, policy_name: str) -> int:
        lock = self._locks.get(policy_name)
        if lock is None:
            return 0
        with lock:
            return len(self._buckets[policy_name])

    def _evict_if_needed(
        self,
        store: OrderedDict[str, tuple[float, float]],
        rule: RateLimitRule,
        now: float,
    ) -> None:
        if len(store) < self._max_clients:
            return
        full_refill_seconds = rule.burst / rule.refill_per_sec
        # Store is kept in ascending last_ts order via move_to_end, so pop stale
        # entries from the front in O(1) amortized time.
        while store:
            oldest_key, (_, last_ts) = next(iter(store.items()))
            if (now - last_ts) >= full_refill_seconds:
                del store[oldest_key]
            else:
                break
        while len(store) >= self._max_clients:
            store.popitem(last=False)

    def check(self, policy_name: str, client_key: str) -> RateLimitDecision:
        rule = self._rules.get(policy_name)
        if rule is None:
            return RateLimitDecision(allowed=True, retry_after_seconds=0)

        with self._locks[policy_name]:
            now = self._clock()
            store = self._buckets[policy_name]
            existing = store.get(client_key)
            if existing is not None:
                prev_tokens, last_ts = existing
                elapsed = max(0.0, now - last_ts)
                effective_ts = max(now, last_ts)
                tokens = min(float(rule.burst), prev_tokens + elapsed * rule.refill_per_sec)
                store.move_to_end(client_key)
            else:
                self._evict_if_needed(store, rule, now)
                effective_ts = now
                tokens = float(rule.burst)

            if tokens >= 1.0:
                store[client_key] = (tokens - 1.0, effective_ts)
                return RateLimitDecision(allowed=True, retry_after_seconds=0)

            store[client_key] = (tokens, effective_ts)
            deficit = 1.0 - tokens
            retry_after = max(1, math.ceil(deficit / rule.refill_per_sec))
            return RateLimitDecision(allowed=False, retry_after_seconds=retry_after)


def _normalize_path(raw_path: str) -> str:
    if not raw_path:
        return "/"
    return raw_path.rstrip("/") or "/"


def _effective_route_path(scope: dict[str, Any]) -> str:
    """Resolve route path relative to ASGI `root_path` (matches Starlette routing)."""
    path = str(scope.get("path", "") or "/")
    root_path = str(scope.get("root_path", "") or "").rstrip("/")
    if root_path and (path == root_path or path.startswith(f"{root_path}/")):
        path = path[len(root_path) :] or "/"
    return _normalize_path(path)


def _set_header(
    headers: list[tuple[bytes, bytes]],
    name_lower: bytes,
    value: bytes,
) -> None:
    """Set or replace an HTTP header case-insensitively without duplicates."""
    headers[:] = [item for item in headers if item[0].lower() != name_lower]
    headers.append((name_lower, value))


class RateLimitMiddleware:
    """
    Pure-ASGI rate-limiting middleware scoped to explicitly mapped endpoints.

    Intercepts throttled requests before body streaming or JSON parsing runs.
    Should be registered inside `CORSMiddleware` so `OPTIONS` preflights bypass
    quota checks and HTTP 429 responses receive CORS headers.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        rate_limiter: TokenBucketRateLimiter,
        endpoint_policies: dict[tuple[str, str], str],
        trusted_proxy_cidrs: tuple[str, ...] = (),
        enabled: bool = True,
    ) -> None:
        self.app = app
        self.rate_limiter = rate_limiter
        self.endpoint_policies = {
            (method.upper(), _normalize_path(path)): policy_name
            for (method, path), policy_name in endpoint_policies.items()
        }
        self.trusted_networks = parse_trusted_proxy_networks(trusted_proxy_cidrs)
        self.enabled = enabled

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        if not self.enabled or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "")).upper()
        path = _effective_route_path(scope)
        policy_name = self.endpoint_policies.get((method, path))
        if policy_name is None:
            await self.app(scope, receive, send)
            return

        client_key = resolve_client_key(scope, self.trusted_networks)
        decision = self.rate_limiter.check(policy_name, client_key)
        if decision.allowed:
            await self.app(scope, receive, send)
            return

        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(_RATE_LIMIT_BODY)).encode("ascii")),
            (b"retry-after", str(decision.retry_after_seconds).encode("ascii")),
            (b"cache-control", b"no-store"),
            (b"pragma", b"no-cache"),
        ]
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": headers,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": _RATE_LIMIT_BODY,
                "more_body": False,
            }
        )


def apply_security_headers(
    headers: list[tuple[bytes, bytes]],
    *,
    is_docs_html: bool = False,
    is_openapi: bool = False,
    hsts_enabled: bool = False,
) -> None:
    """Apply defensive HTTP security headers in place without duplicates."""
    csp_value = _DOCS_CSP if is_docs_html else _API_CSP
    apply_no_store = not is_docs_html and not is_openapi
    _set_header(headers, b"x-content-type-options", b"nosniff")
    _set_header(headers, b"x-frame-options", b"DENY")
    _set_header(headers, b"referrer-policy", b"no-referrer")
    _set_header(headers, b"permissions-policy", _PERMISSIONS_POLICY)
    _set_header(headers, b"x-permitted-cross-domain-policies", b"none")
    _set_header(headers, b"content-security-policy", csp_value)
    if apply_no_store:
        _set_header(headers, b"cache-control", b"no-store")
        _set_header(headers, b"pragma", b"no-cache")
    if hsts_enabled:
        _set_header(headers, b"strict-transport-security", _HSTS_VALUE)


def build_strict_security_headers(*, hsts_enabled: bool = False) -> dict[str, str]:
    """Return strict API security + no-store headers as a plain string dict."""
    raw: list[tuple[bytes, bytes]] = []
    apply_security_headers(
        raw,
        is_docs_html=False,
        is_openapi=False,
        hsts_enabled=hsts_enabled,
    )
    return {name.decode("ascii"): value.decode("ascii") for name, value in raw}


class SecurityHeadersMiddleware:
    """
    Pure-ASGI middleware attaching security headers and `Cache-Control: no-store`.

    - Runs outermost (added after `CORSMiddleware`) so all responses — including
      404, 413, 415, 422, 429, 500, 503, and OPTIONS — carry defensive headers.
    - Uses a docs-compatible CSP on Swagger/ReDoc HTML routes and strict
      `default-src 'none'; frame-ancestors 'none'` on JSON/API/error routes.
    - Intentionally omits `Cross-Origin-Resource-Policy: same-site` so
      split-origin CORS `fetch()` requests from the frontend are not blocked.
    - Emits HSTS only when explicitly enabled (`hsts_enabled=True`).
    """

    def __init__(self, app: ASGIApp, *, hsts_enabled: bool = False) -> None:
        self.app = app
        self.hsts_enabled = hsts_enabled

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = _effective_route_path(scope)
        is_docs_html = path in _DOCS_HTML_PATHS
        is_openapi = path == "/openapi.json"

        async def _send_with_headers(message: dict[str, Any]) -> None:
            if message.get("type") == "http.response.start":
                raw_headers = list(message.get("headers") or ())
                apply_security_headers(
                    raw_headers,
                    is_docs_html=is_docs_html,
                    is_openapi=is_openapi,
                    hsts_enabled=self.hsts_enabled,
                )
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, _send_with_headers)

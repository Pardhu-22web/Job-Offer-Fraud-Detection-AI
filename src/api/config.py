"""
Phase 8.2: Environment-Driven API Configuration
-----------------------------------------------
Reads backend settings strictly from process environment variables (`os.environ`).

Important:
- `.env` and `.env.example` files are NOT automatically loaded. Export
  variables in your shell or deployment runtime before starting the server.
- Legacy `MODEL_ARTIFACT_PATH` is intentionally IGNORED to preserve Phase 7.2's
  strict allowlisted model path confinement.
- Public HTTP requests never populate or override trusted reference-domain
  configuration (`TRUSTED_REGISTRY_PATH` is operator-only).
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import os
from pathlib import Path
import re
from typing import Mapping
from urllib.parse import urlsplit


DEFAULT_API_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8000
DEFAULT_CORS_ALLOWED_ORIGINS: tuple[str, ...] = ("http://localhost:5173",)
DEFAULT_MAX_REQUEST_BODY_BYTES = 262_144  # 256 KiB
DEFAULT_API_DOCS_ENABLED = True
API_VERSION = "0.1.0"

MIN_REQUEST_BODY_BYTES = 1_024        # 1 KiB
MAX_ALLOWED_REQUEST_BODY_BYTES = 10_485_760  # 10 MiB

_CONTROL_OR_WS_RE = re.compile(r"[\s\x00-\x1f\x7f]")
_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def _is_ascii_digits(value: str) -> bool:
    return bool(value) and value.isascii() and value.isdigit()


def _validate_host(host: str, *, setting_name: str) -> str:
    if not host or _CONTROL_OR_WS_RE.search(host) or len(host) > 253:
        raise ValueError(f"{setting_name} must be a valid hostname or IP address without whitespace.")
    # Accept valid IPv4 and bare IPv6 literals (e.g., 127.0.0.1, ::1).
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    if any(ch in host for ch in ("/", ":", "[", "]", "@", "?", "#", "*", "%", "\\")):
        raise ValueError(
            f"{setting_name} must be a plain hostname or IP address without scheme, port, path, or wildcard."
        )
    labels = host.split(".")
    if any(not _DNS_LABEL_RE.match(lbl) for lbl in labels):
        raise ValueError(f"{setting_name} contains invalid DNS hostname labels.")
    return host


def _parse_host(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return DEFAULT_API_HOST
    return _validate_host(raw.strip(), setting_name="API_HOST")


def _parse_port(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return DEFAULT_API_PORT
    cleaned = raw.strip()
    if not _is_ascii_digits(cleaned):
        raise ValueError("API_PORT must contain ASCII digits only (1 to 65535).")
    port = int(cleaned)
    if port < 1 or port > 65535:
        raise ValueError("API_PORT must be between 1 and 65535.")
    return port


def _parse_max_body_bytes(raw: str | None) -> int:
    if raw is None or not raw.strip():
        return DEFAULT_MAX_REQUEST_BODY_BYTES
    cleaned = raw.strip()
    if not _is_ascii_digits(cleaned):
        raise ValueError("MAX_REQUEST_BODY_BYTES must contain ASCII digits only.")
    value = int(cleaned)
    if value < MIN_REQUEST_BODY_BYTES or value > MAX_ALLOWED_REQUEST_BODY_BYTES:
        raise ValueError(
            f"MAX_REQUEST_BODY_BYTES must be between {MIN_REQUEST_BODY_BYTES} "
            f"and {MAX_ALLOWED_REQUEST_BODY_BYTES} bytes."
        )
    return value


def _parse_bool(raw: str | None, name: str, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in _TRUE_VALUES:
        return True
    if low in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean string (true/false/1/0/yes/no/on/off).")


def _validate_origin(origin: str) -> str:
    cleaned = origin.strip()
    if not cleaned:
        raise ValueError("CORS_ALLOWED_ORIGINS entries must not be empty.")
    if cleaned == "*":
        raise ValueError("CORS_ALLOWED_ORIGINS must not use wildcard '*'.")
    if _CONTROL_OR_WS_RE.search(cleaned):
        raise ValueError("CORS_ALLOWED_ORIGINS entries must not contain whitespace or control chars.")
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"}:
        raise ValueError("CORS_ALLOWED_ORIGINS entries must use http:// or https://.")
    if not parts.hostname:
        raise ValueError("CORS_ALLOWED_ORIGINS entries must include a valid host.")
    if "*" in parts.hostname:
        raise ValueError("CORS_ALLOWED_ORIGINS must not contain wildcard hosts.")
    if parts.path not in {"", "/"} or parts.query or parts.fragment or "@" in parts.netloc:
        raise ValueError(
            "CORS_ALLOWED_ORIGINS entries must contain only scheme, host, and optional port."
        )
    if parts.netloc.endswith(":"):
        raise ValueError("CORS_ALLOWED_ORIGINS entries must not include an empty port.")
    _validate_host(parts.hostname, setting_name="CORS_ALLOWED_ORIGINS host")
    # Validate port syntax and range (1-65535) if present.
    port = parts.port
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("CORS_ALLOWED_ORIGINS port must be between 1 and 65535.")
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def _parse_cors_origins(raw: str | None) -> tuple[str, ...]:
    if raw is None or not raw.strip():
        return DEFAULT_CORS_ALLOWED_ORIGINS
    seen: set[str] = set()
    origins: list[str] = []
    for item in raw.split(","):
        if not item.strip():
            raise ValueError("CORS_ALLOWED_ORIGINS must not contain empty entries.")
        norm = _validate_origin(item)
        if norm not in seen:
            seen.add(norm)
            origins.append(norm)
    if not origins:
        raise ValueError("CORS_ALLOWED_ORIGINS must specify at least one valid origin.")
    return tuple(origins)


def _parse_registry_path(raw: str | None) -> Path | None:
    if raw is None or not raw.strip():
        return None
    cleaned = raw.strip()
    if "\x00" in cleaned:
        raise ValueError("TRUSTED_REGISTRY_PATH must not contain null bytes.")
    return Path(cleaned).expanduser().resolve()


@dataclass(frozen=True)
class APISettings:
    """Validated immutable settings for the Phase 8 FastAPI backend."""

    api_host: str = DEFAULT_API_HOST
    api_port: int = DEFAULT_API_PORT
    cors_allowed_origins: tuple[str, ...] = DEFAULT_CORS_ALLOWED_ORIGINS
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES
    trusted_registry_path: Path | None = None
    api_docs_enabled: bool = DEFAULT_API_DOCS_ENABLED
    api_version: str = API_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.api_host, str):
            raise ValueError("api_host must be a valid hostname or IP address.")
        _validate_host(self.api_host, setting_name="api_host")
        if isinstance(self.api_port, bool) or not isinstance(self.api_port, int) or not (1 <= self.api_port <= 65535):
            raise ValueError("api_port must be an integer between 1 and 65535.")
        if not isinstance(self.cors_allowed_origins, tuple) or not self.cors_allowed_origins:
            raise ValueError("cors_allowed_origins must be a non-empty tuple of origins.")
        object.__setattr__(
            self,
            "cors_allowed_origins",
            tuple(_validate_origin(o) for o in self.cors_allowed_origins),
        )
        if (
            isinstance(self.max_request_body_bytes, bool)
            or not isinstance(self.max_request_body_bytes, int)
            or not (MIN_REQUEST_BODY_BYTES <= self.max_request_body_bytes <= MAX_ALLOWED_REQUEST_BODY_BYTES)
        ):
            raise ValueError(
                f"max_request_body_bytes must be an integer in "
                f"[{MIN_REQUEST_BODY_BYTES}, {MAX_ALLOWED_REQUEST_BODY_BYTES}]."
            )
        if self.trusted_registry_path is not None and not isinstance(self.trusted_registry_path, Path):
            raise ValueError("trusted_registry_path must be a Path or None.")
        if not isinstance(self.api_docs_enabled, bool):
            raise ValueError("api_docs_enabled must be a bool.")
        if not isinstance(self.api_version, str) or not self.api_version.strip():
            raise ValueError("api_version must be a non-empty string.")


def load_api_settings(environ: Mapping[str, str] | None = None) -> APISettings:
    """
    Load and validate `APISettings` strictly from `environ` (default: `os.environ`).

    Does NOT automatically load `.env` or `.env.example` files and completely
    ignores the legacy `MODEL_ARTIFACT_PATH` variable.
    """
    env = os.environ if environ is None else environ
    return APISettings(
        api_host=_parse_host(env.get("API_HOST")),
        api_port=_parse_port(env.get("API_PORT")),
        cors_allowed_origins=_parse_cors_origins(env.get("CORS_ALLOWED_ORIGINS")),
        max_request_body_bytes=_parse_max_body_bytes(env.get("MAX_REQUEST_BODY_BYTES")),
        trusted_registry_path=_parse_registry_path(env.get("TRUSTED_REGISTRY_PATH")),
        api_docs_enabled=_parse_bool(
            env.get("API_DOCS_ENABLED"),
            name="API_DOCS_ENABLED",
            default=DEFAULT_API_DOCS_ENABLED,
        ),
    )

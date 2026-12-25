"""
Phase 8.2: Operator-Controlled Trusted Company-Domain Registry Loader
---------------------------------------------------------------------
Loads curated trusted company-to-domain mappings from a server-side JSON file
specified by the operator (never from public HTTP requests).

Expected JSON shape:
```json
{
  "Example Company": ["example.com", "careers.example.com"]
}
```

Guarantees:
- Defaults to an empty registry (`{}`) when no path is configured.
- Contains zero hardcoded/invented company domains.
- Strictly validates file bounds, UTF-8 JSON object shape, company names,
  domain syntax, and rejects free/consumer webmail providers loudly so
  operator misconfiguration fails safely at startup.
- Returns `dict[str, tuple[str, ...]]`, matching `HybridDetectionPipeline`'s
  `trusted_reference_domains: Mapping[str, tuple[str, ...]]` parameter directly.
"""

from __future__ import annotations

import ipaddress
import json
from pathlib import Path
import re


DEFAULT_MAX_REGISTRY_BYTES = 1_048_576  # 1 MiB
DEFAULT_MAX_COMPANIES = 1_000
DEFAULT_MAX_DOMAINS_PER_COMPANY = 50
MAX_COMPANY_NAME_CHARS = 500
MAX_DOMAIN_CHARS = 253

_WS_RE = re.compile(r"\s+")
_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Curated consumer/free webmail providers (NOT exhaustive).
_FREE_WEBMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "gmail.co.uk",
        "googlemail.com",
        "yahoo.com",
        "yahoo.co.in",
        "yahoo.co.uk",
        "yahoo.com.au",
        "ymail.com",
        "outlook.com",
        "outlook.in",
        "hotmail.com",
        "hotmail.co.uk",
        "live.com",
        "msn.com",
        "icloud.com",
        "me.com",
        "mac.com",
        "aol.com",
        "proton.me",
        "protonmail.com",
        "protonmail.ch",
        "rediffmail.com",
        "mail.com",
        "gmx.com",
        "yandex.com",
        "fastmail.com",
    }
)


def _normalize_company_key(name: str) -> str:
    return _WS_RE.sub(" ", name.strip().lower())


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Reject duplicate raw JSON object keys loudly instead of silently overwriting."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Trusted registry JSON contains duplicate company keys.")
        result[key] = value
    return result


def _validate_registry_domain(raw_domain: object) -> str:
    if not isinstance(raw_domain, str):
        raise ValueError("Trusted registry domain entries must be strings.")
    # Check raw control characters BEFORE stripping whitespace.
    if _CONTROL_RE.search(raw_domain):
        raise ValueError("Trusted registry domain must not contain control characters.")
    cleaned = raw_domain.strip().lower().rstrip(".")
    if not cleaned:
        raise ValueError("Trusted registry domain entry must not be empty.")
    if len(cleaned) > MAX_DOMAIN_CHARS:
        raise ValueError(f"Trusted registry domain exceeds max length of {MAX_DOMAIN_CHARS}.")
    if any(ch in cleaned for ch in (" ", "/", "?", "#", "@", ":", "%", "*")):
        raise ValueError(
            "Trusted registry domain must be a plain hostname without scheme, port, path, query, userinfo, or wildcard."
        )
    try:
        ipaddress.ip_address(cleaned)
        raise ValueError("Trusted registry domain must not be an IP address literal.")
    except ValueError as exc:
        if "IP address literal" in str(exc):
            raise
    labels = cleaned.split(".")
    if len(labels) < 2:
        raise ValueError("Trusted registry domain must contain at least one dot (e.g., example.com).")
    if any(not _LABEL_RE.match(lbl) for lbl in labels):
        raise ValueError("Trusted registry domain contains invalid hostname labels.")
    if labels[-1].isdigit() or len(labels[-1]) < 2:
        raise ValueError("Trusted registry domain must end with a valid top-level domain label.")
    if cleaned in _FREE_WEBMAIL_DOMAINS or any(
        cleaned.endswith(f".{free}") for free in _FREE_WEBMAIL_DOMAINS
    ):
        raise ValueError(
            "Trusted registry must not include free/consumer webmail provider domains."
        )
    return cleaned


def load_trusted_reference_registry(
    path: str | Path | None = None,
    *,
    max_file_bytes: int = DEFAULT_MAX_REGISTRY_BYTES,
    max_companies: int = DEFAULT_MAX_COMPANIES,
    max_domains_per_company: int = DEFAULT_MAX_DOMAINS_PER_COMPANY,
) -> dict[str, tuple[str, ...]]:
    """
    Load and validate the operator-controlled trusted company-domain JSON file.

    Returns an empty dictionary (`{}`) when `path` is `None` or blank.
    Raises `FileNotFoundError` when a configured path does not exist, and
    `ValueError` on oversized, malformed, or invalid registry content.
    """
    if path is None:
        return {}
    if isinstance(path, str):
        if not path.strip():
            return {}
        resolved = Path(path.strip()).expanduser().resolve()
    elif isinstance(path, Path):
        resolved = path.expanduser().resolve()
    else:
        raise ValueError(f"Registry path must be str, Path, or None, got {type(path).__name__}.")

    if not resolved.exists():
        raise FileNotFoundError("Configured trusted registry file does not exist.")
    if not resolved.is_file():
        raise ValueError("Configured trusted registry path must be a regular file.")

    # Read bounded bytes directly from the open file handle to avoid a stat/read TOCTOU gap.
    with resolved.open("rb") as fh:
        raw_bytes = fh.read(max_file_bytes + 1)
    if len(raw_bytes) > max_file_bytes:
        raise ValueError(
            f"Trusted registry file exceeds maximum allowed size of {max_file_bytes} bytes."
        )

    try:
        raw_text = raw_bytes.decode("utf-8")
        data = json.loads(raw_text, object_pairs_hook=_reject_duplicate_json_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Trusted registry file is not valid UTF-8 JSON ({type(exc).__name__}).") from exc

    if not isinstance(data, dict):
        raise ValueError("Trusted registry JSON root must be an object mapping company names to domain lists.")
    if len(data) > max_companies:
        raise ValueError(f"Trusted registry exceeds maximum company count of {max_companies}.")

    merged: dict[str, list[str]] = {}
    for raw_company, raw_domains in data.items():
        if not isinstance(raw_company, str):
            raise ValueError("Trusted registry company keys must be strings.")
        norm_company = _normalize_company_key(raw_company)
        if not norm_company:
            raise ValueError("Trusted registry company keys must not be empty.")
        if len(norm_company) > MAX_COMPANY_NAME_CHARS:
            raise ValueError(
                f"Trusted registry company key exceeds max length of {MAX_COMPANY_NAME_CHARS}."
            )
        if not isinstance(raw_domains, list):
            raise ValueError("Trusted registry values must be JSON arrays of domain strings.")
        if not raw_domains:
            raise ValueError("Trusted registry company entries must include at least one domain.")
        if len(raw_domains) > max_domains_per_company:
            raise ValueError(
                f"Trusted registry company entry exceeds max domain count of {max_domains_per_company}."
            )

        bucket = merged.setdefault(norm_company, [])
        seen = set(bucket)
        for raw_dom in raw_domains:
            dom = _validate_registry_domain(raw_dom)
            if dom not in seen:
                seen.add(dom)
                bucket.append(dom)

        if len(bucket) > max_domains_per_company:
            raise ValueError(
                f"Merged trusted registry company entry exceeds max domain count of {max_domains_per_company}."
            )

    return {company: tuple(domains) for company, domains in merged.items()}

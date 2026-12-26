"""
Shared offline domain classification constants and pure helpers.

Zero external, network, ML, or API dependencies so all inference and API
modules can import this single source of truth without drift or import-time
side effects.
"""

from __future__ import annotations


# Canonical curated consumer/free webmail providers (NOT exhaustive).
# Single source of truth reused by registry loader, company verifier, and pipeline.
FREE_WEBMAIL_DOMAINS: frozenset[str] = frozenset(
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

# Common multi-part public suffixes for registrable-domain and subdomain checks.
MULTIPART_SUFFIXES: frozenset[str] = frozenset(
    {
        "co.uk",
        "org.uk",
        "ac.uk",
        "gov.uk",
        "com.au",
        "net.au",
        "org.au",
        "edu.au",
        "co.in",
        "net.in",
        "org.in",
        "ac.in",
        "gov.in",
        "co.jp",
        "ne.jp",
        "or.jp",
        "com.br",
        "co.nz",
        "co.za",
        "com.sg",
        "com.mx",
    }
)

# Known URL shortener services (inspected by url_analyzer; never treated as employer identity domains
# when extracted solely from message body text).
KNOWN_URL_SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "cutt.ly",
        "rb.gy",
        "rebrand.ly",
        "shorturl.at",
        "tiny.cc",
        "lnkd.in",
        "s.id",
        "clck.ru",
        "bl.ink",
    }
)

# Major third-party social, developer, docs, and meeting platforms that commonly appear
# in legitimate job offers as external links rather than the employer's corporate domain.
# Intentionally excludes broad root domains like `google.com` or `microsoft.com` so
# impersonation checks on primary employer claims remain accurate.
THIRD_PARTY_EXTERNAL_DOMAINS: frozenset[str] = frozenset(
    {
        "linkedin.com",
        "github.com",
        "gitlab.com",
        "bitbucket.org",
        "stackoverflow.com",
        "medium.com",
        "youtube.com",
        "youtu.be",
        "x.com",
        "twitter.com",
        "facebook.com",
        "instagram.com",
        "docs.google.com",
        "drive.google.com",
        "forms.gle",
        "meet.google.com",
        "calendar.google.com",
        "zoom.us",
        "teams.microsoft.com",
        "calendly.com",
        "notion.so",
        "notion.site",
    }
)


def _normalize_host(domain: str) -> str:
    return domain.strip().lower().rstrip(".")


def is_subdomain_or_exact(domain: str, domain_set: frozenset[str]) -> bool:
    """Return True if `domain` equals an entry in `domain_set` or is a dot-bounded subdomain."""
    norm = _normalize_host(domain)
    if not norm:
        return False
    return any(norm == entry or norm.endswith(f".{entry}") for entry in domain_set)


def is_free_webmail_domain(domain: str) -> bool:
    """Return True if `domain` matches a known consumer/free webmail provider."""
    return is_subdomain_or_exact(domain, FREE_WEBMAIL_DOMAINS)


def is_third_party_body_domain(domain: str) -> bool:
    """
    Return True if a body-extracted domain is a known URL shortener or third-party
    social/developer/docs/meeting platform that should not be treated as the
    claimed employer's corporate domain during company-domain verification.
    """
    norm = _normalize_host(domain)
    if not norm:
        return False
    return is_subdomain_or_exact(norm, KNOWN_URL_SHORTENERS) or is_subdomain_or_exact(
        norm, THIRD_PARTY_EXTERNAL_DOMAINS
    )

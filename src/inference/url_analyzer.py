"""
Phase 7.4: Offline URL Structural Analyzer
------------------------------------------
Extracts and inspects URLs and email domains from recruitment messages using
strictly offline standard-library parsing (`urllib.parse`, `ipaddress`,
`unicodedata`). Returns the immutable Phase 7.1 `URLFinding` contract.

Guarantees:
- Zero network activity: never visits URLs, resolves DNS, performs HTTP
  requests, or follows redirects.
- Never claims a URL is malicious or safe; reports objective structural
  indicators only (`heuristic_warning` vs. `no_suspicious_indicators`).
- Strips and redacts userinfo/credentials, ports, paths, query values, and
  fragments before populating `URLFindingItem.domain` or `email_domains_found`.
- Enforces input length and extraction caps (`MAX_MESSAGE_CHARS`,
  `MAX_EXTRACTED_URLS`, `MAX_EXTRACTED_EMAIL_DOMAINS`) with bounded,
  non-backtracking regexes.
- Independent of ML models, rule engine signals, company verification, and
  composite risk scoring.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from src.features.text_normalizer import decode_html_entities, strip_html_markup
from src.inference.domain_constants import (
    KNOWN_URL_SHORTENERS,
    MULTIPART_SUFFIXES,
    is_subdomain_or_exact,
)
from src.inference.schemas import (
    DEFAULT_URL_OFFLINE_NOTE,
    MAX_MESSAGE_CHARS,
    MAX_SHORT_TEXT_CHARS,
    URLFinding,
    URLFindingItem,
    URLItemStatus,
    URLOverallStatus,
    redact_sensitive_text,
)


MAX_EXTRACTED_URLS = 50
MAX_EXTRACTED_EMAIL_DOMAINS = 50
MAX_SINGLE_URL_CHARS = 2_000
MAX_DOMAIN_CHARS = 253
LONG_URL_WARNING_CHARS = 200

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\u2060]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

# Email extraction (we retain only the domain portion, never the local part).
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@"
    r"([A-Za-z0-9](?:[A-Za-z0-9.-]{0,251}[A-Za-z0-9])?\.[A-Za-z]{2,24})\b"
)

# Explicit standard or unusual/obfuscated schemes.
_SCHEME_URL_RE = re.compile(
    r"(?<![A-Za-z0-9@._-])"
    r"(?:https?|hxxps?|ftps?|htp|http|https|javascript|data):"
    r"(?://[^\s<>\"']+|/[^\s<>\"']+|[A-Za-z0-9][^\s<>\"']*)",
    re.IGNORECASE,
)

# `www.` prefixed URLs without scheme.
_WWW_URL_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])www\.[A-Za-z0-9\u0080-\uffff.-]{1,250}(?:[/?#\\][^\s<>\"']*)?",
    re.IGNORECASE,
)

# Bare domain / IPv4 host with optional port/path/query/fragment.
_BARE_IPV4_URL_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])"
    r"(?:\d{1,3}\.){3}\d{1,3}"
    r"(?::\d{1,5})?(?:[/?#\\][^\s<>\"']*)?"
)
_BARE_DOMAIN_URL_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])"
    r"(?:[A-Za-z0-9\u0080-\uffff](?:[A-Za-z0-9\u0080-\uffff-]{0,61}[A-Za-z0-9\u0080-\uffff])?\.)+"
    r"(?:xn--[A-Za-z0-9-]{2,59}|[A-Za-z\u0080-\uffff]{2,24})"
    r"(?::\d{1,5})?(?:[/?#\\][^\s<>\"']*)?"
)

_OBFUSCATED_IPV4_HOST_RE = re.compile(
    r"^(?:0x[0-9a-f]+|\d{8,10}|0[0-7]{1,3}(?:\.[0-9a-fx]+){1,3}|\d{1,3}\.\d{1,3}(?:\.\d{1,5})?)$",
    re.IGNORECASE,
)
_BROKEN_HTTP_SCHEME_RE = re.compile(r"^(?:htp://|https?:/(?!\/)|https?:(?!//))", re.IGNORECASE)
_HTML_HREF_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*(?:\"([^\"]{1,2000})\"|'([^']{1,2000})'|([^\s>]{1,2000}))[^>]*>",
    re.IGNORECASE,
)

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "passcode",
        "otp",
        "pin",
        "cvv",
        "cvc",
        "token",
        "access_token",
        "auth_token",
        "auth",
        "secret",
        "api_key",
        "apikey",
        "ssn",
        "card",
        "card_number",
    }
)

# Common single-label TLDs checked strictly as dot-bounded subdomain labels
# preceded by another label (e.g., `google.com.hr-verify.example`).
# Excludes common country/role labels like `de`, `in`, `us`, `hr`, `it`, `io`, `ai`.
_EMBEDDED_SINGLE_TLDS: frozenset[str] = frozenset({"com", "org", "net", "edu", "gov"})

# Common document/code file extensions and prose abbreviations ignored as bare domains.
_NON_DOMAIN_TLDS: frozenset[str] = frozenset(
    {
        "pdf",
        "doc",
        "docx",
        "xls",
        "xlsx",
        "csv",
        "tsv",
        "txt",
        "rtf",
        "ppt",
        "pptx",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "svg",
        "zip",
        "rar",
        "tar",
        "gz",
        "json",
        "xml",
        "yaml",
        "yml",
        "py",
        "js",
        "ts",
        "java",
        "cpp",
        "exe",
        "msi",
        "apk",
        "mp3",
        "mp4",
    }
)
_NON_DOMAIN_TOKENS: frozenset[str] = frozenset(
    {
        "e.g",
        "i.e",
        "u.s",
        "u.k",
        "a.m",
        "p.m",
        "rs",
        "mr",
        "ms",
        "dr",
        "vs",
        "etc",
        "__url__",
        "__email__",
        "__phone__",
    }
)

_TRAILING_PROSE_PUNCT = ".,;:!?'\"`}]>"
_WARNING_NOTE = (
    f"{DEFAULT_URL_OFFLINE_NOTE} "
    "Structural warning indicators do not prove a URL is malicious."
)


def _clean_text(text: str) -> str:
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    return decode_html_entities(cleaned, max_passes=2)


def _strip_wrapping_punctuation(candidate: str) -> str:
    """Trim trailing prose punctuation while keeping balanced trailing `)`."""
    val = candidate.strip().lstrip("<([{\"'")
    while val:
        last = val[-1]
        if last in _TRAILING_PROSE_PUNCT:
            val = val[:-1]
            continue
        if last == ")" and val.count(")") > val.count("("):
            val = val[:-1]
            continue
        break
    return val


def _safe_domain_label(value: str) -> str:
    """Return a bounded, credential-free, ASCII/Unicode-safe domain string."""
    cleaned = _CONTROL_CHARS_RE.sub("", value).strip().lower().rstrip(".")
    # Guard against accidental userinfo or path leakage into domain field.
    if "@" in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1]
    cleaned = cleaned.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    cleaned = redact_sensitive_text(cleaned)
    if not cleaned:
        return "invalid-url"
    if len(cleaned) > MAX_DOMAIN_CHARS:
        return cleaned[: MAX_DOMAIN_CHARS - 1] + "…"
    return cleaned


def _detect_host_scripts(host: str) -> set[str]:
    """Return Unicode script families for alphabetic characters in `host`."""
    scripts: set[str] = set()
    for ch in host:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if not name:
            continue
        script = name.split(" ", 1)[0]
        if script in {"LATIN", "CYRILLIC", "GREEK", "HEBREW", "ARABIC", "DEVANAGARI", "HAN", "HIRAGANA", "KATAKANA", "HANGUL"}:
            scripts.add(script)
    return scripts


def _is_shortener(host: str) -> bool:
    return is_subdomain_or_exact(host, KNOWN_URL_SHORTENERS)


def _subdomain_depth(host: str) -> int:
    labels = [lbl for lbl in host.split(".") if lbl]
    if labels and labels[0] == "www":
        labels = labels[1:]
    if len(labels) <= 2:
        return 0
    tail2 = ".".join(labels[-2:])
    suffix_len = 3 if tail2 in MULTIPART_SUFFIXES and len(labels) >= 3 else 2
    return max(0, len(labels) - suffix_len)


def _has_embedded_domain_in_subdomain(host: str) -> bool:
    """
    Detect domain-like `<name>.<tld>` patterns embedded inside subdomains before
    the registrable domain (e.g., `google.com.hr-verify.example` or
    `paypal.co.uk.login-check.example`).

    Uses strict dot-bounded label checks and multipart public-suffix awareness
    so ordinary labels containing `com` (e.g., `company.acme.example`), leading
    `com.*` hosts (`com.acme.example`), and legitimate ccTLD sites
    (`jobs.acme.co.uk`, `www.careers.acme.co.in`) are not flagged.
    """
    labels = [lbl for lbl in host.lower().split(".") if lbl]
    if labels and labels[0] == "www":
        labels = labels[1:]
    if len(labels) <= 2:
        return False

    tail2 = ".".join(labels[-2:])
    suffix_len = 3 if tail2 in MULTIPART_SUFFIXES and len(labels) >= 3 else 2
    sub_labels = labels[:-suffix_len]
    if len(sub_labels) < 2:
        return False

    for i in range(1, len(sub_labels)):
        lbl = sub_labels[i]
        prev_lbl = sub_labels[i - 1]
        if not prev_lbl or not lbl:
            continue
        if lbl in _EMBEDDED_SINGLE_TLDS:
            return True
        if i >= 2 and f"{prev_lbl}.{lbl}" in MULTIPART_SUFFIXES and sub_labels[i - 2]:
            return True
    return False


def _has_sensitive_query_keys(query: str) -> bool:
    if not query:
        return False
    for key, _val in parse_qsl(query, keep_blank_values=True, max_num_fields=50):
        norm_key = key.strip().lower().replace("-", "_")
        if norm_key in _SENSITIVE_QUERY_KEYS:
            return True
    return False


def _normalize_email_domain(domain: str) -> str | None:
    cleaned = domain.strip().lower().rstrip(".")
    if not cleaned or "." not in cleaned or len(cleaned) > MAX_DOMAIN_CHARS:
        return None
    if _CONTROL_CHARS_RE.search(cleaned):
        return None
    return redact_sensitive_text(cleaned)


def _is_plausible_bare_domain(candidate: str) -> bool:
    low = candidate.lower()
    if low in _NON_DOMAIN_TOKENS or low.startswith(("__url__", "__email__", "__phone__")):
        return False
    host_part = candidate.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].split(":", 1)[0]
    host_low = host_part.lower().rstrip(".")
    if not host_low or "." not in host_low:
        return False
    if host_low in _NON_DOMAIN_TOKENS:
        return False
    labels = host_low.split(".")
    # Ignore pure decimal numbers like 500.00
    if all(lbl.isdigit() for lbl in labels):
        return False
    tld = labels[-1]
    if tld in _NON_DOMAIN_TLDS:
        return False
    if len(tld) < 2:
        return False
    return True


def _extract_raw_candidates(
    raw_message: str,
    application_url: str | None = None,
    sender_email: str | None = None,
) -> tuple[list[str], list[str]]:
    """Extract bounded raw URL strings and email domains without network access."""
    email_domains: list[str] = []
    seen_email_domains: set[str] = set()
    url_candidates: list[str] = []

    def _add_email_domain(dom: str) -> None:
        norm = _normalize_email_domain(dom)
        if norm and norm not in seen_email_domains and len(email_domains) < MAX_EXTRACTED_EMAIL_DOMAINS:
            seen_email_domains.add(norm)
            email_domains.append(norm)

    if sender_email and "@" in sender_email:
        dom_part = sender_email.rsplit("@", 1)[-1].strip().rstrip(".,;:!?>)")
        _add_email_domain(dom_part)

    if application_url:
        cleaned_app = _strip_wrapping_punctuation(_clean_text(application_url))
        if cleaned_app:
            url_candidates.append(cleaned_app)

    decoded = _clean_text(raw_message)

    # Capture HTML anchor hrefs (including non-http schemes like javascript:).
    for match in _HTML_HREF_RE.finditer(decoded):
        href = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        if not href:
            continue
        low_href = href.lower()
        if low_href.startswith("mailto:"):
            addr = href[len("mailto:") :].split("?", 1)[0].strip()
            if "@" in addr:
                _add_email_domain(addr.rsplit("@", 1)[-1])
            continue
        if low_href.startswith("tel:") or low_href.startswith("#") or low_href.startswith("/"):
            continue
        url_candidates.append(_strip_wrapping_punctuation(href))

    # Strip HTML tags for body scanning while keeping <https://...> / <jobs@example.com>.
    body = strip_html_markup(decoded)

    # Extract explicit scheme URLs FIRST so URL userinfo (`user:pass@host`) or
    # query emails are never mis-parsed as email addresses.
    # Each pass blanks out matched spans with spaces (preserving offsets) so overlap
    # avoidance stays strictly O(n) even on repetitive 50k inputs.
    spans: list[tuple[int, str]] = []

    def _consume_pattern(
        text: str,
        pattern: re.Pattern[str],
        validator: Any = None,
        skip_abbrev: bool = False,
    ) -> str:
        buf: list[str] | None = None
        for match in pattern.finditer(text):
            s, e = match.span()
            cand = _strip_wrapping_punctuation(match.group(0))
            if not cand:
                continue
            if validator is not None and not validator(cand):
                continue
            if skip_abbrev and re.match(r"^(?:rs|mr|ms|dr|no|st)\.", cand, re.IGNORECASE):
                continue
            spans.append((s, cand))
            if buf is None:
                buf = list(text)
            buf[s:e] = " " * (e - s)
        return "".join(buf) if buf is not None else text

    work = _consume_pattern(body, _SCHEME_URL_RE)

    # Extract email domains next and mask emails so they aren't re-parsed as bare domains.
    def _mask_email(match: re.Match[str]) -> str:
        _add_email_domain(match.group(1))
        return " " * (match.end() - match.start())

    work = _EMAIL_RE.sub(_mask_email, work)

    # Collect www. URLs, IPv4 URLs, and bare domains in document order.
    work = _consume_pattern(work, _WWW_URL_RE)
    work = _consume_pattern(work, _BARE_IPV4_URL_RE)
    _consume_pattern(work, _BARE_DOMAIN_URL_RE, validator=_is_plausible_bare_domain, skip_abbrev=True)

    spans.sort(key=lambda item: item[0])
    url_candidates.extend(item[1] for item in spans)
    return url_candidates, sorted(email_domains)


def _inspect_single_url(raw_url: str) -> tuple[tuple[Any, ...], URLFindingItem]:
    """Parse and inspect one URL candidate offline, returning a dedup key and item."""
    flags: list[str] = []

    if len(raw_url) > MAX_SINGLE_URL_CHARS:
        return (
            ("malformed", "", "oversized", len(raw_url)),
            URLFindingItem(
                domain="oversized-url",
                scheme="",
                status="heuristic_warning",
                flags=("malformed_url", "unusually_long_url"),
                note=_WARNING_NOTE,
            ),
        )

    if len(raw_url) > LONG_URL_WARNING_CHARS:
        flags.append("unusually_long_url")

    if _CONTROL_CHARS_RE.search(raw_url) or any(ch.isspace() for ch in raw_url):
        flags.append("malformed_url")

    cleaned = _CONTROL_CHARS_RE.sub("", raw_url).strip()
    low = cleaned.lower()

    # Check obfuscated/broken schemes before handing to urlsplit.
    scheme_override: str | None = None
    to_parse = cleaned

    if low.startswith(("hxxp://", "hxxps://")):
        flags.append("non_standard_scheme")
        scheme_override = low.split("://", 1)[0]
        to_parse = "http" + cleaned[4:]
    elif _BROKEN_HTTP_SCHEME_RE.match(cleaned):
        flags.append("malformed_url")
        raw_scheme = cleaned.split(":", 1)[0].lower()
        scheme_override = raw_scheme
        rest = cleaned.split(":", 1)[1].lstrip("/")
        to_parse = f"http://{rest}"
    elif low.startswith(("javascript:", "data:")):
        raw_scheme = low.split(":", 1)[0]
        return (
            ("non_standard_scheme", raw_scheme, ""),
            URLFindingItem(
                domain=f"{raw_scheme}-uri",
                scheme=raw_scheme,
                status="heuristic_warning",
                flags=("non_standard_scheme",),
                note=_WARNING_NOTE,
            ),
        )
    elif not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        to_parse = f"//{cleaned}"

    try:
        parts = urlsplit(to_parse)
    except ValueError:
        return (
            ("malformed", "invalid-url", ""),
            URLFindingItem(
                domain="invalid-url",
                scheme=(scheme_override or ""),
                status="heuristic_warning",
                flags=tuple(sorted(set(flags + ["malformed_url"]))),
                note=_WARNING_NOTE,
            ),
        )

    scheme = scheme_override if scheme_override is not None else parts.scheme.lower()
    if scheme == "http":
        flags.append("insecure_http")
    elif scheme and scheme not in {"http", "https", "hxxp", "hxxps"}:
        flags.append("non_standard_scheme")

    # Detect userinfo (`user:pass@host` or `trusted.com@evil.example`) without exposing it.
    if "@" in parts.netloc:
        flags.append("userinfo_in_url")

    # Reject backslashes in URL authority before trusting `parts.hostname`
    # (prevents WHATWG browser vs. Python urlsplit authority confusion).
    if "\\" in parts.netloc:
        flags.append("malformed_url")
        return (
            ("malformed", scheme, "invalid-url"),
            URLFindingItem(
                domain="invalid-url",
                scheme=scheme,
                status="heuristic_warning",
                flags=tuple(sorted(set(flags))),
                note=_WARNING_NOTE,
            ),
        )

    # Safely parse port.
    port: int | None = None
    try:
        port = parts.port
    except ValueError:
        flags.append("malformed_url")
    if port is not None:
        if (scheme in {"http", "hxxp", ""} and port not in {80, 443}) or (
            scheme in {"https", "hxxps"} and port != 443
        ):
            flags.append("unusual_port")

    raw_host = parts.hostname
    if not raw_host:
        netloc_fallback = parts.netloc.rsplit("@", 1)[-1].split(":", 1)[0]
        safe_dom = _safe_domain_label(netloc_fallback or "invalid-url")
        flags.append("malformed_url")
        return (
            ("malformed", scheme, safe_dom),
            URLFindingItem(
                domain=safe_dom,
                scheme=scheme,
                status="heuristic_warning",
                flags=tuple(sorted(set(flags))),
                note=_WARNING_NOTE,
            ),
        )

    host = raw_host.strip().lower().rstrip(".")
    if "%" in host:
        flags.append("encoded_host_chars")

    # Check IPv4 / IPv6 literal hosts.
    is_ip = False
    try:
        ip_obj = ipaddress.ip_address(host)
        is_ip = True
        flags.append("ip_address_host")
        host_canonical = str(ip_obj)
    except ValueError:
        host_canonical = host

    if not is_ip and _OBFUSCATED_IPV4_HOST_RE.match(host):
        flags.append("obfuscated_numeric_ip")

    # Punycode / non-ASCII / mixed-script homograph checks.
    if not is_ip:
        labels = host.split(".")
        has_punycode = any(lbl.startswith("xn--") for lbl in labels)
        has_non_ascii = any(ord(ch) > 127 for ch in host)
        if has_punycode:
            flags.append("punycode_idn")
            try:
                decoded_host = host.encode("ascii").decode("idna")
                if len(_detect_host_scripts(decoded_host)) > 1:
                    flags.append("mixed_script_host")
            except (UnicodeError, ValueError):
                flags.append("malformed_url")
        if has_non_ascii:
            flags.append("non_ascii_host")
            if len(_detect_host_scripts(host)) > 1:
                flags.append("mixed_script_host")
            try:
                host_ascii = host.encode("idna").decode("ascii")
            except (UnicodeError, ValueError):
                host_ascii = host
                flags.append("malformed_url")
        else:
            host_ascii = host

        if "." not in host and "obfuscated_numeric_ip" not in flags:
            flags.append("malformed_url")
        if _is_shortener(host_ascii) or _is_shortener(host):
            flags.append("url_shortener")
        if _subdomain_depth(host_ascii) >= 3:
            flags.append("excessive_subdomains")
        if _has_embedded_domain_in_subdomain(host_ascii):
            flags.append("embedded_domain_in_subdomain")
        # Ignore `xn--` double hyphens when checking hyphen density.
        non_puny_labels = [lbl[4:] if lbl.startswith("xn--") else lbl for lbl in labels]
        joined_non_puny = ".".join(non_puny_labels)
        if joined_non_puny.count("-") >= 3 or "--" in joined_non_puny:
            flags.append("hyphen_dense_host")
        if any(lbl.startswith("-") or lbl.endswith("-") or len(lbl) > 63 or not lbl for lbl in labels):
            flags.append("malformed_url")
        host_key = host_ascii
    else:
        host_key = host_canonical

    if "//" in parts.path:
        flags.append("double_slash_redirect_pattern")
    if _has_sensitive_query_keys(parts.query):
        flags.append("sensitive_query_params")

    safe_domain = _safe_domain_label(host_canonical)
    norm_path = parts.path.rstrip("/")
    dedup_key = (scheme, host_key, port, norm_path)
    unique_flags = tuple(sorted(set(flags)))
    status: URLItemStatus = "heuristic_warning" if unique_flags else "no_suspicious_indicators"
    note = _WARNING_NOTE if unique_flags else DEFAULT_URL_OFFLINE_NOTE
    return (
        dedup_key,
        URLFindingItem(
            domain=safe_domain,
            scheme=scheme,
            status=status,
            flags=unique_flags,
            note=note,
        ),
    )


def _merge_items(existing: URLFindingItem, incoming: URLFindingItem) -> URLFindingItem:
    merged_flags = tuple(sorted(set(existing.flags) | set(incoming.flags)))
    status: URLItemStatus = "heuristic_warning" if merged_flags else "no_suspicious_indicators"
    note = _WARNING_NOTE if merged_flags else DEFAULT_URL_OFFLINE_NOTE
    return URLFindingItem(
        domain=existing.domain,
        scheme=existing.scheme,
        status=status,
        flags=merged_flags,
        note=note,
    )


def analyze_urls(
    raw_message: object,
    *,
    application_url: str | None = None,
    sender_email: str | None = None,
) -> URLFinding:
    """
    Extract and perform offline structural inspection of URLs and email domains.

    Parameters
    ----------
    raw_message:
        Recruitment message text. Non-strings or blank strings are handled safely.
        Strings longer than `MAX_MESSAGE_CHARS` raise `ValueError` without echoing text.
    application_url:
        Optional explicit application URL string (bounded to `MAX_SINGLE_URL_CHARS`).
    sender_email:
        Optional sender email address (bounded to `MAX_SHORT_TEXT_CHARS`; only the
        domain portion is retained).
    """
    if application_url is not None:
        if not isinstance(application_url, str):
            raise ValueError(
                f"application_url must be a string or None, got {type(application_url).__name__}."
            )
        if len(application_url) > MAX_SINGLE_URL_CHARS:
            raise ValueError(
                f"application_url exceeds maximum allowed length of {MAX_SINGLE_URL_CHARS} characters."
            )

    if sender_email is not None:
        if not isinstance(sender_email, str):
            raise ValueError(
                f"sender_email must be a string or None, got {type(sender_email).__name__}."
            )
        if len(sender_email) > MAX_SHORT_TEXT_CHARS:
            raise ValueError(
                f"sender_email exceeds maximum allowed length of {MAX_SHORT_TEXT_CHARS} characters."
            )

    message_text = ""
    if isinstance(raw_message, str):
        if len(raw_message) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"raw_message exceeds maximum allowed length of {MAX_MESSAGE_CHARS} characters."
            )
        message_text = raw_message

    raw_urls, email_domains = _extract_raw_candidates(
        raw_message=message_text,
        application_url=application_url,
        sender_email=sender_email,
    )

    deduped: dict[tuple[Any, ...], URLFindingItem] = {}
    seen_raw: set[str] = set()
    for candidate in raw_urls:
        if candidate in seen_raw:
            continue
        seen_raw.add(candidate)
        key, item = _inspect_single_url(candidate)
        if key in deduped:
            deduped[key] = _merge_items(deduped[key], item)
        else:
            deduped[key] = item

    all_items = list(deduped.values())
    total_unique = len(all_items)
    capped_items = tuple(all_items[:MAX_EXTRACTED_URLS])

    if total_unique == 0:
        overall_status: URLOverallStatus = "none_found"
    elif any(item.status == "heuristic_warning" for item in capped_items) or any(
        item.status == "heuristic_warning" for item in all_items[MAX_EXTRACTED_URLS:]
    ):
        overall_status = "heuristic_warning"
    else:
        overall_status = "no_suspicious_indicators"

    return URLFinding(
        urls_found_count=total_unique,
        overall_status=overall_status,
        email_domains_found=tuple(email_domains),
        items=capped_items,
    )

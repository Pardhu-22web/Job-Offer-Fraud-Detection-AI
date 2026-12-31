"""
Phase 7.4: Offline Company Identity & Domain Verifier
-----------------------------------------------------
Compares a claimed company name against email/website domains using strictly
offline, conservative lexical and trusted-reference matching. Returns the
immutable Phase 7.1 `CompanyFinding` contract.

Status mapping (exact Phase 7.1 `CompanyVerificationStatus` enum):
- `verified_domain_match` : Confirmed ONLY against explicitly supplied,
                            non-free `reference_domains`.
- `plausible_domain_match`: Conservative lexical consistency between claimed
                            company name and registrable domain label; NOT
                            independently verified.
- `mismatched`            : Corporate domain conflicts with supplied
                            `reference_domains` or has zero lexical overlap
                            with a comparable company name (includes caveat
                            that third-party recruiters/subsidiaries exist).
- `free_email_for_company`: Only free/consumer webmail domain(s) supplied;
                            explicitly notes this alone is NOT proof of fraud.
- `unknown`               : Insufficient, unparseable, or non-comparable
                            evidence to assess identity.

Guarantees:
- Zero network activity (no web search, DNS lookup, WHOIS, or HTTP request).
- Never claims a company is genuine solely from a plausible domain name.
- Never stores raw email local parts, URL credentials, query values, or
  fragments in returned `CompanyFinding` fields.
- Independent of ML models, rule engine signals, URL analyzer, and risk scores.
"""

from __future__ import annotations

import ipaddress
import re
import unicodedata
from typing import Iterable
from urllib.parse import urlsplit

from src.inference.domain_constants import (
    MULTIPART_SUFFIXES,
    is_free_webmail_domain,
)
from src.inference.schemas import (
    MAX_REFERENCE_DOMAINS,
    MAX_SHORT_TEXT_CHARS,
    CompanyFinding,
    DomainProvenanceCategory,
    DomainProvenanceItem,
    DomainProvenanceSource,
    redact_sensitive_text,
)


MAX_APPLICATION_URL_CHARS = 2_000
MAX_CHECKED_DOMAINS = 50

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\u2060]")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Legal forms & overly generic descriptors stripped before lexical comparison.
_GENERIC_COMPANY_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "of",
        "inc",
        "incorporated",
        "llc",
        "llp",
        "ltd",
        "limited",
        "corp",
        "corporation",
        "co",
        "company",
        "pvt",
        "private",
        "plc",
        "gmbh",
        "ag",
        "sa",
        "bv",
        "nv",
        "group",
        "holdings",
        "technologies",
        "technology",
        "tech",
        "solutions",
        "services",
        "service",
        "systems",
        "labs",
        "lab",
        "software",
        "global",
        "international",
        "india",
        "usa",
        "us",
        "uk",
        "enterprises",
        "enterprise",
        "industries",
        "consulting",
        "ventures",
        "digital",
        "careers",
        "jobs",
        "hr",
        "recruiting",
        "recruitment",
    }
)


def _clean_text(value: str) -> str:
    return _CONTROL_CHARS_RE.sub("", _ZERO_WIDTH_RE.sub("", value)).strip()


def _normalize_domain(raw: str) -> str | None:
    """Safely normalize a bare domain, email address, or URL into a clean host."""
    cleaned = _clean_text(raw).lower()
    if not cleaned:
        return None

    # Reject backslashes in the authority segment before '@' stripping or
    # urlsplit() to prevent WHATWG browser vs. Python urlsplit confusion.
    if "://" not in cleaned:
        authority_prefix = cleaned.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        if "\\" in authority_prefix:
            return None

    # Handle email addresses by keeping ONLY the domain portion.
    if "@" in cleaned and "://" not in cleaned:
        cleaned = cleaned.rsplit("@", 1)[-1].strip()

    to_parse = cleaned if "://" in cleaned else f"//{cleaned}"
    try:
        parts = urlsplit(to_parse)
        if "\\" in parts.netloc:
            return None
        host = parts.hostname
    except ValueError:
        return None

    if not host:
        return None
    host = host.strip().lower().rstrip(".")
    if host.startswith("www.") and len(host) > 4:
        host = host[4:]

    # Reject IP literals and malformed hostnames without a dot.
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass

    if "." not in host or len(host) > 253 or "%" in host:
        return None
    labels = host.split(".")
    if any(not lbl or len(lbl) > 63 or lbl.startswith("-") or lbl.endswith("-") for lbl in labels):
        return None
    return redact_sensitive_text(host)


def _registrable_domain_and_label(domain: str) -> tuple[str, str]:
    """Return `(registrable_domain, primary_label)` respecting common multi-part ccTLDs."""
    labels = domain.split(".")
    if len(labels) <= 2:
        return domain, labels[0]
    tail2 = ".".join(labels[-2:])
    if tail2 in MULTIPART_SUFFIXES and len(labels) >= 3:
        reg = ".".join(labels[-3:])
        return reg, labels[-3]
    reg = ".".join(labels[-2:])
    return reg, labels[-2]


def _is_free_email_domain(domain: str) -> bool:
    return is_free_webmail_domain(domain)


def _matches_trusted_reference(domain: str, reference_domains: frozenset[str]) -> bool:
    """Exact match or dot-bounded subdomain match against trusted reference domains."""
    for ref in reference_domains:
        if domain == ref or domain.endswith(f".{ref}"):
            return True
    return False


def _company_lexical_candidates(company_name: str) -> tuple[list[str], set[str], set[str]]:
    """
    Derive conservative lexical candidates for a claimed company name:
    - `core_tokens`: non-generic ASCII alphanumeric tokens
    - `exact_slugs`: exact joined / hyphenated forms
    - `acronyms`: acronym for multi-word names (length >= 2)
    """
    normalized = unicodedata.normalize("NFKC", _clean_text(company_name)).lower()
    raw_tokens = [tok for tok in _TOKEN_SPLIT_RE.split(normalized) if tok]
    if not raw_tokens:
        return [], set(), set()

    core_tokens = [tok for tok in raw_tokens if tok not in _GENERIC_COMPANY_WORDS]
    # Remove single-letter leftovers only if there are longer core tokens.
    meaningful_core = [tok for tok in core_tokens if len(tok) >= 2] or core_tokens
    if not meaningful_core:
        return [], set(), set()

    exact_slugs: set[str] = {
        "".join(meaningful_core),
        "-".join(meaningful_core),
        "".join(raw_tokens),
        "-".join(raw_tokens),
    }
    if len(meaningful_core) == 1:
        exact_slugs.add(meaningful_core[0])

    # Also allow core + common legal/group suffix stripped from raw tokens (e.g. `acmecorp` or `acme`).
    if len(core_tokens) >= 2:
        exact_slugs.add("".join(core_tokens))
        exact_slugs.add("-".join(core_tokens))

    acronyms: set[str] = set()
    if len(raw_tokens) >= 2:
        full_acr = "".join(tok[0] for tok in raw_tokens if tok)
        if len(full_acr) >= 2:
            acronyms.add(full_acr)
    # Acronym excluding trailing legal suffix (e.g., "Tata Consultancy Services Ltd" -> "tcs").
    trimmed_legal = [
        tok
        for tok in raw_tokens
        if tok not in {"inc", "incorporated", "llc", "llp", "ltd", "limited", "corp", "corporation", "co", "company", "pvt", "private", "plc", "gmbh"}
    ]
    if len(trimmed_legal) >= 2:
        trim_acr = "".join(tok[0] for tok in trimmed_legal if tok)
        if len(trim_acr) >= 2:
            acronyms.add(trim_acr)

    return meaningful_core, exact_slugs, acronyms


def _is_lexically_plausible(domain: str, exact_slugs: set[str], acronyms: set[str]) -> bool:
    """
    Conservative lexical check strictly against the registrable domain's primary
    label so spoofed subdomains (`acme.com.evil.example`) and compound lookalikes
    (`acme-hr-login.example`) are NOT marked plausible.
    """
    _reg, primary_label = _registrable_domain_and_label(domain)
    if primary_label.startswith("xn--"):
        return False
    compact_label = primary_label.replace("-", "")
    if primary_label in exact_slugs or compact_label in exact_slugs:
        return True
    if primary_label in acronyms:
        return True
    return False


def _validate_optional_str(value: object, name: str, max_chars: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or None, got {type(value).__name__}.")
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        raise ValueError(f"{name} exceeds max length of {max_chars} characters.")
    return cleaned


def _collect_checked_domains_with_sources(
    sender_email: str | None,
    application_url: str | None,
    domains: Iterable[object],
    body_domains: Iterable[object],
    excluded_body_domains: Iterable[object],
) -> tuple[list[str], dict[str, list[DomainProvenanceSource]], list[str], bool]:
    """
    Return `(checked_domains, domain_sources_map, excluded_only_domains, had_unparseable)`.
    Preserves exact source provenance (`sender_email`, `application_url`, `message_body`)
    without placing third-party excluded body hosts into `checked_domains`.
    """
    seen_checked: set[str] = set()
    checked_out: list[str] = []
    sources_map: dict[str, list[DomainProvenanceSource]] = {}
    excluded_only: list[str] = []
    seen_excluded: set[str] = set()
    had_unparseable = False

    def _record_source(domain: str, source: DomainProvenanceSource) -> None:
        bucket = sources_map.setdefault(domain, [])
        if source not in bucket:
            bucket.append(source)

    def _add_checked(raw_value: str, source: DomainProvenanceSource) -> None:
        nonlocal had_unparseable
        norm = _normalize_domain(raw_value)
        if norm is None:
            had_unparseable = True
            return
        if norm not in seen_checked:
            if len(checked_out) >= MAX_CHECKED_DOMAINS:
                return
            seen_checked.add(norm)
            checked_out.append(norm)
        _record_source(norm, source)

    if sender_email is not None:
        if "@" not in sender_email:
            had_unparseable = True
        else:
            _add_checked(sender_email, "sender_email")

    if application_url is not None:
        _add_checked(application_url, "application_url")

    for idx, item in enumerate(domains):
        if not isinstance(item, str):
            raise ValueError(f"domains[{idx}] must be a string, got {type(item).__name__}.")
        if len(item) > MAX_APPLICATION_URL_CHARS:
            raise ValueError(f"domains[{idx}] exceeds max length of {MAX_APPLICATION_URL_CHARS} characters.")
        if item.strip():
            _add_checked(item, "message_body")

    for idx, item in enumerate(body_domains):
        if not isinstance(item, str):
            raise ValueError(f"body_domains[{idx}] must be a string, got {type(item).__name__}.")
        if len(item) > MAX_APPLICATION_URL_CHARS:
            raise ValueError(
                f"body_domains[{idx}] exceeds max length of {MAX_APPLICATION_URL_CHARS} characters."
            )
        if item.strip():
            _add_checked(item, "message_body")

    for idx, item in enumerate(excluded_body_domains):
        if not isinstance(item, str):
            raise ValueError(
                f"excluded_body_domains[{idx}] must be a string, got {type(item).__name__}."
            )
        if len(item) > MAX_APPLICATION_URL_CHARS:
            raise ValueError(
                f"excluded_body_domains[{idx}] exceeds max length of {MAX_APPLICATION_URL_CHARS} characters."
            )
        if item.strip():
            norm = _normalize_domain(item)
            if norm is None:
                continue
            _record_source(norm, "message_body")
            if norm not in seen_checked and norm not in seen_excluded:
                if len(excluded_only) < MAX_CHECKED_DOMAINS:
                    seen_excluded.add(norm)
                    excluded_only.append(norm)

    return checked_out, sources_map, excluded_only, had_unparseable


def _build_provenance_items(
    checked_domains: tuple[str, ...],
    excluded_only_domains: list[str],
    sources_map: dict[str, list[DomainProvenanceSource]],
    category_map: dict[str, DomainProvenanceCategory],
) -> tuple[DomainProvenanceItem, ...]:
    items: list[DomainProvenanceItem] = []
    for dom in checked_domains:
        srcs = tuple(sources_map.get(dom, ["message_body"]))
        items.append(
            DomainProvenanceItem(
                domain=dom,
                sources=srcs,
                category=category_map.get(dom, "unassessed"),
            )
        )
    for dom in excluded_only_domains:
        srcs = tuple(sources_map.get(dom, ["message_body"]))
        items.append(
            DomainProvenanceItem(
                domain=dom,
                sources=srcs,
                category="third_party_external",
            )
        )
    return tuple(items)


def verify_company_identity(
    claimed_company: str | None = None,
    *,
    sender_email: str | None = None,
    application_url: str | None = None,
    domains: tuple[str, ...] | list[str] = (),
    body_domains: tuple[str, ...] | list[str] = (),
    excluded_body_domains: tuple[str, ...] | list[str] = (),
    reference_domains: tuple[str, ...] = (),
) -> CompanyFinding:
    """
    Compare a claimed company name against email/website domains offline.

    Returns a Phase 7.1 `CompanyFinding` instance using strictly conservative
    evidence rules:
    - `verified_domain_match` ONLY when explicitly supplied trusted, non-free
      `reference_domains` match all corporate checked domains.
    - `free_email_for_company` explicitly notes free webmail alone is NOT proof
      of fraud.
    - `plausible_domain_match` explicitly notes lexical consistency is NOT
      independent verification.
    """
    company = _validate_optional_str(claimed_company, "claimed_company", MAX_SHORT_TEXT_CHARS)
    email = _validate_optional_str(sender_email, "sender_email", MAX_SHORT_TEXT_CHARS)
    app_url = _validate_optional_str(application_url, "application_url", MAX_APPLICATION_URL_CHARS)

    if not isinstance(domains, (tuple, list)):
        raise ValueError(f"domains must be a tuple or list of strings, got {type(domains).__name__}.")
    if not isinstance(body_domains, (tuple, list)):
        raise ValueError(
            f"body_domains must be a tuple or list of strings, got {type(body_domains).__name__}."
        )
    if not isinstance(excluded_body_domains, (tuple, list)):
        raise ValueError(
            f"excluded_body_domains must be a tuple or list of strings, got {type(excluded_body_domains).__name__}."
        )
    if not isinstance(reference_domains, (tuple, list)):
        raise ValueError(
            f"reference_domains must be a tuple or list of strings, got {type(reference_domains).__name__}."
        )
    if len(reference_domains) > MAX_REFERENCE_DOMAINS:
        raise ValueError(f"reference_domains exceeds max item count of {MAX_REFERENCE_DOMAINS}.")

    trusted_refs: set[str] = set()
    ignored_free_refs = False
    for idx, ref in enumerate(reference_domains):
        if not isinstance(ref, str):
            raise ValueError(f"reference_domains[{idx}] must be a string, got {type(ref).__name__}.")
        if len(ref) > MAX_SHORT_TEXT_CHARS:
            raise ValueError(
                f"reference_domains[{idx}] exceeds max length of {MAX_SHORT_TEXT_CHARS} characters."
            )
        norm_ref = _normalize_domain(ref)
        if not norm_ref:
            continue
        if _is_free_email_domain(norm_ref):
            # Consumer webmail domains cannot establish corporate identity verification.
            ignored_free_refs = True
            continue
        trusted_refs.add(norm_ref)

    checked_list, sources_map, excluded_only, had_unparseable = (
        _collect_checked_domains_with_sources(
            email, app_url, domains, body_domains, excluded_body_domains
        )
    )
    checked_tuple = tuple(checked_list)

    if company is None:
        return CompanyFinding(
            claimed_company=None,
            verification_status="unknown",
            checked_domains=checked_tuple,
            authenticity_status="not_checked",
            reference_source_trusted=False,
            domain_provenance=_build_provenance_items(
                checked_tuple, excluded_only, sources_map, {}
            ),
            explanation=(
                "Unverified: no claimed company name was provided to compare against domain evidence."
            ),
        )

    if not checked_tuple:
        note = (
            " Supplied email/URL values could not be parsed into valid domain names."
            if had_unparseable
            else ""
        )
        return CompanyFinding(
            claimed_company=company,
            verification_status="unknown",
            checked_domains=(),
            authenticity_status="insufficient_information",
            reference_source_trusted=bool(trusted_refs),
            domain_provenance=_build_provenance_items(
                (), excluded_only, sources_map, {}
            ),
            explanation=(
                f"Unverified: no valid email or website domains were available to compare "
                f"against the claimed company identity.{note}"
            ),
        )

    free_domains = [d for d in checked_tuple if _is_free_email_domain(d)]
    corporate_domains = [d for d in checked_tuple if not _is_free_email_domain(d)]
    trusted_frozen = frozenset(trusted_refs)
    category_map: dict[str, DomainProvenanceCategory] = {d: "free_email" for d in free_domains}

    # Case 1: Explicitly supplied trusted (non-free) reference domains.
    if trusted_frozen:
        if not corporate_domains:
            return CompanyFinding(
                claimed_company=company,
                verification_status="free_email_for_company",
                checked_domains=checked_tuple,
                authenticity_status="free_email_provider",
                reference_source_trusted=True,
                domain_provenance=_build_provenance_items(
                    checked_tuple, excluded_only, sources_map, category_map
                ),
                explanation=(
                    "Only free email provider domain(s) were observed rather than the supplied "
                    "trusted reference domain(s). A free email provider alone is not proof of "
                    "fraud, so independently verify this offer through official channels."
                ),
            )

        matched = [d for d in corporate_domains if _matches_trusted_reference(d, trusted_frozen)]
        unmatched = [d for d in corporate_domains if not _matches_trusted_reference(d, trusted_frozen)]
        for dom in matched:
            category_map[dom] = "trusted_match"
        for dom in unmatched:
            category_map[dom] = "conflict_trusted_reference"
        provenance = _build_provenance_items(
            checked_tuple, excluded_only, sources_map, category_map
        )

        if not unmatched and matched:
            free_note = (
                " Note: a free email domain was also present and is not verified by itself."
                if free_domains
                else ""
            )
            return CompanyFinding(
                claimed_company=company,
                verification_status="verified_domain_match",
                checked_domains=checked_tuple,
                authenticity_status="verified_trusted_reference",
                reference_source_trusted=True,
                domain_provenance=provenance,
                explanation=(
                    "Verified against explicitly supplied trusted, non-free reference domain(s) via "
                    f"exact or subdomain match ({', '.join(matched)}). Offline check only; "
                    f"does not verify sender ownership or email authenticity (SPF/DKIM).{free_note}"
                ),
            )

        return CompanyFinding(
            claimed_company=company,
            verification_status="mismatched",
            checked_domains=checked_tuple,
            authenticity_status="trusted_reference_conflict",
            reference_source_trusted=True,
            domain_provenance=provenance,
            explanation=(
                "Mismatch: observed corporate domain(s) "
                f"({', '.join(unmatched)}) do not match the explicitly supplied trusted "
                "reference domain(s). This conflicts with the reference list, though "
                "third-party recruiters or subsidiaries are possible; verify independently."
            ),
        )

    # Case 2: No trusted reference domains supplied (conservative offline check).
    ref_caveat = (
        " Consumer webmail reference domain(s) were ignored because they cannot verify "
        "corporate identity."
        if ignored_free_refs
        else ""
    )

    if not corporate_domains:
        return CompanyFinding(
            claimed_company=company,
            verification_status="free_email_for_company",
            checked_domains=checked_tuple,
            authenticity_status="free_email_provider",
            reference_source_trusted=False,
            domain_provenance=_build_provenance_items(
                checked_tuple, excluded_only, sources_map, category_map
            ),
            explanation=(
                "Unverified: only free email provider domain(s) were observed for the claimed "
                "company. Free email alone is not proof of fraud, as small employers and "
                f"independent recruiters sometimes use them; verify via official channels.{ref_caveat}"
            ),
        )

    core_tokens, exact_slugs, acronyms = _company_lexical_candidates(company)
    if not core_tokens:
        return CompanyFinding(
            claimed_company=company,
            verification_status="unknown",
            checked_domains=checked_tuple,
            authenticity_status="insufficient_information",
            reference_source_trusted=False,
            domain_provenance=_build_provenance_items(
                checked_tuple, excluded_only, sources_map, category_map
            ),
            explanation=(
                "Unverified: the claimed company name contains no comparable non-generic "
                "ASCII tokens, and no trusted reference domain was supplied. "
                f"Offline check only.{ref_caveat}"
            ),
        )

    plausible = [d for d in corporate_domains if _is_lexically_plausible(d, exact_slugs, acronyms)]
    unrelated = [d for d in corporate_domains if not _is_lexically_plausible(d, exact_slugs, acronyms)]
    for dom in plausible:
        category_map[dom] = "possible_lexical_match"
    for dom in unrelated:
        category_map[dom] = "unverified_mismatch"
    provenance = _build_provenance_items(
        checked_tuple, excluded_only, sources_map, category_map
    )

    if not unrelated and plausible:
        free_note = (
            " Note: a free email provider domain was also present and is not proof of fraud."
            if free_domains
            else ""
        )
        return CompanyFinding(
            claimed_company=company,
            verification_status="plausible_domain_match",
            checked_domains=checked_tuple,
            authenticity_status="possible_lexical_match",
            reference_source_trusted=False,
            domain_provenance=provenance,
            explanation=(
                "Plausible match: domain naming appears lexically consistent with the claimed "
                "company name, but is NOT independently verified because no trusted reference "
                "domain was supplied. A plausible domain alone does not prove the company or "
                f"sender is genuine.{free_note}{ref_caveat}"
            ),
        )

    return CompanyFinding(
        claimed_company=company,
        verification_status="mismatched",
        checked_domains=checked_tuple,
        authenticity_status="unverified_lexical_mismatch",
        reference_source_trusted=False,
        domain_provenance=provenance,
        explanation=(
            "Mismatch: corporate domain(s) "
            f"({', '.join(unrelated)}) do not appear lexically related to the claimed "
            "company name, and no trusted reference domain confirms the association. "
            "This may indicate spoofing or an unverified third-party recruiter/subsidiary; "
            f"confirm independently before responding.{ref_caveat}"
        ),
    )

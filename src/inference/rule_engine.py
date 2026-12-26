"""
Phase 7.3: Explainable Rule-Based Fraud Signal Detection
--------------------------------------------------------
Detects suspicious recruitment behaviours using bounded, linear-time regular
expressions grouped into five independent signal families:

1. `credential_theft`
2. `upfront_payment`
3. `unrealistic_offer`
4. `pressure_tactics`
5. `off_platform_contact`

Guarantees:
- Returns immutable Phase 7.1 `DetectedSignal` tuples (at most one canonical
  signal per family, keeping the highest-severity match deterministically).
- Sub-clause-scoped negation and disclaimer guards prevent unrelated negations
  or prepended warnings from suppressing affirmative demands in another clause,
  while still suppressing true warnings (`Scam alert:`, `Beware of`,
  `We never charge registration fees`, `Never share your OTP`).
- Does not flag neutral mentions of salary, money, urgency, WhatsApp chatbot
  development, internal transfers, or placement support.
- Redacts the FULL clause before extracting bounded whitespace-aligned evidence
  snippets so passwords, OTPs, PINs, CVVs, card numbers, phone numbers, email
  addresses, URLs, and bare domains are never truncated into leaked fragments
  and `[REDACTED]` markers are never split.
- Completely independent of ML models, probabilities, and final risk levels.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import re
import unicodedata
from typing import Pattern

from src.features.text_normalizer import replace_contact_entities
from src.inference.schemas import (
    MAX_EVIDENCE_CHARS,
    MAX_MESSAGE_CHARS,
    DetectedSignal,
    SignalFamily,
    SignalSeverity,
    redact_sensitive_text,
)


_SEVERITY_RANK: dict[str, int] = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\u2060]")
_WHITESPACE_RE = re.compile(r"[ \t]+")
# Split at actual sentence boundaries, newlines, and semicolons — preserving
# decimals ($50.00), abbreviations (Rs., Mr., Dr., Inc.), and domain names.
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\r\n|\n|;+|"
    r"(?<!\bRs\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bNo\.)(?<!\bSt\.)"
    r"(?<!\bInc\.)(?<!\bLtd\.)(?<!\bPvt\.)(?<!\bCo\.)(?<!\bO\.T\.P\.)(?<=[.!?])\s+)",
    re.IGNORECASE,
)
_TRUNCATED_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d[\d\s./-]{6,16}\d|\d{3}[-.\s]\d{3,4}(?:[-.\s]\d{3,4})?|\d{8,15})(?!\w)"
)
_TRUNCATED_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]*")
_BARE_DOMAIN_RE = re.compile(
    r"(?<![@\w.-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:[A-Za-z]{2,24})(?::\d{1,5})?(?:[/?#][^\s)<>]*)?"
)
_NON_DOMAIN_ABBREVS: frozenset[str] = frozenset(
    {"e.g", "i.e", "u.s", "u.k", "a.m", "p.m", "vs.", "etc.", "rs.", "mr.", "ms.", "dr."}
)

# Sub-clause separator used for scoped negation/disclaimer evaluation.
# Avoids splitting inside URL schemes (`https://`) or domain ports (`:8080`).
_SUBCLAUSE_BREAK_RE = re.compile(
    r"(?i)(?:[,;—–]+|:(?!//|\d)|\s-\s|\b(?:but|however|instead|yet)\b|"
    r"\band\b(?=\s+(?:please\s+)?(?:send|share|pay|transfer|deposit|wire|provide|give|enter|submit|forward|reply|"
    r"message|contact|text|dm|reach|connect)\b))"
)

# Negation cues checked strictly inside the immediate left context of the SAME sub-clause.
_LOCAL_NEGATION_RE = re.compile(
    r"(?i)\b(?:"
    r"never|no|not|without|zero|waived|exempt|free\s+of|"
    r"don'?t|do\s+not|does\s+not|doesn'?t|will\s+not|won'?t|cannot|can'?t|"
    r"refuse\s+to|avoid|decline"
    r")\b"
)
# Rule-specific negation check for `offer_easy_or_extreme_pay` where a negation
# can appear between "No experience needed" and "earn $500 per day" inside the match.
_OFFER_EARN_NEGATION_RE = re.compile(
    r"(?i)\b(?:never|not|don'?t|do\s+not|won'?t|will\s+not|cannot|can'?t)\s+"
    r"(?:ever\s+)?(?:expect\s+to\s+|promise\s+to\s+|guaranteed\s+to\s+)?"
    r"(?:earn|make|be\s+paid|get\s+paid|paid)\b"
)

# Explicit sentence-level educational/warning headers (e.g., "Scam alert: ...", "Example of a scam: ...").
_HEADER_DISCLAIMER_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:scam|fraud)\s+(?:alert|warning|notice|example)\s*[:—–-]"
    r"|^\s*disclaimer\s*[:—–-]"
    r"|^\s*warning\s*[:—–-]"
    r"|^\s*(?:here\s+is\s+(?:an\s+)?)?example\s+of\s+(?:a\s+)?(?:job\s+)?(?:scam|fraud)\s*[:—–-]"
    r"|^\s*beware\s+of\s+(?:scams?|fraud(?:sters?)?|fake\s+(?:jobs?|offers?|recruiters?)|scammers?)\s*[:—–-]"
    r"|^\s*watch\s+out\s+for\s+(?:scams?|fraud(?:sters?)?|scammers?)\s*[:—–-]"
    r"|^\s*if\s+(?:anyone|someone|a\s+recruiter|they)\s+(?:asks?|demands?|tells?|requests?)\b"
    r"|^\s*report\s+(?:anyone|someone|messages?|scams?)\s+(?:who|asking|demanding)\b"
    r")"
)

# Sub-clause-scoped disclaimer/negation wording (never suppresses a demand in another sub-clause).
_SUBCLAUSE_DISCLAIMER_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:never|do\s+not|don'?t)\s+(?:ever\s+)?(?:share|give|send|pay|transfer|wire|provide|disclose)\b"
    r"|\b(?:we|our\s+company|employers?|legitimate\s+(?:companies|employers?|recruiters?)|hr)\s+"
    r"(?:never|do\s+not|don'?t|does\s+not|doesn'?t|will\s+not|won'?t)\s+"
    r"(?:ever\s+)?(?:ask|charge|require|request|collect|demand|contact|interview|conduct)\b"
    r"|\bno\s+(?:registration|interview|training|application|security|onboarding|joining|processing|hidden|upfront)\s+"
    r"(?:fee|fees|deposit|charges?|payment|cost)\b"
    r"|\b(?:do\s+not|don'?t|never)\s+pay\b"
    r"|\b(?:beware\s+of|watch\s+out\s+for)\b"
    r"|\b(?:is|are)\s+(?:a\s+)?(?:common\s+)?(?:scam|fraud)\b"
    r"|\bsigns?\s+of\s+(?:a\s+)?(?:job\s+)?(?:scam|fraud)\b"
    r")"
)


_CRED_LIST_VERB_RE = re.compile(
    r"(?i)\b(?:share|send|provide|enter|submit|forward|reply(?:\s+[a-z]+){0,2}\s+with|"
    r"verify|confirm|give|type|read)\b"
)


@dataclass(frozen=True)
class RuleSpec:
    rule_id: str
    family: SignalFamily
    severity: SignalSeverity
    pattern: Pattern[str]
    reason: str
    check_negation: bool = True
    check_disclaimer: bool = True
    per_subclause: bool = True
    list_pattern: Pattern[str] | None = None


# Bounded, linear-time regexes (no nested quantifiers, bounded gaps).
# Note: `clause` is already split on sentence boundaries and stripped of newlines,
# so `.{0,40}` preserves decimals ($50.00) and abbreviations (Rs. 500) safely.
RULES: tuple[RuleSpec, ...] = (
    # --- Family 1: credential_theft ---
    RuleSpec(
        rule_id="cred_otp_request",
        family="credential_theft",
        severity="critical",
        pattern=re.compile(
            r"(?i)\b(?:share|send|provide|enter|submit|forward|reply(?:\s+[a-z]+){0,2}\s+with|verify|confirm|give|type|read)\b"
            r"[^,;:\n—–]{0,40}\b(?:otp|o[\s.-]+t[\s.-]+p\.?|one[\s-]time\s+(?:password|passcode|pin|code)|"
            r"2fa\s+code|mfa\s+code|verification\s+code|security\s+code|"
            r"\d[\s-]?digit\s+(?:verification\s+|security\s+|login\s+|sms\s+)?code|"
            r"code\s+sent\s+to\s+your\s+(?:phone|mobile|email|number))(?!\w)"
        ),
        list_pattern=re.compile(
            r"(?i)\b(?:share|send|provide|enter|submit|forward|reply(?:\s+[a-z]+){0,2}\s+with|verify|confirm|give|type|read)\b"
            r"[^;:\n—–]{0,110}\b(?:otp|o[\s.-]+t[\s.-]+p\.?|one[\s-]time\s+(?:password|passcode|pin|code)|"
            r"2fa\s+code|mfa\s+code|verification\s+code|security\s+code|"
            r"\d[\s-]?digit\s+(?:verification\s+|security\s+|login\s+|sms\s+)?code|"
            r"code\s+sent\s+to\s+your\s+(?:phone|mobile|email|number))(?!\w)"
        ),
        reason="Requests a one-time password (OTP), verification code, or multi-factor code.",
    ),
    RuleSpec(
        rule_id="cred_password_pin_request",
        family="credential_theft",
        severity="critical",
        pattern=re.compile(
            r"(?i)\b(?:share|send|provide|enter|submit|forward|reply(?:\s+[a-z]+){0,2}\s+with|give|confirm)\b"
            r"[^,;:\n]{0,40}\b(?:passwords?|passwd|passcode|atm\s+pin|account\s+pin|security\s+pin|"
            r"bank(?:ing)?\s+(?:login|password|credentials|pin)|login\s+credentials|"
            r"netbanking\s+password|cvv|cvc)\b"
        ),
        list_pattern=re.compile(
            r"(?i)\b(?:share|send|provide|enter|submit|forward|reply(?:\s+[a-z]+){0,2}\s+with|give|confirm)\b"
            r"[^;:\n]{0,110}\b(?:passwords?|passwd|passcode|atm\s+pin|account\s+pin|security\s+pin|"
            r"bank(?:ing)?\s+(?:login|password|credentials|pin)|login\s+credentials|"
            r"netbanking\s+password|cvv|cvc)\b"
        ),
        reason="Requests passwords, banking credentials, PINs, or card security codes.",
    ),
    RuleSpec(
        rule_id="cred_sensitive_financial_id",
        family="credential_theft",
        severity="high",
        pattern=re.compile(
            r"(?i)\b(?:share|send|provide|reply(?:\s+[a-z]+){0,2}\s+with|give|forward)\b"
            r"[^,;:\n]{0,40}\b(?:debit\s+card|credit\s+card|card\s+number|"
            r"social\s+security\s+number|ssn|aadhaar\s+(?:otp|number)|pan\s+card\s+pin)\b"
        ),
        list_pattern=re.compile(
            r"(?i)\b(?:share|send|provide|reply(?:\s+[a-z]+){0,2}\s+with|give|forward)\b"
            r"[^;:\n]{0,110}\b(?:debit\s+card|credit\s+card|card\s+number|"
            r"social\s+security\s+number|ssn|aadhaar\s+(?:otp|number)|pan\s+card\s+pin)\b"
        ),
        reason="Requests sensitive financial card or government identity credentials in a recruitment message.",
    ),
    # --- Family 2: upfront_payment ---
    RuleSpec(
        rule_id="pay_pre_employment_fee",
        family="upfront_payment",
        severity="critical",
        pattern=re.compile(
            r"(?i)(?:"
            r"(?:\b(?:pay|send|transfer|deposit|wire|submit|remit|cover)\b[^,;:\n]{0,40}"
            r"|\b(?:requires?|must\s+pay|need\s+to\s+pay|charges?)\b[^,;:\n]{0,25})"
            r"\b(?:registration|interview|application|processing|onboarding|joining|"
            r"offer\s+letter|background\s+check|training|uniform|equipment|laptop|"
            r"security|refundable|document(?:ation)?|verification|assessment|gate\s+pass|id\s+card)"
            r"\s+(?:fee|fees|deposit|charges?|amount|cost|payment)\b"
            r"|\b(?:refundable\s+)?(?:registration|interview|application|processing|onboarding|"
            r"joining|training|security|equipment|laptop|verification)\s+"
            r"(?:fee|fees|deposit|charges?|payment)\b[^,;:\n]{0,30}"
            r"\b(?:is\s+(?:mandatory|required|payable|applicable|needed)|must\s+be\s+paid|"
            r"before\s+(?:joining|starting|interview|onboarding|day\s+one))\b"
            r")"
        ),
        reason="Requests an upfront or mandatory fee/deposit tied to hiring, interviews, training, or onboarding.",
    ),
    RuleSpec(
        rule_id="pay_crypto_or_payment_app",
        family="upfront_payment",
        severity="critical",
        pattern=re.compile(
            r"(?i)\b(?:pay|send|buy|purchase|transfer|deposit|wire|remit)\b.{0,40}"
            r"\b(?:gift\s+cards?|itunes\s+cards?|google\s+play\s+cards?|steam\s+cards?|"
            r"amazon\s+(?:gift\s+)?cards?|crypto(?:currency)?|bitcoin|btc|usdt|ethereum|"
            r"moneygram|western\s+union|zelle|venmo|cash\s*app|upi|paytm|phonepe|gpay)\b"
        ),
        reason="Requests payment via gift cards, cryptocurrency, wire services, or instant peer-to-peer payment apps.",
    ),
    RuleSpec(
        rule_id="pay_before_employment",
        family="upfront_payment",
        severity="high",
        pattern=re.compile(
            r"(?i)\b(?:pay|transfer|deposit|wire|send\s+(?:money|funds|payment))\b"
            r".{0,45}\b(?:before\s+(?:joining|starting|day\s+one|interview|onboarding|"
            r"receiving\s+(?:your\s+)?offer)|"
            r"to\s+(?:confirm|secure|reserve|book|activate|unlock)\s+(?:your|the)\s+"
            r"(?:seat|slot|offer|position|job|internship|interview|laptop|equipment))\b"
        ),
        reason="Asks for payment before employment or to reserve a job/interview slot.",
    ),
    RuleSpec(
        rule_id="pay_fake_check_equipment",
        family="upfront_payment",
        severity="high",
        pattern=re.compile(
            r"(?i)\b(?:deposit|cash)\s+(?:a|the|our|this)\s+check\b"
            r".{0,45}\b(?:send|wire|transfer|return|purchase|buy|vendor)\b"
        ),
        reason="Matches a check-deposit and forward/vendor-purchase payment pattern.",
        per_subclause=False,
    ),
    # --- Family 3: unrealistic_offer ---
    RuleSpec(
        rule_id="offer_guaranteed_selection",
        family="unrealistic_offer",
        severity="high",
        pattern=re.compile(
            r"(?i)\b(?:guaranteed\s+(?:job|placement|selection|offer|hiring|employment|internship|income|earning)"
            r"(?!\s+(?:(?:placement\s+)?(?:support|assistance|guidance|services?|cell)|"
            r"satisfaction|growth|learning|mentorship)\b)"
            r"|100%\s+(?:guaranteed|sure|assured)\s+(?:job|placement|selection|offer|income)"
            r"|100%\s+job\s+guarantee"
            r"|direct\s+joining\s+without\s+(?:an?\s+)?interview"
            r"|no\s+interview\s+(?:required|needed)"
            r"(?!\s+for\s+(?:(?:senior|junior|existing|current)\s+)?internal\s+(?:transfers?|candidates?|roles?|promotions?)\b)"
            r"|instant\s+offer\s+letter"
            r"|hired\s+immediately\s+without\s+(?:an?\s+)?interview)\b"
        ),
        reason="Claims guaranteed job selection, placement, or hiring without an interview.",
        check_negation=False,
    ),
    RuleSpec(
        rule_id="offer_easy_or_extreme_pay",
        family="unrealistic_offer",
        severity="medium",
        pattern=re.compile(
            r"(?i)(?:"
            r"\b(?:easy\s+money|get\s+rich\s+quick|make\s+money\s+fast|"
            r"unlimited\s+daily\s+income\s+guaranteed)\b"
            r"|\bno\s+(?:experience|skills?|qualifications?)\s+(?:needed|required)\b"
            r".{0,45}\b(?:earn|make|paid)\s+[$£€₹]\s?\d{3,6}\s*(?:per|a|/)\s*(?:day|hour|week)\b"
            r"|\bearn\s+[$£€₹]\s?\d{3,6}\s*(?:per|a|/)\s*(?:day|hour)\b"
            r".{0,40}\b(?:working|work|just|only)\s+\d{1,2}\s*(?:min|mins|minutes?|hrs?|hours?)\b"
            r")"
        ),
        reason="Combines unrealistic fast/high pay claims with minimal effort or no experience.",
        per_subclause=False,
    ),
    # --- Family 4: pressure_tactics ---
    RuleSpec(
        rule_id="pressure_consequence_threat",
        family="pressure_tactics",
        severity="medium",
        pattern=re.compile(
            r"(?i)(?:"
            r"\bfailure\s+to\s+(?:pay|respond|verify|submit)\s+(?:immediately|within)\b"
            r"|\byour\s+(?:offer|slot|spot|position|seat|application)\s+will\s+be\s+"
            r"(?:permanently\s+|immediately\s+)?"
            r"(?:revoked|cancelled|canceled|forfeited|terminated|reassigned)\s+"
            r"(?:unless|if\s+you\s+do\s+not|if\s+not)\b"
            r"|\bact\s+now\s+or\s+lose\s+(?:your|this)\s+(?:offer|slot|spot|position|job)\b"
            r")"
        ),
        reason="Threatens revocation or loss of the offer unless the recipient acts immediately.",
    ),
    RuleSpec(
        rule_id="pressure_urgent_action_deadline",
        family="pressure_tactics",
        severity="medium",
        pattern=re.compile(
            r"(?i)(?:"
            r"\b(?:within\s+(?:the\s+next\s+)?(?:\d{1,2}\s*(?:min|mins|minutes?|hrs?|hours?)|24\s*hours?)|"
            r"before\s+midnight|right\s+now)\b.{0,45}"
            r"\b(?:pay|deposit|transfer|share\s+(?:your\s+)?(?:\d[\s-]?digit\s+)?(?:verification\s+|security\s+)?(?:otp|o[\s.-]+t[\s.-]+p\.?|pin|password|verification\s+code|security\s+code)|"
            r"send\s+(?:the\s+)?(?:your\s+)?(?:\d[\s-]?digit\s+)?(?:fee|money|otp|o[\s.-]+t[\s.-]+p\.?|pin|password|verification\s+code|security\s+code)|"
            r"lose|forfeit(?:ed)?|expire|revoked|cancelled|canceled|disqualified|given\s+to\s+(?:another|the\s+next\s+candidate))(?!\w)"
            r"|\b(?:pay|deposit|transfer|share\s+(?:your\s+)?(?:\d[\s-]?digit\s+)?(?:verification\s+|security\s+)?(?:otp|o[\s.-]+t[\s.-]+p\.?|pin|password|verification\s+code|security\s+code)|"
            r"send\s+(?:the\s+)?(?:your\s+)?(?:\d[\s-]?digit\s+)?(?:fee|money|otp|o[\s.-]+t[\s.-]+p\.?|pin|password|verification\s+code|security\s+code))(?!\w)"
            r".{0,60}\b(?:within\s+(?:the\s+next\s+)?(?:\d{1,2}\s*(?:min|mins|minutes?|hrs?|hours?)|24\s*hours?)|"
            r"before\s+midnight|right\s+now|immediately\s+or\s+lose)\b"
            r")"
        ),
        reason="Uses an urgent short deadline tied to payment, credential sharing, or losing the offer.",
    ),
    # --- Family 5: off_platform_contact ---
    RuleSpec(
        rule_id="contact_move_off_platform",
        family="off_platform_contact",
        severity="medium",
        pattern=re.compile(
            r"(?i)(?:"
            r"\b(?:contact|message|text|ping|reach|connect|dm|chat\s+with|interview|"
            r"confirm|reply|respond|continue|"
            r"send\s+(?:your\s+)?(?:\d[\s-]?digit\s+)?(?:details|resume|cv|documents?|payment|fee|"
            r"otp|o[\s.-]+t[\s.-]+p\.?|verification\s+code|security\s+code|pin|password))\b"
            r".{0,45}\b(?:on|via|through|over|at)\s+"
            r"(?:whatsapp|telegram|signal|hangouts|kik|wickr|zangi|wechat)\b"
            r"|\b(?:whatsapp|telegram|signal|hangouts|kik|wickr|zangi|wechat)\s+"
            r"(?:interview|hiring|onboarding|hr\s+team|coordinator|manager)\b"
            r")"
        ),
        reason="Directs recruitment communication, interviews, or document submission to an informal messaging app.",
    ),
    RuleSpec(
        rule_id="contact_exclusive_unofficial_channel",
        family="off_platform_contact",
        severity="low",
        pattern=re.compile(
            r"(?i)\b(?:only|exclusively)\s+(?:via|on|through)\s+"
            r"(?:whatsapp|telegram|signal|personal\s+email)\b"
            r"|\bno\s+official\s+(?:company\s+)?(?:email|website|portal)\b"
        ),
        reason="Restricts recruitment communication exclusively to unofficial or personal channels.",
    ),
)


def _preprocess_for_rules(text: str) -> str:
    """Normalize invisible chars and Unicode compatibility without losing punctuation."""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned)


def _subclause_span(clause: str, pos: int) -> tuple[int, int]:
    """Return `(start, end)` bounds of the sub-clause containing `pos`."""
    left = 0
    right = len(clause)
    for m in _SUBCLAUSE_BREAK_RE.finditer(clause):
        if m.end() <= pos:
            left = m.end()
        elif m.start() >= pos:
            right = m.start()
            break
    return left, right


def _locate_subclause_bounds(
    subclause_starts: list[int],
    subclause_targets: list[tuple[int, int, str]],
    pos: int,
    fallback_end: int,
) -> tuple[int, int]:
    """Locate precomputed `(start, end)` sub-clause bounds for `pos` in O(log k)."""
    if not subclause_starts:
        return pos, fallback_end
    idx = bisect_right(subclause_starts, pos) - 1
    if idx >= 0:
        sc_start, sc_end, _ = subclause_targets[idx]
        if sc_start <= pos <= sc_end:
            return sc_start, sc_end
    return pos, fallback_end


def _is_negated_or_disclaimer(
    clause: str,
    match_start: int,
    match_end: int,
    check_negation: bool,
    check_disclaimer: bool,
    subclause_bounds: tuple[int, int] | None = None,
    check_header: bool = True,
) -> bool:
    """
    Scope negation and disclaimer checks strictly to the matching sub-clause,
    while honoring explicit sentence-level warning headers (`Scam alert:`,
    `Disclaimer:`, `If anyone asks...`).
    """
    if check_header and check_disclaimer and _HEADER_DISCLAIMER_RE.search(clause):
        return True

    if subclause_bounds is None:
        sc_start, sc_end = _subclause_span(clause, match_start)
    else:
        sc_start, sc_end = subclause_bounds
    subclause = clause[sc_start:sc_end]

    if check_disclaimer and _SUBCLAUSE_DISCLAIMER_RE.search(subclause):
        return True

    if not check_negation:
        return False

    local_prefix = clause[sc_start:match_start]
    # Only check immediate left window within the same sub-clause.
    local_prefix = local_prefix[-70:]
    # Narrow further if preceded by "please" / "instead" / "however" / "but".
    pivot = re.split(r"(?i)\b(?:but|however|instead|please)\b", local_prefix)[-1]
    return bool(_LOCAL_NEGATION_RE.search(pivot))


def _replace_bare_domain(match: re.Match[str]) -> str:
    token = match.group(0)
    stripped = token.rstrip(".,;:!?\"')]}")
    trailing = token[len(stripped) :]
    low = stripped.lower()
    if low in _NON_DOMAIN_ABBREVS or low.startswith("__url") or low.startswith("__email"):
        return token
    return f"__url__{trailing}"


def _redact_full_clause(clause: str) -> str:
    """Apply contact, bare-domain, phone, email, and credential redaction to the full clause."""
    masked = replace_contact_entities(clause)
    masked = _BARE_DOMAIN_RE.sub(_replace_bare_domain, masked)
    masked = _TRUNCATED_PHONE_RE.sub(" __phone__ ", masked)
    masked = _TRUNCATED_EMAIL_RE.sub(" __email__ ", masked)
    masked = _WHITESPACE_RE.sub(" ", masked).strip()
    return redact_sensitive_text(masked)


def _slice_on_word_boundaries(text: str, max_chars: int = MAX_EVIDENCE_CHARS, anchor_ratio: float = 0.5) -> str:
    """
    Extract a bounded snippet on whitespace boundaries without splitting
    `[REDACTED]`, `[REDACTED_NUMBER]`, `__url__`, `__email__`, or `__phone__`.
    """
    if len(text) <= max_chars:
        return text

    words = text.split(" ")
    center_char = int(len(text) * max(0.0, min(1.0, anchor_ratio)))
    # Find word index closest to center_char.
    cum = 0
    center_idx = 0
    for i, w in enumerate(words):
        cum += len(w) + 1
        if cum >= center_char:
            center_idx = i
            break

    # Expand outward symmetrically while respecting max_chars (leave room for ellipsis).
    budget = max(1, max_chars - 2)
    lo = center_idx
    hi = center_idx
    cur = words[center_idx]
    if len(cur) > budget:
        # Never expose partial secrets from an oversized unspaced token.
        return "[REDACTED]" if "REDACTED" in cur else "__token__"

    while True:
        expanded = False
        if lo > 0:
            cand_len = len(words[lo - 1]) + 1 + len(" ".join(words[lo : hi + 1]))
            if cand_len <= budget:
                lo -= 1
                expanded = True
        if hi + 1 < len(words):
            cand_len = len(" ".join(words[lo : hi + 1])) + 1 + len(words[hi + 1])
            if cand_len <= budget:
                hi += 1
                expanded = True
        if not expanded:
            break

    snippet = " ".join(words[lo : hi + 1])
    prefix = "…" if lo > 0 else ""
    suffix = "…" if hi + 1 < len(words) else ""
    return f"{prefix}{snippet}{suffix}"


def _redact_evidence(clause: str, match_start: int, match_end: int) -> str:
    """Redact the FULL clause first, then take a bounded whitespace-aligned excerpt."""
    full_redacted = _redact_full_clause(clause)
    if not full_redacted:
        return ""
    mid = (match_start + match_end) / 2.0
    ratio = mid / len(clause) if clause else 0.5
    return _slice_on_word_boundaries(full_redacted, max_chars=MAX_EVIDENCE_CHARS, anchor_ratio=ratio)


def detect_fraud_signals_detailed(
    raw_message: object,
) -> tuple[tuple[DetectedSignal, ...], tuple[DetectedSignal, ...]]:
    """
    Analyze a recruitment message and return `(primary_signals, secondary_signals)`.

    - `primary_signals`: deduplicated highest-severity signal per family (used
      exclusively for risk scoring and corroboration, identical to
      `detect_fraud_signals()`).
    - `secondary_signals`: additional distinct `(family, rule_id)` matches
      within families that already have a primary signal, preserved strictly for
      user-facing explainability (never counted as extra risk or corroboration).
    """
    if not isinstance(raw_message, str):
        return (), ()
    if len(raw_message) > MAX_MESSAGE_CHARS:
        raise ValueError(
            f"raw_message exceeds maximum allowed length of {MAX_MESSAGE_CHARS} characters."
        )
    if not raw_message.strip():
        return (), ()

    prepared = _preprocess_for_rules(raw_message)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(prepared) if c.strip()]

    best_by_rule: dict[tuple[SignalFamily, str], DetectedSignal] = {}
    for clause in clauses:
        if _HEADER_DISCLAIMER_RE.search(clause):
            continue

        redacted_clause_cache: str | None = None
        subclause_targets: list[tuple[int, int, str]] = []
        subclause_starts: list[int] = []
        pos = 0
        for brk in _SUBCLAUSE_BREAK_RE.finditer(clause):
            if brk.start() > pos:
                piece = clause[pos : brk.start()]
                if piece.strip():
                    subclause_targets.append((pos, brk.start(), piece))
                    subclause_starts.append(pos)
            pos = brk.end()
        if pos < len(clause):
            piece = clause[pos:]
            if piece.strip():
                subclause_targets.append((pos, len(clause), piece))
                subclause_starts.append(pos)

        # Precompute bounded comma-list spans anchored on non-negated credential verbs
        # so lists like "reply immediately with your password, account PIN, and OTP"
        # keep negation isolation intact for unrelated clauses.
        comma_list_spans: list[tuple[int, int, int, str]] = []
        for idx, (sc_start, sc_end, sc_text) in enumerate(subclause_targets):
            if _SUBCLAUSE_DISCLAIMER_RE.search(sc_text):
                continue
            verb_match = _CRED_LIST_VERB_RE.search(sc_text)
            if not verb_match:
                continue
            if _is_negated_or_disclaimer(
                clause=clause,
                match_start=sc_start + verb_match.start(),
                match_end=sc_start + verb_match.end(),
                check_negation=True,
                check_disclaimer=True,
                subclause_bounds=(sc_start, sc_end),
                check_header=False,
            ):
                continue
            prev_end = sc_end
            last_end = sc_end
            joined_count = 0
            for j in range(idx + 1, len(subclause_targets)):
                if joined_count >= 3:
                    break
                next_start, next_end, next_text = subclause_targets[j]
                if clause[prev_end:next_start].strip() != ",":
                    break
                if next_end - sc_start > 260:
                    break
                if (
                    _LOCAL_NEGATION_RE.search(next_text)
                    or _SUBCLAUSE_DISCLAIMER_RE.search(next_text)
                    or _CRED_LIST_VERB_RE.search(next_text)
                ):
                    break
                prev_end = next_end
                last_end = next_end
                joined_count += 1
            if joined_count > 0:
                comma_list_spans.append((sc_start, sc_end, last_end, clause[sc_start:last_end]))

        for rule in RULES:
            if rule.per_subclause:
                search_targets = subclause_targets
            else:
                search_targets = [(0, len(clause), clause)]

            matched = False
            for base_offset, target_end, target_text in search_targets:
                for match in rule.pattern.finditer(target_text):
                    abs_start = base_offset + match.start()
                    abs_end = base_offset + match.end()
                    if rule.per_subclause:
                        sc_bounds = (base_offset, target_end)
                    else:
                        sc_bounds = _locate_subclause_bounds(
                            subclause_starts,
                            subclause_targets,
                            abs_start,
                            len(clause),
                        )
                    if _is_negated_or_disclaimer(
                        clause=clause,
                        match_start=abs_start,
                        match_end=abs_end,
                        check_negation=rule.check_negation,
                        check_disclaimer=rule.check_disclaimer,
                        subclause_bounds=sc_bounds,
                        check_header=False,
                    ):
                        continue
                    if (
                        rule.rule_id == "offer_easy_or_extreme_pay"
                        and _OFFER_EARN_NEGATION_RE.search(match.group(0))
                    ):
                        continue

                    if redacted_clause_cache is None:
                        redacted_clause_cache = _redact_full_clause(clause)
                    mid = (abs_start + abs_end) / 2.0
                    ratio = mid / len(clause) if clause else 0.5
                    evidence = _slice_on_word_boundaries(
                        redacted_clause_cache,
                        max_chars=MAX_EVIDENCE_CHARS,
                        anchor_ratio=ratio,
                    )

                    candidate = DetectedSignal(
                        family=rule.family,
                        rule_id=rule.rule_id,
                        severity=rule.severity,
                        reason=rule.reason,
                        redacted_evidence=evidence,
                    )
                    rule_key = (rule.family, rule.rule_id)
                    existing_rule = best_by_rule.get(rule_key)
                    if existing_rule is None or (
                        _SEVERITY_RANK[candidate.severity] > _SEVERITY_RANK[existing_rule.severity]
                    ):
                        best_by_rule[rule_key] = candidate
                    matched = True
                    break
                if matched:
                    break

            if not matched and rule.list_pattern is not None and comma_list_spans:
                for span_start, anchor_end, _span_end, span_text in comma_list_spans:
                    for match in rule.list_pattern.finditer(span_text):
                        abs_start = span_start + match.start()
                        abs_end = span_start + match.end()
                        if _is_negated_or_disclaimer(
                            clause=clause,
                            match_start=abs_start,
                            match_end=abs_end,
                            check_negation=rule.check_negation,
                            check_disclaimer=rule.check_disclaimer,
                            subclause_bounds=(span_start, anchor_end),
                            check_header=False,
                        ):
                            continue
                        if redacted_clause_cache is None:
                            redacted_clause_cache = _redact_full_clause(clause)
                        mid = (abs_start + abs_end) / 2.0
                        ratio = mid / len(clause) if clause else 0.5
                        evidence = _slice_on_word_boundaries(
                            redacted_clause_cache,
                            max_chars=MAX_EVIDENCE_CHARS,
                            anchor_ratio=ratio,
                        )
                        candidate = DetectedSignal(
                            family=rule.family,
                            rule_id=rule.rule_id,
                            severity=rule.severity,
                            reason=rule.reason,
                            redacted_evidence=evidence,
                        )
                        rule_key = (rule.family, rule.rule_id)
                        existing_rule = best_by_rule.get(rule_key)
                        if existing_rule is None or (
                            _SEVERITY_RANK[candidate.severity]
                            > _SEVERITY_RANK[existing_rule.severity]
                        ):
                            best_by_rule[rule_key] = candidate
                        matched = True
                        break
                    if matched:
                        break

    # Select primary signal per family preserving exact legacy `RULES` order on
    # equal-severity ties (first highest-severity match wins).
    rule_order = {rule.rule_id: idx for idx, rule in enumerate(RULES)}
    best_by_family: dict[SignalFamily, DetectedSignal] = {}
    for sig in sorted(
        best_by_rule.values(),
        key=lambda s: (rule_order.get(s.rule_id, len(rule_order)), s.family, s.rule_id),
    ):
        existing = best_by_family.get(sig.family)
        if existing is None or (
            _SEVERITY_RANK[sig.severity] > _SEVERITY_RANK[existing.severity]
        ):
            best_by_family[sig.family] = sig

    primary_rule_keys = {(s.family, s.rule_id) for s in best_by_family.values()}
    primary_ordered = tuple(
        sorted(
            best_by_family.values(),
            key=lambda s: (-_SEVERITY_RANK[s.severity], s.family, s.rule_id),
        )
    )
    secondary_ordered = tuple(
        sorted(
            (s for key, s in best_by_rule.items() if key not in primary_rule_keys),
            key=lambda s: (-_SEVERITY_RANK[s.severity], s.family, s.rule_id),
        )
    )
    return primary_ordered, secondary_ordered


def detect_fraud_signals(raw_message: object) -> tuple[DetectedSignal, ...]:
    """
    Analyze a recruitment message and return deduplicated `DetectedSignal` items
    (at most one highest-severity signal per family, sorted deterministically).

    - Non-string or blank input returns `()`.
    - Oversized input (`> MAX_MESSAGE_CHARS`) raises `ValueError` without echoing text.
    """
    primary, _secondary = detect_fraud_signals_detailed(raw_message)
    return primary

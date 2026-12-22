"""
Phase 4: Reproducible Text Normalization Module
-----------------------------------------------
Provides stateless, deterministic text normalization functions and a
scikit-learn compatible transformer (`TextNormalizer`) so the exact same
cleaning rules apply during training, validation, testing, and inference.

Design principles:
- Never modifies raw `message_text`; always produces normalized strings.
- Uses `html.unescape` (bounded up to 2 passes for double-escaped entities).
- Preserves fraud-relevant cues in the default `balanced` mode:
  numbers, currency symbols ($ £ € ₹ ¥), percentages, repeated urgency
  punctuation (`!!`, `??`), and semantic contact tokens (`__url__`,
  `__email__`, `__phone__`).
- Maps BOTH EMSCAD anonymized placeholders (`#URL_<hex>#`, `#EMAIL_<hex>#`,
  `#PHONE_<hex>#`) AND real-world URLs/emails/phones to the same tokens so
  training and live user inference speak the same vocabulary.
- Supports three explicit modes (`minimal`, `balanced`, `aggressive`) for
  transparent ablation and comparison.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from typing import Iterable, Literal

from sklearn.base import BaseEstimator, TransformerMixin

NormalizationMode = Literal["minimal", "balanced", "aggressive"]
VALID_MODES: tuple[NormalizationMode, ...] = ("minimal", "balanced", "aggressive")

# Pre-compiled patterns for speed and readability.
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_ANGLE_EMAIL_RE = re.compile(r"<([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})>")
_ANGLE_URL_RE = re.compile(r"<((?:https?://|www\.)[^\s<>\"']+)>", re.IGNORECASE)
_ANCHOR_HREF_RE = re.compile(
    r"<a\b[^>]*\bhref\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s>]+))[^>]*>",
    re.IGNORECASE,
)
_HTTP_OR_WWW_PREFIX_RE = re.compile(r"^(?:https?://|www\.)", re.IGNORECASE)
_MAILTO_PREFIX_RE = re.compile(r"^mailto:", re.IGNORECASE)
_TEL_PREFIX_RE = re.compile(r"^tel:", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*\b[^>]*>")

# EMSCAD anonymized placeholders (hex hashes of any length >= 8).
# Trailing `#` is optional in case a message was truncated.
_EMSCAD_URL_RE = re.compile(r"#URL_[a-fA-F0-9]{8,}#?", re.IGNORECASE)
_EMSCAD_EMAIL_RE = re.compile(r"#EMAIL_[a-fA-F0-9]{8,}#?", re.IGNORECASE)
_EMSCAD_PHONE_RE = re.compile(r"#PHONE_[a-fA-F0-9]{8,}#?", re.IGNORECASE)

# Real-world URLs, email addresses, and phone numbers.
# Note: URLs are replaced before emails/phones so query params aren't misread.
# - `(?<![@\w.])` prevents matching `www.` inside emails/subdomains (e.g. `jobs@www.example.com`).
# - `(?<![!?])` leaves trailing urgency markers (`!!`, `??`) outside the URL match.
_REAL_URL_RE = re.compile(
    r"(?<![@\w.])(?:https?://|www\.)[^\s<>\"']+(?<![!?])",
    re.IGNORECASE,
)
_REAL_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
# Careful phone regex: avoids matching signed amounts (`+100000 USD`), salary ranges
# (`80000 - 130000`), or years (`2012-2014`), while matching valid international numbers
# with 2-digit area codes (`+44 20 7946 0958`, `+91 80 42821630`) and E.164 (`+919876543210`).
_REAL_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+\d{1,3}[\s./-](?:\(\d{1,4}\)[\s./-]?)?\d{2,5}[\s./-]\d{3,8}(?:[\s./-]\d{2,5})?"
    r"|\+\d{1,3}\(\d{1,4}\)[\s./-]?\d{3,5}[\s./-]\d{3,5}"
    r"|\+\d{10,15}"
    r"|\(\d{3}\)[\s./-]?\d{3}[\s./-]?\d{4}"
    r"|\d{3}[-./\s]\d{3}[-./\s]\d{4}"
    r"|\d{10,13}"
    r")(?!\w)"
)

# Zero-width / BOM invisible characters.
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff\u2060]")
# Commas inside formatted numbers (e.g. 130,000 -> 130000; 1,500.50 -> 1500.50).
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
# Currency symbols and percent sign (spaced out in balanced mode so tokenizers keep them).
_CURRENCY_PERCENT_RE = re.compile(r"([$£€₹¥%])")
# Repeated urgency punctuation (`!!`, `???`) collapsed to a standard cue.
_MULTI_EXCL_RE = re.compile(r"!{2,}")
_MULTI_QMARK_RE = re.compile(r"\?{2,}")
# Aggressive-only filter: keep ASCII lowercase letters only.
_NON_ALPHA_RE = re.compile(r"[^a-z]+")
# Control characters (keep whitespace handled separately).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Punctuation cleanup in balanced mode: keep letters/digits (Unicode), spaces,
# underscores (for __url__/__email__/__phone__), apostrophes inside words,
# currency symbols, percent, `!`, and `?`.
_BALANCED_NOISE_PUNCT_RE = re.compile(r"[^\w\s$£€₹¥%!?']+", re.UNICODE)
_STANDALONE_UNDERSCORE_RE = re.compile(r"(?<!__)\b_+\b(?!__)")
_EDGE_APOSTROPHE_RE = re.compile(r"(?<!\w)'+|'+(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")
# Common Unicode punctuation normalized to clean ASCII equivalents.
_UNICODE_PUNCT_MAP = str.maketrans(
    {
        "\u00a0": " ",   # non-breaking space
        "\u2007": " ",   # figure space
        "\u202f": " ",   # narrow no-break space
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201a": "'",   # single low-9 quote
        "\u201c": '"',   # left double quote
        "\u201d": '"',   # right double quote
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2212": "-",   # minus sign
        "\u2022": " ",   # bullet •
        "\u00b7": " ",   # middle dot ·
        "\u2026": "...", # ellipsis
    }
)


def _safe_to_str(value: object) -> str:
    """Convert None / NaN / non-string inputs safely into a string."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def decode_html_entities(text: str, max_passes: int = 2) -> str:
    """
    Decode HTML entities such as `&amp;` -> `&`, `&nbsp;` -> space, `&#39;` -> `'`.
    Runs up to `max_passes` times (stopping early if unchanged) to handle
    double-escaped text like `&amp;amp;` without over-decoding.
    """
    current = text
    for _ in range(max_passes):
        decoded = html.unescape(current)
        if decoded == current:
            break
        current = decoded
    return current


def _replace_anchor_tag(match: re.Match[str]) -> str:
    """Keep http(s)/www, mailto:, and tel: `href` targets from `<a>` tags; drop others."""
    href = (match.group(1) or match.group(2) or match.group(3) or "").strip()
    if not href:
        return " "
    if _HTTP_OR_WWW_PREFIX_RE.match(href):
        return f" {href} "
    if _MAILTO_PREFIX_RE.match(href):
        email_part = href[len("mailto:") :].split("?", 1)[0].strip()
        return f" {email_part} " if email_part else " "
    if _TEL_PREFIX_RE.match(href):
        phone_part = href[len("tel:") :].strip()
        return f" {phone_part} " if phone_part else " "
    return " "


def _replace_phone_match(match: re.Match[str]) -> str:
    """Replace phone matches only when they contain enough digits (guards short `+` numbers)."""
    raw = match.group(0)
    digit_count = sum(ch.isdigit() for ch in raw)
    if raw.startswith("+") and digit_count < 9:
        return raw
    return " __phone__ "


def strip_html_markup(text: str) -> str:
    """
    Remove `<script>`/`<style>` blocks and HTML tags while preserving visible text,
    angle-bracketed emails (`<jobs@example.com>`), angle-wrapped URLs
    (`<https://example.com>`), and `<a>` tag `href` URL targets.
    """
    without_scripts = _SCRIPT_STYLE_RE.sub(" ", text)
    # Preserve angle-bracketed emails and URLs before stripping tags.
    preserved = _ANGLE_EMAIL_RE.sub(r" \1 ", without_scripts)
    preserved = _ANGLE_URL_RE.sub(r" \1 ", preserved)
    # Extract http(s)/www URL targets from anchor tags before generic tag removal.
    preserved = _ANCHOR_HREF_RE.sub(_replace_anchor_tag, preserved)
    return _HTML_TAG_RE.sub(" ", preserved)


def normalize_unicode_and_whitespace(text: str) -> str:
    """Apply NFKC compatibility normalization, remove invisible chars, tidy spaces."""
    # Remove zero-width / BOM characters and ASCII control characters first.
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    # Normalize common typographic quotes, dashes, bullets, and non-breaking spaces.
    cleaned = cleaned.translate(_UNICODE_PUNCT_MAP)
    # NFKC turns full-width chars/ligatures (e.g. `ﬁ` -> `fi`, `＄` -> `$`) into canonical forms.
    cleaned = unicodedata.normalize("NFKC", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def replace_contact_entities(text: str) -> str:
    """
    Replace both EMSCAD anonymized placeholders and real URLs/emails/phones
    with unified, space-padded semantic tokens (`__url__`, `__email__`, `__phone__`).

    Padding with spaces prevents token fusion when EMSCAD omits whitespace
    (e.g. `#URL_abc...#Apply` -> `__url__ Apply`).
    """
    # Step 1: EMSCAD hashed placeholders.
    out = _EMSCAD_URL_RE.sub(" __url__ ", text)
    out = _EMSCAD_EMAIL_RE.sub(" __email__ ", out)
    out = _EMSCAD_PHONE_RE.sub(" __phone__ ", out)

    # Step 2: Real-world URLs, emails, and phone numbers.
    out = _REAL_URL_RE.sub(" __url__ ", out)
    out = _REAL_EMAIL_RE.sub(" __email__ ", out)
    out = _REAL_PHONE_RE.sub(_replace_phone_match, out)
    return out


def normalize_text(text: object, mode: NormalizationMode = "balanced") -> str:
    """
    Normalize a single recruitment message according to `mode`:

    - `minimal`:
        Decode HTML entities, strip HTML tags, normalize Unicode/whitespace,
        lowercase. Keeps punctuation, URLs, raw hashes, numbers, currency.
    - `balanced` (recommended default):
        Same base cleanup + unified semantic contact tokens (`__url__`,
        `__email__`, `__phone__`), preserve numbers/currency/percent symbols,
        preserve repeated urgency punctuation (`!!`, `??`), remove noisy
        punctuation while keeping word-internal apostrophes.
    - `aggressive` (comparison baseline only):
        Same base cleanup + remove contact tokens, numbers, currency,
        punctuation, and single-letter tokens; keeps only alphabetic words
        with length >= 2. Included to show what fraud signal is LOST.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Expected one of {VALID_MODES}.")

    raw = _safe_to_str(text)
    if not raw.strip():
        return ""

    # 1. Decode HTML entities first so `&lt;br&gt;` or `&amp;` are exposed properly.
    out = decode_html_entities(raw)
    # 2. Strip HTML tags (`<script>`, `<style>`, `<p>`, `<br>`, `<a href=...>`).
    out = strip_html_markup(out)
    # 3. Handle odd NBSP / zero-width / smart-quote / NFKC ligatures.
    out = normalize_unicode_and_whitespace(out)
    if not out:
        return ""

    if mode == "minimal":
        return _WHITESPACE_RE.sub(" ", out.lower()).strip()

    # Replace URLs, emails, phones (both EMSCAD hashes and real contacts).
    out = replace_contact_entities(out)
    out = out.lower()

    if mode == "balanced":
        # Protect unified tokens from punctuation cleanup (they use double underscores).
        # Strip commas inside numbers: `130,000` -> `130000`.
        out = _THOUSANDS_COMMA_RE.sub("", out)
        # Preserve multi-exclamation / multi-question urgency signals with spaces.
        out = _MULTI_EXCL_RE.sub(" !! ", out)
        out = _MULTI_QMARK_RE.sub(" ?? ", out)
        # Drop single lone `!` and `?` so normal sentence endings don't add noise.
        out = re.sub(r"(?<!!)!(?!!)", " ", out)
        out = re.sub(r"(?<!\?)\?(?!\?)", " ", out)
        # Space out currency symbols and `%` so `$80` becomes `$ 80` (both kept!).
        out = _CURRENCY_PERCENT_RE.sub(r" \1 ", out)
        # Remove remaining noisy punctuation while keeping word chars, spaces, `'`, `$£€₹¥%!?`.
        out = _BALANCED_NOISE_PUNCT_RE.sub(" ", out)
        # Remove stray underscores not belonging to `__url__` / `__email__` / `__phone__`.
        out = _STANDALONE_UNDERSCORE_RE.sub(" ", out)
        out = _EDGE_APOSTROPHE_RE.sub("", out)
        return _WHITESPACE_RE.sub(" ", out).strip()

    # mode == "aggressive": strip semantic tokens, numbers, currency, punctuation.
    out = re.sub(r"__(?:url|email|phone)__", " ", out)
    out = _NON_ALPHA_RE.sub(" ", out)
    tokens = [tok for tok in out.split() if len(tok) >= 2]
    return " ".join(tokens)


class TextNormalizer(BaseEstimator, TransformerMixin):
    """
    Stateless scikit-learn transformer wrapping `normalize_text`.

    Because normalization has no learned statistics from the dataset,
    `fit()` is a safe no-op that never leaks target or test information.
    """

    def __init__(self, mode: NormalizationMode = "balanced") -> None:
        self.mode = mode

    def fit(self, X: Iterable[object], y: object = None) -> "TextNormalizer":
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}. Expected one of {VALID_MODES}.")
        return self

    def transform(self, X: Iterable[object]) -> list[str]:
        return [normalize_text(item, mode=self.mode) for item in X]

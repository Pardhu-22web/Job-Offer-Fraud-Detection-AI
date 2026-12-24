"""
Phase 7.5: Offline Unknown-Pattern / Out-of-Distribution (OOD) Detector
-----------------------------------------------------------------------
Measures how familiar an incoming recruitment message appears relative to the
Phase 5.2 English-dominant training vocabulary using strictly offline signals:

- Normalized lexical word count and unique token diversity
- In-vocabulary vs. out-of-vocabulary (OOV) lexical unigram rate
- Unique in-vocabulary feature coverage (unigrams + bigrams when configured)
- Non-Latin alphabetic script ratio

Returns the existing immutable Phase 7.1 `UnknownPatternResult` contract:
- `in_distribution`       : Familiar
- `borderline_unfamiliar` : Partially unfamiliar
- `out_of_distribution`   : Highly unfamiliar
- `insufficient_text`     : Insufficient text

- `raw_word_count` in the returned Phase 7.1 `UnknownPatternResult` schema
  is populated with the count of **normalized lexical tokens** (excluding
  `__url__`, `__email__`, `__phone__`, and pure digits), capped at
  `MAX_ANALYZED_TOKENS`, rather than the original raw message word count.

Critical guarantees:
- Unfamiliarity represents **uncertainty only** and NEVER independently
  increases fraud suspicion, assigns a fraud label, or produces a risk score.
- Reuses Phase 4 `normalize_text(..., mode="balanced")` unchanged.
- Never calls any classifier (`predict`, `predict_proba`, `decision_function`).
- Loads the training vocabulary ONLY via Phase 7.2's explicitly allowlisted
  `load_approved_pipeline()` helper (no arbitrary user-supplied file paths).
- Bounded linear-time processing (`MAX_MESSAGE_CHARS`, `MAX_ANALYZED_TOKENS`).
- Zero raw message text, credentials, or sensitive tokens in returned notes.
- Zero network access, DNS lookups, or external dependencies.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Callable, Iterable, Mapping

from src.inference.schemas import (
    MAX_MESSAGE_CHARS,
    PatternStatus,
    UnknownPatternResult,
)


# Bounded analysis limits (protect latency on adversarial 50k inputs).
MAX_ANALYZED_TOKENS = 2_000
DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"

# Hand-chosen heuristic familiarity thresholds (NOT statistically calibrated).
MIN_WORDS_FOR_ASSESSMENT = 8
MIN_NON_LATIN_ALPHA_CHARS = 20
SHORT_TEXT_WORDS = 20
LOW_DIVERSITY_UNIQUE_WORDS = 4
MIN_IN_VOCAB_FEATURES_FOR_FAMILIAR = 5
MODERATE_OOV_RATE = 0.35
HIGH_OOV_RATE = 0.65
MODERATE_NON_LATIN_RATIO = 0.15
HIGH_NON_LATIN_RATIO = 0.50

_CONTACT_PLACEHOLDERS: frozenset[str] = frozenset({"__url__", "__email__", "__phone__"})
_FALLBACK_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL)
_FALLBACK_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*\b[^>]*>")
_CONTACT_URL_RE = re.compile(
    r"(?<![@\w.])(?:https?://|www\.)[^\s<>\"']{1,2000}",
    re.IGNORECASE,
)
_CONTACT_EMAIL_RE = re.compile(
    r"(?:mailto:)?\b[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,24}\b",
    re.IGNORECASE,
)
_CONTACT_BARE_IPV4_RE = re.compile(
    r"(?<![A-Za-z0-9@._/-])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?:[/?#][^\s<>\"']{0,2000})?"
)
_CONTACT_BARE_DOMAIN_RE = re.compile(
    r"(?<![@\w.-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:[A-Za-z]{2,24})(?::\d{1,5})?(?:[/?#][^\s<>\"']{0,2000})?"
)
_NON_DOMAIN_TLDS: frozenset[str] = frozenset(
    {"pdf", "doc", "docx", "xls", "xlsx", "csv", "txt", "png", "jpg", "jpeg", "zip", "json", "py"}
)
_COMMON_DOMAIN_TLDS: frozenset[str] = frozenset(
    {
        "com",
        "org",
        "net",
        "edu",
        "gov",
        "io",
        "co",
        "ai",
        "app",
        "dev",
        "example",
        "info",
        "biz",
        "uk",
        "in",
        "de",
        "fr",
        "jp",
        "au",
        "ca",
        "us",
        "me",
        "ly",
        "gl",
        "be",
        "tv",
        "xyz",
        "site",
        "online",
        "tech",
        "jobs",
        "careers",
        "hr",
    }
)
_NON_DOMAIN_ABBREVS: frozenset[str] = frozenset(
    {"e.g", "i.e", "u.s", "u.k", "a.m", "p.m", "rs", "mr", "ms", "dr", "vs", "etc"}
)
_CONTACT_PHONE_RE = re.compile(
    r"(?:tel:)?(?<!\w)(?:"
    r"\+\d{1,3}[\s./-](?:\(\d{1,4}\)[\s./-]?)?\d{2,5}[\s./-]\d{3,8}(?:[\s./-]\d{2,5})?"
    r"|\+\d{1,3}\(\d{1,4}\)[\s./-]?\d{3,5}[\s./-]\d{3,5}"
    r"|\+\d{10,15}"
    r"|\(\d{3}\)[\s./-]?\d{3}[\s./-]?\d{4}"
    r"|\d{3}[-./\s]\d{3}[-./\s]\d{4}"
    r"|\d{10,13}"
    r")(?!\w)",
    re.IGNORECASE,
)
_FALLBACK_WS_RE = re.compile(r"\s+")

RAW_WORD_COUNT_NOTE = (
    f"raw_word_count reports normalized lexical tokens (capped at {MAX_ANALYZED_TOKENS}), "
    "not the original raw message word count."
)
UNCERTAINTY_CAVEAT = (
    "Unfamiliarity reflects uncertainty only and never independently increases "
    "or implies fraud suspicion."
)


def _replace_bare_domain(match: re.Match[str]) -> str:
    token = match.group(0)
    has_url_suffix = any(ch in token for ch in "/?:#")
    host = token.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].split(":", 1)[0]
    host_low = host.lower().rstrip(".")
    if host_low in _NON_DOMAIN_ABBREVS or host_low.startswith(("__url__", "__email__", "__phone__")):
        return token
    tld = host_low.rsplit(".", 1)[-1] if "." in host_low else ""
    if tld in _NON_DOMAIN_TLDS:
        return token
    # Guard against missing space between sentences (e.g., "engineer.Apply")
    # unless the token includes URL punctuation or a known domain TLD.
    if not has_url_suffix and not host.islower() and not host.isupper() and tld not in _COMMON_DOMAIN_TLDS:
        return token
    return " __url__ "


def _mask_contact_entities(text: str) -> str:
    """
    Replace URLs, email addresses, bare IPv4 hosts, bare domains, and phone
    numbers with unified placeholders (`__url__`, `__email__`, `__phone__`) in
    URL -> email -> bare-host -> phone order so contact-only text is excluded
    from lexical token counts in both Phase 4 and fallback paths.
    """
    masked = _CONTACT_URL_RE.sub(" __url__ ", text)
    masked = _CONTACT_EMAIL_RE.sub(" __email__ ", masked)
    masked = _CONTACT_BARE_IPV4_RE.sub(" __url__ ", masked)
    masked = _CONTACT_BARE_DOMAIN_RE.sub(_replace_bare_domain, masked)
    masked = _CONTACT_PHONE_RE.sub(" __phone__ ", masked)
    return masked


def _strip_html_stdlib(text: str) -> str:
    """Decode HTML entities (up to 2 passes) and strip script/style/HTML tags."""
    current = text
    for _ in range(2):
        decoded = html.unescape(current)
        if decoded == current:
            break
        current = decoded
    stripped = _FALLBACK_SCRIPT_STYLE_RE.sub(" ", current)
    return _FALLBACK_HTML_TAG_RE.sub(" ", stripped)


def _fallback_normalize_text(text: str) -> str:
    """
    Minimal stdlib-only cleanup used ONLY when Phase 4 `text_normalizer` cannot
    be imported (e.g., optional `sklearn`/`joblib` packages unavailable).
    Masks URLs, email addresses, bare domains, and phone numbers with semantic
    placeholders so contact-only text is excluded from lexical token counts,
    while preserving rough length/script estimation. Never used for vocabulary
    matching or claiming `in_distribution`.
    """
    stripped = _strip_html_stdlib(text)
    masked = _mask_contact_entities(stripped)
    cleaned = unicodedata.normalize("NFKC", masked).lower()
    return _FALLBACK_WS_RE.sub(" ", cleaned).strip()


def _load_phase4_normalizer() -> tuple[
    tuple[Callable[..., str], Callable[..., str], Callable[..., str]] | None,
    str | None,
]:
    """
    Lazily import Phase 4 text-normalizer helpers so importing `ood_detector`
    does not eagerly pull in `sklearn.base` / `joblib` / `numpy`.
    """
    try:
        from src.features.text_normalizer import (
            decode_html_entities,
            normalize_text,
            strip_html_markup,
        )

        return (decode_html_entities, strip_html_markup, normalize_text), None
    except ImportError as exc:
        return None, type(exc).__name__


def _compute_script_stats(text: str) -> tuple[int, float]:
    """
    Return `(total_alpha_chars, non_latin_ratio)`.
    Uses a fast code-point fast path for Basic Latin / Latin-1 / Extended-A/B
    (`ord < 0x0250`) before falling back to `unicodedata.name()`.
    """
    total_alpha = 0
    non_latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        total_alpha += 1
        if ord(ch) < 0x0250:
            continue
        name = unicodedata.name(ch, "")
        if not name.startswith("LATIN"):
            non_latin += 1
    if total_alpha == 0:
        return 0, 0.0
    return total_alpha, max(0.0, min(1.0, non_latin / total_alpha))


def _clamp_ratio(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 4)


def _extract_lexical_tokens(normalized_text: str, token_re: re.Pattern[str]) -> tuple[list[str], bool]:
    """
    Extract up to `MAX_ANALYZED_TOKENS` normalized lexical tokens matching the
    vectorizer's token pattern, excluding synthetic contact placeholders
    (`__url__`, `__email__`, `__phone__`) and pure digits.

    Returns `(tokens, was_truncated)` using `finditer()` so tokens beyond the
    cap are never allocated.
    """
    tokens: list[str] = []
    was_truncated = False
    for match in token_re.finditer(normalized_text):
        tok = match.group(0)
        if tok in _CONTACT_PLACEHOLDERS or tok.isdigit():
            continue
        if len(tokens) >= MAX_ANALYZED_TOKENS:
            was_truncated = True
            break
        tokens.append(tok)
    return tokens, was_truncated


def _normalize_ngram_range(ngram_range: tuple[int, int]) -> tuple[int, int]:
    if (
        not isinstance(ngram_range, tuple)
        or len(ngram_range) != 2
        or isinstance(ngram_range[0], bool)
        or isinstance(ngram_range[1], bool)
        or not isinstance(ngram_range[0], int)
        or not isinstance(ngram_range[1], int)
        or ngram_range[0] < 1
        or ngram_range[1] < ngram_range[0]
        or ngram_range[1] > 3
    ):
        raise ValueError(f"Unsupported ngram_range {ngram_range!r}; expected (min_n, max_n) in 1..3.")
    return ngram_range


class OODDetector:
    """
    Offline familiarity / out-of-distribution detector returning Phase 7.1
    `UnknownPatternResult` assessments without issuing fraud scores or labels.
    """

    def __init__(
        self,
        vocabulary: Iterable[str] | Mapping[str, int] | None = None,
        *,
        ngram_range: tuple[int, int] = (1, 2),
        token_pattern: str = DEFAULT_TOKEN_PATTERN,
        vocab_source: str = "custom",
        vocab_load_error: str | None = None,
    ) -> None:
        self._ngram_range = _normalize_ngram_range(ngram_range)
        self._token_re = re.compile(token_pattern)
        self._vocab_source = vocab_source
        self._vocab_load_error = vocab_load_error

        if vocabulary is None:
            self._vocab: frozenset[str] | None = None
        elif isinstance(vocabulary, Mapping):
            self._vocab = frozenset(k for k in vocabulary.keys() if isinstance(k, str))
        else:
            self._vocab = frozenset(k for k in vocabulary if isinstance(k, str))

    @property
    def has_vocabulary(self) -> bool:
        """True when a non-empty vocabulary is loaded for OOV comparison."""
        return bool(self._vocab)

    @classmethod
    def from_approved_baseline(cls, model_name: str = "logreg_balanced") -> "OODDetector":
        """
        Safely extract ONLY the fitted `TfidfVectorizer` vocabulary and token
        settings from an explicitly allowlisted Phase 5.2 baseline pipeline.

        Falls back gracefully to `vocabulary=None` (with a safe note) if
        optional ML dependencies (`sklearn`/`joblib`/`numpy`) or the artifact
        are unavailable or fail validation.
        """
        try:
            from src.inference.ml_predictor import load_approved_pipeline

            pipe, _vocab_size = load_approved_pipeline(model_name)
            tfidf = pipe.named_steps["tfidf"]
            ngram_range = tuple(tfidf.ngram_range)
            token_pattern = tfidf.token_pattern or DEFAULT_TOKEN_PATTERN
            return cls(
                vocabulary=tfidf.vocabulary_,
                ngram_range=(int(ngram_range[0]), int(ngram_range[1])),
                token_pattern=str(token_pattern),
                vocab_source=f"allowlisted:{model_name}",
            )
        except Exception as exc:
            return cls(
                vocabulary=None,
                vocab_source=f"unavailable:{model_name}",
                vocab_load_error=type(exc).__name__,
            )

    def _compute_vocab_metrics(self, tokens: list[str]) -> tuple[int, float]:
        """Return `(unique_in_vocab_features, token_occurrence_oov_rate)`."""
        if not tokens or not self._vocab:
            return 0, 1.0

        min_n, max_n = self._ngram_range
        in_vocab_occurrences = 0
        in_vocab_features: set[str] = set()

        for tok in tokens:
            if tok in self._vocab:
                in_vocab_occurrences += 1
                if min_n <= 1:
                    in_vocab_features.add(tok)

        oov_rate = 1.0 - (in_vocab_occurrences / len(tokens))

        # Check adjacent n-grams (capped at n <= 3) inside the bounded token window.
        if max_n >= 2 and len(tokens) >= 2:
            for n in range(max(2, min_n), max_n + 1):
                limit = len(tokens) - n + 1
                for i in range(limit):
                    gram = " ".join(tokens[i : i + n])
                    if gram in self._vocab:
                        in_vocab_features.add(gram)

        return len(in_vocab_features), max(0.0, min(1.0, oov_rate))

    def assess(self, raw_message: object) -> UnknownPatternResult:
        """
        Assess text familiarity relative to the configured English-dominant
        training vocabulary.

        - Non-string or blank input returns `insufficient_text`.
        - Oversized string (`> MAX_MESSAGE_CHARS`) raises `ValueError` without
          echoing raw message text.
        - `UnknownPatternResult.raw_word_count` stores the count of normalized
          lexical tokens (excluding contact placeholders and pure digits),
          capped at `MAX_ANALYZED_TOKENS`, not the original raw word count.
        """
        if not isinstance(raw_message, str):
            return UnknownPatternResult(
                status="insufficient_text",
                raw_word_count=0,
                in_vocab_features=0,
                tfidf_oov_rate=1.0,
                non_latin_ratio=0.0,
                notes=(
                    "No valid text string was supplied; unable to assess familiarity.",
                    UNCERTAINTY_CAVEAT,
                ),
            )

        if len(raw_message) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"raw_message exceeds maximum allowed length of {MAX_MESSAGE_CHARS} characters."
            )

        if not raw_message.strip():
            return UnknownPatternResult(
                status="insufficient_text",
                raw_word_count=0,
                in_vocab_features=0,
                tfidf_oov_rate=1.0,
                non_latin_ratio=0.0,
                notes=(
                    "Message text is empty or whitespace-only; unable to assess familiarity.",
                    UNCERTAINTY_CAVEAT,
                ),
            )

        phase4_helpers, normalizer_error = _load_phase4_normalizer()
        if phase4_helpers is not None:
            decode_html_entities, strip_html_markup, phase4_normalizer = phase4_helpers
            # Strip HTML entities/tags first, mask bare domains/IPs/contacts so
            # bare-domain-only messages cannot leak into lexical OOV counts, then
            # reuse Phase 4 balanced normalization unchanged.
            prepared = _mask_contact_entities(strip_html_markup(decode_html_entities(raw_message)))
            normalized = phase4_normalizer(prepared, mode="balanced")
        else:
            normalized = _fallback_normalize_text(raw_message)

        if not normalized:
            empty_notes = [
                "No usable text remained after normalization (e.g., HTML-only input)."
            ]
            if normalizer_error is not None:
                empty_notes.append(
                    f"Phase 4 text normalizer unavailable ({normalizer_error}); "
                    "used minimal stdlib fallback."
                )
            empty_notes.append(UNCERTAINTY_CAVEAT)
            return UnknownPatternResult(
                status="insufficient_text",
                raw_word_count=0,
                in_vocab_features=0,
                tfidf_oov_rate=1.0,
                non_latin_ratio=0.0,
                notes=tuple(empty_notes),
            )

        # Compute script ratio on raw normalized-script text (excluding contact placeholders).
        script_text = (
            normalized.replace("__url__", " ")
            .replace("__email__", " ")
            .replace("__phone__", " ")
        )
        alpha_count, non_latin_ratio = _compute_script_stats(script_text)

        tokens, was_truncated = _extract_lexical_tokens(normalized, self._token_re)
        token_count = len(tokens)
        unique_tokens = len(set(tokens))

        # Unspaced non-Latin scripts (e.g., Japanese, Chinese, Thai) yield very few
        # whitespace/regex tokens despite containing substantial text; treat them as
        # out_of_distribution when alphabetic length meets MIN_NON_LATIN_ALPHA_CHARS.
        substantial_non_latin = (
            non_latin_ratio >= HIGH_NON_LATIN_RATIO and alpha_count >= MIN_NON_LATIN_ALPHA_CHARS
        )

        if token_count < MIN_WORDS_FOR_ASSESSMENT and not substantial_non_latin:
            # Still report script and vocab indicators if available so callers have context.
            if normalizer_error is None and self.has_vocabulary and tokens:
                in_vocab_features, oov_rate = self._compute_vocab_metrics(tokens)
            else:
                in_vocab_features, oov_rate = 0, 1.0
            notes: list[str] = [
                f"Insufficient lexical text ({token_count} word(s) < {MIN_WORDS_FOR_ASSESSMENT} minimum) "
                "to reliably judge distribution familiarity."
            ]
            if non_latin_ratio >= MODERATE_NON_LATIN_RATIO:
                notes.append(
                    f"Contains substantial non-Latin script ({non_latin_ratio * 100:.1f}% of alphabetic characters)."
                )
            if normalizer_error is not None:
                notes.append(
                    f"Phase 4 text normalizer unavailable ({normalizer_error}); "
                    "used minimal stdlib fallback and skipped vocabulary comparison."
                )
            elif not self.has_vocabulary:
                notes.append("Training vocabulary was unavailable; OOV coverage could not be verified.")
            notes.append(RAW_WORD_COUNT_NOTE)
            notes.append(UNCERTAINTY_CAVEAT)
            return UnknownPatternResult(
                status="insufficient_text",
                raw_word_count=token_count,
                in_vocab_features=in_vocab_features,
                tfidf_oov_rate=_clamp_ratio(oov_rate),
                non_latin_ratio=_clamp_ratio(non_latin_ratio),
                notes=tuple(notes),
            )

        notes = []
        severity_level = 0  # 0=in_distribution, 1=borderline_unfamiliar, 2=out_of_distribution

        if was_truncated:
            notes.append(
                f"Message exceeded token analysis cap; familiarity computed on the first {MAX_ANALYZED_TOKENS} lexical tokens."
            )

        if non_latin_ratio >= HIGH_NON_LATIN_RATIO:
            severity_level = max(severity_level, 2)
            notes.append(
                f"Predominantly non-Latin script ({non_latin_ratio * 100:.1f}% >= {HIGH_NON_LATIN_RATIO * 100:.0f}%); "
                "training data is predominantly English."
            )
        elif non_latin_ratio >= MODERATE_NON_LATIN_RATIO:
            severity_level = max(severity_level, 1)
            notes.append(
                f"Notable non-Latin script content ({non_latin_ratio * 100:.1f}% >= {MODERATE_NON_LATIN_RATIO * 100:.0f}%); "
                "training data is predominantly English."
            )

        if normalizer_error is not None:
            in_vocab_features = 0
            oov_rate = 1.0
            severity_level = max(severity_level, 1)
            notes.append(
                f"Phase 4 text normalizer unavailable ({normalizer_error}); "
                "used minimal stdlib fallback and skipped vocabulary comparison."
            )
        elif not self.has_vocabulary:
            in_vocab_features = 0
            oov_rate = 1.0
            severity_level = max(severity_level, 1)
            err_detail = f" ({self._vocab_load_error})" if self._vocab_load_error else ""
            notes.append(
                f"Training vocabulary unavailable{err_detail}; vocabulary coverage could not be verified."
            )
        else:
            in_vocab_features, oov_rate = self._compute_vocab_metrics(tokens)
            if oov_rate >= HIGH_OOV_RATE:
                severity_level = max(severity_level, 2)
                notes.append(
                    f"High out-of-vocabulary rate ({oov_rate * 100:.1f}% >= {HIGH_OOV_RATE * 100:.0f}%) "
                    "relative to the training vocabulary."
                )
            elif oov_rate >= MODERATE_OOV_RATE:
                severity_level = max(severity_level, 1)
                notes.append(
                    f"Moderate out-of-vocabulary rate ({oov_rate * 100:.1f}% >= {MODERATE_OOV_RATE * 100:.0f}%) "
                    "relative to the training vocabulary."
                )
            if in_vocab_features < MIN_IN_VOCAB_FEATURES_FOR_FAMILIAR:
                severity_level = max(severity_level, 1)
                notes.append(
                    f"Low in-vocabulary feature coverage ({in_vocab_features} unique feature(s) "
                    f"< {MIN_IN_VOCAB_FEATURES_FOR_FAMILIAR})."
                )

        if not substantial_non_latin and token_count < SHORT_TEXT_WORDS:
            severity_level = max(severity_level, 1)
            notes.append(
                f"Short message ({token_count} lexical words < {SHORT_TEXT_WORDS}); "
                "limited distribution evidence."
            )

        if not substantial_non_latin and unique_tokens < LOW_DIVERSITY_UNIQUE_WORDS:
            severity_level = max(severity_level, 1)
            notes.append(
                f"Low lexical diversity ({unique_tokens} unique lexical token(s) across {token_count} words); "
                "repetition limits familiarity confidence."
            )

        if severity_level == 0:
            status: PatternStatus = "in_distribution"
            notes.append(
                "Text length, script, and vocabulary coverage fall within heuristic familiarity bounds "
                "(not proof of legitimacy or safety)."
            )
        elif severity_level == 1:
            status = "borderline_unfamiliar"
        else:
            status = "out_of_distribution"

        notes.append(RAW_WORD_COUNT_NOTE)
        notes.append(
            "Heuristic thresholds only; not statistically calibrated OOD probabilities."
        )
        notes.append(UNCERTAINTY_CAVEAT)

        return UnknownPatternResult(
            status=status,
            raw_word_count=token_count,
            in_vocab_features=in_vocab_features,
            tfidf_oov_rate=_clamp_ratio(oov_rate),
            non_latin_ratio=_clamp_ratio(non_latin_ratio),
            notes=tuple(notes),
        )


_DEFAULT_DETECTOR: OODDetector | None = None


def detect_unknown_pattern(
    raw_message: object,
    *,
    detector: OODDetector | None = None,
) -> UnknownPatternResult:
    """
    Assess familiarity of `raw_message` using the supplied `detector` or a lazily
    cached `OODDetector.from_approved_baseline()` instance.
    """
    global _DEFAULT_DETECTOR
    if detector is not None:
        return detector.assess(raw_message)
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = OODDetector.from_approved_baseline()
    return _DEFAULT_DETECTOR.assess(raw_message)

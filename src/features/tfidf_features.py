"""
Phase 4: Unfitted TF-IDF Feature Builders
-----------------------------------------
Factory functions for word-level, character-level, and combined TF-IDF
feature extractors using scikit-learn.

CRITICAL ANTI-LEAKAGE RULE:
- Every builder in this module returns an **UNFITTED** vectorizer / FeatureUnion.
- NEVER fit and save a TF-IDF vectorizer on the full dataset.
- In Phase 5, wrap these inside a scikit-learn `Pipeline` and fit strictly
  on the training split (or inside each cross-validation training fold).
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion


# Custom token pattern tailored for `balanced` normalized text:
# - Matches semantic tokens: `__url__`, `__email__`, `__phone__`
# - Matches currency symbols & percent: `$`, `£`, `€`, `₹`, `¥`, `%`
# - Matches repeated urgency markers: `!!`, `??`
# - Matches Unicode letters/digits (`[^\W_]+`, including single digits) and
#   word-internal apostrophes (e.g., `24`, `500`, `we're`, `data`, `130000`, `café`)
WORD_TOKEN_PATTERN = r"(?u)(?:__(?:url|email|phone)__|[$£€₹¥%]|!{2,}|\?{2,}|[^\W_]+(?:'[^\W_]+)?)"


def build_word_tfidf(
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 3,
    max_df: float = 0.90,
    max_features: int | None = 50_000,
    sublinear_tf: bool = True,
    stop_words: str | None = None,
    token_pattern: str = WORD_TOKEN_PATTERN,
) -> TfidfVectorizer:
    """
    Create an UNFITTED word-level TF-IDF vectorizer.

    Why these defaults?
    - `lowercase=True`: defensive lowercasing even if called directly on raw strings.
    - `ngram_range=(1, 2)`: captures both single words (`bonus`, `$`, `__url__`)
      and short phrases (`data entry`, `signing bonus`, `work home`).
    - `min_df=3`: drops ultra-rare typos/one-offs that bloat memory without generalizing.
    - `max_df=0.90`: drops words appearing in >90% of postings (near-zero discriminative value).
    - `stop_words=None`: keeps negations (`no`, `not`, `without`) and pronouns
      (`you`, `your`) that can matter in scam phrasing (`no experience`, `your bank`).
    - `sublinear_tf=True`: applies `1 + log(tf)` so repeating one word 20x doesn't dominate.
    """
    return TfidfVectorizer(
        analyzer="word",
        lowercase=True,
        token_pattern=token_pattern,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        stop_words=stop_words,
        strip_accents=None,  # Preserve currency & international characters accurately
        dtype=np.float32,
    )


def build_char_tfidf(
    ngram_range: tuple[int, int] = (3, 5),
    min_df: int = 5,
    max_df: float = 0.90,
    max_features: int | None = 50_000,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """
    Create an UNFITTED character-level TF-IDF vectorizer (`analyzer="char_wb"`).

    Why `char_wb` (character n-grams inside word boundaries)?
    - Captures spelling variations (`assitstant`, `parttime`), morphological stems
      (`recruit`, `recruiter`, `recruiting`), and punctuation/currency cues.
    - Avoids generating noisy n-grams across unrelated adjacent word endings/starts.
    - `min_df=5` keeps vocabulary compact while retaining recurring subword patterns.
    """
    return TfidfVectorizer(
        analyzer="char_wb",
        lowercase=True,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        strip_accents=None,
        dtype=np.float32,
    )


def build_combined_tfidf(
    word_max_features: int | None = 50_000,
    char_max_features: int | None = 50_000,
    word_min_df: int = 3,
    char_min_df: int = 5,
) -> FeatureUnion:
    """
    Create an UNFITTED FeatureUnion combining word (1–2) and char_wb (3–5) TF-IDF.

    Each block is independently L2-normalized by TfidfVectorizer, so word and
    character blocks enter downstream linear models on balanced scales.
    """
    return FeatureUnion(
        transformer_list=[
            (
                "word",
                build_word_tfidf(
                    ngram_range=(1, 2),
                    min_df=word_min_df,
                    max_features=word_max_features,
                ),
            ),
            (
                "char",
                build_char_tfidf(
                    ngram_range=(3, 5),
                    min_df=char_min_df,
                    max_features=char_max_features,
                ),
            ),
        ]
    )

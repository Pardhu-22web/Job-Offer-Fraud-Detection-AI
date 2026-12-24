"""
Phase 6.1: Validation-Only Baseline Error Analysis
--------------------------------------------------
Performs read-only error analysis of the six saved Phase 5.2 baseline
pipelines strictly on `validation` (fold 1, n = 2,266, 101 suspicious).

Strict guarantees:
- Test fold 0 (`split == "test"`) is strictly reserved: it never enters the
  retained analysis DataFrame, model inputs, predictions, diagnostics, or
  exported reports.
- Transient parsing transparency: because the source CSVs are unindexed flat
  files, chunked `pd.read_csv(..., chunksize=2000)` transiently parses
  non-validation rows (train folds 2-6 and test fold 0) into memory inside each
  chunk solely to filter by `job_id` (and count discarded rows), then discards
  them immediately. Split-manifest IDs/groups/labels are read in full to verify
  zero cross-split group overlap.
- Zero model training, tuning, calibration, or threshold changes.
- All six Phase 5.2 validation results must reproduce exactly (counts exact,
  float metrics within 1e-9) before any report or figure is written.
- Probability scores (`predict_proba`) and margin scores (`decision_function`)
  are always reported separately with distinct axes and labels.
- Raw EMSCAD metadata (`has_company_logo`, missing `company_profile`, etc.)
  is converted immediately to binary/boolean diagnostic flags for validation
  rows ONLY — never kept as raw text and never used as model features.
- Privacy protection: ZERO raw or shortened recruitment message previews appear
  in any tracked JSON, CSV, Markdown, or figure output. Exported vocabulary
  attribution terms are filtered against contact/URL/hash/numeric patterns and
  a train-IDF rarity threshold (`MAX_EXPORT_IDF`) to avoid leaking names,
  addresses, or identifying fragments.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.data.create_splits import (
    GROUP_COL,
    NORMALIZED_DATA_PATH,
    RAW_DATA_PATH,
    SPLIT_ASSIGNMENTS_PATH,
    TARGET_COL,
    TEST_FOLD,
    TEXT_COL,
    VAL_FOLD,
    validate_no_group_leakage,
)
from src.evaluation.metrics import (
    _validate_binary_labels,
    evaluate_predictions,
    get_continuous_scores,
)
from src.models.train_baselines import (
    METRICS_JSON_PATH as BASELINE_METRICS_JSON_PATH,
    MODEL_SPECS,
    MODELS_DIR,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
ERROR_ANALYSIS_JSON_PATH = PROJECT_ROOT / "reports" / "phase6_1_error_analysis.json"
ERROR_ANALYSIS_MD_PATH = PROJECT_ROOT / "reports" / "phase6_1_error_analysis_report.md"
ERROR_SLICES_CSV_PATH = PROJECT_ROOT / "reports" / "phase6_1_validation_error_slices.csv"
CHART_SCORES_PATH = PROJECT_ROOT / "reports" / "figures" / "11_phase6_1_error_score_distributions.png"
CHART_SLICES_PATH = PROJECT_ROOT / "reports" / "figures" / "12_phase6_1_errors_by_length_and_cues.png"

PRIMARY_MODELS: tuple[str, ...] = ("logreg_balanced", "linear_svc_balanced")
NON_DUMMY_MODELS: tuple[str, ...] = (
    "logreg_default",
    "logreg_balanced",
    "multinomial_nb",
    "linear_svc_default",
    "linear_svc_balanced",
)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "predict_proba": 0.5,
    "decision_function": 0.0,
}

FLOAT_TOL = 1e-9
CSV_CHUNK_SIZE = 2000
# Train-fitted TF-IDF IDF ceiling for exporting attribution terms in tracked
# reports. Suppresses rare terms (roughly df < ~62 in 11,338 train docs) that
# are more likely to be company names, locations, or identifying fragments,
# while keeping common recruitment vocabulary and all numeric attributions.
MAX_EXPORT_IDF = 6.2
_SEMANTIC_SAFE_TOKENS = frozenset({"__url__", "__email__", "__phone__"})

_RAW_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")
_RAW_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*\b[^>]*>")
_RAW_EMSCAD_PLACEHOLDER_RE = re.compile(r"#(?:URL|EMAIL|PHONE)_[a-fA-F0-9]{8,}#?", re.IGNORECASE)
_PRIVACY_EMAIL_RE = re.compile(r"(?:@|\bmailto:)", re.IGNORECASE)
_PRIVACY_URL_RE = re.compile(
    r"(?:https?://|\bwww\.|\.(?:com|net|org|edu|gov|io|co|uk|us|ca|au|in|de|fr|ae|sg|nz|ru|cn|jp|ai|dev|app|ly|gl|gg|info|biz|me|tv|xyz)\b)",
    re.IGNORECASE,
)
_PRIVACY_TOKENIZED_CONTACT_RE = re.compile(
    r"(?:\b(?:https?|www|mailto|tel)\b"
    r"|\b(?:gmail|yahoo|hotmail|outlook|icloud|aol|protonmail|yandex|zoho|live|msn|mail|example)\s+com\b"
    r"|\b(?:co\s+uk|com\s+au|gov\s+uk|org\s+uk)\b)",
    re.IGNORECASE,
)
_PRIVACY_PHONE_OR_ID_RE = re.compile(
    r"(?:\+\d|\b\d{5,}\b|\b\d{3}[-.\s/]\d{3,4}\b|\b\d{4}[-.\s/]\d{4,}\b|\b\d{2,4}[-.\s/]\d{2,4}[-.\s/]\d{2,4}\b)"
)
_PRIVACY_EMSCAD_FRAG_RE = re.compile(
    r"(?:#?(?:url|email|phone)_[a-z0-9]+|\b(?:url|email|phone)\s+[a-f0-9]{4,}\b)",
    re.IGNORECASE,
)
_PRIVACY_HEX_HASH_RE = re.compile(r"\b(?=[a-f0-9]{8,}\b)(?=[a-f0-9]*[a-f])(?=[a-f0-9]*\d)[a-f0-9]+\b", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"[$£€₹¥]")
_URGENCY_EXCL_RE = re.compile(r"!{2,}")
_URGENCY_QMARK_RE = re.compile(r"\?{2,}")
_DIGIT_TOKEN_RE = re.compile(r"\b\d+\b")

RAW_WORD_BINS: list[tuple[str, int, int | None]] = [
    ("<50", 0, 49),
    ("50-149", 50, 149),
    ("150-299", 150, 299),
    ("300-599", 300, 599),
    ("600+", 600, None),
]
GROUP_SIZE_BINS: list[tuple[str, int, int | None]] = [
    ("1 (singleton)", 1, 1),
    ("2-5", 2, 5),
    ("6-20", 6, 20),
    ("21+", 21, None),
]
DIAGNOSTIC_BOOL_COLS: list[tuple[str, str]] = [
    ("raw_company_profile_missing", "Missing raw company_profile"),
    ("raw_requirements_missing", "Missing raw requirements"),
    ("raw_benefits_missing", "Missing raw benefits"),
    ("raw_salary_range_missing", "Missing raw salary_range"),
    ("raw_has_company_logo", "Has company logo (raw)"),
    ("raw_has_questions", "Has screening questions (raw)"),
    ("raw_telecommuting", "Telecommuting flag (raw)"),
    ("has_url", "Contains __url__"),
    ("has_email", "Contains __email__"),
    ("has_phone", "Contains __phone__"),
    ("has_currency", "Contains currency symbol"),
    ("has_percent", "Contains % symbol"),
    ("has_urgency_punct", "Contains !! or ??"),
    ("raw_has_html_entity", "Raw HTML entity"),
    ("raw_has_html_tag", "Raw HTML tag"),
    ("raw_has_emscad_placeholder", "Raw EMSCAD placeholder"),
]
DIAGNOSTIC_RAW_TEXT_COLS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "salary_range",
]
DIAGNOSTIC_RAW_FLAG_COLS = ["telecommuting", "has_company_logo", "has_questions"]


def _bin_label(value: int, bins: list[tuple[str, int, int | None]]) -> str:
    for label, low, high in bins:
        if high is None and value >= low:
            return label
        if high is not None and low <= value <= high:
            return label
    return bins[-1][0]


def _is_missing_text(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype("string").fillna("").str.strip() == "")


def classify_term_privacy(
    term: str,
    idf_value: float | None = None,
    max_export_idf: float | None = MAX_EXPORT_IDF,
) -> str | None:
    """
    Return `None` if a vocabulary attribution term is safe to export in tracked
    reports, or a reason string (`"pattern_redacted"` / `"rare_term_suppressed"`)
    when it should be excluded to reduce privacy/entity-identification risk.
    """
    cleaned = str(term).strip()
    if not cleaned:
        return "pattern_redacted"

    # Allow exact semantic placeholder unigrams/bigrams produced by normalization.
    parts = cleaned.split()
    if all(p in _SEMANTIC_SAFE_TOKENS for p in parts):
        return None

    if (
        _PRIVACY_EMAIL_RE.search(cleaned)
        or _PRIVACY_URL_RE.search(cleaned)
        or _PRIVACY_TOKENIZED_CONTACT_RE.search(cleaned)
        or _PRIVACY_PHONE_OR_ID_RE.search(cleaned)
        or _PRIVACY_EMSCAD_FRAG_RE.search(cleaned)
        or _PRIVACY_HEX_HASH_RE.search(cleaned)
    ):
        return "pattern_redacted"

    # Suppress very rare terms (high train IDF) likely to be entity/company names.
    if max_export_idf is not None and idf_value is not None and float(idf_value) > float(max_export_idf):
        return "rare_term_suppressed"

    return None


def _require_csv_columns(csv_path: Path, required_cols: list[str]) -> None:
    """Validate required header columns exist before chunked parsing."""
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    missing = [col for col in required_cols if col not in header]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path.name}: {missing}")


def load_validation_only_with_diagnostics(
    normalized_path: Path = NORMALIZED_DATA_PATH,
    splits_path: Path = SPLIT_ASSIGNMENTS_PATH,
    raw_path: Path | None = RAW_DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load strictly `validation` (fold 1) rows with chunk-filtered isolation.

    Note on transient parsing:
    Because the normalized and raw CSVs are flat unindexed files, pandas chunk
    reading transiently parses non-validation rows (train folds 2-6 and test
    fold 0) into per-chunk buffers solely to filter by `job_id` and count
    discarded rows, then immediately discards them. Non-validation rows never
    enter the returned DataFrames, model inputs, predictions, diagnostics, or
    exported reports.

    Returns:
    - `val_data`: validation rows with `job_id`, `dup_group_id`, `label`, `fold`,
      `split`, `message_text`, `normalized_text`, and Phase 3 group metadata
      (kept in memory ONLY for computing numeric characteristics and model inputs;
      never written to tracked outputs).
    - `val_raw_diag`: validation-only binary/boolean diagnostic flags derived
      from `data/raw/fake_job_postings.csv` (NO raw text columns retained).
    - `isolation_meta`: row counts and isolation audit metadata.
    """
    if not splits_path.exists():
        raise FileNotFoundError(f"Split manifest missing: {splits_path}")
    if not normalized_path.exists():
        raise FileNotFoundError(f"Normalized dataset missing: {normalized_path}")

    required_split_cols = ["job_id", GROUP_COL, TARGET_COL, "fold", "split"]
    _require_csv_columns(splits_path, required_split_cols)
    splits = pd.read_csv(splits_path)
    if splits.empty:
        raise ValueError(f"Split manifest is empty: {splits_path}")
    if splits["job_id"].isna().any():
        raise ValueError("Found null `job_id` values in split manifest.")
    if splits["fold"].isna().any() or splits["split"].isna().any():
        raise ValueError("Found null `fold` or `split` values in split manifest.")
    if splits[TARGET_COL].isna().any():
        raise ValueError("Found null `label` values in split manifest.")
    _validate_binary_labels(splits[TARGET_COL].to_numpy(), "splits.label")
    if not splits["job_id"].astype(int).is_unique:
        raise ValueError("Duplicate `job_id` values found in split manifest.")
    validate_no_group_leakage(splits, group_col=GROUP_COL)

    split_folds = set(splits["fold"].astype(int).unique().tolist())
    if VAL_FOLD not in split_folds or TEST_FOLD not in split_folds:
        raise ValueError(f"Unexpected folds in split manifest: {sorted(split_folds)}")

    val_flag = splits["split"] == "validation"
    test_flag = splits["split"] == "test"
    if not (val_flag == (splits["fold"].astype(int) == VAL_FOLD)).all():
        raise ValueError("Inconsistent `split`/`fold` mapping for validation rows in split manifest.")
    if not (test_flag == (splits["fold"].astype(int) == TEST_FOLD)).all():
        raise ValueError("Inconsistent `split`/`fold` mapping for test rows in split manifest.")

    val_splits = splits[val_flag & (splits["fold"].astype(int) == VAL_FOLD)].copy()
    if val_splits.empty:
        raise ValueError("No validation rows (split=='validation', fold==1) in split manifest.")
    test_ids = set(splits.loc[test_flag | (splits["fold"].astype(int) == TEST_FOLD), "job_id"].astype(int))
    train_ids = set(splits.loc[splits["split"] == "train", "job_id"].astype(int))
    val_ids = set(val_splits["job_id"].astype(int))

    if not val_ids.isdisjoint(test_ids):
        raise AssertionError("Validation and test job_id sets overlap!")
    if not val_ids.isdisjoint(train_ids):
        raise AssertionError("Validation and train job_id sets overlap!")

    keep_norm_cols = [
        "job_id",
        "message_text",
        TEXT_COL,
        TARGET_COL,
        GROUP_COL,
        "dup_group_size",
        "is_near_dup_group",
        "group_has_label_conflict",
        "group_match_reason",
        "max_jaccard_in_group",
        "category",
        "source_type",
        "source_name",
    ]
    _require_csv_columns(normalized_path, keep_norm_cols)

    val_chunks: list[pd.DataFrame] = []
    skipped_test_rows = 0
    skipped_train_rows = 0
    total_scanned = 0
    for chunk in pd.read_csv(normalized_path, usecols=keep_norm_cols, chunksize=CSV_CHUNK_SIZE):
        total_scanned += len(chunk)
        if chunk["job_id"].isna().any():
            raise ValueError("Found null `job_id` values in normalized dataset.")
        jids = chunk["job_id"].astype(int)
        skipped_test_rows += int(jids.isin(test_ids).sum())
        skipped_train_rows += int(jids.isin(train_ids).sum())
        hit = chunk[jids.isin(val_ids)]
        if not hit.empty:
            val_chunks.append(hit.copy())

    if not val_chunks:
        raise ValueError("No validation rows found in normalized dataset.")

    val_df = pd.concat(val_chunks, ignore_index=True)
    if not val_df["job_id"].astype(int).is_unique:
        raise ValueError("Duplicate validation `job_id` values found in normalized dataset.")
    if len(val_df) != len(val_splits) or set(val_df["job_id"].astype(int)) != val_ids:
        raise ValueError("Validation row count or job_id set mismatch against split manifest.")

    val_data = val_df.merge(
        val_splits[["job_id", GROUP_COL, TARGET_COL, "fold", "split"]],
        on="job_id",
        how="inner",
        suffixes=("", "_split"),
    )
    if not (val_data[GROUP_COL] == val_data[f"{GROUP_COL}_split"]).all():
        raise ValueError("`dup_group_id` mismatch between normalized data and split manifest.")
    if not (val_data[TARGET_COL] == val_data[f"{TARGET_COL}_split"]).all():
        raise ValueError("`label` mismatch between normalized data and split manifest.")
    val_data = val_data.drop(columns=[f"{GROUP_COL}_split", f"{TARGET_COL}_split"])
    val_data = val_data.sort_values("job_id").reset_index(drop=True)

    # Defense-in-depth assertions on retained DataFrame.
    assert (val_data["split"] == "validation").all()
    assert (val_data["fold"].astype(int) == VAL_FOLD).all()
    assert not val_data["job_id"].astype(int).isin(test_ids).any()

    # Optional raw EMSCAD metadata diagnostics (validation job_ids ONLY; text dropped immediately).
    raw_diag_available = False
    raw_diag_rows_matched = 0
    raw_rows_scanned = 0
    raw_skipped_train_rows = 0
    raw_skipped_test_rows = 0
    if raw_path is not None and raw_path.exists():
        raw_usecols = ["job_id", *DIAGNOSTIC_RAW_TEXT_COLS, *DIAGNOSTIC_RAW_FLAG_COLS]
        _require_csv_columns(raw_path, raw_usecols)
        diag_chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(raw_path, usecols=raw_usecols, chunksize=CSV_CHUNK_SIZE):
            raw_rows_scanned += len(chunk)
            if chunk["job_id"].isna().any():
                raise ValueError("Found null `job_id` values in raw diagnostic dataset.")
            jids = chunk["job_id"].astype(int)
            raw_skipped_test_rows += int(jids.isin(test_ids).sum())
            raw_skipped_train_rows += int(jids.isin(train_ids).sum())
            hit = chunk[jids.isin(val_ids)]
            if hit.empty:
                continue
            flags = pd.DataFrame({"job_id": hit["job_id"].astype(int).to_numpy()})
            for col in DIAGNOSTIC_RAW_TEXT_COLS:
                flags[f"raw_{col}_missing"] = _is_missing_text(hit[col]).to_numpy()
            for col in DIAGNOSTIC_RAW_FLAG_COLS:
                flag_vals = hit[col].fillna(0).to_numpy()
                validated_flags = _validate_binary_labels(flag_vals, f"raw.{col}")
                flags[f"raw_{col}"] = validated_flags.astype(bool)
            diag_chunks.append(flags)
        if diag_chunks:
            val_raw_diag = pd.concat(diag_chunks, ignore_index=True).sort_values("job_id").reset_index(drop=True)
            if not val_raw_diag["job_id"].astype(int).is_unique:
                raise ValueError("Duplicate validation `job_id` values found in raw diagnostic dataset.")
            if len(val_raw_diag) != len(val_ids) or set(val_raw_diag["job_id"].astype(int)) != val_ids:
                raise ValueError("Raw diagnostic job_id set does not match validation job_ids.")
            raw_diag_available = True
            raw_diag_rows_matched = int(len(val_raw_diag))
        else:
            raise ValueError("Raw diagnostic file exists but matched zero validation job_ids.")
    else:
        val_raw_diag = pd.DataFrame({"job_id": val_data["job_id"].astype(int)})

    isolation_meta = {
        "total_manifest_rows": int(len(splits)),
        "normalized_rows_scanned_chunked": int(total_scanned),
        "validation_rows_loaded": int(len(val_data)),
        "validation_groups_loaded": int(val_data[GROUP_COL].nunique()),
        "validation_max_group_size": int(val_data.groupby(GROUP_COL).size().max()) if len(val_data) else 0,
        "validation_suspicious_count": int(val_data[TARGET_COL].sum()),
        "train_rows_discarded_during_chunk_filter": int(skipped_train_rows),
        "test_fold_0_rows_discarded_during_chunk_filter": int(skipped_test_rows),
        "test_fold_0_rows_in_analysis_df": int(val_data["job_id"].astype(int).isin(test_ids).sum()),
        "raw_rows_scanned_chunked": int(raw_rows_scanned),
        "raw_train_rows_discarded_during_chunk_filter": int(raw_skipped_train_rows),
        "raw_test_fold_0_rows_discarded_during_chunk_filter": int(raw_skipped_test_rows),
        "non_validation_rows_transiently_parsed_then_discarded": True,
        "transient_parsing_note": (
            "Both normalized and raw CSVs are unindexed flat files read in 2,000-row "
            "chunks; non-validation rows (train folds 2-6 and test fold 0) are "
            "transiently parsed into per-chunk pandas buffers solely to filter by "
            "job_id and count discarded rows, then immediately discarded before "
            "constructing retained DataFrames, model inputs, predictions, diagnostics, "
            "or reports."
        ),
        "validation_conflict_groups": int(
            val_data.loc[val_data["group_has_label_conflict"], GROUP_COL].nunique()
        ),
        "raw_diagnostics_available": raw_diag_available,
        "raw_diagnostics_rows_matched": raw_diag_rows_matched,
        "raw_text_columns_retained_in_diagnostics": False,
    }
    return val_data, val_raw_diag, isolation_meta


def load_verified_baseline_pipeline(
    model_name: str,
    models_dir: Path = MODELS_DIR,
    expected_vocab_size: int | None = None,
) -> tuple[Pipeline, Path]:
    """Safely load an allowlisted local baseline Pipeline and validate its state."""
    allowlist = {name for name, _ in MODEL_SPECS}
    if model_name not in allowlist:
        raise ValueError(f"Model name {model_name!r} is not in allowlist {sorted(allowlist)}.")

    resolved_dir = models_dir.resolve()
    artifact_path = (resolved_dir / f"{model_name}.joblib").resolve()
    if artifact_path.parent != resolved_dir:
        raise ValueError(f"Resolved artifact path escaped models_dir: {artifact_path}")
    if not artifact_path.exists():
        raise FileNotFoundError(f"Baseline model artifact missing: {artifact_path}")

    pipe = joblib.load(artifact_path)
    if not isinstance(pipe, Pipeline):
        raise TypeError(f"Expected sklearn Pipeline in {artifact_path.name}, got {type(pipe).__name__}.")
    for step in ("tfidf", "clf"):
        if step not in pipe.named_steps:
            raise ValueError(f"Pipeline {artifact_path.name} missing required step {step!r}.")

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    check_is_fitted(tfidf)
    check_is_fitted(clf)

    if tfidf.analyzer != "word":
        raise ValueError(f"Expected word TF-IDF analyzer in {model_name}, got {tfidf.analyzer!r}.")
    vocab_size = len(tfidf.vocabulary_)
    if expected_vocab_size is not None and vocab_size != expected_vocab_size:
        raise ValueError(
            f"Vocab size mismatch for {model_name}: expected {expected_vocab_size}, got {vocab_size}."
        )
    return pipe, artifact_path


def assign_error_buckets(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Validate binary inputs in {0,1} strictly before mapping to {'TN','FP','FN','TP'}."""
    yt = _validate_binary_labels(y_true, "y_true")
    yp = _validate_binary_labels(y_pred, "y_pred")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    out = np.empty(len(yt), dtype=object)
    out[(yt == 0) & (yp == 0)] = "TN"
    out[(yt == 0) & (yp == 1)] = "FP"
    out[(yt == 1) & (yp == 0)] = "FN"
    out[(yt == 1) & (yp == 1)] = "TP"
    return out


def verify_reproduced_metrics(
    model_name: str,
    reproduced: dict,
    score_type: str,
    stored_entry: dict,
    tol: float = FLOAT_TOL,
) -> list[str]:
    """Compare reproduced validation metrics against stored Phase 5.2 JSON."""
    mismatches: list[str] = []
    stored_val = stored_entry["validation"]

    if score_type != stored_entry["score_type"]:
        mismatches.append(f"score_type: got {score_type!r}, expected {stored_entry['score_type']!r}")

    for key in ("n_samples", "tn", "fp", "fn", "tp"):
        if int(reproduced[key]) != int(stored_val[key]):
            mismatches.append(f"{key}: got {reproduced[key]}, expected {stored_val[key]}")

    for cls_key in ("class_0", "class_1"):
        for sub_key in ("precision", "recall", "f1", "support"):
            got = float(reproduced[cls_key][sub_key])
            exp = float(stored_val[cls_key][sub_key])
            if abs(got - exp) > tol:
                mismatches.append(f"{cls_key}.{sub_key}: got {got}, expected {exp}")

    for key in ("fn_rate", "fpr", "macro_f1", "accuracy_secondary", "roc_auc", "pr_auc"):
        got = reproduced[key]
        exp = stored_val[key]
        if (got is None) != (exp is None):
            mismatches.append(f"{key}: got {got}, expected {exp}")
        elif got is not None and abs(float(got) - float(exp)) > tol:
            mismatches.append(f"{key}: got {got}, expected {exp}")

    return [f"[{model_name}] {msg}" for msg in mismatches]


def compute_text_characteristics(
    val_data: pd.DataFrame,
    tfidf_vectorizer=None,
) -> pd.DataFrame:
    """
    Compute purely numeric/boolean diagnostic characteristics for validation rows.
    Returns NO raw or normalized text columns.
    """
    raw_series = val_data["message_text"].fillna("").astype(str)
    norm_series = val_data[TEXT_COL].fillna("").astype(str)

    analyzer = tfidf_vectorizer.build_analyzer() if tfidf_vectorizer is not None else None
    vocab = set(tfidf_vectorizer.vocabulary_.keys()) if tfidf_vectorizer is not None else None

    rows: list[dict] = []
    for raw, norm in zip(raw_series, norm_series):
        raw_words = len(raw.split())
        raw_chars = len(raw)
        norm_tokens = norm.split()
        norm_token_count = len(norm_tokens)

        alpha_chars = [ch for ch in raw if ch.isalpha()]
        upper_chars = sum(1 for ch in alpha_chars if ch.isupper())
        upper_ratio = float(upper_chars / len(alpha_chars)) if alpha_chars else 0.0

        url_cnt = norm_tokens.count("__url__")
        email_cnt = norm_tokens.count("__email__")
        phone_cnt = norm_tokens.count("__phone__")
        curr_cnt = len(_CURRENCY_RE.findall(norm))
        pct_cnt = norm.count("%")
        digit_cnt = len(_DIGIT_TOKEN_RE.findall(norm))
        excl_cnt = len(_URGENCY_EXCL_RE.findall(norm))
        qmark_cnt = len(_URGENCY_QMARK_RE.findall(norm))

        oov_rate = None
        in_vocab_feats = None
        if analyzer is not None and vocab is not None:
            doc_feats = analyzer(norm)
            if doc_feats:
                hits = sum(1 for feat in doc_feats if feat in vocab)
                in_vocab_feats = int(hits)
                oov_rate = float(1.0 - (hits / len(doc_feats)))
            else:
                in_vocab_feats = 0
                oov_rate = 1.0

        rows.append(
            {
                "raw_word_count": int(raw_words),
                "raw_char_count": int(raw_chars),
                "norm_token_count": int(norm_token_count),
                "norm_char_count": int(len(norm)),
                "length_bin_raw_words": _bin_label(raw_words, RAW_WORD_BINS),
                "url_count": int(url_cnt),
                "has_url": bool(url_cnt > 0),
                "email_count": int(email_cnt),
                "has_email": bool(email_cnt > 0),
                "phone_count": int(phone_cnt),
                "has_phone": bool(phone_cnt > 0),
                "any_contact_token": bool((url_cnt + email_cnt + phone_cnt) > 0),
                "currency_count": int(curr_cnt),
                "has_currency": bool(curr_cnt > 0),
                "has_percent": bool(pct_cnt > 0),
                "digit_token_count": int(digit_cnt),
                "has_digits": bool(digit_cnt > 0),
                "urgency_excl_count": int(excl_cnt),
                "urgency_qmark_count": int(qmark_cnt),
                "has_urgency_punct": bool((excl_cnt + qmark_cnt) > 0),
                "raw_uppercase_ratio": round(upper_ratio, 5),
                "raw_has_html_entity": bool(_RAW_HTML_ENTITY_RE.search(raw)),
                "raw_has_html_tag": bool(_RAW_HTML_TAG_RE.search(raw)),
                "raw_has_emscad_placeholder": bool(_RAW_EMSCAD_PLACEHOLDER_RE.search(raw)),
                "tfidf_in_vocab_features": in_vocab_feats,
                "tfidf_oov_rate": round(oov_rate, 5) if oov_rate is not None else None,
            }
        )
    return pd.DataFrame(rows, index=val_data.index)


def score_summary_by_bucket(scores: np.ndarray, buckets: np.ndarray) -> dict[str, dict]:
    """Summarize continuous scores separately for TN, FP, FN, TP buckets."""
    out: dict[str, dict] = {}
    arr = np.asarray(scores, dtype=float)
    b_arr = np.asarray(buckets, dtype=object)
    for bucket in ("TN", "FP", "FN", "TP"):
        vals = arr[b_arr == bucket]
        if len(vals) == 0:
            out[bucket] = {"count": 0}
            continue
        out[bucket] = {
            "count": int(len(vals)),
            "min": float(np.min(vals)),
            "p10": float(np.percentile(vals, 10)),
            "p25": float(np.percentile(vals, 25)),
            "median": float(np.median(vals)),
            "p75": float(np.percentile(vals, 75)),
            "p90": float(np.percentile(vals, 90)),
            "max": float(np.max(vals)),
            "mean": float(np.mean(vals)),
        }
    return out


def _metrics_for_slice(sub: pd.DataFrame, bucket_col: str, group_col: str = GROUP_COL) -> dict:
    buckets = sub[bucket_col]
    tn = int((buckets == "TN").sum())
    fp = int((buckets == "FP").sum())
    fn = int((buckets == "FN").sum())
    tp = int((buckets == "TP").sum())
    legit_n = tn + fp
    susp_n = tp + fn
    return {
        "n": int(len(sub)),
        "legit_n": legit_n,
        "susp_n": susp_n,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall_1": float(tp / susp_n) if susp_n else None,
        "precision_1": float(tp / (tp + fp)) if (tp + fp) else None,
        "fn_rate": float(fn / susp_n) if susp_n else None,
        "fpr": float(fp / legit_n) if legit_n else None,
        "n_groups": int(sub[group_col].nunique()),
        "susp_groups": int(sub.loc[sub[TARGET_COL] == 1, group_col].nunique()),
        "legit_groups": int(sub.loc[sub[TARGET_COL] == 0, group_col].nunique()),
        "fn_groups": int(sub.loc[buckets == "FN", group_col].nunique()),
        "fp_groups": int(sub.loc[buckets == "FP", group_col].nunique()),
    }


def slice_error_summary(
    eval_df: pd.DataFrame,
    slice_col: str,
    bucket_col: str,
    ordered_values: list | None = None,
) -> list[dict]:
    """Compute row-level and group-level error metrics grouped by `slice_col`."""
    values = ordered_values if ordered_values is not None else sorted(eval_df[slice_col].dropna().unique().tolist())
    records: list[dict] = []
    for val in values:
        sub = eval_df[eval_df[slice_col] == val]
        if sub.empty:
            continue
        rec = {"slice_value": bool(val) if isinstance(val, (bool, np.bool_)) else val}
        rec.update(_metrics_for_slice(sub, bucket_col))
        records.append(rec)
    return records


def compute_linear_top_contributions(
    pipe: Pipeline,
    text: str,
    top_k: int = 6,
    max_export_idf: float | None = MAX_EXPORT_IDF,
) -> dict:
    """
    Compute exact per-feature linear contributions (`tfidf_weight * coef_`)
    using ONLY the train-fitted Pipeline. Filters exported terms through
    `classify_term_privacy()` so contact/URL/hash/identifying fragments and
    rare entity-like terms are suppressed while numeric totals stay exact.
    """
    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        raise TypeError(f"Estimator {type(clf).__name__} does not expose `coef_`.")

    row = tfidf.transform([text])
    coefs = np.asarray(clf.coef_[0], dtype=float)
    intercept = float(clf.intercept_[0]) if hasattr(clf, "intercept_") else 0.0
    feat_names = tfidf.get_feature_names_out()
    idf_vals = getattr(tfidf, "idf_", None)

    indices = row.indices
    data = row.data.astype(float)
    contribs = data * coefs[indices]

    pos_order = np.argsort(-contribs)
    neg_order = np.argsort(contribs)

    redacted_count = 0
    suppressed_rare_count = 0

    def _collect(order: np.ndarray, want_positive: bool) -> list[dict]:
        nonlocal redacted_count, suppressed_rare_count
        selected: list[dict] = []
        for i in order:
            if want_positive and contribs[i] <= 0:
                continue
            if not want_positive and contribs[i] >= 0:
                continue
            feat_idx = int(indices[i])
            term = str(feat_names[feat_idx])
            idf_val = float(idf_vals[feat_idx]) if idf_vals is not None else None
            reason = classify_term_privacy(term, idf_value=idf_val, max_export_idf=max_export_idf)
            if reason == "pattern_redacted":
                redacted_count += 1
                continue
            if reason == "rare_term_suppressed":
                suppressed_rare_count += 1
                continue
            selected.append(
                {
                    "term": term,
                    "contribution": round(float(contribs[i]), 5),
                    "tfidf": round(float(data[i]), 5),
                    "coef": round(float(coefs[feat_idx]), 5),
                }
            )
            if len(selected) >= top_k:
                break
        return selected

    top_pos = _collect(pos_order, want_positive=True)
    top_neg = _collect(neg_order, want_positive=False)

    return {
        "intercept": round(intercept, 5),
        "sum_tfidf_contrib": round(float(contribs.sum()), 5),
        "linear_logit_or_margin": round(intercept + float(contribs.sum()), 5),
        "active_features": int(len(indices)),
        "redacted_terms_count": int(redacted_count),
        "suppressed_rare_terms_count": int(suppressed_rare_count),
        "top_positive_terms": top_pos,
        "top_negative_terms": top_neg,
    }


def compute_aggregate_error_term_drivers(
    pipe: Pipeline,
    texts: list[str],
    top_k: int = 12,
    max_export_idf: float | None = MAX_EXPORT_IDF,
) -> dict:
    """
    Aggregate linear `tfidf * coef_` contributions across an error bucket
    (e.g., all FN rows or all FP rows) to identify systematic feature drivers,
    filtered through `classify_term_privacy()` before export.
    """
    if not texts:
        return {
            "n_rows": 0,
            "redacted_terms_count": 0,
            "suppressed_rare_terms_count": 0,
            "top_positive_terms": [],
            "top_negative_terms": [],
        }

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    X = tfidf.transform(texts)
    coefs = np.asarray(clf.coef_[0], dtype=float)
    feat_names = tfidf.get_feature_names_out()
    idf_vals = getattr(tfidf, "idf_", None)

    # Mean contribution per feature across the bucket: mean(tfidf_ij) * coef_j
    mean_tfidf = np.asarray(X.mean(axis=0)).ravel().astype(float)
    mean_contrib = mean_tfidf * coefs
    doc_freq = np.asarray((X > 0).sum(axis=0)).ravel().astype(int)

    pos_idx = np.argsort(-mean_contrib)
    neg_idx = np.argsort(mean_contrib)

    redacted_count = 0
    suppressed_rare_count = 0

    def _collect(order: np.ndarray, want_positive: bool) -> list[dict]:
        nonlocal redacted_count, suppressed_rare_count
        selected: list[dict] = []
        for j in order:
            if want_positive and mean_contrib[j] <= 0:
                continue
            if not want_positive and mean_contrib[j] >= 0:
                continue
            term = str(feat_names[j])
            idf_val = float(idf_vals[j]) if idf_vals is not None else None
            reason = classify_term_privacy(term, idf_value=idf_val, max_export_idf=max_export_idf)
            if reason == "pattern_redacted":
                redacted_count += 1
                continue
            if reason == "rare_term_suppressed":
                suppressed_rare_count += 1
                continue
            selected.append(
                {
                    "term": term,
                    "mean_contribution": round(float(mean_contrib[j]), 6),
                    "coef": round(float(coefs[j]), 5),
                    "docs_with_term": int(doc_freq[j]),
                }
            )
            if len(selected) >= top_k:
                break
        return selected

    top_pos = _collect(pos_idx, want_positive=True)
    top_neg = _collect(neg_idx, want_positive=False)

    return {
        "n_rows": int(len(texts)),
        "redacted_terms_count": int(redacted_count),
        "suppressed_rare_terms_count": int(suppressed_rare_count),
        "top_positive_terms": top_pos,
        "top_negative_terms": top_neg,
    }


def compute_case_records(
    eval_df: pd.DataFrame,
    norm_texts: pd.Series,
    pipe: Pipeline,
    model_name: str,
    score_type: str,
    top_k: int = 10,
) -> dict:
    """
    Build metadata-only records (NO message text!) for highest-confidence FNs,
    highest-confidence FPs, and borderline errors near the default threshold.
    """
    threshold = DEFAULT_THRESHOLDS[score_type]
    bucket_col = f"bucket_{model_name}"
    score_col = f"score_{model_name}"
    pred_col = f"pred_{model_name}"

    def _serialize(sub: pd.DataFrame) -> list[dict]:
        items: list[dict] = []
        for idx, row in sub.iterrows():
            score = float(row[score_col])
            rec = {
                "job_id": int(row["job_id"]),
                "dup_group_id": str(row[GROUP_COL]),
                "dup_group_size": int(row["dup_group_size"]),
                "is_near_dup_group": bool(row["is_near_dup_group"]),
                "label": int(row[TARGET_COL]),
                "pred": int(row[pred_col]),
                "bucket": str(row[bucket_col]),
                "score": round(score, 6),
                "score_type": score_type,
                "margin_from_threshold": round(score - threshold, 6),
                "raw_word_count": int(row["raw_word_count"]),
                "norm_token_count": int(row["norm_token_count"]),
                "tfidf_oov_rate": float(row["tfidf_oov_rate"]) if pd.notna(row["tfidf_oov_rate"]) else None,
                "has_url": bool(row["has_url"]),
                "has_email": bool(row["has_email"]),
                "has_phone": bool(row["has_phone"]),
                "has_currency": bool(row["has_currency"]),
                "has_urgency_punct": bool(row["has_urgency_punct"]),
                "raw_company_profile_missing": bool(row["raw_company_profile_missing"]) if "raw_company_profile_missing" in row.index else None,
                "raw_has_company_logo": bool(row["raw_has_company_logo"]) if "raw_has_company_logo" in row.index else None,
                "attribution": compute_linear_top_contributions(pipe, str(norm_texts.loc[idx]), top_k=5),
            }
            items.append(rec)
        return items

    fn_df = eval_df[eval_df[bucket_col] == "FN"].copy()
    fp_df = eval_df[eval_df[bucket_col] == "FP"].copy()
    err_df = eval_df[eval_df[bucket_col].isin(["FN", "FP"])].copy()
    err_df["_abs_dist"] = (err_df[score_col] - threshold).abs()

    return {
        "threshold": threshold,
        "score_type": score_type,
        "highest_confidence_fn": _serialize(fn_df.sort_values(score_col, ascending=True).head(top_k)),
        "highest_confidence_fp": _serialize(fp_df.sort_values(score_col, ascending=False).head(top_k)),
        "borderline_errors": _serialize(err_df.sort_values("_abs_dist", ascending=True).head(top_k)),
    }


def compute_cross_model_overlap(eval_df: pd.DataFrame) -> dict:
    """Summarize error overlap and disagreement across all 5 non-dummy baselines."""
    susp_mask = eval_df[TARGET_COL] == 1
    legit_mask = eval_df[TARGET_COL] == 0

    fn_count_per_row = sum((eval_df[f"bucket_{m}"] == "FN").astype(int) for m in NON_DUMMY_MODELS)
    fp_count_per_row = sum((eval_df[f"bucket_{m}"] == "FP").astype(int) for m in NON_DUMMY_MODELS)

    susp_dist = {
        f"missed_by_{k}_of_{len(NON_DUMMY_MODELS)}": int((fn_count_per_row[susp_mask] == k).sum())
        for k in range(len(NON_DUMMY_MODELS) + 1)
    }
    legit_dist = {
        f"flagged_by_{k}_of_{len(NON_DUMMY_MODELS)}": int((fp_count_per_row[legit_mask] == k).sum())
        for k in range(len(NON_DUMMY_MODELS) + 1)
    }

    lr_b = eval_df["bucket_logreg_balanced"]
    sv_b = eval_df["bucket_linear_svc_balanced"]
    primary_agreement = {
        "both_fn": int(((lr_b == "FN") & (sv_b == "FN")).sum()),
        "only_logreg_balanced_fn": int(((lr_b == "FN") & (sv_b == "TP")).sum()),
        "only_linear_svc_balanced_fn": int(((lr_b == "TP") & (sv_b == "FN")).sum()),
        "both_tp": int(((lr_b == "TP") & (sv_b == "TP")).sum()),
        "both_fp": int(((lr_b == "FP") & (sv_b == "FP")).sum()),
        "only_logreg_balanced_fp": int(((lr_b == "FP") & (sv_b == "TN")).sum()),
        "only_linear_svc_balanced_fp": int(((lr_b == "TN") & (sv_b == "FP")).sum()),
        "both_tn": int(((lr_b == "TN") & (sv_b == "TN")).sum()),
    }

    pairwise_fn = {}
    pairwise_fp = {}
    for m1 in NON_DUMMY_MODELS:
        pairwise_fn[m1] = {}
        pairwise_fp[m1] = {}
        for m2 in NON_DUMMY_MODELS:
            pairwise_fn[m1][m2] = int(((eval_df[f"bucket_{m1}"] == "FN") & (eval_df[f"bucket_{m2}"] == "FN")).sum())
            pairwise_fp[m1][m2] = int(((eval_df[f"bucket_{m1}"] == "FP") & (eval_df[f"bucket_{m2}"] == "FP")).sum())

    all_5_missed = eval_df[susp_mask & (fn_count_per_row == len(NON_DUMMY_MODELS))]
    consensus_fp = eval_df[legit_mask & (fp_count_per_row >= 2)]

    return {
        "models_compared": list(NON_DUMMY_MODELS),
        "suspicious_fn_count_distribution": susp_dist,
        "legitimate_fp_count_distribution": legit_dist,
        "primary_pair_agreement": primary_agreement,
        "pairwise_fn_overlap": pairwise_fn,
        "pairwise_fp_overlap": pairwise_fp,
        "missed_by_all_5_job_ids": [int(x) for x in all_5_missed["job_id"].tolist()],
        "missed_by_all_5_groups": int(all_5_missed[GROUP_COL].nunique()),
        "flagged_by_2plus_models_job_ids": [int(x) for x in consensus_fp["job_id"].tolist()],
        "flagged_by_2plus_models_groups": int(consensus_fp[GROUP_COL].nunique()),
    }


def compute_group_concentration(eval_df: pd.DataFrame, bucket_col: str, top_k: int = 10) -> dict:
    """Measure whether errors concentrate inside repeated duplicate groups."""
    grp_rows = []
    for gid, grp in eval_df.groupby(GROUP_COL):
        fn_cnt = int((grp[bucket_col] == "FN").sum())
        fp_cnt = int((grp[bucket_col] == "FP").sum())
        if fn_cnt > 0 or fp_cnt > 0:
            grp_rows.append(
                {
                    "dup_group_id": str(gid),
                    "dup_group_size": int(len(grp)),
                    "is_near_dup_group": bool(grp["is_near_dup_group"].iloc[0]),
                    "group_match_reason": str(grp["group_match_reason"].iloc[0]),
                    "label_set": sorted(int(v) for v in grp[TARGET_COL].unique().tolist()),
                    "fn": fn_cnt,
                    "fp": fp_cnt,
                    "tp": int((grp[bucket_col] == "TP").sum()),
                    "tn": int((grp[bucket_col] == "TN").sum()),
                }
            )
    top_fn_groups = sorted([g for g in grp_rows if g["fn"] > 0], key=lambda x: (-x["fn"], -x["dup_group_size"], x["dup_group_id"]))[:top_k]
    top_fp_groups = sorted([g for g in grp_rows if g["fp"] > 0], key=lambda x: (-x["fp"], -x["dup_group_size"], x["dup_group_id"]))[:top_k]
    return {
        "total_groups_with_any_fn": int(sum(1 for g in grp_rows if g["fn"] > 0)),
        "total_groups_with_any_fp": int(sum(1 for g in grp_rows if g["fp"] > 0)),
        "size_bin_breakdown": slice_error_summary(
            eval_df,
            "group_size_bin",
            bucket_col,
            ordered_values=[b[0] for b in GROUP_SIZE_BINS],
        ),
        "top_fn_groups": top_fn_groups,
        "top_fp_groups": top_fp_groups,
    }


def save_score_distribution_chart(
    eval_df: pd.DataFrame,
    output_path: Path = CHART_SCORES_PATH,
) -> Path:
    """
    Plot validation score distributions separately for `predict_proba`
    (LogReg balanced) and `decision_function` (LinearSVC balanced).
    Never places raw SVM margins on a probability axis.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))

    specs = [
        (0, "logreg_balanced", "LogReg (balanced) — predict_proba", "Predicted Probability P(label=1)", 0.5, (0.0, 1.0)),
        (1, "linear_svc_balanced", "LinearSVC (balanced) — decision_function", "Raw Decision Margin (NOT Probability)", 0.0, None),
    ]
    bucket_order = ["TN", "FP", "FN", "TP"]
    bucket_palette = {"TN": "#457B9D", "FP": "#F4A261", "FN": "#D1495B", "TP": "#2A9D8F"}

    for col_idx, model_name, title, xlabel, thresh, xlim in specs:
        score_col = f"score_{model_name}"
        bucket_col = f"bucket_{model_name}"

        ax_top = axes[0, col_idx]
        legit_scores = eval_df.loc[eval_df[TARGET_COL] == 0, score_col].to_numpy()
        susp_scores = eval_df.loc[eval_df[TARGET_COL] == 1, score_col].to_numpy()
        ax_top.hist(legit_scores, bins=35, density=True, alpha=0.55, color="#457B9D", label=f"Legit (label=0, n={len(legit_scores):,})")
        ax_top.hist(susp_scores, bins=25, density=True, alpha=0.60, color="#D1495B", label=f"Suspicious (label=1, n={len(susp_scores)})")
        ax_top.axvline(thresh, color="#222222", linestyle="--", linewidth=1.6, label=f"Default threshold ({thresh})")
        ax_top.set_title(f"{title}\nClass Score Density (Validation Fold 1)", fontsize=10.5, fontweight="bold")
        ax_top.set_xlabel(xlabel)
        ax_top.set_ylabel("Density")
        if xlim is not None:
            ax_top.set_xlim(*xlim)
        ax_top.legend(fontsize=8.3, frameon=True)

        ax_bot = axes[1, col_idx]
        counts = {b: int((eval_df[bucket_col] == b).sum()) for b in bucket_order}
        sns.boxplot(
            data=eval_df,
            x=bucket_col,
            y=score_col,
            order=bucket_order,
            hue=bucket_col,
            palette=bucket_palette,
            legend=False,
            showfliers=True,
            fliersize=3,
            ax=ax_bot,
        )
        ax_bot.axhline(thresh, color="#222222", linestyle="--", linewidth=1.4)
        ax_bot.set_xticks(range(len(bucket_order)))
        ax_bot.set_xticklabels([f"{b}\n(n={counts[b]:,})" for b in bucket_order])
        ax_bot.set_xlabel("Validation Outcome Bucket")
        ax_bot.set_ylabel(xlabel)
        ax_bot.set_title(f"Score Spread by Outcome Bucket ({model_name})", fontsize=10.5, fontweight="bold")
        if xlim is not None:
            ax_bot.set_ylim(-0.04, 1.04)

    fig.suptitle(
        "Phase 6.1: Validation Score & Margin Distributions (Fold 1 Only; Test Fold 0 Excluded from Analysis; No Tuning)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return output_path


def save_slice_error_chart(
    analysis: dict,
    output_path: Path = CHART_SLICES_PATH,
) -> Path:
    """Plot FN rates and FPRs by message length bin and diagnostic flags."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))

    lr = analysis["models"]["logreg_balanced"]
    sv = analysis["models"]["linear_svc_balanced"]

    # Panel A: FN rate by raw word-count bin
    ax_a = axes[0, 0]
    len_bins = [r["slice_value"] for r in lr["by_length_raw_words"]]
    x = np.arange(len(len_bins))
    w = 0.36
    lr_fnr = [(r["fn_rate"] or 0.0) * 100 for r in lr["by_length_raw_words"]]
    sv_fnr = [(r["fn_rate"] or 0.0) * 100 for r in sv["by_length_raw_words"]]
    susp_ns = [r["susp_n"] for r in lr["by_length_raw_words"]]
    ax_a.bar(x - w / 2, lr_fnr, w, label="LogReg (balanced)", color="#D1495B")
    ax_a.bar(x + w / 2, sv_fnr, w, label="LinearSVC (balanced)", color="#E76F51")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([f"{b}\n(susp={n})" for b, n in zip(len_bins, susp_ns)], fontsize=8.8)
    ax_a.set_ylabel("False Negative Rate (%)")
    ax_a.set_title("FN Rate by Raw Word Count Bin (Class 1)", fontweight="bold")
    ax_a.set_ylim(0, max(max(lr_fnr, default=1), max(sv_fnr, default=1), 10) * 1.25)
    ax_a.legend(fontsize=8.5, frameon=True)
    ax_a.grid(axis="x", visible=False)

    # Panel B: FPR by raw word-count bin
    ax_b = axes[0, 1]
    lr_fpr = [(r["fpr"] or 0.0) * 100 for r in lr["by_length_raw_words"]]
    sv_fpr = [(r["fpr"] or 0.0) * 100 for r in sv["by_length_raw_words"]]
    legit_ns = [r["legit_n"] for r in lr["by_length_raw_words"]]
    ax_b.bar(x - w / 2, lr_fpr, w, label="LogReg (balanced)", color="#457B9D")
    ax_b.bar(x + w / 2, sv_fpr, w, label="LinearSVC (balanced)", color="#2A9D8F")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([f"{b}\n(legit={n})" for b, n in zip(len_bins, legit_ns)], fontsize=8.8)
    ax_b.set_ylabel("False Positive Rate (%)")
    ax_b.set_title("FPR by Raw Word Count Bin (Class 0)", fontweight="bold")
    ax_b.set_ylim(0, max(max(lr_fpr, default=0.5), max(sv_fpr, default=0.5), 1.0) * 1.3)
    ax_b.legend(fontsize=8.5, frameon=True)
    ax_b.grid(axis="x", visible=False)

    # Panel C & D: Selected diagnostic flags (True subset)
    flag_keys = [
        ("raw_company_profile_missing", "No company_profile"),
        ("raw_has_company_logo", "Has logo (raw)"),
        ("has_url", "Has __url__"),
        ("has_email", "Has __email__"),
        ("has_phone", "Has __phone__"),
        ("has_currency", "Has currency"),
        ("has_urgency_punct", "Has !! / ??"),
    ]
    used_flags = [(k, lbl) for k, lbl in flag_keys if k in lr["by_diagnostic_flags"]]
    y_pos = np.arange(len(used_flags))
    h = 0.36

    def _true_rate(model_data: dict, key: str, metric: str) -> tuple[float, int]:
        rows = model_data["by_diagnostic_flags"].get(key, [])
        for r in rows:
            if r["slice_value"] is True:
                n_key = "susp_n" if metric == "fn_rate" else "legit_n"
                return (r[metric] or 0.0) * 100.0, int(r[n_key])
        return 0.0, 0

    ax_c = axes[1, 0]
    lr_f_fnr = [_true_rate(lr, k, "fn_rate")[0] for k, _ in used_flags]
    sv_f_fnr = [_true_rate(sv, k, "fn_rate")[0] for k, _ in used_flags]
    f_susp_n = [_true_rate(lr, k, "fn_rate")[1] for k, _ in used_flags]
    ax_c.barh(y_pos - h / 2, lr_f_fnr, h, label="LogReg (balanced)", color="#D1495B")
    ax_c.barh(y_pos + h / 2, sv_f_fnr, h, label="LinearSVC (balanced)", color="#E76F51")
    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([f"{lbl} (n={n})" for (_, lbl), n in zip(used_flags, f_susp_n)], fontsize=8.8)
    ax_c.set_xlabel("False Negative Rate (%) when Flag = True")
    ax_c.set_title("FN Rate by Diagnostic Flag (Class 1)", fontweight="bold")
    ax_c.invert_yaxis()
    ax_c.legend(fontsize=8.3, frameon=True)
    ax_c.grid(axis="y", visible=False)

    ax_d = axes[1, 1]
    lr_f_fpr = [_true_rate(lr, k, "fpr")[0] for k, _ in used_flags]
    sv_f_fpr = [_true_rate(sv, k, "fpr")[0] for k, _ in used_flags]
    f_legit_n = [_true_rate(lr, k, "fpr")[1] for k, _ in used_flags]
    ax_d.barh(y_pos - h / 2, lr_f_fpr, h, label="LogReg (balanced)", color="#457B9D")
    ax_d.barh(y_pos + h / 2, sv_f_fpr, h, label="LinearSVC (balanced)", color="#2A9D8F")
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([f"{lbl} (n={n})" for (_, lbl), n in zip(used_flags, f_legit_n)], fontsize=8.8)
    ax_d.set_xlabel("False Positive Rate (%) when Flag = True")
    ax_d.set_title("FPR by Diagnostic Flag (Class 0)", fontweight="bold")
    ax_d.invert_yaxis()
    ax_d.legend(fontsize=8.3, frameon=True)
    ax_d.grid(axis="y", visible=False)

    fig.suptitle(
        "Phase 6.1: Validation Error Rates by Length & Diagnostic Characteristics (Fold 1 Only)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return output_path


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_f(val: float | None, digits: int = 3) -> str:
    return "n/a" if val is None else f"{val:.{digits}f}"


def write_markdown_report(
    analysis: dict,
    output_path: Path = ERROR_ANALYSIS_MD_PATH,
) -> Path:
    """
    Write the human-readable Phase 6.1 Markdown report.
    Strictly excludes all raw or shortened recruitment message previews and
    applies defense-in-depth term redaction.
    """
    lines: list[str] = []
    add = lines.append
    iso = analysis["isolation_meta"]
    susp_total = int(iso["validation_suspicious_count"])
    legit_total = int(iso["validation_rows_loaded"]) - susp_total

    def _safe_term(term: str) -> str:
        return term if classify_term_privacy(term, idf_value=None, max_export_idf=None) is None else "[redacted]"

    add("# Phase 6.1: Validation-Only Baseline Error Analysis Report")
    add("")
    add(f"> **Privacy & Isolation Guarantee:** This report contains **zero raw or shortened recruitment message previews** — only `job_id`s, `dup_group_id`s, aggregate counts, numeric scores/margins, boolean diagnostic flags, and privacy-filtered 1–2 token vocabulary feature attributions (pattern-redacted + rare-term suppressed above train IDF `{MAX_EXPORT_IDF}`).")
    add(">")
    add(f"> **Test-fold isolation:** Both normalized and raw source CSVs are unindexed flat files, so chunked loading transiently parses non-validation rows (`{iso['train_rows_discarded_during_chunk_filter']:,}` train rows and `{iso['test_fold_0_rows_discarded_during_chunk_filter']:,}` test fold `0` rows in normalized CSV; `{iso.get('raw_train_rows_discarded_during_chunk_filter', 0):,}` train and `{iso.get('raw_test_fold_0_rows_discarded_during_chunk_filter', 0):,}` test fold `0` rows in raw CSV when enabled) into per-chunk buffers strictly to filter by `job_id`, then discards them immediately. Test fold `0` never enters the retained analysis DataFrame (`{iso['test_fold_0_rows_in_analysis_df']}` rows), model inputs, predictions, diagnostics, or reports. All numbers come strictly from **Validation fold `1`** (`{iso['validation_rows_loaded']:,}` rows, `{iso['validation_groups_loaded']:,}` groups, `{susp_total}` suspicious). No model was trained, tuned, or modified; default thresholds (`0.5` for `predict_proba`, `0.0` for `decision_function`) remain unchanged.")
    add("")

    add("## 1. Exact Reproduction of Phase 5.2 Validation Results")
    add("")
    add("All six saved pipelines in `models/baselines/*.joblib` were loaded through an allowlisted validator, verified fitted (`analyzer='word'`, `vocab_size=50,000`), and evaluated without retraining against `reports/phase5_2_baseline_metrics.json`. Every confusion count matched **exactly** and every floating-point metric matched within `1e-9`.")
    add("")
    add("| Model | Score Type | TN | FP | FN | TP | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC | ROC-AUC | Match |")
    add("| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m in analysis["reproduction_table"]:
        add(
            f"| `{m['model_name']}` | `{m['score_type']}` | {m['tn']:,} | {m['fp']:,} | **{m['fn']}** | **{m['tp']}** | "
            f"{m['precision_1']:.3f} | {m['recall_1']:.3f} | {m['f1_1']:.3f} | {_fmt_f(m['pr_auc'])} | {_fmt_f(m['roc_auc'])} | **EXACT** |"
        )
    add("")

    add("## 2. Score / Margin Distributions by Outcome Bucket")
    add("")
    add("*(Probability scores and LinearSVC decision margins are shown in separate tables — never compared as equivalent probabilities.)*")
    add("")
    for m_name, label in [
        ("logreg_balanced", "LogReg (balanced) — `predict_proba`, threshold `0.5`"),
        ("linear_svc_balanced", "LinearSVC (balanced) — `decision_function` margin, threshold `0.0`"),
    ]:
        add(f"### {label}")
        add("")
        add("| Bucket | Count | Min | p10 | Median | p90 | Max | Mean |")
        add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for b in ("TN", "FP", "FN", "TP"):
            s = analysis["models"][m_name]["score_by_bucket"][b]
            if s["count"] == 0:
                add(f"| `{b}` | 0 | — | — | — | — | — | — |")
            else:
                add(
                    f"| `{b}` | {s['count']:,} | {s['min']:.4f} | {s['p10']:.4f} | "
                    f"{s['median']:.4f} | {s['p90']:.4f} | {s['max']:.4f} | {s['mean']:.4f} |"
                )
        add("")

    add("## 3. Cross-Model Error Overlap (5 Non-Dummy Baselines)")
    add("")
    ov = analysis["cross_model_overlap"]
    pa = ov["primary_pair_agreement"]
    add("### `logreg_balanced` vs. `linear_svc_balanced` Agreement Matrix")
    add("")
    add("| Category | Count | Interpretation |")
    add("| :--- | ---: | :--- |")
    add(f"| Both `FN` | **{pa['both_fn']}** | Missed by both leading balanced baselines |")
    add(f"| Only `logreg_balanced` `FN` (SVC caught) | {pa['only_logreg_balanced_fn']} | Margin model catches, balanced LogReg misses |")
    add(f"| Only `linear_svc_balanced` `FN` (LogReg caught) | {pa['only_linear_svc_balanced_fn']} | Balanced LogReg catches, margin model misses |")
    add(f"| Both `TP` | {pa['both_tp']} | Caught by both leading balanced baselines |")
    add(f"| Both `FP` | **{pa['both_fp']}** | Legitimate rows flagged by both |")
    add(f"| Only `logreg_balanced` `FP` | {pa['only_logreg_balanced_fp']} | Extra false alarms from higher-recall LogReg |")
    add(f"| Only `linear_svc_balanced` `FP` | {pa['only_linear_svc_balanced_fp']} | False alarms unique to LinearSVC |")
    add(f"| Both `TN` | {pa['both_tn']:,} | Correctly cleared by both |")
    add("")
    add(f"- **Suspicious rows missed by ALL 5 non-dummy models:** **{ov['suspicious_fn_count_distribution']['missed_by_5_of_5']} / {susp_total}** (across `{ov['missed_by_all_5_groups']}` unique groups)")
    add(f"- **Suspicious rows caught by ALL 5 non-dummy models:** `{ov['suspicious_fn_count_distribution']['missed_by_0_of_5']}` / {susp_total}")
    add(f"- **Legitimate rows flagged by ≥ 2 of 5 non-dummy models:** `{len(ov['flagged_by_2plus_models_job_ids'])}` / {legit_total:,} (across `{ov['flagged_by_2plus_models_groups']}` unique groups)")
    add("")

    add("## 4. Errors by Raw Message Length (Words)")
    add("")
    add(f"*(With only `{susp_total}` suspicious validation rows, report raw counts alongside percentages so small bins are not over-interpreted.)*")
    add("")
    for m_name, title in [
        ("logreg_balanced", "LogReg (balanced)"),
        ("linear_svc_balanced", "LinearSVC (balanced)"),
    ]:
        add(f"### {title}")
        add("")
        add("| Raw Word Bin | Rows (`n`) | Legit (`0`) | Susp. (`1`) | TN | FP | FN | TP | FN Rate | FPR | FN Groups | FP Groups |")
        add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for r in analysis["models"][m_name]["by_length_raw_words"]:
            add(
                f"| `{r['slice_value']}` | {r['n']:,} | {r['legit_n']:,} | {r['susp_n']} | "
                f"{r['tn']:,} | {r['fp']} | **{r['fn']}** | {r['tp']} | "
                f"{_fmt_pct(r['fn_rate'])} | {_fmt_pct(r['fpr'])} | {r['fn_groups']} | {r['fp_groups']} |"
            )
        add("")

    add("## 5. Errors by Text Characteristics & Raw Diagnostic Flags")
    add("")
    add("> **Diagnostic-only note:** `raw_*` columns (`raw_company_profile_missing`, `raw_has_company_logo`, etc.) were joined strictly by validation `job_id`s from `data/raw/fake_job_postings.csv` as boolean flags to understand the text-only ceiling — they are **NOT** features in the baseline models.")
    add("")
    for m_name, title in [
        ("logreg_balanced", "LogReg (balanced)"),
        ("linear_svc_balanced", "LinearSVC (balanced)"),
    ]:
        add(f"### {title} (`Flag = True` vs. `Flag = False`)")
        add("")
        add("| Diagnostic Flag | State | Legit (`0`) | Susp. (`1`) | FP | FN | FN Rate | FPR |")
        add("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for key, desc in DIAGNOSTIC_BOOL_COLS:
            rows = analysis["models"][m_name]["by_diagnostic_flags"].get(key, [])
            for r in rows:
                state = "True" if r["slice_value"] else "False"
                add(
                    f"| {desc} | `{state}` | {r['legit_n']:,} | {r['susp_n']} | "
                    f"{r['fp']} | **{r['fn']}** | {_fmt_pct(r['fn_rate'])} | {_fmt_pct(r['fpr'])} |"
                )
        add("")

    add("## 6. Duplicate Group Concentration (Row vs. Group Level)")
    add("")
    add(
        f"Validation fold `1` has **`{iso['validation_conflict_groups']}` mixed-label conflict groups**"
        + (", so none of its errors come from Phase 3 conflict groups." if iso["validation_conflict_groups"] == 0 else ".")
        + f" Its largest duplicate group has `{iso.get('validation_max_group_size', 0)}` rows, so both row counts and group counts are checked below."
    )
    add("")
    for m_name, title in [
        ("logreg_balanced", "LogReg (balanced)"),
        ("linear_svc_balanced", "LinearSVC (balanced)"),
    ]:
        gc = analysis["models"][m_name]["group_concentration"]
        add(f"### {title}")
        add(f"- Groups with ≥1 FN: **`{gc['total_groups_with_any_fn']}`** | Groups with ≥1 FP: **`{gc['total_groups_with_any_fp']}`**")
        add("")
        add("| Group Size Bucket | Rows (`n`) | Groups | Legit (`0`) | Susp. (`1`) | FP (Rows/Grps) | FN (Rows/Grps) | FN Rate | FPR |")
        add("| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |")
        for r in gc["size_bin_breakdown"]:
            add(
                f"| `{r['slice_value']}` | {r['n']:,} | {r['n_groups']:,} | {r['legit_n']:,} | {r['susp_n']} | "
                f"{r['fp']} / {r['fp_groups']} | {r['fn']} / {r['fn_groups']} | {_fmt_pct(r['fn_rate'])} | {_fmt_pct(r['fpr'])} |"
            )
        add("")

        if gc["top_fn_groups"]:
            top_fn_str = ", ".join(f"`{g['dup_group_id']}` (FN={g['fn']}/{g['dup_group_size']})" for g in gc["top_fn_groups"][:5])
            add(f"- Top FN groups: {top_fn_str}")
        if gc["top_fp_groups"]:
            top_fp_str = ", ".join(f"`{g['dup_group_id']}` (FP={g['fp']}/{g['dup_group_size']})" for g in gc["top_fp_groups"][:5])
            add(f"- Top FP groups: {top_fp_str}")
        add("")

    add("## 7. Vocabulary / OOV Rate by Outcome Bucket (`logreg_balanced` Train Vocab)")
    add("")
    add("| Bucket | Count | Mean OOV Rate | Median OOV Rate | p90 OOV Rate | Max OOV Rate |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for b in ("TN", "FP", "FN", "TP"):
        s = analysis["models"]["logreg_balanced"]["oov_by_bucket"][b]
        if s["count"] == 0:
            add(f"| `{b}` | 0 | — | — | — | — |")
        else:
            add(
                f"| `{b}` | {s['count']:,} | {s['mean']*100:.2f}% | {s['median']*100:.2f}% | "
                f"{s['p90']*100:.2f}% | {s['max']*100:.2f}% |"
            )
    add("")

    add("## 8. Aggregate Linear Feature Drivers (Train-Fitted Weights Only)")
    add("")
    add(f"*(Individual 1–2 word vocabulary features averaged across FN or FP rows; filtered against contact/URL/hash/numeric patterns and train IDF > `{MAX_EXPORT_IDF}` to suppress rare entity-like terms. **Not** raw message text or previews.)*")
    add("")
    for m_name, title in [
        ("logreg_balanced", "LogReg (balanced)"),
        ("linear_svc_balanced", "LinearSVC (balanced)"),
    ]:
        drivers = analysis["models"][m_name]["aggregate_error_drivers"]
        fn_neg = ", ".join(f"`{_safe_term(t['term'])}` ({t['docs_with_term']} docs)" for t in drivers["FN"]["top_negative_terms"][:8])
        fp_pos = ", ".join(f"`{_safe_term(t['term'])}` ({t['docs_with_term']} docs)" for t in drivers["FP"]["top_positive_terms"][:8])
        fn_sup = drivers["FN"].get("redacted_terms_count", 0) + drivers["FN"].get("suppressed_rare_terms_count", 0)
        fp_sup = drivers["FP"].get("redacted_terms_count", 0) + drivers["FP"].get("suppressed_rare_terms_count", 0)
        add(f"- **{title} — Top terms pulling `FN` rows toward `0` (legit):** {fn_neg or 'none'} *(suppressed: {fn_sup})*")
        add(f"- **{title} — Top terms pulling `FP` rows toward `1` (suspicious):** {fp_pos or 'none'} *(suppressed: {fp_sup})*")
    add("")

    add("## 9. Highest-Confidence Errors (IDs & Diagnostic Flags Only — Zero Text)")
    add("")
    for m_name, title in [
        ("logreg_balanced", "LogReg (balanced) — `predict_proba`"),
        ("linear_svc_balanced", "LinearSVC (balanced) — `decision_function`"),
    ]:
        cases = analysis["models"][m_name]["case_records"]
        add(f"### {title}: Top 10 Missed Suspicious (`FN`)")
        add("")
        add("| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Neg. Filtered Terms |")
        add("| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |")
        for c in cases["highest_confidence_fn"]:
            flags = f"{int(c['has_url'])}/{int(c['has_email'])}/{int(c['has_phone'])}"
            oov = "n/a" if c["tfidf_oov_rate"] is None else f"{c['tfidf_oov_rate']*100:.1f}%"
            no_prof = "n/a" if c["raw_company_profile_missing"] is None else ("Y" if c["raw_company_profile_missing"] else "N")
            logo = "n/a" if c["raw_has_company_logo"] is None else ("Y" if c["raw_has_company_logo"] else "N")
            neg_terms = ", ".join(f"`{_safe_term(t['term'])}`" for t in c["attribution"]["top_negative_terms"][:3])
            add(f"| `{c['job_id']}` | `{c['dup_group_id']}` ({c['dup_group_size']}) | {c['score']:.4f} | {c['raw_word_count']} | {oov} | {no_prof} | {logo} | {flags} | {neg_terms} |")
        add("")

        add(f"### {title}: Top 10 False Alarms (`FP`)")
        add("")
        add("| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Pos. Filtered Terms |")
        add("| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |")
        for c in cases["highest_confidence_fp"]:
            flags = f"{int(c['has_url'])}/{int(c['has_email'])}/{int(c['has_phone'])}"
            oov = "n/a" if c["tfidf_oov_rate"] is None else f"{c['tfidf_oov_rate']*100:.1f}%"
            no_prof = "n/a" if c["raw_company_profile_missing"] is None else ("Y" if c["raw_company_profile_missing"] else "N")
            logo = "n/a" if c["raw_has_company_logo"] is None else ("Y" if c["raw_has_company_logo"] else "N")
            pos_terms = ", ".join(f"`{_safe_term(t['term'])}`" for t in c["attribution"]["top_positive_terms"][:3])
            add(f"| `{c['job_id']}` | `{c['dup_group_id']}` ({c['dup_group_size']}) | {c['score']:.4f} | {c['raw_word_count']} | {oov} | {no_prof} | {logo} | {flags} | {pos_terms} |")
        add("")

    add("## 10. Artifacts Generated")
    add("")
    add("- `src/evaluation/error_analysis.py` — Read-only validation-only error analysis script")
    add("- `tests/test_error_analysis.py` — Unit tests for isolation, metric reproduction, slicing, and privacy")
    add("- `reports/phase6_1_error_analysis.json` — Structured metrics/slices/attributions (zero message text)")
    add("- `reports/phase6_1_validation_error_slices.csv` — Row-level validation IDs, scores, buckets, numeric flags (zero message text)")
    add("- `reports/figures/11_phase6_1_error_score_distributions.png` — Separate probability vs. margin distributions")
    add("- `reports/figures/12_phase6_1_errors_by_length_and_cues.png` — Error rates by length and diagnostic flags")
    add("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_error_analysis(
    normalized_path: Path = NORMALIZED_DATA_PATH,
    splits_path: Path = SPLIT_ASSIGNMENTS_PATH,
    raw_path: Path | None = RAW_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    baseline_metrics_path: Path = BASELINE_METRICS_JSON_PATH,
    write_outputs: bool = True,
    json_path: Path = ERROR_ANALYSIS_JSON_PATH,
    md_path: Path = ERROR_ANALYSIS_MD_PATH,
    csv_path: Path = ERROR_SLICES_CSV_PATH,
    chart_scores_path: Path = CHART_SCORES_PATH,
    chart_slices_path: Path = CHART_SLICES_PATH,
) -> dict:
    """Execute Phase 6.1 validation-only error analysis end-to-end."""
    if not baseline_metrics_path.exists():
        raise FileNotFoundError(f"Phase 5.2 metrics JSON missing: {baseline_metrics_path}")
    baseline_json = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    stored_by_name = {entry["model_name"]: entry for entry in baseline_json["models"]}

    val_data, val_raw_diag, isolation_meta = load_validation_only_with_diagnostics(
        normalized_path=normalized_path,
        splits_path=splits_path,
        raw_path=raw_path,
    )

    X_val = val_data[TEXT_COL].fillna("").astype(str).to_numpy()
    y_val = val_data[TARGET_COL].astype(int).to_numpy()

    # Load, validate, and strictly reproduce ALL SIX Phase 5.2 baselines BEFORE reporting.
    pipelines: dict[str, Pipeline] = {}
    reproduction_table: list[dict] = []
    all_mismatches: list[str] = []
    preds_map: dict[str, np.ndarray] = {}
    scores_map: dict[str, np.ndarray] = {}
    buckets_map: dict[str, np.ndarray] = {}
    score_types: dict[str, str] = {}

    for model_name, display_name in MODEL_SPECS:
        stored_entry = stored_by_name[model_name]
        pipe, _ = load_verified_baseline_pipeline(
            model_name=model_name,
            models_dir=models_dir,
            expected_vocab_size=int(stored_entry["vocab_size"]),
        )
        y_pred = np.asarray(pipe.predict(X_val), dtype=int)
        y_score, score_type = get_continuous_scores(pipe, X_val)
        reproduced = evaluate_predictions(y_val, y_pred, y_score)

        mismatches = verify_reproduced_metrics(model_name, reproduced, score_type, stored_entry)
        all_mismatches.extend(mismatches)

        pipelines[model_name] = pipe
        preds_map[model_name] = y_pred
        scores_map[model_name] = y_score
        buckets_map[model_name] = assign_error_buckets(y_val, y_pred)
        score_types[model_name] = score_type

        reproduction_table.append(
            {
                "model_name": model_name,
                "display_name": display_name,
                "score_type": score_type,
                "n_samples": reproduced["n_samples"],
                "tn": reproduced["tn"],
                "fp": reproduced["fp"],
                "fn": reproduced["fn"],
                "tp": reproduced["tp"],
                "precision_1": reproduced["class_1"]["precision"],
                "recall_1": reproduced["class_1"]["recall"],
                "f1_1": reproduced["class_1"]["f1"],
                "fn_rate": reproduced["fn_rate"],
                "fpr": reproduced["fpr"],
                "roc_auc": reproduced["roc_auc"],
                "pr_auc": reproduced["pr_auc"],
                "exact_match": len(mismatches) == 0,
            }
        )

    if all_mismatches:
        joined = "\n  - ".join(all_mismatches)
        raise RuntimeError(
            "Phase 5.2 validation metric reproduction FAILED — aborting report generation:\n  - "
            + joined
        )

    # Build metadata-only DataFrame (NO message_text or normalized_text columns!).
    ref_tfidf = pipelines["logreg_balanced"].named_steps["tfidf"]
    char_df = compute_text_characteristics(val_data, tfidf_vectorizer=ref_tfidf)

    eval_df = val_data[
        [
            "job_id",
            GROUP_COL,
            "fold",
            "split",
            TARGET_COL,
            "dup_group_size",
            "is_near_dup_group",
            "group_has_label_conflict",
            "group_match_reason",
            "max_jaccard_in_group",
        ]
    ].copy()
    eval_df["group_size_bin"] = eval_df["dup_group_size"].astype(int).map(lambda v: _bin_label(v, GROUP_SIZE_BINS))
    eval_df = pd.concat([eval_df, char_df], axis=1)
    if isolation_meta["raw_diagnostics_available"]:
        eval_df = eval_df.merge(val_raw_diag, on="job_id", how="left")

    for model_name, _ in MODEL_SPECS:
        eval_df[f"pred_{model_name}"] = preds_map[model_name]
        eval_df[f"score_{model_name}"] = scores_map[model_name]
        eval_df[f"bucket_{model_name}"] = buckets_map[model_name]

    norm_texts = val_data[TEXT_COL].fillna("").astype(str)

    # Build structured analysis dictionary (ZERO raw or shortened message text!).
    models_analysis: dict[str, dict] = {}
    for model_name in PRIMARY_MODELS:
        bucket_col = f"bucket_{model_name}"
        score_col = f"score_{model_name}"
        pipe = pipelines[model_name]

        diag_slices: dict[str, list[dict]] = {}
        for col, _ in DIAGNOSTIC_BOOL_COLS:
            if col in eval_df.columns:
                diag_slices[col] = slice_error_summary(eval_df, col, bucket_col, ordered_values=[True, False])

        fn_texts = norm_texts[eval_df[bucket_col] == "FN"].tolist()
        fp_texts = norm_texts[eval_df[bucket_col] == "FP"].tolist()

        models_analysis[model_name] = {
            "score_type": score_types[model_name],
            "default_threshold": DEFAULT_THRESHOLDS[score_types[model_name]],
            "score_by_bucket": score_summary_by_bucket(eval_df[score_col].to_numpy(), eval_df[bucket_col].to_numpy()),
            "oov_by_bucket": score_summary_by_bucket(eval_df["tfidf_oov_rate"].to_numpy(), eval_df[bucket_col].to_numpy()),
            "by_length_raw_words": slice_error_summary(
                eval_df,
                "length_bin_raw_words",
                bucket_col,
                ordered_values=[b[0] for b in RAW_WORD_BINS],
            ),
            "by_diagnostic_flags": diag_slices,
            "group_concentration": compute_group_concentration(eval_df, bucket_col),
            "aggregate_error_drivers": {
                "FN": compute_aggregate_error_term_drivers(pipe, fn_texts, top_k=12),
                "FP": compute_aggregate_error_term_drivers(pipe, fp_texts, top_k=12),
            },
            "case_records": compute_case_records(
                eval_df=eval_df,
                norm_texts=norm_texts,
                pipe=pipe,
                model_name=model_name,
                score_type=score_types[model_name],
                top_k=10,
            ),
        }

    # Include compact bucket counts for all 6 models.
    all_model_summaries = {}
    for model_name, _ in MODEL_SPECS:
        bc = f"bucket_{model_name}"
        all_model_summaries[model_name] = {
            "score_type": score_types[model_name],
            "score_by_bucket": score_summary_by_bucket(eval_df[f"score_{model_name}"].to_numpy(), eval_df[bc].to_numpy()),
        }

    analysis = {
        "phase": "6.1",
        "scope": "validation_only_error_analysis",
        "test_fold_0_locked": True,
        "test_fold_0_excluded_from_retained_data_and_models": True,
        "test_fold_0_isolation_definition": (
            "Analysis and modeling isolation only: chunked CSV loading transiently "
            "parses non-validation rows (including test fold 0) into per-chunk pandas "
            "buffers solely to filter by job_id and count discarded rows, then discards "
            "them immediately. Test fold 0 rows never enter the retained analysis "
            "DataFrame, model inputs, predictions, diagnostics, or exported reports."
        ),
        "privacy_no_message_previews": True,
        "privacy_max_export_idf": MAX_EXPORT_IDF,
        "models_reproduced_exactly": True,
        "thresholds_modified": False,
        "models_modified_or_retrained": False,
        "isolation_meta": isolation_meta,
        "reproduction_table": reproduction_table,
        "cross_model_overlap": compute_cross_model_overlap(eval_df),
        "all_models_score_summaries": all_model_summaries,
        "models": models_analysis,
    }

    if write_outputs:
        # Double-check forbidden text columns are absent from CSV output.
        forbidden = {"message_text", "normalized_text", "title", "company_profile", "description", "requirements", "benefits", "salary_range"}
        leak_cols = forbidden.intersection(set(eval_df.columns))
        if leak_cols:
            raise AssertionError(f"Forbidden text columns detected in CSV export: {sorted(leak_cols)}")

        csv_path.parent.mkdir(parents=True, exist_ok=True)
        eval_df.to_csv(csv_path, index=False)

        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

        write_markdown_report(analysis, output_path=md_path)
        save_score_distribution_chart(eval_df, output_path=chart_scores_path)
        save_slice_error_chart(analysis, output_path=chart_slices_path)

    return analysis


def main() -> None:
    try:
        analysis = run_error_analysis(write_outputs=True)
        iso = analysis["isolation_meta"]
        print("=== Phase 6.1: Validation-Only Baseline Error Analysis ===")
        print(
            f"Validation loaded: {iso['validation_rows_loaded']:,} rows "
            f"({iso['validation_groups_loaded']:,} groups, {iso['validation_suspicious_count']} susp.) | "
            f"Test fold 0 discarded: {iso['test_fold_0_rows_discarded_during_chunk_filter']:,} rows "
            f"(in analysis df: {iso['test_fold_0_rows_in_analysis_df']})"
        )
        print("\n--- Six-Model Exact Validation Reproduction ---")
        for m in analysis["reproduction_table"]:
            print(
                f"  [{m['model_name']:20s}] {m['score_type']:17s} | "
                f"TN={m['tn']:4d} FP={m['fp']:2d} FN={m['fn']:3d} TP={m['tp']:2d} | "
                f"Prec={m['precision_1']:.3f} Rec={m['recall_1']:.3f} F1={m['f1_1']:.3f} | "
                f"PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f} | MATCH={m['exact_match']}"
            )
        print(f"\nSaved JSON report : {ERROR_ANALYSIS_JSON_PATH}")
        print(f"Saved MD report   : {ERROR_ANALYSIS_MD_PATH}")
        print(f"Saved slices CSV  : {ERROR_SLICES_CSV_PATH}")
        print(f"Saved charts      : {CHART_SCORES_PATH.name}, {CHART_SLICES_PATH.name}")
        print("ZERO raw or shortened message previews written. Test fold 0 transiently discarded during chunk filtering and excluded from retained data, models, diagnostics, and reports.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

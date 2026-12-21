"""
Phase 1: Dataset Preparation Script
-----------------------------------
Reads the untouched raw EMSCAD dataset (data/raw/fake_job_postings.csv),
validates its schema and labels, checks missing values and duplicates,
preserves provenance metadata, and saves a clean CSV to:
    data/processed/recruitment_messages.csv

Note: This script does NOT perform train-test splitting, text preprocessing
(like stemming or stopword removal), TF-IDF vectorization, or model training.
Those belong to later phases.
"""

from pathlib import Path
import re
import sys

import pandas as pd


# Define project paths relative to this script so it works from any folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages.csv"

# Text fields from EMSCAD that describe the job offer itself.
TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
REQUIRED_COLUMNS = ["job_id", *TEXT_COLUMNS, "fraudulent"]


def normalize_for_dedup(text: str) -> str:
    """
    Create a temporary lowercase, single-spaced version of text ONLY for
    detecting duplicate or whitespace-variant messages.
    The original readable text is kept intact in `message_text`.
    """
    return re.sub(r"\s+", " ", text.lower()).strip()


def combine_text_fields(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """
    Combine multiple text columns into one message string per row.
    Missing values (NaN) are replaced with empty strings before joining
    so a missing section never turns the whole message into NaN.
    """
    cleaned_parts = [df[col].fillna("").astype(str).str.strip() for col in columns]

    def join_non_empty(parts: tuple[str, ...]) -> str:
        return "\n\n".join(part for part in parts if part)

    return pd.Series(
        [join_non_empty(row) for row in zip(*cleaned_parts)],
        index=df.index,
        dtype="string",
    )


def prepare_emscad(raw_path: Path, output_path: Path) -> pd.DataFrame:
    """Load, audit, clean, deduplicate, and save the EMSCAD dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at:\n  {raw_path}\n\n"
            "Please place the original 'fake_job_postings.csv' file inside "
            "'data/raw/' without modifying it, then re-run this script.\n"
            "Official Kaggle page:\n"
            "  https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction"
        )

    print(f"Loading raw dataset from: {raw_path}")
    df_raw = pd.read_csv(raw_path)

    print("\n--- 1. Raw Dataset Overview ---")
    print(f"Rows: {df_raw.shape[0]:,}, Columns: {df_raw.shape[1]}")
    print(f"Column names: {list(df_raw.columns)}")

    # Verify that every expected column is present.
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in raw CSV: {missing_cols}")

    print("\n--- 2. Missing Values in Selected Text & Target Columns ---")
    for col in [*TEXT_COLUMNS, "fraudulent"]:
        null_count = int(df_raw[col].isna().sum())
        null_pct = (null_count / len(df_raw)) * 100
        print(f"  {col:18s}: {null_count:6,} missing ({null_pct:5.2f}%)")

    # Validate target labels (must be strictly 0 or 1).
    valid_labels = df_raw["fraudulent"].isin([0, 1])
    invalid_label_count = int((~valid_labels).sum())
    print(f"\nRows with missing/invalid 'fraudulent' label: {invalid_label_count:,}")
    df_work = df_raw.loc[valid_labels, REQUIRED_COLUMNS].copy()
    df_work["label"] = df_work["fraudulent"].astype(int)

    # Combine text fields into a single column while keeping original wording.
    df_work["message_text"] = combine_text_fields(df_work, TEXT_COLUMNS)

    # Drop rows where all text fields combined are empty.
    empty_text_mask = df_work["message_text"].str.strip() == ""
    empty_text_count = int(empty_text_mask.sum())
    print(f"Rows with completely empty combined text: {empty_text_count:,}")
    df_work = df_work.loc[~empty_text_mask].copy()

    # Create provenance metadata columns so real data is clearly labeled.
    df_work["category"] = "job_offer"
    df_work["source_type"] = "real_public"
    df_work["source_name"] = "EMSCAD_fake_job_postings"

    # Detect exact raw-text duplicates and normalized (case/space) duplicates.
    print("\n--- 3. Duplicate & Label-Conflict Audit ---")
    raw_exact_dupes = int(df_work.duplicated(subset=["message_text"]).sum())
    print(f"Exact duplicate `message_text` rows: {raw_exact_dupes:,}")

    df_work["_norm_text"] = df_work["message_text"].map(normalize_for_dedup)
    norm_dupes = int(df_work.duplicated(subset=["_norm_text"]).sum())
    print(f"Normalized (case/whitespace) duplicate rows: {norm_dupes:,}")

    # Check whether any identical normalized message has conflicting labels (0 AND 1).
    label_nunique = df_work.groupby("_norm_text")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    conflict_rows = int(conflict_mask.sum())
    conflict_groups = int(df_work.loc[conflict_mask, "_norm_text"].nunique())
    print(
        f"Conflicting-label duplicate groups: {conflict_groups:,} "
        f"({conflict_rows:,} rows)"
    )

    if conflict_rows > 0:
        print("  -> Dropping all conflicting-label rows to avoid contradictory training data.")
        df_work = df_work.loc[~conflict_mask].copy()

    # Keep the first occurrence of each unique normalized message.
    before_dedup = len(df_work)
    df_work = df_work.drop_duplicates(subset=["_norm_text"], keep="first").copy()
    removed_dupes = before_dedup - len(df_work)
    print(f"Duplicate rows removed: {removed_dupes:,}")

    # Select final clean columns (drop temporary helper columns).
    final_columns = [
        "job_id",
        "message_text",
        "label",
        "category",
        "source_type",
        "source_name",
    ]
    df_processed = df_work[final_columns].reset_index(drop=True)

    # Report final dataset summary and class balance.
    print("\n--- 4. Final Processed Dataset Summary ---")
    print(f"Total unique rows saved: {len(df_processed):,}")
    print(f"Total rows removed from raw: {len(df_raw) - len(df_processed):,}")

    label_counts = df_processed["label"].value_counts().sort_index()
    for label_val, count in label_counts.items():
        name = "Legitimate-looking" if label_val == 0 else "Suspicious"
        pct = (count / len(df_processed)) * 100
        print(f"  label={label_val} ({name:18s}): {count:6,} ({pct:5.2f}%)")

    # Ensure output directory exists and save without modifying raw data.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(output_path, index=False)
    print(f"\nSaved processed dataset to: {output_path}")
    print("Note: The raw file in data/raw/ was NOT modified.")

    return df_processed


def main() -> None:
    try:
        prepare_emscad(RAW_DATA_PATH, PROCESSED_DATA_PATH)
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

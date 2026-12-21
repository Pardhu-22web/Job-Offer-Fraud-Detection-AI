"""
Phase 2: Exploratory Data Analysis (EDA)
----------------------------------------
Performs a reproducible, read-only exploratory analysis of the EMSCAD dataset
and saves publication-ready figures to `reports/figures/`.

What this script does:
1. Dataset overview (raw 18-column file vs. Phase 1 deduplicated 15,872 rows).
2. Class distribution (counts and percentages, accounting for severe imbalance).
3. Missing values overall and broken down separately by class (0 vs 1).
4. Text length distributions (character & word counts for individual text fields
   plus combined `message_text`).
5. Top words (unigrams) and phrases (bigrams) compared by *percentage of
   postings in each class* (document frequency), so the 4.5% minority class is
   fairly compared against the 95.5% majority class.
6. Saves 6 clear charts to `reports/figures/` and a summary text report to
   `reports/eda_summary.txt`.

Important notes:
- This script NEVER modifies `data/raw/` or `data/processed/`.
- It does NOT perform model training or save any vectorizer/preprocessing model.
- Individual words are exploratory signals ONLY, never definitive proof of fraud.
"""

from pathlib import Path
import sys
import warnings

import matplotlib

# Use a non-interactive backend so charts save cleanly in scripts/terminals.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer


# Reproducible paths relative to this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SUMMARY_PATH = PROJECT_ROOT / "reports" / "eda_summary.txt"

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
OPTIONAL_META_COLUMNS = [
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]

# Consistent colorblind-friendly palette across all figures.
COLOR_LEGIT = "#2E86AB"       # Calm blue for legitimate-looking (label = 0)
COLOR_SUSPICIOUS = "#D1495B"  # Clear crimson for suspicious (label = 1)
COLOR_OVERALL = "#6C757D"     # Neutral slate for overall totals
CLASS_LABELS = {0: "Legitimate-looking (0)", 1: "Suspicious (1)"}

# Visual style setup.
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["savefig.dpi"] = 140
plt.rcParams["axes.titleweight"] = "bold"


def word_count(series: pd.Series) -> pd.Series:
    """Count whitespace-separated tokens per row; missing values count as 0."""
    return series.fillna("").astype(str).str.split().str.len()


def char_count(series: pd.Series) -> pd.Series:
    """Count characters per row; missing values count as 0."""
    return series.fillna("").astype(str).str.len()


def save_fig(fig: plt.Figure, filename: str) -> Path:
    """Save figure to reports/figures/ and close it to free memory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load raw EMSCAD and Phase 1 processed CSVs (read-only).
    Also returns `df_dedup_full`: the raw 18-column rows filtered strictly to
    the deduplicated `job_id`s from Phase 1 so per-field EDA is not skewed
    by reposted duplicates.
    """
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PROCESSED_DATA_PATH}. "
            "Run `python src/data/prepare_data.py` first."
        )

    df_raw = pd.read_csv(RAW_DATA_PATH)
    df_proc = pd.read_csv(PROCESSED_DATA_PATH)

    # Verify job_id uniqueness before joining metadata for EDA.
    if not df_raw["job_id"].is_unique or not df_proc["job_id"].is_unique:
        raise ValueError("Expected unique `job_id` values in both datasets.")

    df_dedup_full = df_raw[df_raw["job_id"].isin(df_proc["job_id"])].copy()
    df_dedup_full = df_dedup_full.merge(
        df_proc[["job_id", "message_text", "label"]],
        on="job_id",
        how="inner",
    )
    return df_raw, df_proc, df_dedup_full


def plot_class_distribution(df_raw: pd.DataFrame, df_dedup: pd.DataFrame) -> Path:
    """Figure 1: Side-by-side class balance for raw vs. deduplicated datasets."""
    raw_counts = df_raw["fraudulent"].value_counts().sort_index()
    dedup_counts = df_dedup["label"].value_counts().sort_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    datasets = [
        ("Raw EMSCAD (n = {:,})".format(len(df_raw)), raw_counts),
        ("Deduplicated Subset (n = {:,})".format(len(df_dedup)), dedup_counts),
    ]

    for ax, (title, counts) in zip(axes, datasets):
        total = counts.sum()
        labels = [CLASS_LABELS[0], CLASS_LABELS[1]]
        values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
        bars = ax.bar(labels, values, color=[COLOR_LEGIT, COLOR_SUSPICIOUS], width=0.55)
        ax.set_title(title, pad=10)
        ax.set_ylabel("Number of postings")
        ax.set_ylim(0, total * 1.24)
        ax.grid(axis="x", visible=False)

        for bar, val in zip(bars, values):
            pct = (val / total) * 100
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + total * 0.02,
                f"{val:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    fig.suptitle(
        "EMSCAD Class Distribution: Severe Class Imbalance",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.04,
        "Note: Deduplication removes 153 duplicate suspicious postings (866 -> 713) "
        "and 1,855 duplicate legitimate postings (17,014 -> 15,159).",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    return save_fig(fig, "01_class_distribution.png")


def compute_missing_table(df: pd.DataFrame, columns: list[str], label_col: str) -> pd.DataFrame:
    """Compute missing count and % overall and separately for each class."""
    legit_df = df[df[label_col] == 0]
    susp_df = df[df[label_col] == 1]

    rows = []
    for col in columns:
        overall_n = int(df[col].isna().sum())
        legit_n = int(legit_df[col].isna().sum())
        susp_n = int(susp_df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "overall_missing": overall_n,
                "overall_pct": (overall_n / len(df)) * 100,
                "legit_missing": legit_n,
                "legit_pct": (legit_n / len(legit_df)) * 100,
                "suspicious_missing": susp_n,
                "suspicious_pct": (susp_n / len(susp_df)) * 100,
                "diff_pct_pts": ((susp_n / len(susp_df)) - (legit_n / len(legit_df))) * 100,
            }
        )
    return pd.DataFrame(rows).sort_values("suspicious_pct", ascending=True).reset_index(drop=True)


def plot_missing_values(missing_df: pd.DataFrame) -> Path:
    """Figure 2: Horizontal grouped bar chart of missingness by class."""
    y = np.arange(len(missing_df))
    height = 0.26

    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.barh(y - height, missing_df["legit_pct"], height, label=CLASS_LABELS[0], color=COLOR_LEGIT)
    ax.barh(y, missing_df["overall_pct"], height, label="Overall", color=COLOR_OVERALL)
    ax.barh(
        y + height,
        missing_df["suspicious_pct"],
        height,
        label=CLASS_LABELS[1],
        color=COLOR_SUSPICIOUS,
    )

    ax.set_yticks(y)
    ax.set_yticklabels(missing_df["column"])
    ax.set_xlabel("Percentage of postings with missing value (%)")
    ax.set_title("Missing Values by Class (Deduplicated EMSCAD, n = 15,872)", pad=12)
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)

    # Annotate suspicious vs. legitimate % for easy reading.
    for i, row in missing_df.iterrows():
        ax.text(row["suspicious_pct"] + 0.8, i + height, f"{row['suspicious_pct']:.1f}%", va="center", fontsize=8, color=COLOR_SUSPICIOUS, fontweight="bold")
        ax.text(row["legit_pct"] + 0.8, i - height, f"{row['legit_pct']:.1f}%", va="center", fontsize=8, color=COLOR_LEGIT)

    fig.text(
        0.5,
        -0.02,
        "Insight: `company_profile` (+48.7 pp) and `required_experience` (+10.8 pp) are far more often missing in suspicious postings,\n"
        "whereas `salary_range` is actually missing more often in legitimate postings (83.5% vs. 72.9%).",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    return save_fig(fig, "02_missing_values_by_class.png")


def compute_length_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Compute word and character length summary statistics per field and class."""
    rows = []
    for col in columns:
        wc = word_count(df[col])
        cc = char_count(df[col])
        for label_val in [0, 1]:
            mask = df["label"] == label_val
            wc_sub = wc[mask]
            cc_sub = cc[mask]
            rows.append(
                {
                    "field": col,
                    "class": "Legitimate (0)" if label_val == 0 else "Suspicious (1)",
                    "mean_words": wc_sub.mean(),
                    "median_words": wc_sub.median(),
                    "p95_words": wc_sub.quantile(0.95),
                    "max_words": int(wc_sub.max()),
                    "mean_chars": cc_sub.mean(),
                    "median_chars": cc_sub.median(),
                }
            )
    return pd.DataFrame(rows)


def plot_text_lengths(df: pd.DataFrame, columns: list[str]) -> Path:
    """Figure 3: Distribution of word counts (log1p scale) by field and class."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()

    for ax, col in zip(axes, columns):
        wc = word_count(df[col])
        legit_wc = wc[df["label"] == 0]
        susp_wc = wc[df["label"] == 1]

        # Plot clipped at 99th percentile so extreme outliers don't crush the view.
        upper = max(10, float(np.quantile(wc, 0.99)))
        bins = np.linspace(0, upper, 30)

        # `stat="density"` normalizes each class area to 1 so imbalanced classes compare fairly.
        ax.hist(
            legit_wc.clip(upper=upper),
            bins=bins,
            density=True,
            alpha=0.55,
            color=COLOR_LEGIT,
            label=f"Legit (med={legit_wc.median():.0f}w)",
        )
        ax.hist(
            susp_wc.clip(upper=upper),
            bins=bins,
            density=True,
            alpha=0.55,
            color=COLOR_SUSPICIOUS,
            label=f"Susp. (med={susp_wc.median():.0f}w)",
        )
        ax.axvline(legit_wc.median(), color=COLOR_LEGIT, linestyle="--", linewidth=1.4)
        ax.axvline(susp_wc.median(), color=COLOR_SUSPICIOUS, linestyle="--", linewidth=1.4)
        ax.set_title(f"{col} (word count)", fontsize=11)
        ax.set_xlabel("Words (clipped at 99th pct)")
        ax.set_ylabel("Density (normalized per class)")
        ax.legend(fontsize=8, frameon=True)

    fig.suptitle(
        "Word Count Distributions by Text Field & Class (Normalized Density)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Each class is normalized to density so the 4.5% suspicious class is visually comparable to the 95.5% legitimate class. "
        "Dashed lines show medians (including missing fields as 0 words).",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    return save_fig(fig, "03_text_length_distributions.png")


def compute_term_prevalence(
    texts: pd.Series,
    labels: pd.Series,
    ngram_range: tuple[int, int],
    min_df: int = 10,
    max_features: int = 5000,
) -> pd.DataFrame:
    """
    Compute *document prevalence* (% of postings containing each term at least once)
    separately for legitimate-looking vs. suspicious postings.

    Why document prevalence instead of raw counts?
    - Legitimate postings outnumber suspicious ones ~21:1.
    - Raw counts would hide minority-class patterns completely.
    - Using binary=True + class % asks: "Out of 100 suspicious ads, how many
      contain this word/phrase?" vs. "Out of 100 legitimate ads?"
    """
    vectorizer = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=ngram_range,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
        min_df=min_df,
        max_features=max_features,
        binary=True,
    )
    X_bin = vectorizer.fit_transform(texts.fillna("").astype(str))
    terms = np.array(vectorizer.get_feature_names_out())

    legit_mask = (labels == 0).to_numpy()
    susp_mask = (labels == 1).to_numpy()

    legit_doc_count = np.asarray(X_bin[legit_mask].sum(axis=0)).ravel()
    susp_doc_count = np.asarray(X_bin[susp_mask].sum(axis=0)).ravel()

    legit_pct = (legit_doc_count / legit_mask.sum()) * 100
    susp_pct = (susp_doc_count / susp_mask.sum()) * 100

    df_terms = pd.DataFrame(
        {
            "term": terms,
            "legit_docs": legit_doc_count.astype(int),
            "legit_pct": legit_pct,
            "susp_docs": susp_doc_count.astype(int),
            "susp_pct": susp_pct,
            "diff_pct_pts": susp_pct - legit_pct,
        }
    )
    return df_terms


def plot_top_terms_side_by_side(
    df_terms: pd.DataFrame,
    title: str,
    filename: str,
    top_n: int = 15,
) -> Path:
    """Side-by-side horizontal bar charts of top N terms by class prevalence (%)."""
    top_legit = df_terms.sort_values("legit_pct", ascending=False).head(top_n).iloc[::-1]
    top_susp = df_terms.sort_values("susp_pct", ascending=False).head(top_n).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))

    axes[0].barh(top_legit["term"], top_legit["legit_pct"], color=COLOR_LEGIT)
    axes[0].set_title(f"Top {top_n} in Legitimate-looking Postings", pad=8)
    axes[0].set_xlabel("% of legitimate postings containing term")
    axes[0].grid(axis="y", visible=False)
    for i, val in enumerate(top_legit["legit_pct"]):
        axes[0].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[0].set_xlim(0, max(top_legit["legit_pct"].max(), 1) * 1.15)

    axes[1].barh(top_susp["term"], top_susp["susp_pct"], color=COLOR_SUSPICIOUS)
    axes[1].set_title(f"Top {top_n} in Suspicious Postings", pad=8)
    axes[1].set_xlabel("% of suspicious postings containing term")
    axes[1].grid(axis="y", visible=False)
    for i, val in enumerate(top_susp["susp_pct"]):
        axes[1].text(val + 0.5, i, f"{val:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(top_susp["susp_pct"].max(), 1) * 1.15)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    fig.text(
        0.5,
        -0.02,
        "Caution: Many high-frequency words overlap across both classes (e.g., 'experience', 'work', 'team').\n"
        "Individual words are exploratory associations ONLY — never definitive proof of fraud.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    return save_fig(fig, filename)


def plot_term_prevalence_diff(df_unigrams: pd.DataFrame, df_bigrams: pd.DataFrame, top_n: int = 12) -> Path:
    """
    Figure 6: Diverging bar charts showing terms with the largest difference in
    prevalence (% suspicious minus % legitimate).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))

    for ax, df_terms, subtitle in [
        (axes[0], df_unigrams, "Single Words (Unigrams)"),
        (axes[1], df_bigrams, "Two-Word Phrases (Bigrams)"),
    ]:
        # Filter to terms appearing in at least 20 docs overall to avoid noisy rare spikes.
        filtered = df_terms[(df_terms["legit_docs"] + df_terms["susp_docs"]) >= 25]
        more_susp = filtered.sort_values("diff_pct_pts", ascending=False).head(top_n)
        more_legit = filtered.sort_values("diff_pct_pts", ascending=True).head(top_n)
        combined = pd.concat([more_legit, more_susp]).sort_values("diff_pct_pts", ascending=True)

        colors = [COLOR_SUSPICIOUS if v > 0 else COLOR_LEGIT for v in combined["diff_pct_pts"]]
        ax.barh(combined["term"], combined["diff_pct_pts"], color=colors)
        ax.axvline(0, color="#333333", linewidth=1.0)
        ax.set_title(f"{subtitle}: Prevalence Difference", pad=8)
        ax.set_xlabel("% in Suspicious minus % in Legitimate (percentage points)")
        ax.grid(axis="y", visible=False)

    fig.suptitle(
        "Terms Most Over-Represented in Suspicious (Red) vs. Legitimate (Blue) Postings",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Exploratory only (computed on deduplicated EMSCAD, minimum 25 total postings). "
        "Note: Over-representation reflects EMSCAD's specific corpus, NOT universal rules for fraud.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout()
    return save_fig(fig, "06_term_prevalence_difference.png")


def run_eda() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    lines: list[str] = []

    def log(text: str = "") -> None:
        print(text)
        lines.append(text)

    df_raw, df_proc, df_dedup = load_datasets()

    # 1. Dataset Overview
    log("=" * 72)
    log("PHASE 2: EXPLORATORY DATA ANALYSIS (EMSCAD)")
    log("=" * 72)
    log("\n--- 1. Dataset Overview ---")
    log(f"Raw dataset path        : {RAW_DATA_PATH}")
    log(f"Raw shape               : {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
    log(f"Processed dataset path  : {PROCESSED_DATA_PATH}")
    log(f"Processed shape         : {df_proc.shape[0]:,} rows x {df_proc.shape[1]} columns")
    log(f"Deduplicated full join  : {df_dedup.shape[0]:,} rows (matched on unique job_id)")
    log("\nRaw column data types:")
    for col, dtype in df_raw.dtypes.items():
        log(f"  {col:22s}: {dtype}")

    # 2. Class Distribution
    log("\n--- 2. Class Distribution ---")
    for name, series in [
        ("Raw EMSCAD", df_raw["fraudulent"]),
        ("Deduplicated EMSCAD", df_dedup["label"]),
    ]:
        counts = series.value_counts().sort_index()
        total = len(series)
        c0, c1 = int(counts.get(0, 0)), int(counts.get(1, 0))
        ratio = c0 / c1 if c1 else float("inf")
        log(f"\n{name} (n = {total:,}):")
        log(f"  0 (Legitimate-looking): {c0:6,} ({c0 / total * 100:5.2f}%)")
        log(f"  1 (Suspicious)        : {c1:6,} ({c1 / total * 100:5.2f}%)")
        log(f"  Imbalance ratio       : {ratio:.2f} legitimate per 1 suspicious posting")
    log(
        "  -> Dummy majority baseline on deduplicated data would get "
        f"{(df_dedup['label'] == 0).mean() * 100:.2f}% accuracy but 0.00% recall on scams."
    )

    # 3. Missing Values (Overall & By Class)
    audit_cols = [*TEXT_COLUMNS, *OPTIONAL_META_COLUMNS]
    missing_raw = compute_missing_table(df_raw, audit_cols, "fraudulent")
    missing_dedup = compute_missing_table(df_dedup, audit_cols, "label")

    log("\n--- 3. Missing Values (Deduplicated EMSCAD, n = 15,872) ---")
    log(
        f"{'Column':22s} {'Overall %':>10s} {'Legit %':>10s} "
        f"{'Susp. %':>10s} {'Diff (S-L)':>12s}"
    )
    for _, row in missing_dedup.sort_values("diff_pct_pts", ascending=False).iterrows():
        log(
            f"{row['column']:22s} {row['overall_pct']:9.2f}% {row['legit_pct']:9.2f}% "
            f"{row['suspicious_pct']:9.2f}% {row['diff_pct_pts']:+11.2f} pp"
        )

    log("\n  Note: Key raw-dataset missing % for comparison:")
    for col in TEXT_COLUMNS:
        r = missing_raw[missing_raw["column"] == col].iloc[0]
        log(
            f"    {col:18s}: overall={r['overall_pct']:5.2f}% | "
            f"legit={r['legit_pct']:5.2f}% | susp={r['suspicious_pct']:5.2f}%"
        )

    # 4. Text Length Distributions
    length_cols = [*TEXT_COLUMNS, "message_text"]
    length_stats = compute_length_stats(df_dedup, length_cols)
    log("\n--- 4. Text Length Distributions (Word Counts, Deduplicated) ---")
    log(
        f"{'Field':18s} {'Class':16s} {'Mean':>8s} {'Median':>8s} "
        f"{'P95':>8s} {'Max':>8s}"
    )
    for _, row in length_stats.iterrows():
        log(
            f"{row['field']:18s} {row['class']:16s} {row['mean_words']:8.1f} "
            f"{row['median_words']:8.1f} {row['p95_words']:8.1f} {row['max_words']:8,d}"
        )

    # 5. Top Words & Phrases (Document Prevalence %)
    log("\n--- 5. Top Words & Phrases (% of Postings Containing Term) ---")
    df_unigrams = compute_term_prevalence(
        df_dedup["message_text"], df_dedup["label"], ngram_range=(1, 1), min_df=15
    )
    df_bigrams = compute_term_prevalence(
        df_dedup["message_text"], df_dedup["label"], ngram_range=(2, 2), min_df=15
    )

    log("\nTop 12 Unigrams — Legitimate-looking:")
    for _, r in df_unigrams.sort_values("legit_pct", ascending=False).head(12).iterrows():
        log(f"  {r['term']:20s}: legit={r['legit_pct']:5.1f}% | susp={r['susp_pct']:5.1f}%")

    log("\nTop 12 Unigrams — Suspicious:")
    for _, r in df_unigrams.sort_values("susp_pct", ascending=False).head(12).iterrows():
        log(f"  {r['term']:20s}: susp={r['susp_pct']:5.1f}% | legit={r['legit_pct']:5.1f}%")

    log("\nTop 12 Unigrams Most Over-Represented in Suspicious (diff = S - L, min 25 docs):")
    uni_filt = df_unigrams[(df_unigrams["legit_docs"] + df_unigrams["susp_docs"]) >= 25]
    for _, r in uni_filt.sort_values("diff_pct_pts", ascending=False).head(12).iterrows():
        log(
            f"  {r['term']:20s}: {r['diff_pct_pts']:+5.1f} pp "
            f"(susp={r['susp_pct']:4.1f}% [{r['susp_docs']:3d}], legit={r['legit_pct']:4.1f}% [{r['legit_docs']:5d}])"
        )

    log("\nTop 12 Bigrams — Legitimate-looking:")
    for _, r in df_bigrams.sort_values("legit_pct", ascending=False).head(12).iterrows():
        log(f"  {r['term']:26s}: legit={r['legit_pct']:5.1f}% | susp={r['susp_pct']:5.1f}%")

    log("\nTop 12 Bigrams — Suspicious:")
    for _, r in df_bigrams.sort_values("susp_pct", ascending=False).head(12).iterrows():
        log(f"  {r['term']:26s}: susp={r['susp_pct']:5.1f}% | legit={r['legit_pct']:5.1f}%")

    log("\nTop 12 Bigrams Most Over-Represented in Suspicious (diff = S - L, min 25 docs):")
    bi_filt = df_bigrams[(df_bigrams["legit_docs"] + df_bigrams["susp_docs"]) >= 25]
    for _, r in bi_filt.sort_values("diff_pct_pts", ascending=False).head(12).iterrows():
        log(
            f"  {r['term']:26s}: {r['diff_pct_pts']:+5.1f} pp "
            f"(susp={r['susp_pct']:4.1f}% [{r['susp_docs']:3d}], legit={r['legit_pct']:4.1f}% [{r['legit_docs']:5d}])"
        )

    # 6. Check raw data quality notes (HTML entities / URL placeholders)
    html_entity_rate = df_dedup["message_text"].str.contains(r"&amp;|&nbsp;|&lt;|&gt;", regex=True)
    url_token_rate = df_dedup["message_text"].str.contains(r"#URL_|#EMAIL_|#PHONE_", regex=True)
    log("\n--- 6. Text Artifacts Observed (Useful for Phase 3 Planning) ---")
    log(
        f"  Contains HTML entities (&amp;, etc.) : {int(html_entity_rate.sum()):,} "
        f"({html_entity_rate.mean() * 100:.2f}%)"
    )
    log(
        f"  Contains anonymized placeholders     : {int(url_token_rate.sum()):,} "
        f"({url_token_rate.mean() * 100:.2f}%)  [e.g., #URL_, #EMAIL_, #PHONE_]"
    )
    for token in ["#URL_", "#EMAIL_", "#PHONE_"]:
        present = df_dedup["message_text"].str.contains(token, regex=False)
        l_pct = present[df_dedup["label"] == 0].mean() * 100
        s_pct = present[df_dedup["label"] == 1].mean() * 100
        log(f"    {token:10s}: legit={l_pct:5.1f}% | susp={s_pct:5.1f}%")

    # Generate and save charts
    saved_charts = [
        plot_class_distribution(df_raw, df_dedup),
        plot_missing_values(missing_dedup),
        plot_text_lengths(df_dedup, length_cols),
        plot_top_terms_side_by_side(
            df_unigrams,
            "Top 15 Single Words (Unigrams) by Class Prevalence",
            "04_top_unigrams_by_class.png",
        ),
        plot_top_terms_side_by_side(
            df_bigrams,
            "Top 15 Two-Word Phrases (Bigrams) by Class Prevalence",
            "05_top_bigrams_by_class.png",
        ),
        plot_term_prevalence_diff(df_unigrams, df_bigrams),
    ]

    log("\n--- 7. Saved Charts ---")
    for path in saved_charts:
        log(f"  {path}")

    # Save exact reproducible text report.
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    log(f"\nSaved EDA summary report to: {SUMMARY_PATH}")
    log("Note: Raw and processed CSV files were NOT modified.")


def main() -> None:
    try:
        run_eda()
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

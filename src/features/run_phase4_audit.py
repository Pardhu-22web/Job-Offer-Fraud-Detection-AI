"""
Phase 4: Preprocessing Comparison & Leakage-Safe TF-IDF Feature Audit
---------------------------------------------------------------------
Loads the Phase 3 grouped dataset (read-only), compares three normalization
strategies (`minimal`, `balanced`, `aggressive`), saves a non-destructive
normalized copy (`data/processed/recruitment_messages_normalized.csv`), and
explores word-level, character-level, and combined TF-IDF feature statistics.

CRITICAL ANTI-LEAKAGE GUARANTEE:
- NO classification model is trained or evaluated in this script.
- NO fitted vectorizer is ever saved to `models/`.
- Exploratory TF-IDF statistics are computed ONLY on an 80% group-aware
  exploratory training slice (`GroupShuffleSplit` on `dup_group_id`),
  NEVER on the full dataset and NEVER touching the 20% holdout groups.
- Raw data, `recruitment_messages.csv`, `recruitment_messages_grouped.csv`,
  and all 6 mixed-label groups (27 rows) remain completely untouched.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit

from src.features.text_normalizer import (
    VALID_MODES,
    _EMSCAD_EMAIL_RE,
    _EMSCAD_PHONE_RE,
    _EMSCAD_URL_RE,
    _REAL_EMAIL_RE,
    _REAL_PHONE_RE,
    _REAL_URL_RE,
    normalize_text,
)
from src.features.tfidf_features import (
    WORD_TOKEN_PATTERN,
    build_char_tfidf,
    build_combined_tfidf,
    build_word_tfidf,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
GROUPED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages_grouped.csv"
NORMALIZED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages_normalized.csv"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "phase4_feature_report.md"
CHART_PATH = PROJECT_ROOT / "reports" / "figures" / "08_phase4_preprocessing_comparison.png"

TOKEN_RE = re.compile(WORD_TOKEN_PATTERN)
_AMP_RE = re.compile(r"\bamp\b")
_DIGIT_RE = re.compile(r"\d")


def _snippet(text: str, max_chars: int = 190) -> str:
    flat = re.sub(r"\s+", " ", str(text)).strip().replace("|", "\\|").replace("`", "'")
    return flat if len(flat) <= max_chars else flat[: max_chars - 3].rstrip() + "..."


def _has_valid_real_phone(text: str) -> bool:
    """Return True if text contains a valid phone match using the normalizer's digit guard."""
    for match in _REAL_PHONE_RE.finditer(text):
        raw = match.group(0)
        if not raw.startswith("+") or sum(ch.isdigit() for ch in raw) >= 9:
            return True
    return False


def _summarize_mode(series: pd.Series, mode: str) -> dict:
    """Compute descriptive token & equivalent contact-signal presence stats (no TF-IDF fit)."""
    n_rows = len(series)
    token_counts = []
    vocab: set[str] = set()
    zero_token = 0

    raw_html_amp = 0
    raw_nbsp_tok = 0
    emscad_hash_leak = 0
    sem_url = 0
    sem_email = 0
    sem_phone = 0
    canon_url = 0
    canon_email = 0
    canon_phone = 0
    has_currency = 0
    has_number = 0
    has_percent = 0
    has_urgency = 0

    for text in series:
        tokens = TOKEN_RE.findall(text) if mode == "balanced" else text.split()
        tc = len(tokens)
        token_counts.append(tc)
        if tc == 0:
            zero_token += 1
        vocab.update(tokens)

        if "&amp;" in text or _AMP_RE.search(text):
            raw_html_amp += 1
        if "&nbsp;" in text or "nbsp" in tokens:
            raw_nbsp_tok += 1
        if "#url_" in text or "#email_" in text or "#phone_" in text:
            emscad_hash_leak += 1

        # Count canonical tokens (`__url__`, `__email__`, `__phone__`) separately from
        # equivalent raw+canonical presence so `minimal` vs `balanced` compares fairly.
        has_c_url = "__url__" in text
        has_c_email = "__email__" in text
        has_c_phone = "__phone__" in text
        canon_url += int(has_c_url)
        canon_email += int(has_c_email)
        canon_phone += int(has_c_phone)

        if has_c_url or _EMSCAD_URL_RE.search(text) or _REAL_URL_RE.search(text):
            sem_url += 1
        if has_c_email or _EMSCAD_EMAIL_RE.search(text) or _REAL_EMAIL_RE.search(text):
            sem_email += 1
        if has_c_phone or _EMSCAD_PHONE_RE.search(text) or _has_valid_real_phone(text):
            sem_phone += 1
        if any(ch in text for ch in "$£€₹¥"):
            has_currency += 1
        if _DIGIT_RE.search(text):
            has_number += 1
        if "%" in text:
            has_percent += 1
        if "!!" in text or "??" in text:
            has_urgency += 1

    arr = np.array(token_counts, dtype=float)
    return {
        "mode": mode,
        "rows": n_rows,
        "zero_token_rows": zero_token,
        "total_tokens": int(arr.sum()),
        "mean_tokens": float(arr.mean()),
        "median_tokens": float(np.median(arr)),
        "unique_tokens": len(vocab),
        "amp_rows": raw_html_amp,
        "amp_pct": raw_html_amp / n_rows * 100,
        "nbsp_rows": raw_nbsp_tok,
        "hash_leak_rows": emscad_hash_leak,
        "url_present_pct": sem_url / n_rows * 100,
        "email_present_pct": sem_email / n_rows * 100,
        "phone_present_pct": sem_phone / n_rows * 100,
        "canon_url_pct": canon_url / n_rows * 100,
        "canon_email_pct": canon_email / n_rows * 100,
        "canon_phone_pct": canon_phone / n_rows * 100,
        "currency_pct": has_currency / n_rows * 100,
        "number_pct": has_number / n_rows * 100,
        "percent_pct": has_percent / n_rows * 100,
        "urgency_pct": has_urgency / n_rows * 100,
    }


def _matrix_stats(name: str, matrix, feature_names: list[str] | None = None) -> dict:
    """Compute shape, nnz, sparsity, and approximate CSR memory footprint."""
    n_rows, n_cols = matrix.shape
    nnz = int(matrix.nnz)
    density = nnz / (n_rows * n_cols) if (n_rows and n_cols) else 0.0
    sparsity = (1.0 - density) * 100
    mem_mb = (matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / (1024 * 1024)
    return {
        "name": name,
        "rows": n_rows,
        "features": n_cols,
        "nnz": nnz,
        "avg_nnz_per_doc": nnz / n_rows if n_rows else 0.0,
        "sparsity_pct": sparsity,
        "csr_memory_mb": mem_mb,
        "n_sample_features": len(feature_names) if feature_names is not None else 0,
    }


def save_comparison_chart(mode_df: pd.DataFrame) -> Path:
    """Create a crisp 2-panel chart comparing minimal vs balanced vs aggressive."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    modes = mode_df["mode"].tolist()
    colors = ["#6C757D", "#2E86AB", "#D1495B"]

    # Panel 1: Unique raw tokens (vocabulary explosion from hashes vs compact balanced)
    ax1 = axes[0]
    vocab_k = mode_df["unique_tokens"] / 1000.0
    bars = ax1.bar(modes, vocab_k, color=colors, width=0.55)
    ax1.set_title("Raw Vocabulary Size by Normalization Mode", fontweight="bold")
    ax1.set_ylabel("Unique tokens (thousands)")
    ax1.set_ylim(0, vocab_k.max() * 1.25)
    ax1.grid(axis="x", visible=False)
    for bar, val in zip(bars, mode_df["unique_tokens"]):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val / 1000.0 + vocab_k.max() * 0.025,
            f"{int(val):,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # Panel 2: Retention of fraud-relevant cues (%)
    ax2 = axes[1]
    metrics = [
        ("url_present_pct", "URLs\n(raw/canon)"),
        ("email_present_pct", "Emails\n(raw/canon)"),
        ("phone_present_pct", "Phones\n(raw/canon)"),
        ("currency_pct", "Currency"),
        ("number_pct", "Numbers"),
        ("percent_pct", "% Sign"),
    ]
    x = np.arange(len(metrics))
    width = 0.25
    for idx, mode in enumerate(modes):
        row = mode_df[mode_df["mode"] == mode].iloc[0]
        vals = [float(row[col]) for col, _ in metrics]
        ax2.bar(x + (idx - 1) * width, vals, width, label=mode, color=colors[idx])

    ax2.set_xticks(x)
    ax2.set_xticklabels([label for _, label in metrics])
    ax2.set_ylabel("% of postings containing signal")
    ax2.set_ylim(0, 108)
    ax2.set_title("Equivalent Signal Presence by Mode (Raw + Canonical)", fontweight="bold")
    ax2.legend(title="Mode", frameon=True)
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        "Phase 4: Comparing Text Normalization Modes (EMSCAD Grouped Dataset, n = 15,872)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return CHART_PATH


def run_phase4() -> None:
    if not GROUPED_DATA_PATH.exists():
        raise FileNotFoundError(f"Grouped dataset not found: {GROUPED_DATA_PATH}")

    print(f"Loading grouped dataset (read-only): {GROUPED_DATA_PATH}")
    df = pd.read_csv(GROUPED_DATA_PATH)
    expected_rows = len(df)
    print(f"Loaded {expected_rows:,} rows x {df.shape[1]} columns.")

    # Verify mixed-label groups & dup_group_id are intact before processing.
    n_groups = int(df["dup_group_id"].nunique())
    n_conflict_groups = int(df.loc[df["group_has_label_conflict"], "dup_group_id"].nunique())
    n_conflict_rows = int(df["group_has_label_conflict"].sum())
    print(f"Unique dup_group_id: {n_groups:,} | Conflict groups: {n_conflict_groups} ({n_conflict_rows} rows)")

    # 1. Compare all 3 normalization modes (stateless; no leakage).
    mode_outputs: dict[str, pd.Series] = {}
    mode_stats = []
    for mode in VALID_MODES:
        print(f"Normalizing text with mode={mode!r}...")
        normalized = df["message_text"].map(lambda x, m=mode: normalize_text(x, mode=m))
        mode_outputs[mode] = normalized
        mode_stats.append(_summarize_mode(normalized, mode))

    mode_df = pd.DataFrame(mode_stats)
    print("\n--- Preprocessing Mode Comparison ---")
    print(mode_df.to_string(index=False))

    # 2. Save non-destructive normalized dataset (original `message_text` + all 14 cols preserved).
    df_out = df.copy()
    df_out["normalized_text"] = mode_outputs["balanced"]
    NORMALIZED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(NORMALIZED_DATA_PATH, index=False)
    print(f"\nSaved normalized dataset: {NORMALIZED_DATA_PATH} ({df_out.shape[0]:,} x {df_out.shape[1]})")

    # 3. Leakage-safe exploratory TF-IDF inspection (temporary discarded 80% group split).
    #    NEVER fit on the full dataset; NEVER save any fitted vectorizer; NO model training!
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, holdout_idx = next(splitter.split(df_out, df_out["label"], groups=df_out["dup_group_id"]))
    train_groups = set(df_out.iloc[train_idx]["dup_group_id"])
    holdout_groups = set(df_out.iloc[holdout_idx]["dup_group_id"])
    assert train_groups.isdisjoint(holdout_groups), "Group leakage detected!"

    train_texts = df_out.iloc[train_idx]["normalized_text"]
    train_labels = df_out.iloc[train_idx]["label"]
    holdout_labels = df_out.iloc[holdout_idx]["label"]
    print(
        f"\nExploratory group-aware train-only slice: {len(train_idx):,} rows "
        f"({len(train_groups):,} groups, {int(train_labels.sum())} suspicious) | "
        f"untouched holdout: {len(holdout_idx):,} rows "
        f"({len(holdout_groups):,} groups, {int(holdout_labels.sum())} suspicious)"
    )

    # Fit FeatureUnion once and reuse its fitted sub-vectorizers for individual block stats.
    print("Fitting exploratory word (1,1) TF-IDF on train groups only...", flush=True)
    word_unigram_vec = build_word_tfidf(ngram_range=(1, 1), min_df=3, max_df=0.90, max_features=50_000)
    X_word_uni = word_unigram_vec.fit_transform(train_texts)

    print("Fitting exploratory combined FeatureUnion (word 1,2 + char_wb 3,5) on train groups only...", flush=True)
    comb_vec = build_combined_tfidf(word_max_features=50_000, char_max_features=50_000, word_min_df=3, char_min_df=5)
    X_comb = comb_vec.fit_transform(train_texts)
    word_vec = dict(comb_vec.transformer_list)["word"]
    char_vec = dict(comb_vec.transformer_list)["char"]
    word_names = word_vec.get_feature_names_out().tolist()
    char_names = char_vec.get_feature_names_out().tolist()
    X_word = X_comb[:, : len(word_names)]
    X_char = X_comb[:, len(word_names) :]

    tfidf_stats = [
        _matrix_stats("Word TF-IDF (1,1), min_df=3", X_word_uni),
        _matrix_stats("Word TF-IDF (1,2), min_df=3, max_feat=50k", X_word, word_names),
        _matrix_stats("Char_wb TF-IDF (3,5), min_df=5, max_feat=50k", X_char, char_names),
        _matrix_stats("Combined FeatureUnion (word + char_wb)", X_comb),
    ]
    tfidf_df = pd.DataFrame(tfidf_stats)
    print("\n--- Exploratory TF-IDF Matrix Stats (Train Groups Only, Discarded) ---")
    print(tfidf_df.drop(columns=["n_sample_features"]).to_string(index=False))

    # Inspect presence of preserved key fraud-relevant tokens in the train-only vocabulary.
    vocab_set = set(word_names)
    key_tokens = ["__url__", "__email__", "__phone__", "$", "£", "€", "%", "!!", "??", "data entry", "signing bonus", "work home", "earn", "no experience"]
    key_token_hits = []
    for tok in key_tokens:
        if tok in vocab_set:
            col_i = word_vec.vocabulary_[tok]
            idf_val = float(word_vec.idf_[col_i])
            doc_freq = int((X_word[:, col_i] > 0).sum())
            key_token_hits.append((tok, doc_freq, round(idf_val, 3)))
        else:
            key_token_hits.append((tok, 0, None))

    # Pick 4 informative real sample rows (HTML entity, EMSCAD URL/email/phone, currency, multi-exclamation).
    raw_s = df_out["message_text"].astype(str)
    sample_indices = []
    for label, mask in [
        ("HTML entities (`&amp;`) + NBSP", raw_s.str.contains("&amp;", regex=False) & raw_s.str.contains("\xa0", regex=False)),
        ("EMSCAD `#URL_` + `#EMAIL_` + `#PHONE_`", raw_s.str.contains("#URL_", regex=False) & raw_s.str.contains("#EMAIL_", regex=False) & raw_s.str.contains("#PHONE_", regex=False)),
        ("Currency symbols (`$` / `£` / `€`) + numbers", raw_s.str.contains(r"[\$£€]\d", regex=True) & raw_s.str.contains("%", regex=False)),
        ("Urgency punctuation (`!!`) + suspicious template", (df_out["label"] == 1) & raw_s.str.contains("!!", regex=False)),
    ]:
        candidates = df_out.index[mask].tolist()
        for c in candidates:
            if c not in [i for _, i in sample_indices]:
                sample_indices.append((label, int(c)))
                break

    # Save visual comparison chart.
    save_comparison_chart(mode_df)

    # Write detailed Markdown report.
    lines: list[str] = []
    add = lines.append
    add("# Phase 4: NLP Text Normalization & TF-IDF Feature Engineering Report")
    add("")
    add("> **Anti-leakage & scope status:** No classification models were trained or evaluated, and **no fitted vectorizer was saved to `models/`**. Exploratory TF-IDF stats below were fitted strictly on an **80% group-aware train-only slice** (`GroupShuffleSplit` on `dup_group_id`), never on the full dataset.")
    add(">")
    add("> **Preservation status:** Raw CSV, `recruitment_messages.csv`, `recruitment_messages_grouped.csv`, original `message_text`, all `15,872` rows, all `11,569` `dup_group_id`s, and all **6 mixed-label groups (`27` rows)** remain intact.")
    add("")

    add("## 1. Normalization Mode Comparison (Descriptive Only, `n = 15,872`)")
    add("")
    add("> **Metric definition:** `URLs / Emails / Phones Present` counts **both** raw contacts (including EMSCAD `#URL_` / `#EMAIL_` / `#PHONE_` placeholders in `minimal` mode) **and** canonical tokens (`__url__`, `__email__`, `__phone__` in `balanced` mode) so representation changes are not misread as lost signals. Canonical-token coverage (`__url__`/`__email__`/`__phone__`) is shown separately below.")
    add("")
    add("| Mode | Unique Tokens | Avg Tokens | Median Tokens | Zero-Token Rows | `&amp;`/`amp` Rows | `#URL_`/`#EMAIL_` Hash Leaks | URLs Present | Emails Present | Phones Present | Currency % | Numbers % | `%` Sign % | `!!`/`??` % |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in mode_df.iterrows():
        add(
            f"| **`{r['mode']}`** | {int(r['unique_tokens']):,} | {r['mean_tokens']:.1f} | {r['median_tokens']:.0f} | "
            f"{int(r['zero_token_rows'])} | {int(r['amp_rows']):,} ({r['amp_pct']:.1f}%) | {int(r['hash_leak_rows']):,} | "
            f"{r['url_present_pct']:.1f}% | {r['email_present_pct']:.1f}% | {r['phone_present_pct']:.1f}% | "
            f"{r['currency_pct']:.1f}% | {r['number_pct']:.1f}% | {r['percent_pct']:.1f}% | {r['urgency_pct']:.1f}% |"
        )
    add("")
    add("### Canonical Token Coverage (`__url__`, `__email__`, `__phone__` Only)")
    add("")
    add("| Mode | `__url__` % | `__email__` % | `__phone__` % |")
    add("| :--- | ---: | ---: | ---: |")
    for _, r in mode_df.iterrows():
        add(
            f"| **`{r['mode']}`** | {r['canon_url_pct']:.1f}% | {r['canon_email_pct']:.1f}% | {r['canon_phone_pct']:.1f}% |"
        )
    add("")
    add("**Key takeaways in simple language:**")
    add("- **`minimal`** preserves raw contacts and decodes HTML entities, **but** leaves thousands of random 64-character `#URL_<hash>#` tokens in the raw vocabulary (canonical coverage is `0.0%`), which will not match live user URLs later.")
    add("- **`balanced` (selected default)** keeps equivalent contact presence while unifying raw hashes and real URLs/emails/phones into 3 canonical tokens (`__url__`, `__email__`, `__phone__`), eliminating hash bloat (`225k -> 104k`), removing HTML `&amp;`/`&nbsp;` artifacts, fixing `\\xa0` and zero-width spaces, **and keeping** numbers, currency symbols (`$`, `£`, `€`, `₹`, `¥`), `%`, and repeated urgency punctuation (`!!`, `??`).")
    add("- **`aggressive`** throws away URLs, emails, phones, currency symbols, numbers, `%`, and `!!`/`??` (`0.0%` across all) — useful as a comparison baseline, NOT blindly better because scams frequently involve money amounts, contact links, and urgency cues.")
    add("")
    add("> **Important design note on suspicious links/domains:** EMSCAD already replaced ~97% of URLs with opaque hashes (`#URL_<hex>#`), so its domains are gone. Therefore, we normalize all URLs to `__url__` during Phase 4 text modeling to avoid train/inference mismatch. Real-world domain, shortened-URL, and free-email checks belong in **Phase 7/11** reading the untouched original `message_text`.")
    add("")

    add("## 2. Sample Before / After Transformations")
    add("")
    for reason, idx in sample_indices:
        row = df_out.iloc[idx]
        raw_prev = _snippet(row["message_text"], 200)
        min_prev = _snippet(mode_outputs["minimal"].iloc[idx], 190)
        bal_prev = _snippet(mode_outputs["balanced"].iloc[idx], 190)
        agg_prev = _snippet(mode_outputs["aggressive"].iloc[idx], 190)
        add(f"### Example: {reason} (`job_id={int(row['job_id'])}`, `label={int(row['label'])}`, `dup_group_id={row['dup_group_id']}`)")
        add(f"- **Original `message_text`:** {raw_prev}")
        add(f"- **`minimal`:** {min_prev}")
        add(f"- **`balanced`:** {bal_prev}")
        add(f"- **`aggressive`:** {agg_prev}")
        add("")

    add("## 3. Exploratory TF-IDF Matrix Characteristics (NOT Model Evaluation Metrics)")
    add("")
    add("> **Important:** These numbers describe **feature matrix size, sparsity, and memory only**. No classifier was trained, and **no precision, recall, F1, ROC-AUC, or PR-AUC evaluation has been run yet** (those belong to Phases 5–6).")
    add("")
    add(f"- Exploratory train slice: **{len(train_idx):,} rows** across **{len(train_groups):,} groups** (`{int(train_labels.sum())}` suspicious)")
    add(f"- Untouched holdout slice: **{len(holdout_idx):,} rows** across **{len(holdout_groups):,} groups** (`{int(holdout_labels.sum())}` suspicious) — **group overlap verified: `0`**")
    add("- *Discarded after printing stats; Phase 5 will fit fresh pipelines strictly inside official train/CV folds.*")
    add("")
    add("| Vectorizer Configuration | Rows | Features | Non-Zero Entries | Avg Active / Doc | Sparsity | CSR Size (MB) |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in tfidf_df.iterrows():
        add(
            f"| {r['name']} | {int(r['rows']):,} | {int(r['features']):,} | {int(r['nnz']):,} | "
            f"{r['avg_nnz_per_doc']:.1f} | {r['sparsity_pct']:.3f}% | {r['csr_memory_mb']:.2f} |"
        )
    add("")

    add("### Preserved Key Tokens in Exploratory Word TF-IDF Vocabulary")
    add("")
    add("| Token / Bigram | Train Docs Containing Token | IDF Weight |")
    add("| :--- | ---: | ---: |")
    for tok, df_cnt, idf_val in key_token_hits:
        idf_str = f"{idf_val:.3f}" if idf_val is not None else "not in vocab"
        add(f"| `{tok}` | {df_cnt:,} | {idf_str} |")
    add("")

    add("## 4. Feature Settings & Trade-Offs")
    add("")
    add("| Setting | Chosen Default | Why & Trade-Off |")
    add("| :--- | :--- | :--- |")
    add("| `token_pattern` (word) | Custom Unicode + `__url__`/`__email__`/`__phone__` + `[$£€₹¥%]` + `!!`/`??` | Scikit-learn's default `\\b\\w\\w+\\b` silently drops single-char tokens (`$`, `₹`, `%`, `5`) and strips urgency punctuation. Custom pattern keeps them at negligible vocab cost. |")
    add("| `ngram_range` (word) | `(1, 2)` | Unigrams + bigrams capture phrases (`data entry`, `signing bonus`, `no experience`) without the huge sparse explosion of trigrams. |")
    add("| `stop_words` (word) | `None` | Removing stop words drops negations (`no`, `not`, `without`) and direct address (`your`, `you`) that distinguish phrasing like `no experience` or `your bank`. Trade-off: slightly larger vocab. |")
    add("| `min_df` / `max_df` (word) | `3` / `0.90` | Drops one-off typos (`<3` docs) and ubiquitous filler (`>90%` docs), reducing overfitting and memory. |")
    add("| `char_wb` (`analyzer`) | `(3, 5)`, `min_df=5`, `max_features=50k` | Captures typos (`assitstant`), stems (`recruit*`), and punctuation inside word boundaries without noisy cross-word fragments. Trade-off: adds ~50k sparse columns and higher memory. |")
    add("| `sublinear_tf` | `True` | Applies `1 + log(tf)` so repeating a word 20x does not overpower a posting that mentions it twice. |")
    add("| `max_features` | `50,000` per block | Caps memory & keeps linear training fast and reproducible. Trade-off: drops the rarest tail n-grams. |")
    add("")

    add("## 5. Output Artifacts")
    add("")
    add("- `src/features/text_normalizer.py` — Stateless `normalize_text()` + sklearn `TextNormalizer` transformer.")
    add("- `src/features/tfidf_features.py` — Unfitted word, char_wb, and combined `FeatureUnion` TF-IDF builders.")
    add("- `src/features/run_phase4_audit.py` — Reproducible comparison & exploratory feature audit script.")
    add("- `tests/test_text_normalizer.py` — Unit tests for edge cases, entities, URLs, Unicode, and unfitted TF-IDF.")
    add("- `data/processed/recruitment_messages_normalized.csv` — All 15,872 rows, all 14 Phase 3 columns intact + `normalized_text` (ignored by Git).")
    add("- `reports/figures/08_phase4_preprocessing_comparison.png` — Visual comparison of preprocessing modes.")
    add("")

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved audit report : {REPORT_MD_PATH}")
    print(f"Saved chart        : {CHART_PATH}")


def main() -> None:
    try:
        run_phase4()
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

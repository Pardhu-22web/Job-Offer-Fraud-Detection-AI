"""
Phase 3: Data Preparation & Near-Duplicate Audit
------------------------------------------------
Performs a thorough, read-only audit of exact duplicates, near-duplicates,
lightly edited scam templates, and conflicting labels in EMSCAD WITHOUT
modifying `data/raw/fake_job_postings.csv` or
`data/processed/recruitment_messages.csv`.

What this script does:
1. Reconciles exact deduplication step-by-step: 17,880 raw rows -> 15,872 rows.
   - Exact raw `message_text` duplicates
   - Case/whitespace-normalized duplicates
   - Exact conflicting-label groups (logged in full)
   - Verifies 100% job_id match with `data/processed/recruitment_messages.csv`
2. Audits exact duplicate `description` fields (catches copy-pasted bodies
   with swapped titles/locations).
3. Audits near-duplicates across the 15,872 processed rows using deterministic
   5-word shingle Jaccard similarity (pure Python, NO TF-IDF, NO ML training).
   - Evaluates threshold sensitivity across 0.50, 0.60, 0.70, 0.80, 0.90.
   - Checks conflicting labels (`0` AND `1`) inside near-duplicate groups.
   - Identifies lightly edited suspicious templates and representative examples.
4. Builds connected-component duplicate groups (`dup_group_id`) via Union-Find
   WITHOUT deleting any near-duplicate rows.
5. Saves:
   - `data/processed/recruitment_messages_grouped.csv` (all 15,872 rows + group IDs)
   - `reports/duplicate_groups_summary.csv` (compact multi-member cluster table)
   - `reports/duplicate_audit_report.md` (human-readable audit findings)
   - `reports/figures/07_near_duplicate_audit.png` (visual summary chart)

Important:
- Normalization (`html.unescape`, lowercase, word tokens) is used ONLY to
  compute similarity fingerprints for auditing — `message_text` stays intact.
- Do NOT confuse this audit with Phase 4 text preprocessing or TF-IDF.
"""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import html
from pathlib import Path
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Reproducible paths relative to this script (src/data/audit_duplicates.py).
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_job_postings.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages.csv"
GROUPED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages_grouped.csv"
SUMMARY_CSV_PATH = PROJECT_ROOT / "reports" / "duplicate_groups_summary.csv"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "duplicate_audit_report.md"
AUDIT_CHART_PATH = PROJECT_ROOT / "reports" / "figures" / "07_near_duplicate_audit.png"

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
REQUIRED_COLUMNS = ["job_id", *TEXT_COLUMNS, "fraudulent"]

# Near-duplicate detection parameters (transparent and documented).
SHINGLE_SIZE = 5
INDEX_MAX_DF = 400            # Skip ultra-common boilerplate shingles for candidate lookup only
MIN_CANDIDATE_SHARED = 4      # Minimum shared non-boilerplate shingles to check exact Jaccard
MIN_PAIR_JACCARD_AUDIT = 0.50 # Lowest threshold included in sensitivity audit
PRIMARY_JACCARD_THRESHOLD = 0.60
MIN_DESC_WORDS_EXACT = 20     # Ignore tiny/empty descriptions for exact-description matching
MAX_SEQ_MATCHER_WORDS = 1200  # Safety guard so SequenceMatcher stays fast on rare huge ads

THRESHOLDS = [0.50, 0.60, 0.70, 0.80, 0.90]


# --- Helpers ---

class UnionFind:
    """Disjoint Set Union for grouping connected duplicate/near-duplicate rows."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def normalize_whitespace_lower(text: str) -> str:
    """Exact same normalization rule used by src/data/prepare_data.py."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def combine_text_fields(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Exact same field-combination rule used by src/data/prepare_data.py."""
    cleaned_parts = [df[col].fillna("").astype(str).str.strip() for col in columns]
    return pd.Series(
        ["\n\n".join(part for part in row if part) for row in zip(*cleaned_parts)],
        index=df.index,
        dtype="string",
    )


def tokenize_for_fingerprint(text: str) -> list[str]:
    """
    Lightweight, audit-only tokenization used strictly to measure text overlap.
    Decodes HTML entities (&amp; -> &) so identical ads with different escaping
    still match. Leaves the stored `message_text` column untouched.
    """
    unescaped = html.unescape(str(text)).lower()
    return re.findall(r"[a-z0-9]+", unescaped)


def make_shingles(tokens: list[str], k: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    """Return unique k-word consecutive phrases (shingles) from a token list."""
    if len(tokens) < k:
        if not tokens:
            return set()
        return {tuple(tokens)}
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def snippet(text: str, max_chars: int = 180) -> str:
    """Return a clean single-line preview snippet for Markdown tables/examples."""
    flat = re.sub(r"\s+", " ", html.unescape(str(text))).strip()
    flat = flat.replace("|", "\\|").replace("`", "'")
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 3].rstrip() + "..."


def sequence_similarity(tokens_a: list[str], tokens_b: list[str]) -> float | None:
    """Compute word-order edit similarity ratio for human-readable spot checks."""
    if len(tokens_a) > MAX_SEQ_MATCHER_WORDS or len(tokens_b) > MAX_SEQ_MATCHER_WORDS:
        return None
    return SequenceMatcher(None, tokens_a, tokens_b, autojunk=False).ratio()


# --- Part 1: Exact Deduplication Reconciliation ---

def reconcile_exact_dedup(df_raw: pd.DataFrame, df_proc: pd.DataFrame) -> dict:
    """Replay Phase 1 exact deduplication logic to produce exact audit counts."""
    raw_total = len(df_raw)
    raw_counts = df_raw["fraudulent"].value_counts().sort_index().to_dict()

    valid_mask = df_raw["fraudulent"].isin([0, 1])
    invalid_labels = int((~valid_mask).sum())

    work = df_raw.loc[valid_mask, REQUIRED_COLUMNS].copy()
    work["label"] = work["fraudulent"].astype(int)
    work["message_text"] = combine_text_fields(work, TEXT_COLUMNS)

    empty_mask = work["message_text"].str.strip() == ""
    empty_rows = int(empty_mask.sum())
    work = work.loc[~empty_mask].copy()

    exact_raw_dupes = int(work.duplicated(subset=["message_text"]).sum())
    exact_raw_dupes_by_class = (
        work.loc[work.duplicated(subset=["message_text"]), "label"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    work["_norm_text"] = work["message_text"].map(normalize_whitespace_lower)
    exact_norm_dupes = int(work.duplicated(subset=["_norm_text"]).sum())
    case_ws_only_extra_dupes = exact_norm_dupes - exact_raw_dupes

    # Conflicting-label exact duplicates
    label_nunique = work.groupby("_norm_text")["label"].transform("nunique")
    conflict_mask = label_nunique > 1
    conflict_df = work.loc[conflict_mask].copy()

    conflict_groups = []
    if not conflict_df.empty:
        for _, grp in conflict_df.groupby("_norm_text"):
            conflict_groups.append(
                {
                    "n_rows": len(grp),
                    "job_ids": sorted(grp["job_id"].astype(int).tolist()),
                    "labels": grp.sort_values("job_id")["label"].astype(int).tolist(),
                    "titles": grp.sort_values("job_id")["title"].fillna("(missing)").astype(str).tolist(),
                    "preview": snippet(grp.iloc[0]["message_text"], 160),
                }
            )
    conflict_rows_removed = len(conflict_df)
    work_no_conflict = work.loc[~conflict_mask].copy()

    # Exact normalized duplicates dropped via keep="first"
    dup_keep_first_mask = work_no_conflict.duplicated(subset=["_norm_text"], keep="first")
    dropped_dupes = work_no_conflict.loc[dup_keep_first_mask].copy()
    dropped_by_class = dropped_dupes["label"].value_counts().sort_index().to_dict()

    kept = work_no_conflict.loc[~dup_keep_first_mask].copy()
    kept_by_class = kept["label"].value_counts().sort_index().to_dict()

    # Verify 100% identity with saved processed CSV
    ids_match = set(kept["job_id"].astype(int)) == set(df_proc["job_id"].astype(int))
    if not ids_match:
        raise ValueError(
            "Reconciled job_id set does NOT match data/processed/recruitment_messages.csv!"
        )

    return {
        "raw_total": raw_total,
        "raw_legit": int(raw_counts.get(0, 0)),
        "raw_susp": int(raw_counts.get(1, 0)),
        "invalid_labels": invalid_labels,
        "empty_rows": empty_rows,
        "exact_raw_dupes": exact_raw_dupes,
        "exact_raw_dupes_legit": int(exact_raw_dupes_by_class.get(0, 0)),
        "exact_raw_dupes_susp": int(exact_raw_dupes_by_class.get(1, 0)),
        "exact_norm_dupes": exact_norm_dupes,
        "case_ws_only_extra_dupes": case_ws_only_extra_dupes,
        "conflict_groups": conflict_groups,
        "conflict_rows_removed": conflict_rows_removed,
        "dup_rows_removed": len(dropped_dupes),
        "dup_removed_legit": int(dropped_by_class.get(0, 0)),
        "dup_removed_susp": int(dropped_by_class.get(1, 0)),
        "final_total": len(kept),
        "final_legit": int(kept_by_class.get(0, 0)),
        "final_susp": int(kept_by_class.get(1, 0)),
        "ids_match_processed": ids_match,
    }


# --- Part 2: Exact Description Audit ---

def audit_exact_descriptions(df_dedup: pd.DataFrame) -> dict:
    """Find groups sharing the exact same normalized `description` (>=20 words)."""
    norm_descs = []
    word_counts = []
    for text in df_dedup["description"].fillna("").astype(str):
        tokens = tokenize_for_fingerprint(text)
        norm_descs.append(" ".join(tokens))
        word_counts.append(len(tokens))

    desc_map: dict[str, list[int]] = defaultdict(list)
    for idx, (nd, wc) in enumerate(zip(norm_descs, word_counts)):
        if wc >= MIN_DESC_WORDS_EXACT:
            desc_map[nd].append(idx)

    multi_groups = [idxs for idxs in desc_map.values() if len(idxs) >= 2]
    edges: list[tuple[int, int]] = []
    mixed_groups = []
    susp_only_groups = 0
    legit_only_groups = 0
    rows_in_groups = 0
    susp_rows_in_groups = 0

    for idxs in multi_groups:
        rows_in_groups += len(idxs)
        labels = df_dedup.iloc[idxs]["label"].astype(int).tolist()
        s_count = sum(labels)
        susp_rows_in_groups += s_count
        if s_count == 0:
            legit_only_groups += 1
        elif s_count == len(idxs):
            susp_only_groups += 1
        else:
            mixed_groups.append(idxs)

        anchor = idxs[0]
        for other in idxs[1:]:
            edges.append((min(anchor, other), max(anchor, other)))

    return {
        "n_multi_groups": len(multi_groups),
        "rows_in_groups": rows_in_groups,
        "susp_rows_in_groups": susp_rows_in_groups,
        "legit_only_groups": legit_only_groups,
        "susp_only_groups": susp_only_groups,
        "mixed_groups": mixed_groups,
        "edges": edges,
    }


# --- Part 3: 5-Word Shingle Near-Duplicate Detection ---

def find_near_duplicate_pairs(
    texts: pd.Series,
) -> tuple[list[tuple[int, int, float, float, int]], list[list[str]], dict]:
    """
    Build deterministic 5-word shingle sets and find all candidate pairs with
    exact Jaccard similarity >= MIN_PAIR_JACCARD_AUDIT (0.50).

    Returns:
      - pairs: list of (i, j, jaccard_5w, containment_5w, shared_shingles)
      - token_lists: audit-only token lists aligned with `texts`
      - index_stats: transparent diagnostics on skipped boilerplate shingles
    """
    print(f"Tokenizing & shingling {len(texts):,} messages (k={SHINGLE_SIZE})...")
    token_lists: list[list[str]] = []
    shingle_id_sets: list[set[int]] = []
    shingle_to_id: dict[tuple[str, ...], int] = {}
    id_to_shingle: list[tuple[str, ...]] = []
    inverted_index: list[list[int]] = []

    for doc_idx, text in enumerate(texts):
        tokens = tokenize_for_fingerprint(text)
        token_lists.append(tokens)
        shingles = make_shingles(tokens, SHINGLE_SIZE)

        doc_ids: set[int] = set()
        for sh in shingles:
            sid = shingle_to_id.get(sh)
            if sid is None:
                sid = len(id_to_shingle)
                shingle_to_id[sh] = sid
                id_to_shingle.append(sh)
                inverted_index.append([])
            doc_ids.add(sid)
            inverted_index[sid].append(doc_idx)
        shingle_id_sets.append(doc_ids)

    # Identify ultra-common boilerplate shingles skipped ONLY during candidate lookup.
    skipped_boilerplate = [
        (len(postings), " ".join(id_to_shingle[sid]))
        for sid, postings in enumerate(inverted_index)
        if len(postings) > INDEX_MAX_DF
    ]
    skipped_boilerplate.sort(reverse=True)

    print(
        f"Unique {SHINGLE_SIZE}-word shingles: {len(id_to_shingle):,} "
        f"(skipping {len(skipped_boilerplate):,} boilerplate shingles with df > {INDEX_MAX_DF} "
        "during candidate generation)."
    )

    # Candidate generation + exact Jaccard verification on full unpruned sets.
    pairs: list[tuple[int, int, float, float, int]] = []
    n_docs = len(texts)
    checked_candidates = 0

    for i in range(n_docs):
        doc_ids = shingle_id_sets[i]
        if not doc_ids:
            continue
        overlap_counts: Counter[int] = Counter()
        for sid in doc_ids:
            postings = inverted_index[sid]
            if len(postings) > INDEX_MAX_DF:
                continue
            for j in postings:
                if j > i:
                    overlap_counts[j] += 1

        if not overlap_counts:
            continue

        len_i = len(doc_ids)
        for j, approx_shared in overlap_counts.items():
            # Keep pairs with enough overlap (plus short docs with < k shingles).
            if approx_shared < MIN_CANDIDATE_SHARED and min(len_i, len(shingle_id_sets[j])) >= MIN_CANDIDATE_SHARED:
                continue
            checked_candidates += 1
            other_ids = shingle_id_sets[j]
            len_j = len(other_ids)
            exact_shared = len(doc_ids.intersection(other_ids))
            union_size = len_i + len_j - exact_shared
            jaccard = exact_shared / union_size if union_size else 0.0
            if jaccard >= MIN_PAIR_JACCARD_AUDIT:
                min_len = min(len_i, len_j)
                containment = exact_shared / min_len if min_len else 0.0
                pairs.append((i, j, jaccard, containment, exact_shared))

    index_stats = {
        "total_unique_shingles": len(id_to_shingle),
        "skipped_boilerplate_count": len(skipped_boilerplate),
        "top_skipped_boilerplate": skipped_boilerplate[:10],
        "checked_candidates": checked_candidates,
        "pairs_ge_min_audit": len(pairs),
    }
    print(
        f"Checked {checked_candidates:,} candidate pairs -> "
        f"{len(pairs):,} pairs with 5-word Jaccard >= {MIN_PAIR_JACCARD_AUDIT:.2f}."
    )
    return pairs, token_lists, index_stats


def evaluate_threshold_sensitivity(
    n_docs: int,
    labels: np.ndarray,
    pairs: list[tuple[int, int, float, float, int]],
    thresholds: list[float],
) -> pd.DataFrame:
    """Summarize cluster counts, coverage, and label conflicts at each threshold."""
    rows = []
    for thr in thresholds:
        uf = UnionFind(n_docs)
        edge_count = 0
        for i, j, jac, _, _ in pairs:
            if jac >= thr:
                uf.union(i, j)
                edge_count += 1

        comps: dict[int, list[int]] = defaultdict(list)
        for idx in range(n_docs):
            comps[uf.find(idx)].append(idx)

        multi = [idxs for idxs in comps.values() if len(idxs) >= 2]
        rows_in_multi = sum(len(idxs) for idxs in multi)
        susp_in_multi = sum(int(labels[idxs].sum()) for idxs in multi)
        legit_in_multi = rows_in_multi - susp_in_multi
        mixed = sum(
            1 for idxs in multi if 0 < int(labels[idxs].sum()) < len(idxs)
        )
        susp_only = sum(1 for idxs in multi if int(labels[idxs].sum()) == len(idxs))
        legit_only = len(multi) - susp_only - mixed
        largest = max((len(idxs) for idxs in multi), default=1)

        rows.append(
            {
                "threshold": thr,
                "pairs": edge_count,
                "multi_clusters": len(multi),
                "rows_in_clusters": rows_in_multi,
                "pct_rows": (rows_in_multi / n_docs) * 100,
                "susp_in_clusters": susp_in_multi,
                "pct_susp": (susp_in_multi / int(labels.sum())) * 100,
                "legit_in_clusters": legit_in_multi,
                "susp_only_clusters": susp_only,
                "legit_only_clusters": legit_only,
                "mixed_label_clusters": mixed,
                "largest_cluster": largest,
            }
        )
    return pd.DataFrame(rows)


def build_final_groups(
    df_dedup: pd.DataFrame,
    pairs: list[tuple[int, int, float, float, int]],
    desc_edges: list[tuple[int, int]],
    jaccard_threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Combine 5-word Jaccard edges (>= threshold) AND exact-description edges
    into connected-component `dup_group_id` labels WITHOUT deleting any rows.
    """
    n_docs = len(df_dedup)
    labels = df_dedup["label"].astype(int).to_numpy()
    uf = UnionFind(n_docs)

    jac_edge_set: set[tuple[int, int]] = set()
    desc_edge_set: set[tuple[int, int]] = set(desc_edges)
    pair_jaccard_map: dict[tuple[int, int], float] = {}
    max_sim_per_row = np.zeros(n_docs, dtype=float)

    for i, j, jac, _, _ in pairs:
        if jac >= jaccard_threshold:
            uf.union(i, j)
            key = (i, j) if i < j else (j, i)
            jac_edge_set.add(key)
            pair_jaccard_map[key] = jac
            if jac > max_sim_per_row[i]:
                max_sim_per_row[i] = jac
            if jac > max_sim_per_row[j]:
                max_sim_per_row[j] = jac

    for i, j in desc_edge_set:
        uf.union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_docs):
        comps[uf.find(idx)].append(idx)

    # Sort multi-member clusters deterministically: largest first, then smallest job_id.
    multi_comps = [sorted(idxs) for idxs in comps.values() if len(idxs) >= 2]
    multi_comps.sort(
        key=lambda idxs: (-len(idxs), int(df_dedup.iloc[idxs[0]]["job_id"]))
    )
    singleton_comps = [sorted(idxs) for idxs in comps.values() if len(idxs) == 1]
    singleton_comps.sort(key=lambda idxs: int(df_dedup.iloc[idxs[0]]["job_id"]))

    group_ids = [""] * n_docs
    group_sizes = np.ones(n_docs, dtype=int)
    group_legit_counts = np.zeros(n_docs, dtype=int)
    group_susp_counts = np.zeros(n_docs, dtype=int)
    group_conflicts = np.zeros(n_docs, dtype=bool)
    group_reasons = ["singleton"] * n_docs

    summary_rows = []
    for rank, idxs in enumerate(multi_comps, start=1):
        gid = f"GRP_{rank:04d}"
        idx_set = set(idxs)
        s_count = int(labels[idxs].sum())
        l_count = len(idxs) - s_count
        has_conflict = s_count > 0 and l_count > 0

        # Track why members were linked inside this component.
        jac_scores = []
        has_jac = False
        has_desc = False
        for i in idxs:
            for j in idxs:
                if j <= i:
                    continue
                if (i, j) in jac_edge_set:
                    has_jac = True
                    jac_scores.append(pair_jaccard_map[(i, j)])
                if (i, j) in desc_edge_set:
                    has_desc = True

        if has_jac and has_desc:
            reason = "jaccard_and_exact_desc"
        elif has_jac:
            reason = "jaccard_5w"
        else:
            reason = "exact_desc_only"

        for idx in idxs:
            group_ids[idx] = gid
            group_sizes[idx] = len(idxs)
            group_legit_counts[idx] = l_count
            group_susp_counts[idx] = s_count
            group_conflicts[idx] = has_conflict
            group_reasons[idx] = reason

        sub = df_dedup.iloc[idxs]
        sample_job_ids = ";".join(str(x) for x in sub["job_id"].astype(int).tolist()[:10])
        sample_titles = " | ".join(
            dict.fromkeys(
                snippet(t, 45) for t in sub["title"].fillna("(missing)").astype(str).tolist()
            )
        )
        if len(sample_titles) > 180:
            sample_titles = sample_titles[:177] + "..."

        summary_rows.append(
            {
                "dup_group_id": gid,
                "group_size": len(idxs),
                "legit_count": l_count,
                "suspicious_count": s_count,
                "has_label_conflict": has_conflict,
                "match_reason": reason,
                "min_pair_jaccard": round(min(jac_scores), 4) if jac_scores else np.nan,
                "max_pair_jaccard": round(max(jac_scores), 4) if jac_scores else np.nan,
                "sample_job_ids": sample_job_ids,
                "sample_titles": sample_titles,
            }
        )

    for s_rank, idxs in enumerate(singleton_comps, start=1):
        idx = idxs[0]
        group_ids[idx] = f"SGL_{s_rank:05d}"
        s_count = int(labels[idx])
        group_susp_counts[idx] = s_count
        group_legit_counts[idx] = 1 - s_count

    grouped_out = pd.DataFrame(
        {
            "job_id": df_dedup["job_id"].astype(int),
            "message_text": df_dedup["message_text"],
            "label": df_dedup["label"].astype(int),
            "category": df_dedup["category"],
            "source_type": df_dedup["source_type"],
            "source_name": df_dedup["source_name"],
            "dup_group_id": group_ids,
            "dup_group_size": group_sizes,
            "is_near_dup_group": group_sizes >= 2,
            "group_legit_count": group_legit_counts,
            "group_suspicious_count": group_susp_counts,
            "group_has_label_conflict": group_conflicts,
            "group_match_reason": group_reasons,
            "max_jaccard_in_group": np.round(max_sim_per_row, 4),
        }
    )

    summary_df = pd.DataFrame(summary_rows)
    stats = {
        "n_multi_groups": len(multi_comps),
        "n_singletons": len(singleton_comps),
        "rows_in_multi": int((group_sizes >= 2).sum()),
        "susp_in_multi": int(labels[group_sizes >= 2].sum()),
        "legit_in_multi": int((group_sizes >= 2).sum() - labels[group_sizes >= 2].sum()),
        "susp_only_groups": int(
            ((summary_df["suspicious_count"] > 0) & (summary_df["legit_count"] == 0)).sum()
        )
        if not summary_df.empty
        else 0,
        "legit_only_groups": int(
            ((summary_df["legit_count"] > 0) & (summary_df["suspicious_count"] == 0)).sum()
        )
        if not summary_df.empty
        else 0,
        "mixed_groups": int(summary_df["has_label_conflict"].sum())
        if not summary_df.empty
        else 0,
        "largest_group": int(summary_df["group_size"].max()) if not summary_df.empty else 1,
        "reason_counts": summary_df["match_reason"].value_counts().to_dict()
        if not summary_df.empty
        else {},
        "multi_comps": multi_comps,
        "pair_jaccard_map": pair_jaccard_map,
    }
    return grouped_out, summary_df, stats


# --- Visualization ---

def save_audit_chart(sens_df: pd.DataFrame, summary_df: pd.DataFrame) -> Path:
    """Create a 2-panel Phase 3 chart: threshold sensitivity & cluster composition."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    # Panel 1: Threshold sensitivity (% of suspicious vs % of all rows in clusters)
    ax = axes[0]
    ax.plot(
        sens_df["threshold"],
        sens_df["pct_susp"],
        marker="o",
        linewidth=2.2,
        color="#D1495B",
        label="% of suspicious postings (n=713)",
    )
    ax.plot(
        sens_df["threshold"],
        sens_df["pct_rows"],
        marker="s",
        linewidth=2.2,
        color="#2E86AB",
        label="% of all postings (n=15,872)",
    )
    ax.axvline(
        PRIMARY_JACCARD_THRESHOLD,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label=f"Chosen threshold ({PRIMARY_JACCARD_THRESHOLD:.2f})",
    )
    for _, row in sens_df.iterrows():
        s_val = float(row["pct_susp"])
        r_val = float(row["pct_rows"])
        if s_val >= r_val:
            s_offset, s_va = 1.6, "bottom"
            r_offset, r_va = -1.9, "top"
        else:
            s_offset, s_va = -1.9, "top"
            r_offset, r_va = 1.6, "bottom"

        ax.annotate(
            f"{s_val:.1f}%",
            (row["threshold"], s_val),
            xytext=(0, s_offset * 4),
            textcoords="offset points",
            ha="center",
            va=s_va,
            fontsize=8.5,
            color="#D1495B",
            fontweight="bold",
        )
        ax.annotate(
            f"{r_val:.1f}%",
            (row["threshold"], r_val),
            xytext=(0, r_offset * 4),
            textcoords="offset points",
            ha="center",
            va=r_va,
            fontsize=8,
            color="#2E86AB",
        )
    ax.set_title("Near-Duplicate Sensitivity by 5-Word Jaccard Threshold", fontweight="bold")
    ax.set_xlabel("Minimum 5-word shingle Jaccard similarity")
    ax.set_ylabel("Share of postings inside multi-member clusters (%)")
    ax.set_xticks(sens_df["threshold"])
    ax.set_ylim(0, max(sens_df["pct_susp"].max() * 1.25, 10))
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    # Panel 2: Final grouped composition (suspicious-only vs legit-only vs mixed)
    ax2 = axes[1]
    if not summary_df.empty:
        legit_only = int(((summary_df["legit_count"] > 0) & (summary_df["suspicious_count"] == 0)).sum())
        susp_only = int(((summary_df["suspicious_count"] > 0) & (summary_df["legit_count"] == 0)).sum())
        mixed = int(summary_df["has_label_conflict"].sum())
        categories = ["Legitimate-only\ngroups", "Suspicious-only\ngroups", "Mixed-label\ngroups (conflict)"]
        values = [legit_only, susp_only, mixed]
        colors = ["#2E86AB", "#D1495B", "#F4A261"]
        bars = ax2.bar(categories, values, color=colors, width=0.58)
        ax2.set_ylim(0, max(values) * 1.22)
        for bar, val in zip(bars, values):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + max(values) * 0.03,
                f"{val:,}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
    ax2.set_title(
        f"Multi-Member Duplicate Groups (Jaccard >= {PRIMARY_JACCARD_THRESHOLD:.2f} or Exact Desc)",
        fontweight="bold",
    )
    ax2.set_ylabel("Number of duplicate groups (size >= 2)")
    ax2.grid(axis="x", visible=False)

    fig.suptitle(
        "Phase 3: Near-Duplicate & Template Cluster Audit (EMSCAD Deduplicated Subset)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    AUDIT_CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(AUDIT_CHART_PATH, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return AUDIT_CHART_PATH


# --- Report Generation ---

def format_example_pair(
    df_dedup: pd.DataFrame,
    token_lists: list[list[str]],
    i: int,
    j: int,
    jac: float | None,
    reason_note: str,
) -> list[str]:
    """Render a concise Markdown comparison of two similar postings."""
    ri = df_dedup.iloc[i]
    rj = df_dedup.iloc[j]
    seq_r = sequence_similarity(token_lists[i], token_lists[j])
    seq_str = f"{seq_r:.3f}" if seq_r is not None else "n/a (very long text)"
    jac_str = f"{jac:.3f}" if jac is not None else "exact description match"
    return [
        f"- **Pair `job_id={int(ri['job_id'])}` (label={int(ri['label'])}) vs. `job_id={int(rj['job_id'])}` (label={int(rj['label'])})** — "
        f"5-word Jaccard: `{jac_str}` | word SequenceMatcher: `{seq_str}` | {reason_note}",
        f"  - Titles: *{snippet(ri['title'], 70)}* **vs.** *{snippet(rj['title'], 70)}*",
        f"  - Text A: \"{snippet(ri['message_text'], 165)}\"",
        f"  - Text B: \"{snippet(rj['message_text'], 165)}\"",
    ]


def write_markdown_report(
    exact: dict,
    desc_audit: dict,
    index_stats: dict,
    sens_df: pd.DataFrame,
    grouped_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    group_stats: dict,
    df_dedup: pd.DataFrame,
    token_lists: list[list[str]],
) -> None:
    """Write the complete Phase 3 Markdown audit report."""
    lines: list[str] = []
    add = lines.append

    add("# Phase 3: Data Preparation & Near-Duplicate Audit Report")
    add("")
    add("This report documents:")
    add("1. Exact deduplication steps that reduced EMSCAD from **17,880 → 15,872** records.")
    add("2. Separate audits for **exact duplicates**, **exact duplicate descriptions**, and **near-duplicates** (5-word shingle Jaccard similarity — no TF-IDF or ML training used).")
    add("3. **Conflicting labels** across identical and near-duplicate records.")
    add("4. **Lightly edited scam templates** and representative examples.")
    add("5. Leakage-safe **group IDs (`dup_group_id`)** saved without deleting near-duplicates.")
    add("")
    add("> **Raw data status:** `data/raw/fake_job_postings.csv` and `data/processed/recruitment_messages.csv` were **never modified**. No near-duplicate rows were deleted.")
    add("")

    # Section 1: Exact reconciliation
    add("## 1. Exact Deduplication Reconciliation (17,880 → 15,872)")
    add("")
    add("| Step | Rows | Legit (`0`) | Suspicious (`1`) | Notes |")
    add("| :--- | ---: | ---: | ---: | :--- |")
    add(f"| Raw EMSCAD (`fake_job_postings.csv`) | {exact['raw_total']:,} | {exact['raw_legit']:,} | {exact['raw_susp']:,} | Original untouched dataset |")
    add(f"| Invalid / missing `fraudulent` label | -{exact['invalid_labels']:,} | — | — | Only `0` and `1` kept |")
    add(f"| Empty combined text (all 5 fields blank) | -{exact['empty_rows']:,} | — | — | Nothing to analyze |")
    add(f"| Conflicting-label exact duplicates dropped | -{exact['conflict_rows_removed']:,} | — | — | {len(exact['conflict_groups'])} group(s) had both `0` and `1` |")
    add(f"| Exact normalized duplicates (`keep='first'`) | -{exact['dup_rows_removed']:,} | -{exact['dup_removed_legit']:,} | -{exact['dup_removed_susp']:,} | Lowercase + collapsed whitespace |")
    add(f"| **Final processed CSV (`recruitment_messages.csv`)** | **{exact['final_total']:,}** | **{exact['final_legit']:,}** | **{exact['final_susp']:,}** | **Verified 100% `job_id` match: `{exact['ids_match_processed']}`** |")
    add("")
    add("**Raw exact vs. normalized exact breakdown (before dropping conflicts):**")
    add(f"- Exact raw `message_text` duplicates: **{exact['exact_raw_dupes']:,}** ({exact['exact_raw_dupes_legit']:,} legit, {exact['exact_raw_dupes_susp']:,} suspicious)")
    add(f"- Extra duplicates found only after lowercase + whitespace normalization: **{exact['case_ws_only_extra_dupes']:,}**")
    add(f"- Total normalized duplicates: **{exact['exact_norm_dupes']:,}**")
    add("")

    add("### Exact Conflicting-Label Groups Dropped in Phase 1")
    if not exact["conflict_groups"]:
        add("None found.")
    else:
        add("| # | Rows | `job_id`s | Labels | Title(s) | Text Preview |")
        add("| :--- | ---: | :--- | :--- | :--- | :--- |")
        for idx, cg in enumerate(exact["conflict_groups"], start=1):
            add(
                f"| {idx} | {cg['n_rows']} | `{cg['job_ids']}` | `{cg['labels']}` | "
                f"{snippet('; '.join(dict.fromkeys(cg['titles'])), 60)} | {cg['preview']} |"
            )
    add("")

    # Section 2: Exact description audit
    add("## 2. Exact `description` Duplicate Audit (Inside 15,872 Rows)")
    add("")
    add(f"Checking rows that share the **exact same normalized `description`** (≥ {MIN_DESC_WORDS_EXACT} words) catches copy-pasted job bodies with swapped titles or blanked sections:")
    add("")
    add(f"- Multi-member exact-description groups: **{desc_audit['n_multi_groups']:,}**")
    add(f"- Rows inside those groups: **{desc_audit['rows_in_groups']:,}** ({desc_audit['susp_rows_in_groups']:,} suspicious)")
    add(f"- Legitimate-only groups: **{desc_audit['legit_only_groups']:,}**")
    add(f"- Suspicious-only groups: **{desc_audit['susp_only_groups']:,}**")
    add(f"- **Mixed-label (conflicting) exact-description groups: {len(desc_audit['mixed_groups']):,}**")
    add("")

    # Section 3: Near-duplicate method + sensitivity
    add("## 3. Near-Duplicate Audit (5-Word Shingle Jaccard Similarity)")
    add("")
    add("**Exact Tokenization & Similarity Calculation (audit-only; `message_text` is never modified):**")
    add("1. **HTML decoding:** `html.unescape(text)` converts entities such as `&amp;` → `&` so formatting variants still match.")
    add("2. **Lowercasing & tokenization:** `re.findall(r\"[a-z0-9]+\", unescaped.lower())` extracts lowercase alphanumeric tokens (punctuation and whitespace dropped).")
    add(f"3. **{SHINGLE_SIZE}-word shingling:** Each token list is converted to a unique set of consecutive {SHINGLE_SIZE}-token tuples (shingles). Messages shorter than {SHINGLE_SIZE} tokens become a single tuple.")
    add(f"4. **Candidate lookup:** An inverted index skips {index_stats['skipped_boilerplate_count']} ultra-common boilerplate shingles (`df > {INDEX_MAX_DF}`) *only* during candidate retrieval, requiring `>= {MIN_CANDIDATE_SHARED}` shared non-boilerplate shingles (with a fallback for very short texts `< {MIN_CANDIDATE_SHARED}` shingles).")
    add("5. **Exact similarity score:** Every candidate pair is verified against the **full unpruned shingle sets** using exact Jaccard similarity: `|A ∩ B| / |A ∪ B|`, where `1.0` means identical shingle sets and `0.0` means zero overlap.")
    add(f"6. **Transitive grouping:** Pairs meeting `Jaccard >= {PRIMARY_JACCARD_THRESHOLD:.2f}` OR sharing an exact normalized `description` (`>= {MIN_DESC_WORDS_EXACT}` tokens) are merged into connected components (`dup_group_id`) via Union-Find. Because grouping is transitive, two indirectly linked members inside a large group can have a direct pair similarity below `{PRIMARY_JACCARD_THRESHOLD:.2f}`.")
    add("")
    add(f"> **Important interpretation:** `{PRIMARY_JACCARD_THRESHOLD:.2f}` is a **conservative audit threshold for leakage prevention, NOT proof of duplication or fraud.** It flags textually overlapping postings so they cannot silently split across train and test sets.")
    add("")
    add(f"- Unique 5-word shingles across 15,872 rows: **{index_stats['total_unique_shingles']:,}**")
    add(f"- Ultra-common boilerplate shingles skipped *during candidate lookup only* (`df > {INDEX_MAX_DF}`): **{index_stats['skipped_boilerplate_count']:,}**")
    add(f"- Candidate pairs verified on full unpruned shingle sets: **{index_stats['checked_candidates']:,}**")
    add(f"- Verified pairs with 5-word Jaccard ≥ `{MIN_PAIR_JACCARD_AUDIT:.2f}`: **{index_stats['pairs_ge_min_audit']:,}**")
    if index_stats["top_skipped_boilerplate"]:
        top_bp = ", ".join(f"`{text}` ({cnt})" for cnt, text in index_stats["top_skipped_boilerplate"][:5])
        add(f"- Top skipped boilerplate shingles (common legal/HR phrasing): {top_bp}")
    add("")

    add("### Threshold Sensitivity Table (Jaccard-Only)")
    add("")
    add("| Threshold | Pairs | Groups (size≥2) | Rows in Groups | % of All | Susp. in Groups | % of Susp. (713) | Susp.-Only Groups | Legit-Only Groups | Mixed-Label Groups | Largest Group |")
    add("| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for _, r in sens_df.iterrows():
        add(
            f"| `{r['threshold']:.2f}` | {int(r['pairs']):,} | {int(r['multi_clusters']):,} | "
            f"{int(r['rows_in_clusters']):,} | {r['pct_rows']:.2f}% | {int(r['susp_in_clusters']):,} | "
            f"{r['pct_susp']:.2f}% | {int(r['susp_only_clusters']):,} | {int(r['legit_only_clusters']):,} | "
            f"{int(r['mixed_label_clusters']):,} | {int(r['largest_cluster']):,} |"
        )
    add("")
    add(
        f"**Why `{PRIMARY_JACCARD_THRESHOLD:.2f}` (+ exact-description matches) was chosen for `dup_group_id`:** "
        f"Lowering to `0.50` adds broader template/boilerplate overlap, whereas stricter `0.80`–`0.90` leaves lightly edited template variants split across separate groups. "
        f"`{PRIMARY_JACCARD_THRESHOLD:.2f}` balances catching real template clones without chaining unrelated company postings together."
    )
    add("")

    # Section 4: Final grouped summary
    add(f"## 4. Final Leakage-Safe Duplicate Groups (`Jaccard >= {PRIMARY_JACCARD_THRESHOLD:.2f}` OR Exact `description`)")
    add("")
    add("| Metric | Value |")
    add("| :--- | ---: |")
    add(f"| Total rows preserved (zero deletions) | **{len(grouped_df):,}** |")
    add(f"| Total unique `dup_group_id` values | **{grouped_df['dup_group_id'].nunique():,}** |")
    add(f"| Singleton groups (`size = 1`) | {group_stats['n_singletons']:,} |")
    add(f"| Multi-member groups (`size >= 2`) | **{group_stats['n_multi_groups']:,}** |")
    add(f"| Rows inside multi-member groups | **{group_stats['rows_in_multi']:,}** ({group_stats['rows_in_multi']/len(grouped_df)*100:.2f}% of dataset) |")
    add(f"| Suspicious rows inside multi-member groups | **{group_stats['susp_in_multi']:,} / 713 ({group_stats['susp_in_multi']/713*100:.2f}%)** |")
    add(f"| Legitimate rows inside multi-member groups | {group_stats['legit_in_multi']:,} / 15,159 ({group_stats['legit_in_multi']/15159*100:.2f}%) |")
    add(f"| Suspicious-only multi-member groups | **{group_stats['susp_only_groups']:,}** |")
    add(f"| Legitimate-only multi-member groups | {group_stats['legit_only_groups']:,} |")
    add(f"| **Mixed-label (conflicting) groups** | **{group_stats['mixed_groups']:,}** |")
    add(f"| Largest single group size | {group_stats['largest_group']:,} |")
    add(f"| Match reason breakdown | `{group_stats['reason_counts']}` |")
    add("")

    # Section 5: Conflicting label near-duplicate groups
    add("## 5. Conflicting-Label Near-Duplicate Groups (`0` AND `1` in Same Group)")
    add("")
    mixed_df = summary_df[summary_df["has_label_conflict"]].copy() if not summary_df.empty else pd.DataFrame()
    if mixed_df.empty:
        add("No mixed-label near-duplicate groups were found at the chosen threshold.")
    else:
        conflict_rows_total = int(mixed_df["group_size"].sum())
        add(f"Found **{len(mixed_df):,}** mixed-label group(s) (**{conflict_rows_total:,} rows total**). These are critical because either (a) a scammer cloned a real company's posting, or (b) EMSCAD contains an inconsistent label.")
        add("")
        add("> **Approved Decision:** All 6 groups stay **grouped together** via `dup_group_id` during future train/test splitting to prevent leakage. No rows have been deleted or relabeled; all 6 are flagged below for **manual review before Phase 5**.")
        add("")
        add("### Manual Review Queue (Before Phase 5)")
        add("")
        add("| Group ID | Status | Legit `job_id`s (`label=0`) | Suspicious `job_id`s (`label=1`) |")
        add("| :--- | :--- | :--- | :--- |")
        for idxs in group_stats["multi_comps"]:
            sub = df_dedup.iloc[idxs]
            if sub["label"].nunique() < 2:
                continue
            gid = str(grouped_df.iloc[idxs[0]]["dup_group_id"])
            l_ids = ", ".join(str(x) for x in sorted(sub.loc[sub["label"] == 0, "job_id"].astype(int).tolist()))
            s_ids = ", ".join(str(x) for x in sorted(sub.loc[sub["label"] == 1, "job_id"].astype(int).tolist()))
            add(f"| `{gid}` | `PENDING_MANUAL_REVIEW` | `{l_ids}` | `{s_ids}` |")
        add("")
        add("| Group ID | Size | Legit (`0`) | Susp. (`1`) | Reason | Min–Max Jaccard | Sample Titles |")
        add("| :--- | ---: | ---: | ---: | :--- | :---: | :--- |")
        for _, r in mixed_df.head(20).iterrows():
            jrange = (
                f"{r['min_pair_jaccard']:.2f}–{r['max_pair_jaccard']:.2f}"
                if pd.notna(r["min_pair_jaccard"])
                else "exact desc"
            )
            add(
                f"| `{r['dup_group_id']}` | {int(r['group_size'])} | {int(r['legit_count'])} | "
                f"{int(r['suspicious_count'])} | `{r['match_reason']}` | {jrange} | {r['sample_titles']} |"
            )
        add("")
        add("### Representative Mixed-Label Examples")
        add("")
        shown = 0
        for idxs in group_stats["multi_comps"]:
            sub = df_dedup.iloc[idxs]
            if sub["label"].nunique() < 2:
                continue
            legit_idx = next(idx for idx in idxs if int(df_dedup.iloc[idx]["label"]) == 0)
            susp_idx = next(idx for idx in idxs if int(df_dedup.iloc[idx]["label"]) == 1)
            key = (legit_idx, susp_idx) if legit_idx < susp_idx else (susp_idx, legit_idx)
            jac = group_stats["pair_jaccard_map"].get(key)
            lines.extend(
                format_example_pair(df_dedup, token_lists, legit_idx, susp_idx, jac, "CONFLICTING LABELS")
            )
            shown += 1
            if shown >= 5:
                break
    add("")

    # Section 6: Suspicious template clusters
    add("## 6. Lightly Edited Suspicious Template Clusters (Top 15)")
    add("")
    susp_df = (
        summary_df[(summary_df["suspicious_count"] > 0) & (summary_df["legit_count"] == 0)]
        .sort_values(["group_size", "suspicious_count"], ascending=False)
        if not summary_df.empty
        else pd.DataFrame()
    )
    if susp_df.empty:
        add("No suspicious-only near-duplicate groups found.")
    else:
        add("| Group ID | Size | Reason | Min–Max Jaccard | Sample `job_id`s | Sample Titles |")
        add("| :--- | ---: | :--- | :---: | :--- | :--- |")
        for _, r in susp_df.head(15).iterrows():
            jrange = (
                f"{r['min_pair_jaccard']:.2f}–{r['max_pair_jaccard']:.2f}"
                if pd.notna(r["min_pair_jaccard"])
                else "exact desc"
            )
            add(
                f"| `{r['dup_group_id']}` | {int(r['group_size'])} | `{r['match_reason']}` | "
                f"{jrange} | `{r['sample_job_ids']}` | {r['sample_titles']} |"
            )
        add("")
        add("### Representative Suspicious Template Pairs")
        add("")
        shown_s = 0
        # Sort multi_comps by suspicious-only size desc
        susp_comps = [
            idxs
            for idxs in group_stats["multi_comps"]
            if int(df_dedup.iloc[idxs]["label"].sum()) == len(idxs)
        ]
        susp_comps.sort(key=len, reverse=True)
        for idxs in susp_comps[:5]:
            i, j = idxs[0], idxs[1]
            # Prefer a pair with a recorded Jaccard score if available
            best_pair = (i, j)
            best_jac = group_stats["pair_jaccard_map"].get((i, j))
            if best_jac is None:
                for a_pos in range(len(idxs)):
                    for b_pos in range(a_pos + 1, len(idxs)):
                        key = (idxs[a_pos], idxs[b_pos])
                        if key in group_stats["pair_jaccard_map"]:
                            best_pair = key
                            best_jac = group_stats["pair_jaccard_map"][key]
                            break
                    if best_jac is not None:
                        break
            lines.extend(
                format_example_pair(
                    df_dedup,
                    token_lists,
                    best_pair[0],
                    best_pair[1],
                    best_jac,
                    f"suspicious template cluster (size={len(idxs)})",
                )
            )
            shown_s += 1
            if shown_s >= 5:
                break
    add("")

    # Section 7: Top legitimate-only clusters (why not blindly delete)
    add("## 7. Why Near-Duplicates Were NOT Deleted (Legitimate-Only Examples)")
    add("")
    legit_df = (
        summary_df[(summary_df["legit_count"] > 0) & (summary_df["suspicious_count"] == 0)]
        .sort_values("group_size", ascending=False)
        if not summary_df.empty
        else pd.DataFrame()
    )
    if not legit_df.empty:
        add("| Group ID | Size | Reason | Min–Max Jaccard | Sample Titles |")
        add("| :--- | ---: | :--- | :---: | :--- |")
        for _, r in legit_df.head(8).iterrows():
            jrange = (
                f"{r['min_pair_jaccard']:.2f}–{r['max_pair_jaccard']:.2f}"
                if pd.notna(r["min_pair_jaccard"])
                else "exact desc"
            )
            add(
                f"| `{r['dup_group_id']}` | {int(r['group_size'])} | `{r['match_reason']}` | "
                f"{jrange} | {r['sample_titles']} |"
            )
    add("")
    add("**Technical justification:**")
    add("1. Real employers legitimately reuse job templates when hiring for the same role in multiple cities or teams.")
    add("2. Scam campaigns also reuse slightly tweaked templates — deleting them hides natural template variation.")
    add("3. **The real ML bug is train/test leakage, not the existence of similar rows.** If one copy of a template sits in `train` and a near-identical copy sits in `test`, the model looks artificially brilliant by memorizing templates.")
    add("4. Therefore, we **keep all 15,872 rows** and attach `dup_group_id` in `data/processed/recruitment_messages_grouped.csv`. In **Phase 5**, we will split using **group-aware stratified splitting** (`StratifiedGroupKFold` / grouped holdout) so every posting from the same `dup_group_id` stays strictly on the same side of the train/test boundary!")
    add("")

    # Section 8: Generated outputs
    add("## 8. Phase 3 Output Artifacts")
    add("")
    add("- `data/processed/recruitment_messages_grouped.csv` — All **15,872** rows preserved + `dup_group_id`, `dup_group_size`, `is_near_dup_group`, `group_legit_count`, `group_suspicious_count`, `group_has_label_conflict`, `group_match_reason`, `max_jaccard_in_group` (ignored by Git).")
    add("- `reports/duplicate_groups_summary.csv` — Compact metadata table of multi-member clusters (tracked in Git; no full posting text).")
    add("- `reports/duplicate_audit_report.md` — This full audit report.")
    add("- `reports/figures/07_near_duplicate_audit.png` — Threshold sensitivity & cluster composition chart.")
    add("")

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    try:
        if not RAW_DATA_PATH.exists():
            raise FileNotFoundError(f"Raw dataset missing: {RAW_DATA_PATH}")
        if not PROCESSED_DATA_PATH.exists():
            raise FileNotFoundError(f"Processed dataset missing: {PROCESSED_DATA_PATH}")

        print("Loading raw and processed EMSCAD datasets (read-only)...")
        df_raw = pd.read_csv(RAW_DATA_PATH)
        df_proc = pd.read_csv(PROCESSED_DATA_PATH)

        # Merge raw fields (e.g., title & description) ONLY for read-only auditing.
        df_dedup = df_raw[df_raw["job_id"].isin(df_proc["job_id"])].copy()
        df_dedup = (
            df_proc.merge(
                df_dedup[["job_id", "title", "description", "company_profile"]],
                on="job_id",
                how="inner",
            )
            .sort_values("job_id")
            .reset_index(drop=True)
        )
        if len(df_dedup) != len(df_proc):
            raise ValueError("Row count mismatch when joining raw metadata for audit.")

        print("\n--- 1. Exact Deduplication Reconciliation ---")
        exact = reconcile_exact_dedup(df_raw, df_proc)
        print(
            f"Raw: {exact['raw_total']:,} -> Invalid labels: -{exact['invalid_labels']} -> "
            f"Empty: -{exact['empty_rows']} -> Conflicting exact: -{exact['conflict_rows_removed']} "
            f"({len(exact['conflict_groups'])} groups) -> Duplicates: -{exact['dup_rows_removed']:,} -> "
            f"Final: {exact['final_total']:,} (matches processed CSV: {exact['ids_match_processed']})"
        )

        print("\n--- 2. Exact Description Duplicate Audit ---")
        desc_audit = audit_exact_descriptions(df_dedup)
        print(
            f"Multi-member exact-description groups: {desc_audit['n_multi_groups']:,} "
            f"({desc_audit['rows_in_groups']:,} rows, {desc_audit['susp_rows_in_groups']:,} suspicious, "
            f"{len(desc_audit['mixed_groups']):,} mixed-label)"
        )

        print("\n--- 3. Near-Duplicate Shingle Audit ---")
        pairs, token_lists, index_stats = find_near_duplicate_pairs(df_dedup["message_text"])
        labels = df_dedup["label"].astype(int).to_numpy()
        sens_df = evaluate_threshold_sensitivity(len(df_dedup), labels, pairs, THRESHOLDS)
        print("\nThreshold sensitivity (5-word Jaccard):")
        print(sens_df.to_string(index=False))

        print(f"\n--- 4. Building Duplicate Groups (Jaccard >= {PRIMARY_JACCARD_THRESHOLD:.2f} OR exact desc) ---")
        grouped_df, summary_df, group_stats = build_final_groups(
            df_dedup, pairs, desc_audit["edges"], PRIMARY_JACCARD_THRESHOLD
        )
        print(
            f"Preserved all {len(grouped_df):,} rows across {grouped_df['dup_group_id'].nunique():,} groups: "
            f"{group_stats['n_multi_groups']:,} multi-member groups "
            f"({group_stats['rows_in_multi']:,} rows, {group_stats['susp_in_multi']:,}/713 suspicious "
            f"[{group_stats['susp_in_multi']/713*100:.1f}%]), "
            f"{group_stats['mixed_groups']:,} mixed-label groups, "
            f"largest group={group_stats['largest_group']:,}."
        )

        # Save outputs (NEVER touch raw or recruitment_messages.csv)
        GROUPED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        grouped_df.to_csv(GROUPED_DATA_PATH, index=False)

        SUMMARY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(SUMMARY_CSV_PATH, index=False)

        save_audit_chart(sens_df, summary_df)
        write_markdown_report(
            exact,
            desc_audit,
            index_stats,
            sens_df,
            grouped_df,
            summary_df,
            group_stats,
            df_dedup,
            token_lists,
        )

        print(f"\nSaved grouped dataset : {GROUPED_DATA_PATH}")
        print(f"Saved cluster summary : {SUMMARY_CSV_PATH}")
        print(f"Saved audit report    : {REPORT_MD_PATH}")
        print(f"Saved audit chart     : {AUDIT_CHART_PATH}")
        print("Raw and Phase 1 processed files were NOT modified.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""
Phase 5.1: Reproducible Group-Aware Train / Validation / Test Split
-------------------------------------------------------------------
Creates a deterministic, leakage-safe split of the Phase 4 normalized dataset
using `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` on
`dup_group_id`:

- Test set       : Fold 0      (~14.3%, LOCKED until final evaluation)
- Validation set : Fold 1      (~14.3%, used for model/threshold selection)
- Train set      : Folds 2..6  (~71.4%, ONLY split used for fitting TF-IDF & models)

Key guarantees:
- Zero `dup_group_id` overlap across train, validation, and test.
- All 15,872 rows preserved (including all 6 mixed-label groups / 27 rows).
- Original raw and processed CSVs are NEVER modified.
- Reproducible across runs via a fixed random seed (`RANDOM_STATE = 42`).
- Does NOT fit TF-IDF or train any model.

Note on schema:
- `normalized_text` lives in `data/processed/recruitment_messages_normalized.csv`
  (which preserves every column from `recruitment_messages_grouped.csv` + `normalized_text`).
- The processed binary target column is `label` (`0` = legitimate-looking,
  `1` = suspicious), mapped from raw EMSCAD's `fraudulent` column.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
NORMALIZED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "recruitment_messages_normalized.csv"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "fake_job_postings.csv"
SPLIT_ASSIGNMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "split_assignments.csv"
SPLIT_SUMMARY_JSON_PATH = PROJECT_ROOT / "reports" / "phase5_1_split_summary.json"
SPLIT_REPORT_MD_PATH = PROJECT_ROOT / "reports" / "phase5_1_split_report.md"

TARGET_COL = "label"
GROUP_COL = "dup_group_id"
TEXT_COL = "normalized_text"
CONFLICT_COL = "group_has_label_conflict"

N_SPLITS = 7
RANDOM_STATE = 42
TEST_FOLD = 0
VAL_FOLD = 1

REQUIRED_COLS = [
    "job_id",
    "message_text",
    TEXT_COL,
    TARGET_COL,
    GROUP_COL,
    CONFLICT_COL,
]


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def create_group_aware_splits(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    group_col: str = GROUP_COL,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
    test_fold: int = TEST_FOLD,
    val_fold: int = VAL_FOLD,
) -> pd.DataFrame:
    """
    Assign every row in `df` deterministically to a fold (0..n_splits-1) and
    split (`train`, `validation`, `test`) using `StratifiedGroupKFold`.

    Returns a compact DataFrame sorted by `job_id` containing:
      `job_id`, `dup_group_id`, `label`, `group_has_label_conflict`, `fold`, `split`.
    """
    missing = [col for col in ["job_id", target_col, group_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for splitting: {missing}")
    if df[group_col].isna().any() or df[target_col].isna().any():
        raise ValueError("Found null values in group or target column.")
    if not df["job_id"].is_unique:
        raise ValueError("Expected unique `job_id` values.")
    if n_splits < 3:
        raise ValueError("`n_splits` must be >= 3 to form train, validation, and test splits.")
    if test_fold == val_fold or not (0 <= test_fold < n_splits) or not (0 <= val_fold < n_splits):
        raise ValueError("`test_fold` and `val_fold` must be distinct indices in [0, n_splits).")

    # Sort deterministically by `job_id` before splitting so row order never affects output.
    ordered = df.sort_values("job_id").reset_index(drop=True)
    y = ordered[target_col].astype(int).to_numpy()
    groups = ordered[group_col].astype(str).to_numpy()

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    folds = np.full(len(ordered), -1, dtype=int)
    for fold_idx, (_, hold_idx) in enumerate(sgkf.split(np.zeros(len(ordered)), y, groups=groups)):
        if (folds[hold_idx] != -1).any():
            raise RuntimeError("A row was assigned to multiple folds unexpectedly.")
        folds[hold_idx] = fold_idx

    if (folds == -1).any():
        raise RuntimeError("Some rows were not assigned to any fold.")

    split_names = np.where(
        folds == test_fold,
        "test",
        np.where(folds == val_fold, "validation", "train"),
    )

    out = pd.DataFrame(
        {
            "job_id": ordered["job_id"].astype(int),
            group_col: ordered[group_col].astype(str),
            target_col: ordered[target_col].astype(int),
            CONFLICT_COL: (
                ordered[CONFLICT_COL].astype(bool)
                if CONFLICT_COL in ordered.columns
                else False
            ),
            "fold": folds,
            "split": split_names,
        }
    )

    validate_no_group_leakage(out, group_col=group_col)
    return out


def validate_no_group_leakage(assignments: pd.DataFrame, group_col: str = GROUP_COL) -> None:
    """Assert zero `dup_group_id` overlap across `train`, `validation`, and `test`."""
    split_groups = {
        split_name: set(assignments.loc[assignments["split"] == split_name, group_col])
        for split_name in ("train", "validation", "test")
    }
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_groups[a].intersection(split_groups[b])
        if overlap:
            raise AssertionError(
                f"Group leakage detected between {a} and {b}: {len(overlap)} shared groups "
                f"(sample: {sorted(overlap)[:5]})"
            )


def compute_split_summary(assignments: pd.DataFrame, input_df: pd.DataFrame) -> dict:
    """Compute exact row, group, and class statistics per split and per fold."""
    total_rows = len(assignments)
    total_groups = int(assignments[GROUP_COL].nunique())
    overall_pos_rate = float(assignments[TARGET_COL].mean())

    splits_info: dict[str, dict] = {}
    for split_name in ("train", "validation", "test"):
        sub = assignments[assignments["split"] == split_name]
        legit = int((sub[TARGET_COL] == 0).sum())
        susp = int((sub[TARGET_COL] == 1).sum())
        groups = int(sub[GROUP_COL].nunique())
        max_grp = int(sub.groupby(GROUP_COL).size().max()) if len(sub) else 0
        conflict_gids = sorted(
            sub.loc[sub[CONFLICT_COL], GROUP_COL].unique().tolist()
        )
        conflict_rows = int(sub[CONFLICT_COL].sum())
        splits_info[split_name] = {
            "rows": int(len(sub)),
            "pct_of_rows": round(len(sub) / total_rows * 100, 2),
            "groups": groups,
            "pct_of_groups": round(groups / total_groups * 100, 2),
            "legit_0": legit,
            "suspicious_1": susp,
            "suspicious_pct": round(susp / len(sub) * 100, 2) if len(sub) else 0.0,
            "legit_pct": round(legit / len(sub) * 100, 2) if len(sub) else 0.0,
            "largest_group_size": max_grp,
            "conflict_groups": conflict_gids,
            "conflict_rows": conflict_rows,
        }

    # Fold-level balance table (useful for Phase 5.2 CV inside train folds 2..6).
    folds_info = []
    for f in range(N_SPLITS):
        sub = assignments[assignments["fold"] == f]
        folds_info.append(
            {
                "fold": f,
                "split": str(sub["split"].iloc[0]),
                "rows": int(len(sub)),
                "groups": int(sub[GROUP_COL].nunique()),
                "legit_0": int((sub[TARGET_COL] == 0).sum()),
                "suspicious_1": int((sub[TARGET_COL] == 1).sum()),
                "suspicious_pct": round(float(sub[TARGET_COL].mean()) * 100, 2),
            }
        )

    # Mixed-label group placement mapping
    conflict_placements = {}
    conflict_df = assignments[assignments[CONFLICT_COL]]
    for gid, grp in conflict_df.groupby(GROUP_COL):
        conflict_placements[str(gid)] = {
            "split": str(grp["split"].iloc[0]),
            "fold": int(grp["fold"].iloc[0]),
            "rows": int(len(grp)),
            "legit_0": int((grp[TARGET_COL] == 0).sum()),
            "suspicious_1": int((grp[TARGET_COL] == 1).sum()),
        }

    return {
        "method": "StratifiedGroupKFold",
        "n_splits": N_SPLITS,
        "shuffle": True,
        "random_state": RANDOM_STATE,
        "test_fold": TEST_FOLD,
        "validation_fold": VAL_FOLD,
        "train_folds": [f for f in range(N_SPLITS) if f not in (TEST_FOLD, VAL_FOLD)],
        "input_file": str(NORMALIZED_DATA_PATH.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "input_sha256": sha256_file(NORMALIZED_DATA_PATH),
        "raw_sha256": sha256_file(RAW_DATA_PATH) if RAW_DATA_PATH.exists() else None,
        "total_rows": total_rows,
        "total_groups": total_groups,
        "total_legit_0": int((assignments[TARGET_COL] == 0).sum()),
        "total_suspicious_1": int((assignments[TARGET_COL] == 1).sum()),
        "overall_suspicious_pct": round(overall_pos_rate * 100, 2),
        "splits": splits_info,
        "folds": folds_info,
        "mixed_label_group_placements": conflict_placements,
        "zero_group_overlap_verified": True,
        "input_columns": list(input_df.columns),
    }


def _preview(text: object, max_chars: int = 135) -> str:
    flat = " ".join(str(text).split()).replace("|", "\\|").replace("`", "'")
    return flat if len(flat) <= max_chars else flat[: max_chars - 3].rstrip() + "..."


def write_markdown_report(
    input_df: pd.DataFrame,
    raw_meta: pd.DataFrame,
    assignments: pd.DataFrame,
    summary: dict,
) -> None:
    """Write the complete Phase 5.1 methodology, mixed-label review, and split report."""
    lines: list[str] = []
    add = lines.append

    add("# Phase 5.1: Dataset Inspection & Leakage-Safe Split Report")
    add("")
    add("> **Status:** Split prepared and verified. **No TF-IDF vectorizer was fitted and NO classification model was trained.** Stopping for review and approval before Phase 5.2.")
    add("")

    # 1. Schema clarification
    add("## 1. Dataset Schema & Column Verification")
    add("")
    add("Confirmed exact file and column names before splitting:")
    add("- **Source file used (read-only):** `data/processed/recruitment_messages_normalized.csv` (`15,872 × 15`) — contains every column from `recruitment_messages_grouped.csv` (`15,872 × 14`) **plus** `normalized_text`.")
    add("- **Target column:** `label` (`int64`, `0` = legitimate-looking [`15,159`, `95.51%`], `1` = suspicious [`713`, `4.49%`]), mapped from raw EMSCAD's `fraudulent` column.")
    add("- **Group column:** `dup_group_id` (`11,569` unique groups; `0` nulls).")
    add("- **Input SHA-256:** `" + summary["input_sha256"] + "`")
    add("")
    add("| Column | Dtype | Nulls | Role |")
    add("| :--- | :--- | ---: | :--- |")
    role_map = {
        "job_id": "Traceability ID (join key)",
        "message_text": "Original untouched text (for audit & Phase 7/11 checks)",
        "normalized_text": "Phase 4 `balanced` text input for baseline models",
        "label": "Binary target (`0` legit, `1` suspicious)",
        "dup_group_id": "Leakage-safe group key (Phase 3)",
        "group_has_label_conflict": "Mixed-label review flag (`6` groups / `27` rows)",
    }
    for col in input_df.columns:
        role = role_map.get(col, "Provenance / Phase 3 audit metadata")
        add(f"| `{col}` | `{input_df[col].dtype}` | {int(input_df[col].isna().sum())} | {role} |")
    add("")

    # 2. Group size distribution
    gs = input_df.groupby(GROUP_COL).size()
    add("## 2. Duplicate Group Distribution (`11,569` Groups)")
    add("")
    add("| Group Size Bucket | Groups | Rows | % of All Rows |")
    add("| :--- | ---: | ---: | ---: |")
    for name, mask in [
        ("1 (singleton)", gs == 1),
        ("2", gs == 2),
        ("3–5", (gs >= 3) & (gs <= 5)),
        ("6–10", (gs >= 6) & (gs <= 10)),
        ("11–50", (gs >= 11) & (gs <= 50)),
        ("51–216", gs > 50),
    ]:
        g_cnt = int(mask.sum())
        r_cnt = int(gs[mask].sum())
        add(f"| `{name}` | {g_cnt:,} | {r_cnt:,} | {r_cnt/len(input_df)*100:.2f}% |")
    add("")
    g_sum = input_df.groupby(GROUP_COL)[TARGET_COL].agg(["size", "sum"])
    add(f"- **Pure legitimate groups:** `{int((g_sum['sum']==0).sum()):,}` groups (`{int(g_sum.loc[g_sum['sum']==0,'size'].sum()):,}` rows)")
    add(f"- **Pure suspicious groups:** `{int((g_sum['sum']==g_sum['size']).sum()):,}` groups (`{int(g_sum.loc[g_sum['sum']==g_sum['size'],'size'].sum()):,}` rows)")
    add(f"- **Mixed-label groups:** `{int(((g_sum['sum']>0)&(g_sum['sum']<g_sum['size'])).sum())}` groups (`{int(g_sum.loc[(g_sum['sum']>0)&(g_sum['sum']<g_sum['size']),'size'].sum())}` rows)")
    add("")

    # 3. All 6 mixed-label groups
    add("## 3. Inspection of All Six Mixed-Label Duplicate Groups (`27` Rows)")
    add("")
    add("> **Action taken:** **None deleted, none relabeled, none split.** Every mixed-label group stays completely intact inside a single split (listed below) so zero near-duplicate text leaks between splits.")
    add("")
    merged = input_df.merge(raw_meta, on="job_id", how="left")
    conflict_notes = {
        "GRP_0079": "Same Dyson Retail Demonstrator role: 7 legit ads carry `has_company_logo=1` (staffing agency); 2 suspicious ads have `logo=0`.",
        "GRP_0146": "Generic copy-pasted 'Data Entry Clerk' HR template reused across both `label=0` and `label=1` postings (all `logo=0`).",
        "GRP_0164": "Workable software-developer template: 5 legit ads (`logo=1`, incl. 'Moxie Labs') vs. 1 suspicious ad (`logo=0`, `job_id=9139`).",
        "GRP_1036": "Near-identical 'Assistant Accountant' text (Jaccard `0.868`), both `logo=0` — likely EMSCAD label noise or flagged duplicate account.",
        "GRP_1208": "Similar 'Brand & Logo Design Contest' text (Jaccard `0.650`): `label=0` has `logo=1`, `label=1` has `logo=0`.",
        "GRP_1306": "Similar sales/appointment text (Jaccard `0.617`): `label=0` has `logo=1`, `label=1` has `logo=0`.",
    }
    add("| Group ID | Rows | Legit (`0`) | Susp. (`1`) | Assigned Split (Fold) | Reason | Key Observation |")
    add("| :--- | ---: | ---: | ---: | :--- | :--- | :--- |")
    for gid in sorted(summary["mixed_label_group_placements"].keys()):
        p = summary["mixed_label_group_placements"][gid]
        reason = str(merged.loc[merged[GROUP_COL] == gid, "group_match_reason"].iloc[0])
        add(
            f"| `{gid}` | {p['rows']} | {p['legit_0']} | {p['suspicious_1']} | "
            f"**`{p['split']}`** (fold `{p['fold']}`) | `{reason}` | {conflict_notes.get(gid, '')} |"
        )
    add("")
    add("### Representative Example Pairs (One Legit vs. One Suspicious per Group)")
    add("")
    for gid in sorted(summary["mixed_label_group_placements"].keys()):
        grp = merged[merged[GROUP_COL] == gid].sort_values([TARGET_COL, "job_id"])
        r0 = grp[grp[TARGET_COL] == 0].iloc[0]
        r1 = grp[grp[TARGET_COL] == 1].iloc[0]
        add(f"- **`{gid}`:**")
        add(f"  - `label=0` (`job_id={int(r0['job_id'])}`, `logo={int(r0['has_company_logo'])}`, title: *{_preview(r0['title'], 55)}*): \"{_preview(r0['message_text'], 135)}\"")
        add(f"  - `label=1` (`job_id={int(r1['job_id'])}`, `logo={int(r1['has_company_logo'])}`, title: *{_preview(r1['title'], 55)}*): \"{_preview(r1['message_text'], 135)}\"")
    add("")
    add("**Important insight:** Across all 6 groups, **all 9 suspicious rows have `has_company_logo=0`**, while 14 of 18 legitimate rows have `has_company_logo=1`. This confirms that some EMSCAD labels depended on *account/poster signals* unavailable to a text-only model — an unavoidable baseline ceiling we should remember during Phase 6 error analysis.")
    add("")

    # 4. Split design & results
    add("## 4. Reproducible Group-Aware Split Design")
    add("")
    add("- **Algorithm:** `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` (scikit-learn `1.10.0`).")
    add("- **Why a single 7-fold `StratifiedGroupKFold`?**")
    add("  - Jointly optimizes class balance across all 7 folds in **one deterministic pass** while keeping every `dup_group_id` strictly inside one fold.")
    add("  - Gives clean **~71.4% / ~14.3% / ~14.3%** proportions (`Folds 2–6` = Train, `Fold 1` = Validation, `Fold 0` = locked Test), leaving ~100+ suspicious rows in both validation and test for reliable precision/recall/PR-AUC.")
    add("  - Rows are sorted by `job_id` before splitting so input file row order never changes results.")
    add("  - **Bonus for Phase 5.2:** Train folds `2..6` also provide ready-made group-aware 5-fold cross-validation if needed without ever touching Validation or Test!")
    add("")
    add("### Split Distribution Summary")
    add("")
    add("| Split | Folds | Rows | % Rows | Groups | % Groups | Legit (`0`) | Susp. (`1`) | Susp. % | Largest Group | Conflict Groups (Rows) |")
    add("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    fold_labels = {"train": "`2–6`", "validation": "`1`", "test": "`0`"}
    for name in ("train", "validation", "test"):
        s = summary["splits"][name]
        cg = ", ".join(s["conflict_groups"]) if s["conflict_groups"] else "none"
        add(
            f"| **`{name}`** | {fold_labels[name]} | {s['rows']:,} | {s['pct_of_rows']:.2f}% | "
            f"{s['groups']:,} | {s['pct_of_groups']:.2f}% | {s['legit_0']:,} | {s['suspicious_1']:,} | "
            f"**{s['suspicious_pct']:.2f}%** | {s['largest_group_size']} | {cg} ({s['conflict_rows']}) |"
        )
    add(
        f"| **Total** | `0–6` | **{summary['total_rows']:,}** | **100.00%** | "
        f"**{summary['total_groups']:,}** | **100.00%** | **{summary['total_legit_0']:,}** | "
        f"**{summary['total_suspicious_1']:,}** | **{summary['overall_suspicious_pct']:.2f}%** | `216` | `6` groups (`27` rows) |"
    )
    add("")

    add("### Per-Fold Breakdown (All 7 Folds)")
    add("")
    add("| Fold | Split | Rows | Groups | Legit (`0`) | Susp. (`1`) | Susp. % |")
    add("| :---: | :--- | ---: | ---: | ---: | ---: | ---: |")
    for fi in summary["folds"]:
        add(
            f"| `{fi['fold']}` | `{fi['split']}` | {fi['rows']:,} | {fi['groups']:,} | "
            f"{fi['legit_0']:,} | {fi['suspicious_1']:,} | {fi['suspicious_pct']:.2f}% |"
        )
    add("")

    # 5. Limitations
    add("## 5. Limitations Caused by Group Sizes & Class Imbalance")
    add("")
    add("1. **Uneven split sizes:** Because `StratifiedGroupKFold` greedily assigns entire groups (largest groups up to `216` rows first, e.g., `GRP_0001`), row counts differ slightly from exact `71.4% / 14.3% / 14.3%` even when group counts are balanced.")
    add("2. **Small minority counts in validation & test:** With only `~100` suspicious postings in validation and `~100` in test, **every single false negative changes recall by roughly `~1.0` percentage point**. Report exact confusion-matrix counts alongside percentages.")
    add("3. **Mixed-label groups create an irreducible error floor:** A split cannot put `label=0` in train and `label=1` in test for the same template without leaking text. Whichever split holds `GRP_0079`, `GRP_0146`, `GRP_0164`, `GRP_1036`, `GRP_1208`, or `GRP_1306` will naturally contain near-identical text with opposite labels.")
    add("4. **Shuffle limitation in `StratifiedGroupKFold`:** Per scikit-learn documentation, shuffling only reorders groups with approximately the same class distribution; large pure-class groups are still placed greedily first.")
    add("5. **EMSCAD historical/domain gap:** All splits come from 2012–2014 job-board postings — strong validation/test scores do not guarantee generalization to modern WhatsApp/Telegram internship or placement scams.")
    add("")

    # 6. Leakage-prevention contract
    add("## 6. Leakage-Prevention Contract (for Phase 5.2+)")
    add("")
    add("- **Zero group overlap verified:** `train ∩ validation = ∅`, `train ∩ test = ∅`, `validation ∩ test = ∅`.")
    add("- **TF-IDF fitting rule:** Fit vectorizers and classifiers **exclusively on `split == 'train'`** (or inside CV train folds of `train`).")
    add("- **Validation rule:** Use `split == 'validation'` for model comparison, regularization (`C`, `alpha`), and decision-threshold tuning.")
    add("- **Locked Test rule:** Do **NOT** touch `split == 'test'` (Fold `0`) until Phase 5.2 final evaluation after selecting models/hyperparameters.")
    add("")

    # 7. Output files
    add("## 7. Generated Phase 5.1 Artifacts")
    add("")
    add("- `src/data/create_splits.py` — Reusable group-aware split script.")
    add("- `tests/test_splits.py` — Automated tests for group leakage, mixed-label integrity, class preservation, and reproducibility.")
    add("- `data/processed/split_assignments.csv` — Lightweight `job_id → fold / split` manifest (ignored by Git).")
    add("- `reports/phase5_1_split_summary.json` — Machine-readable split stats and hashes (tracked).")
    add("- `reports/phase5_1_split_report.md` — This report.")
    add("")

    SPLIT_REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    try:
        if not NORMALIZED_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Normalized dataset not found: {NORMALIZED_DATA_PATH}. Run Phase 4 audit first."
            )
        print(f"Loading normalized dataset (read-only): {NORMALIZED_DATA_PATH}")
        df = pd.read_csv(NORMALIZED_DATA_PATH)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns: {missing}")

        raw_meta = pd.read_csv(RAW_DATA_PATH)[["job_id", "title", "has_company_logo"]]

        assignments = create_group_aware_splits(df)
        summary = compute_split_summary(assignments, df)

        SPLIT_ASSIGNMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(SPLIT_ASSIGNMENTS_PATH, index=False)

        SPLIT_SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLIT_SUMMARY_JSON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        write_markdown_report(df, raw_meta, assignments, summary)

        print("\n--- Split Summary (Zero Group Leakage Verified) ---")
        for name in ("train", "validation", "test"):
            s = summary["splits"][name]
            print(
                f"  {name:10s}: {s['rows']:6,} rows ({s['pct_of_rows']:5.2f}%) | "
                f"{s['groups']:5,} groups | legit={s['legit_0']:5,} | "
                f"susp={s['suspicious_1']:3,} ({s['suspicious_pct']:.2f}%) | "
                f"conflicts={len(s['conflict_groups'])} groups ({s['conflict_rows']} rows)"
            )
        print(f"\nSaved split manifest : {SPLIT_ASSIGNMENTS_PATH}")
        print(f"Saved JSON summary   : {SPLIT_SUMMARY_JSON_PATH}")
        print(f"Saved split report   : {SPLIT_REPORT_MD_PATH}")
        print("Raw and normalized CSVs were NOT modified. No model was trained.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

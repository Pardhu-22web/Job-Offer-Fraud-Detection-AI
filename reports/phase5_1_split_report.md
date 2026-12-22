# Phase 5.1: Dataset Inspection & Leakage-Safe Split Report

> **Status:** Split prepared and verified. **No TF-IDF vectorizer was fitted and NO classification model was trained.** Stopping for review and approval before Phase 5.2.

## 1. Dataset Schema & Column Verification

Confirmed exact file and column names before splitting:
- **Source file used (read-only):** `data/processed/recruitment_messages_normalized.csv` (`15,872 × 15`) — contains every column from `recruitment_messages_grouped.csv` (`15,872 × 14`) **plus** `normalized_text`.
- **Target column:** `label` (`int64`, `0` = legitimate-looking [`15,159`, `95.51%`], `1` = suspicious [`713`, `4.49%`]), mapped from raw EMSCAD's `fraudulent` column.
- **Group column:** `dup_group_id` (`11,569` unique groups; `0` nulls).
- **Input SHA-256:** `219EFACA4CFDF16BD02A1044FA5EEDFD783810B092A818CD496606DEF0CDCAE7`

| Column | Dtype | Nulls | Role |
| :--- | :--- | ---: | :--- |
| `job_id` | `int64` | 0 | Traceability ID (join key) |
| `message_text` | `str` | 0 | Original untouched text (for audit & Phase 7/11 checks) |
| `label` | `int64` | 0 | Binary target (`0` legit, `1` suspicious) |
| `category` | `str` | 0 | Provenance / Phase 3 audit metadata |
| `source_type` | `str` | 0 | Provenance / Phase 3 audit metadata |
| `source_name` | `str` | 0 | Provenance / Phase 3 audit metadata |
| `dup_group_id` | `str` | 0 | Leakage-safe group key (Phase 3) |
| `dup_group_size` | `int64` | 0 | Provenance / Phase 3 audit metadata |
| `is_near_dup_group` | `bool` | 0 | Provenance / Phase 3 audit metadata |
| `group_legit_count` | `int64` | 0 | Provenance / Phase 3 audit metadata |
| `group_suspicious_count` | `int64` | 0 | Provenance / Phase 3 audit metadata |
| `group_has_label_conflict` | `bool` | 0 | Mixed-label review flag (`6` groups / `27` rows) |
| `group_match_reason` | `str` | 0 | Provenance / Phase 3 audit metadata |
| `max_jaccard_in_group` | `float64` | 0 | Provenance / Phase 3 audit metadata |
| `normalized_text` | `str` | 0 | Phase 4 `balanced` text input for baseline models |

## 2. Duplicate Group Distribution (`11,569` Groups)

| Group Size Bucket | Groups | Rows | % of All Rows |
| :--- | ---: | ---: | ---: |
| `1 (singleton)` | 9,850 | 9,850 | 62.06% |
| `2` | 1,114 | 2,228 | 14.04% |
| `3–5` | 434 | 1,549 | 9.76% |
| `6–10` | 111 | 804 | 5.07% |
| `11–50` | 57 | 1,018 | 6.41% |
| `51–216` | 3 | 423 | 2.67% |

- **Pure legitimate groups:** `11,050` groups (`15,141` rows)
- **Pure suspicious groups:** `513` groups (`704` rows)
- **Mixed-label groups:** `6` groups (`27` rows)

## 3. Inspection of All Six Mixed-Label Duplicate Groups (`27` Rows)

> **Action taken:** **None deleted, none relabeled, none split.** Every mixed-label group stays completely intact inside a single split (listed below) so zero near-duplicate text leaks between splits.

| Group ID | Rows | Legit (`0`) | Susp. (`1`) | Assigned Split (Fold) | Reason | Key Observation |
| :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| `GRP_0079` | 9 | 7 | 2 | **`train`** (fold `6`) | `jaccard_and_exact_desc` | Same Dyson Retail Demonstrator role: 7 legit ads carry `has_company_logo=1` (staffing agency); 2 suspicious ads have `logo=0`. |
| `GRP_0146` | 6 | 3 | 3 | **`train`** (fold `4`) | `jaccard_and_exact_desc` | Generic copy-pasted 'Data Entry Clerk' HR template reused across both `label=0` and `label=1` postings (all `logo=0`). |
| `GRP_0164` | 6 | 5 | 1 | **`train`** (fold `3`) | `jaccard_and_exact_desc` | Workable software-developer template: 5 legit ads (`logo=1`, incl. 'Moxie Labs') vs. 1 suspicious ad (`logo=0`, `job_id=9139`). |
| `GRP_1036` | 2 | 1 | 1 | **`train`** (fold `5`) | `jaccard_5w` | Near-identical 'Assistant Accountant' text (Jaccard `0.868`), both `logo=0` — likely EMSCAD label noise or flagged duplicate account. |
| `GRP_1208` | 2 | 1 | 1 | **`test`** (fold `0`) | `jaccard_5w` | Similar 'Brand & Logo Design Contest' text (Jaccard `0.650`): `label=0` has `logo=1`, `label=1` has `logo=0`. |
| `GRP_1306` | 2 | 1 | 1 | **`train`** (fold `6`) | `jaccard_5w` | Similar sales/appointment text (Jaccard `0.617`): `label=0` has `logo=1`, `label=1` has `logo=0`. |

### Representative Example Pairs (One Legit vs. One Suspicious per Group)

- **`GRP_0079`:**
  - `label=0` (`job_id=2741`, `logo=1`, title: *Demonstrator*): "Demonstrator As one of the world’s leading staffing companies, our primary objective is clear-cut: To perfectly align the best peopl..."
  - `label=1` (`job_id=3147`, `logo=0`, title: *Bilingual Retail Demonstrator*): "Bilingual Retail Demonstrator Dyson demonstrators work part-time as members of the Field Sales team to engage consumers in an energe..."
- **`GRP_0146`:**
  - `label=0` (`job_id=1659`, `logo=0`, title: *Data Entry*): "Data Entry Prepares source data for computer entry by compiling and sorting information; establishing entry priorities. •Processes c..."
  - `label=1` (`job_id=1923`, `logo=0`, title: *Data entry*): "Data entry Data Entry ClerkData Entry Clerk Job Purpose: Maintains database by entering new and updated customer and account informa..."
- **`GRP_0164`:**
  - `label=0` (`job_id=9318`, `logo=1`, title: *Rails Developer*): "Rails Developer Workable is a venture-backed startup making cloud-based recruitment software for fast-growing companies around the w..."
  - `label=1` (`job_id=9139`, `logo=0`, title: *Front-End/JavaScript Engineer*): "Front-End/JavaScript Engineer Workable is a product-driven software company. With thousands of enterprise users and millions in vent..."
- **`GRP_1036`:**
  - `label=0` (`job_id=4084`, `logo=0`, title: *Accounting Assistant*): "Accounting Assistant We know your career is among the most important things in your life. Our company is currently seeking a Assista..."
  - `label=1` (`job_id=17745`, `logo=0`, title: *Required Assistant Accountant*): "Required Assistant Accountant We know your career is among the most important things in your life. Our company is currently seeking..."
- **`GRP_1208`:**
  - `label=0` (`job_id=6523`, `logo=1`, title: *Brand & Logo Design Contest!!!*): "Brand & Logo Design Contest!!! Insight Riot! is a Digital Marketing Company that helps businesses understand and execute Lead Genera..."
  - `label=1` (`job_id=17741`, `logo=0`, title: *Brand & Logo Design Contest*): "Brand & Logo Design Contest Calling all hungry, young &amp; fresh designers!!!! We want you for a brand &amp; logo design contest. L..."
- **`GRP_1306`:**
  - `label=0` (`job_id=9029`, `logo=1`, title: *Appointment coordinator*): "Appointment coordinator We are testing a new program that allows people with a driven attitude to partner with a industry leader in..."
  - `label=1` (`job_id=8058`, `logo=0`, title: *Marketing/sales Coordinator*): "Marketing/sales Coordinator DESCRIPTIONWho doesn’t want a competitive compensation package AND the opportunity to work with a compan..."

**Important insight:** Across all 6 groups, **all 9 suspicious rows have `has_company_logo=0`**, while 14 of 18 legitimate rows have `has_company_logo=1`. This confirms that some EMSCAD labels depended on *account/poster signals* unavailable to a text-only model — an unavoidable baseline ceiling we should remember during Phase 6 error analysis.

## 4. Reproducible Group-Aware Split Design

- **Algorithm:** `StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)` (scikit-learn `1.10.0`).
- **Why a single 7-fold `StratifiedGroupKFold`?**
  - Jointly optimizes class balance across all 7 folds in **one deterministic pass** while keeping every `dup_group_id` strictly inside one fold.
  - Gives clean **~71.4% / ~14.3% / ~14.3%** proportions (`Folds 2–6` = Train, `Fold 1` = Validation, `Fold 0` = locked Test), leaving ~100+ suspicious rows in both validation and test for reliable precision/recall/PR-AUC.
  - Rows are sorted by `job_id` before splitting so input file row order never changes results.
  - **Bonus for Phase 5.2:** Train folds `2..6` also provide ready-made group-aware 5-fold cross-validation if needed without ever touching Validation or Test!

### Split Distribution Summary

| Split | Folds | Rows | % Rows | Groups | % Groups | Legit (`0`) | Susp. (`1`) | Susp. % | Largest Group | Conflict Groups (Rows) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`train`** | `2–6` | 11,338 | 71.43% | 8,273 | 71.51% | 10,828 | 510 | **4.50%** | 54 | GRP_0079, GRP_0146, GRP_0164, GRP_1036, GRP_1306 (25) |
| **`validation`** | `1` | 2,266 | 14.28% | 1,651 | 14.27% | 2,165 | 101 | **4.46%** | 153 | none (0) |
| **`test`** | `0` | 2,268 | 14.29% | 1,645 | 14.22% | 2,166 | 102 | **4.50%** | 216 | GRP_1208 (2) |
| **Total** | `0–6` | **15,872** | **100.00%** | **11,569** | **100.00%** | **15,159** | **713** | **4.49%** | `216` | `6` groups (`27` rows) |

### Per-Fold Breakdown (All 7 Folds)

| Fold | Split | Rows | Groups | Legit (`0`) | Susp. (`1`) | Susp. % |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `0` | `test` | 2,268 | 1,645 | 2,166 | 102 | 4.50% |
| `1` | `validation` | 2,266 | 1,651 | 2,165 | 101 | 4.46% |
| `2` | `train` | 2,266 | 1,651 | 2,165 | 101 | 4.46% |
| `3` | `train` | 2,266 | 1,655 | 2,165 | 101 | 4.46% |
| `4` | `train` | 2,272 | 1,655 | 2,168 | 104 | 4.58% |
| `5` | `train` | 2,267 | 1,656 | 2,165 | 102 | 4.50% |
| `6` | `train` | 2,267 | 1,656 | 2,165 | 102 | 4.50% |

## 5. Limitations Caused by Group Sizes & Class Imbalance

1. **Uneven split sizes:** Because `StratifiedGroupKFold` greedily assigns entire groups (largest groups up to `216` rows first, e.g., `GRP_0001`), row counts differ slightly from exact `71.4% / 14.3% / 14.3%` even when group counts are balanced.
2. **Small minority counts in validation & test:** With only `~100` suspicious postings in validation and `~100` in test, **every single false negative changes recall by roughly `~1.0` percentage point**. Report exact confusion-matrix counts alongside percentages.
3. **Mixed-label groups create an irreducible error floor:** A split cannot put `label=0` in train and `label=1` in test for the same template without leaking text. Whichever split holds `GRP_0079`, `GRP_0146`, `GRP_0164`, `GRP_1036`, `GRP_1208`, or `GRP_1306` will naturally contain near-identical text with opposite labels.
4. **Shuffle limitation in `StratifiedGroupKFold`:** Per scikit-learn documentation, shuffling only reorders groups with approximately the same class distribution; large pure-class groups are still placed greedily first.
5. **EMSCAD historical/domain gap:** All splits come from 2012–2014 job-board postings — strong validation/test scores do not guarantee generalization to modern WhatsApp/Telegram internship or placement scams.

## 6. Leakage-Prevention Contract (for Phase 5.2+)

- **Zero group overlap verified:** `train ∩ validation = ∅`, `train ∩ test = ∅`, `validation ∩ test = ∅`.
- **TF-IDF fitting rule:** Fit vectorizers and classifiers **exclusively on `split == 'train'`** (or inside CV train folds of `train`).
- **Validation rule:** Use `split == 'validation'` for model comparison, regularization (`C`, `alpha`), and decision-threshold tuning.
- **Locked Test rule:** Do **NOT** touch `split == 'test'` (Fold `0`) until Phase 5.2 final evaluation after selecting models/hyperparameters.

## 7. Generated Phase 5.1 Artifacts

- `src/data/create_splits.py` — Reusable group-aware split script.
- `tests/test_splits.py` — Automated tests for group leakage, mixed-label integrity, class preservation, and reproducibility.
- `data/processed/split_assignments.csv` — Lightweight `job_id → fold / split` manifest (ignored by Git).
- `reports/phase5_1_split_summary.json` — Machine-readable split stats and hashes (tracked).
- `reports/phase5_1_split_report.md` — This report.

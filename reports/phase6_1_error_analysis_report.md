# Phase 6.1: Validation-Only Baseline Error Analysis Report

> **Privacy & Isolation Guarantee:** This report contains **zero raw or shortened recruitment message previews** — only `job_id`s, `dup_group_id`s, aggregate counts, numeric scores/margins, boolean diagnostic flags, and privacy-filtered 1–2 token vocabulary feature attributions (pattern-redacted + rare-term suppressed above train IDF `6.2`).
>
> **Test-fold isolation:** Both normalized and raw source CSVs are unindexed flat files, so chunked loading transiently parses non-validation rows (`11,338` train rows and `2,268` test fold `0` rows in normalized CSV; `11,338` train and `2,268` test fold `0` rows in raw CSV when enabled) into per-chunk buffers strictly to filter by `job_id`, then discards them immediately. Test fold `0` never enters the retained analysis DataFrame (`0` rows), model inputs, predictions, diagnostics, or reports. All numbers come strictly from **Validation fold `1`** (`2,266` rows, `1,651` groups, `101` suspicious). No model was trained, tuned, or modified; default thresholds (`0.5` for `predict_proba`, `0.0` for `decision_function`) remain unchanged.

## 1. Exact Reproduction of Phase 5.2 Validation Results

All six saved pipelines in `models/baselines/*.joblib` were loaded through an allowlisted validator, verified fitted (`analyzer='word'`, `vocab_size=50,000`), and evaluated without retraining against `reports/phase5_2_baseline_metrics.json`. Every confusion count matched **exactly** and every floating-point metric matched within `1e-9`.

| Model | Score Type | TN | FP | FN | TP | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC | ROC-AUC | Match |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dummy_most_frequent` | `predict_proba` | 2,165 | 0 | **101** | **0** | 0.000 | 0.000 | 0.000 | 0.045 | 0.500 | **EXACT** |
| `logreg_default` | `predict_proba` | 2,165 | 0 | **76** | **25** | 1.000 | 0.248 | 0.397 | 0.791 | 0.972 | **EXACT** |
| `logreg_balanced` | `predict_proba` | 2,135 | 30 | **25** | **76** | 0.717 | 0.752 | 0.734 | 0.814 | 0.976 | **EXACT** |
| `multinomial_nb` | `predict_proba` | 2,164 | 1 | **92** | **9** | 0.900 | 0.089 | 0.162 | 0.484 | 0.900 | **EXACT** |
| `linear_svc_default` | `decision_function` | 2,162 | 3 | **51** | **50** | 0.943 | 0.495 | 0.649 | 0.824 | 0.972 | **EXACT** |
| `linear_svc_balanced` | `decision_function` | 2,160 | 5 | **39** | **62** | 0.925 | 0.614 | 0.738 | 0.824 | 0.974 | **EXACT** |

## 2. Score / Margin Distributions by Outcome Bucket

*(Probability scores and LinearSVC decision margins are shown in separate tables — never compared as equivalent probabilities.)*

### LogReg (balanced) — `predict_proba`, threshold `0.5`

| Bucket | Count | Min | p10 | Median | p90 | Max | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TN` | 2,135 | 0.0122 | 0.0302 | 0.0695 | 0.2243 | 0.4986 | 0.1020 |
| `FP` | 30 | 0.5044 | 0.5122 | 0.5816 | 0.7501 | 0.8165 | 0.6048 |
| `FN` | 25 | 0.0936 | 0.1705 | 0.2876 | 0.4734 | 0.4933 | 0.3072 |
| `TP` | 76 | 0.5186 | 0.5875 | 0.8948 | 0.9739 | 0.9932 | 0.8160 |

### LinearSVC (balanced) — `decision_function` margin, threshold `0.0`

| Bucket | Count | Min | p10 | Median | p90 | Max | Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `TN` | 2,160 | -1.8175 | -1.3820 | -1.1238 | -0.7486 | -0.0192 | -1.0849 |
| `FP` | 5 | 0.1115 | 0.1349 | 0.2356 | 0.3401 | 0.3689 | 0.2366 |
| `FN` | 39 | -1.0439 | -0.8644 | -0.4541 | -0.0404 | -0.0299 | -0.4498 |
| `TP` | 62 | 0.0058 | 0.1861 | 0.8213 | 1.1980 | 1.6907 | 0.7657 |

## 3. Cross-Model Error Overlap (5 Non-Dummy Baselines)

### `logreg_balanced` vs. `linear_svc_balanced` Agreement Matrix

| Category | Count | Interpretation |
| :--- | ---: | :--- |
| Both `FN` | **25** | Missed by both leading balanced baselines |
| Only `logreg_balanced` `FN` (SVC caught) | 0 | Margin model catches, balanced LogReg misses |
| Only `linear_svc_balanced` `FN` (LogReg caught) | 14 | Balanced LogReg catches, margin model misses |
| Both `TP` | 62 | Caught by both leading balanced baselines |
| Both `FP` | **5** | Legitimate rows flagged by both |
| Only `logreg_balanced` `FP` | 25 | Extra false alarms from higher-recall LogReg |
| Only `linear_svc_balanced` `FP` | 0 | False alarms unique to LinearSVC |
| Both `TN` | 2,135 | Correctly cleared by both |

- **Suspicious rows missed by ALL 5 non-dummy models:** **25 / 101** (across `21` unique groups)
- **Suspicious rows caught by ALL 5 non-dummy models:** `9` / 101
- **Legitimate rows flagged by ≥ 2 of 5 non-dummy models:** `5` / 2,165 (across `5` unique groups)

## 4. Errors by Raw Message Length (Words)

*(With only `101` suspicious validation rows, report raw counts alongside percentages so small bins are not over-interpreted.)*

### LogReg (balanced)

| Raw Word Bin | Rows (`n`) | Legit (`0`) | Susp. (`1`) | TN | FP | FN | TP | FN Rate | FPR | FN Groups | FP Groups |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<50` | 19 | 13 | 6 | 12 | 1 | **2** | 4 | 33.3% | 7.7% | 2 | 1 |
| `50-149` | 194 | 179 | 15 | 166 | 13 | **3** | 12 | 20.0% | 7.3% | 3 | 13 |
| `150-299` | 541 | 508 | 33 | 495 | 13 | **10** | 23 | 30.3% | 2.6% | 7 | 13 |
| `300-599` | 1,252 | 1,217 | 35 | 1,214 | 3 | **8** | 27 | 22.9% | 0.2% | 8 | 3 |
| `600+` | 260 | 248 | 12 | 248 | 0 | **2** | 10 | 16.7% | 0.0% | 2 | 0 |

### LinearSVC (balanced)

| Raw Word Bin | Rows (`n`) | Legit (`0`) | Susp. (`1`) | TN | FP | FN | TP | FN Rate | FPR | FN Groups | FP Groups |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `<50` | 19 | 13 | 6 | 12 | 1 | **4** | 2 | 66.7% | 7.7% | 4 | 1 |
| `50-149` | 194 | 179 | 15 | 178 | 1 | **4** | 11 | 26.7% | 0.6% | 4 | 1 |
| `150-299` | 541 | 508 | 33 | 505 | 3 | **17** | 16 | 51.5% | 0.6% | 12 | 3 |
| `300-599` | 1,252 | 1,217 | 35 | 1,217 | 0 | **12** | 23 | 34.3% | 0.0% | 10 | 0 |
| `600+` | 260 | 248 | 12 | 248 | 0 | **2** | 10 | 16.7% | 0.0% | 2 | 0 |

## 5. Errors by Text Characteristics & Raw Diagnostic Flags

> **Diagnostic-only note:** `raw_*` columns (`raw_company_profile_missing`, `raw_has_company_logo`, etc.) were joined strictly by validation `job_id`s from `data/raw/fake_job_postings.csv` as boolean flags to understand the text-only ceiling — they are **NOT** features in the baseline models.

### LogReg (balanced) (`Flag = True` vs. `Flag = False`)

| Diagnostic Flag | State | Legit (`0`) | Susp. (`1`) | FP | FN | FN Rate | FPR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing raw company_profile | `True` | 358 | 68 | 22 | **21** | 30.9% | 6.1% |
| Missing raw company_profile | `False` | 1,807 | 33 | 8 | **4** | 12.1% | 0.4% |
| Missing raw requirements | `True` | 297 | 17 | 6 | **5** | 29.4% | 2.0% |
| Missing raw requirements | `False` | 1,868 | 84 | 24 | **20** | 23.8% | 1.3% |
| Missing raw benefits | `True` | 1,037 | 53 | 12 | **14** | 26.4% | 1.2% |
| Missing raw benefits | `False` | 1,128 | 48 | 18 | **11** | 22.9% | 1.6% |
| Missing raw salary_range | `True` | 1,837 | 79 | 21 | **17** | 21.5% | 1.1% |
| Missing raw salary_range | `False` | 328 | 22 | 9 | **8** | 36.4% | 2.7% |
| Has company logo (raw) | `True` | 1,790 | 33 | 10 | **4** | 12.1% | 0.6% |
| Has company logo (raw) | `False` | 375 | 68 | 20 | **21** | 30.9% | 5.3% |
| Has screening questions (raw) | `True` | 998 | 16 | 6 | **3** | 18.8% | 0.6% |
| Has screening questions (raw) | `False` | 1,167 | 85 | 24 | **22** | 25.9% | 2.1% |
| Telecommuting flag (raw) | `True` | 101 | 7 | 4 | **4** | 57.1% | 4.0% |
| Telecommuting flag (raw) | `False` | 2,064 | 94 | 26 | **21** | 22.3% | 1.3% |
| Contains __url__ | `True` | 568 | 41 | 1 | **2** | 4.9% | 0.2% |
| Contains __url__ | `False` | 1,597 | 60 | 29 | **23** | 38.3% | 1.8% |
| Contains __email__ | `True` | 110 | 12 | 2 | **2** | 16.7% | 1.8% |
| Contains __email__ | `False` | 2,055 | 89 | 28 | **23** | 25.8% | 1.4% |
| Contains __phone__ | `True` | 43 | 7 | 1 | **0** | 0.0% | 2.3% |
| Contains __phone__ | `False` | 2,122 | 94 | 29 | **25** | 26.6% | 1.4% |
| Contains currency symbol | `True` | 297 | 23 | 9 | **1** | 4.3% | 3.0% |
| Contains currency symbol | `False` | 1,868 | 78 | 21 | **24** | 30.8% | 1.1% |
| Contains % symbol | `True` | 245 | 9 | 3 | **1** | 11.1% | 1.2% |
| Contains % symbol | `False` | 1,920 | 92 | 27 | **24** | 26.1% | 1.4% |
| Contains !! or ?? | `True` | 26 | 3 | 0 | **0** | 0.0% | 0.0% |
| Contains !! or ?? | `False` | 2,139 | 98 | 30 | **25** | 25.5% | 1.4% |
| Raw HTML entity | `True` | 957 | 53 | 11 | **3** | 5.7% | 1.1% |
| Raw HTML entity | `False` | 1,208 | 48 | 19 | **22** | 45.8% | 1.6% |
| Raw HTML tag | `False` | 2,165 | 101 | 30 | **25** | 24.8% | 1.4% |
| Raw EMSCAD placeholder | `True` | 636 | 49 | 4 | **4** | 8.2% | 0.6% |
| Raw EMSCAD placeholder | `False` | 1,529 | 52 | 26 | **21** | 40.4% | 1.7% |

### LinearSVC (balanced) (`Flag = True` vs. `Flag = False`)

| Diagnostic Flag | State | Legit (`0`) | Susp. (`1`) | FP | FN | FN Rate | FPR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Missing raw company_profile | `True` | 358 | 68 | 4 | **34** | 50.0% | 1.1% |
| Missing raw company_profile | `False` | 1,807 | 33 | 1 | **5** | 15.2% | 0.1% |
| Missing raw requirements | `True` | 297 | 17 | 1 | **8** | 47.1% | 0.3% |
| Missing raw requirements | `False` | 1,868 | 84 | 4 | **31** | 36.9% | 0.2% |
| Missing raw benefits | `True` | 1,037 | 53 | 3 | **22** | 41.5% | 0.3% |
| Missing raw benefits | `False` | 1,128 | 48 | 2 | **17** | 35.4% | 0.2% |
| Missing raw salary_range | `True` | 1,837 | 79 | 3 | **27** | 34.2% | 0.2% |
| Missing raw salary_range | `False` | 328 | 22 | 2 | **12** | 54.5% | 0.6% |
| Has company logo (raw) | `True` | 1,790 | 33 | 1 | **5** | 15.2% | 0.1% |
| Has company logo (raw) | `False` | 375 | 68 | 4 | **34** | 50.0% | 1.1% |
| Has screening questions (raw) | `True` | 998 | 16 | 1 | **4** | 25.0% | 0.1% |
| Has screening questions (raw) | `False` | 1,167 | 85 | 4 | **35** | 41.2% | 0.3% |
| Telecommuting flag (raw) | `True` | 101 | 7 | 1 | **4** | 57.1% | 1.0% |
| Telecommuting flag (raw) | `False` | 2,064 | 94 | 4 | **35** | 37.2% | 0.2% |
| Contains __url__ | `True` | 568 | 41 | 1 | **3** | 7.3% | 0.2% |
| Contains __url__ | `False` | 1,597 | 60 | 4 | **36** | 60.0% | 0.3% |
| Contains __email__ | `True` | 110 | 12 | 0 | **2** | 16.7% | 0.0% |
| Contains __email__ | `False` | 2,055 | 89 | 5 | **37** | 41.6% | 0.2% |
| Contains __phone__ | `True` | 43 | 7 | 0 | **0** | 0.0% | 0.0% |
| Contains __phone__ | `False` | 2,122 | 94 | 5 | **39** | 41.5% | 0.2% |
| Contains currency symbol | `True` | 297 | 23 | 1 | **4** | 17.4% | 0.3% |
| Contains currency symbol | `False` | 1,868 | 78 | 4 | **35** | 44.9% | 0.2% |
| Contains % symbol | `True` | 245 | 9 | 0 | **2** | 22.2% | 0.0% |
| Contains % symbol | `False` | 1,920 | 92 | 5 | **37** | 40.2% | 0.3% |
| Contains !! or ?? | `True` | 26 | 3 | 0 | **1** | 33.3% | 0.0% |
| Contains !! or ?? | `False` | 2,139 | 98 | 5 | **38** | 38.8% | 0.2% |
| Raw HTML entity | `True` | 957 | 53 | 1 | **10** | 18.9% | 0.1% |
| Raw HTML entity | `False` | 1,208 | 48 | 4 | **29** | 60.4% | 0.3% |
| Raw HTML tag | `False` | 2,165 | 101 | 5 | **39** | 38.6% | 0.2% |
| Raw EMSCAD placeholder | `True` | 636 | 49 | 1 | **5** | 10.2% | 0.2% |
| Raw EMSCAD placeholder | `False` | 1,529 | 52 | 4 | **34** | 65.4% | 0.3% |

## 6. Duplicate Group Concentration (Row vs. Group Level)

Validation fold `1` has **`0` mixed-label conflict groups**, so none of its errors come from Phase 3 conflict groups. Its largest duplicate group has `153` rows, so both row counts and group counts are checked below.

### LogReg (balanced)
- Groups with ≥1 FN: **`21`** | Groups with ≥1 FP: **`30`**

| Group Size Bucket | Rows (`n`) | Groups | Legit (`0`) | Susp. (`1`) | FP (Rows/Grps) | FN (Rows/Grps) | FN Rate | FPR |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `1 (singleton)` | 1,408 | 1,408 | 1,349 | 59 | 29 / 29 | 17 / 17 | 28.8% | 2.1% |
| `2-5` | 543 | 222 | 507 | 36 | 0 / 0 | 8 / 4 | 22.2% | 0.0% |
| `6-20` | 162 | 20 | 156 | 6 | 1 / 1 | 0 / 0 | 0.0% | 0.6% |
| `21+` | 153 | 1 | 153 | 0 | 0 / 0 | 0 / 0 | n/a | 0.0% |

- Top FN groups: `GRP_0439` (FN=3/3), `GRP_1239` (FN=2/2), `GRP_1400` (FN=2/2), `GRP_0945` (FN=1/2), `SGL_00064` (FN=1/1)
- Top FP groups: `GRP_0051` (FP=1/12), `SGL_00117` (FP=1/1), `SGL_00133` (FP=1/1), `SGL_00207` (FP=1/1), `SGL_00630` (FP=1/1)

### LinearSVC (balanced)
- Groups with ≥1 FN: **`31`** | Groups with ≥1 FP: **`5`**

| Group Size Bucket | Rows (`n`) | Groups | Legit (`0`) | Susp. (`1`) | FP (Rows/Grps) | FN (Rows/Grps) | FN Rate | FPR |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `1 (singleton)` | 1,408 | 1,408 | 1,349 | 59 | 5 / 5 | 25 / 25 | 42.4% | 0.4% |
| `2-5` | 543 | 222 | 507 | 36 | 0 / 0 | 11 / 5 | 30.6% | 0.0% |
| `6-20` | 162 | 20 | 156 | 6 | 0 / 0 | 3 / 1 | 50.0% | 0.0% |
| `21+` | 153 | 1 | 153 | 0 | 0 / 0 | 0 / 0 | n/a | 0.0% |

- Top FN groups: `GRP_0142` (FN=3/6), `GRP_0439` (FN=3/3), `GRP_0945` (FN=2/2), `GRP_1239` (FN=2/2), `GRP_1400` (FN=2/2)
- Top FP groups: `SGL_00117` (FP=1/1), `SGL_02169` (FP=1/1), `SGL_06413` (FP=1/1), `SGL_06804` (FP=1/1), `SGL_09844` (FP=1/1)

## 7. Vocabulary / OOV Rate by Outcome Bucket (`logreg_balanced` Train Vocab)

| Bucket | Count | Mean OOV Rate | Median OOV Rate | p90 OOV Rate | Max OOV Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `TN` | 2,135 | 30.74% | 31.41% | 39.27% | 83.64% |
| `FP` | 30 | 33.22% | 33.84% | 42.18% | 46.11% |
| `FN` | 25 | 38.90% | 36.82% | 50.09% | 55.56% |
| `TP` | 76 | 33.80% | 33.20% | 42.15% | 46.40% |

## 8. Aggregate Linear Feature Drivers (Train-Fitted Weights Only)

*(Individual 1–2 word vocabulary features averaged across FN or FP rows; filtered against contact/URL/hash/numeric patterns and train IDF > `6.2` to suppress rare entity-like terms. **Not** raw message text or previews.)*

- **LogReg (balanced) — Top terms pulling `FN` rows toward `0` (legit):** `it` (8 docs), `financial` (5 docs), `team` (12 docs), `is` (19 docs), `an` (14 docs), `is a` (10 docs), `we` (13 docs), `our` (7 docs) *(suppressed: 1)*
- **LogReg (balanced) — Top terms pulling `FP` rows toward `1` (suspicious):** `assistant` (8 docs), `$` (9 docs), `receptionist` (5 docs), `customer` (13 docs), `data entry` (4 docs), `administrative` (5 docs), `office` (13 docs), `customer service` (8 docs) *(suppressed: 0)*
- **LinearSVC (balanced) — Top terms pulling `FN` rows toward `0` (legit):** `financial` (10 docs), `experience` (22 docs), `is` (29 docs), `an` (20 docs), `will` (23 docs), `our` (13 docs), `are` (24 docs), `on` (24 docs) *(suppressed: 4)*
- **LinearSVC (balanced) — Top terms pulling `FP` rows toward `1` (suspicious):** `assistant` (2 docs), `receptionist` (1 docs), `should` (3 docs), `office manager` (1 docs), `data entry` (1 docs), `high school` (1 docs), `he` (1 docs), `manager` (2 docs) *(suppressed: 4)*

## 9. Highest-Confidence Errors (IDs & Diagnostic Flags Only — Zero Text)

### LogReg (balanced) — `predict_proba`: Top 10 Missed Suspicious (`FN`)

| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Neg. Filtered Terms |
| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `8421` | `SGL_04898` (1) | 0.0936 | 360 | 40.7% | Y | N | 0/0/0 | `solutions`, `analyst`, `that` |
| `1203` | `SGL_00632` (1) | 0.1491 | 431 | 36.1% | Y | N | 0/0/0 | `marketing`, `software`, `solutions` |
| `17663` | `SGL_09735` (1) | 0.1619 | 139 | 43.3% | Y | N | 0/0/0 | `it`, `team`, `understand` |
| `2898` | `GRP_0439` (3) | 0.1834 | 152 | 33.4% | N | Y | 0/0/0 | `financial`, `is an`, `companies` |
| `7945` | `GRP_0439` (3) | 0.1887 | 152 | 33.8% | N | Y | 0/0/0 | `financial`, `is an`, `companies` |
| `145` | `SGL_00064` (1) | 0.2084 | 61 | 38.0% | Y | N | 0/0/0 | `will help`, `their`, `will` |
| `3056` | `GRP_0945` (2) | 0.2139 | 277 | 46.7% | Y | N | 0/0/0 | `government`, `public`, `local` |
| `6364` | `SGL_03743` (1) | 0.2527 | 327 | 37.4% | Y | N | 1/0/0 | `pm`, `record`, `__url__ __url__` |
| `9754` | `GRP_1400` (2) | 0.2528 | 190 | 34.3% | Y | N | 0/0/0 | `digital`, `we`, `know` |
| `6376` | `SGL_03749` (1) | 0.2593 | 600 | 40.6% | Y | N | 0/0/0 | `client`, `order`, `and the` |

### LogReg (balanced) — `predict_proba`: Top 10 False Alarms (`FP`)

| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Pos. Filtered Terms |
| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `11538` | `SGL_06413` (1) | 0.8165 | 189 | 39.0% | Y | N | 1/0/0 | `wellness`, `and holidays`, `discounts` |
| `12242` | `SGL_06804` (1) | 0.8152 | 29 | 26.3% | Y | N | 0/0/0 | `assistant`, `high school`, `school diploma` |
| `262` | `SGL_00117` (1) | 0.7892 | 163 | 26.8% | Y | N | 0/0/0 | `data entry`, `entry`, `customer service` |
| `16639` | `SGL_09213` (1) | 0.7458 | 335 | 28.6% | N | Y | 0/0/0 | `calls`, `immediate`, `operations in` |
| `1200` | `SGL_00630` (1) | 0.7102 | 81 | 28.2% | Y | N | 0/1/0 | `part time`, `$`, `no experience` |
| `1670` | `SGL_00924` (1) | 0.6574 | 118 | 27.3% | Y | N | 0/0/0 | `receptionist`, `data entry`, `entry` |
| `16686` | `SGL_09245` (1) | 0.6399 | 195 | 19.7% | N | Y | 0/0/0 | `operations in`, `information`, `operations` |
| `3813` | `SGL_02195` (1) | 0.6347 | 245 | 36.1% | N | N | 0/0/0 | `data entry`, `administrative`, `assistant` |
| `11263` | `SGL_06276` (1) | 0.6314 | 59 | 28.2% | Y | N | 0/0/0 | `service representative`, `proficient with`, `customer service` |
| `15960` | `SGL_08836` (1) | 0.6218 | 80 | 33.5% | Y | N | 0/0/0 | `$`, `and set`, `reps` |

### LinearSVC (balanced) — `decision_function`: Top 10 Missed Suspicious (`FN`)

| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Neg. Filtered Terms |
| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `8421` | `SGL_04898` (1) | -1.0439 | 360 | 40.7% | Y | N | 0/0/0 | `analyst`, `solutions`, `handling` |
| `17663` | `SGL_09735` (1) | -0.9686 | 139 | 43.3% | Y | N | 0/0/0 | `it`, `understand`, `7` |
| `2898` | `GRP_0439` (3) | -0.9119 | 152 | 33.4% | N | Y | 0/0/0 | `financial`, `companies`, `agency` |
| `1203` | `SGL_00632` (1) | -0.8669 | 431 | 36.1% | Y | N | 0/0/0 | `software`, `experience`, `big` |
| `6376` | `SGL_03749` (1) | -0.8637 | 600 | 40.6% | Y | N | 0/0/0 | `client`, `order`, `exceptional` |
| `7945` | `GRP_0439` (3) | -0.8534 | 152 | 33.8% | N | Y | 0/0/0 | `financial`, `sales representative`, `companies` |
| `3056` | `GRP_0945` (2) | -0.8419 | 277 | 46.7% | Y | N | 0/0/0 | `government`, `local`, `public` |
| `145` | `SGL_00064` (1) | -0.7808 | 61 | 38.0% | Y | N | 0/0/0 | `will help`, `and will`, `will` |
| `9754` | `GRP_1400` (2) | -0.7514 | 190 | 34.3% | Y | N | 0/0/0 | `digital`, `property`, `pass` |
| `6364` | `SGL_03743` (1) | -0.7291 | 327 | 37.4% | Y | N | 1/0/0 | `pm`, `year`, `medical` |

### LinearSVC (balanced) — `decision_function`: Top 10 False Alarms (`FP`)

| `job_id` | `dup_group_id` (size) | Score | Words | OOV% | No Prof. | Logo | URL/Email/Phone | Top Pos. Filtered Terms |
| ---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `12242` | `SGL_06804` (1) | 0.3689 | 29 | 26.3% | Y | N | 0/0/0 | `assistant`, `high school`, `with full` |
| `262` | `SGL_00117` (1) | 0.2969 | 163 | 26.8% | Y | N | 0/0/0 | `data entry`, `entry`, `customer service` |
| `11538` | `SGL_06413` (1) | 0.2356 | 189 | 39.0% | Y | N | 1/0/0 | `wellness`, `discounts`, `and holidays` |
| `3770` | `SGL_02169` (1) | 0.1700 | 173 | 35.0% | N | Y | 0/0/0 | `receptionist`, `office manager`, `assistant` |
| `17870` | `SGL_09844` (1) | 0.1115 | 97 | 38.8% | Y | N | 0/0/0 | `he`, `should`, `de` |

## 10. Artifacts Generated

- `src/evaluation/error_analysis.py` — Read-only validation-only error analysis script
- `tests/test_error_analysis.py` — Unit tests for isolation, metric reproduction, slicing, and privacy
- `reports/phase6_1_error_analysis.json` — Structured metrics/slices/attributions (zero message text)
- `reports/phase6_1_validation_error_slices.csv` — Row-level validation IDs, scores, buckets, numeric flags (zero message text)
- `reports/figures/11_phase6_1_error_score_distributions.png` — Separate probability vs. margin distributions
- `reports/figures/12_phase6_1_errors_by_length_and_cues.png` — Error rates by length and diagnostic flags

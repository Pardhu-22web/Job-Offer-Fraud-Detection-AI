# Phase 6.2 — Experiment E1 Report: Word-Only vs. Combined Word + Character TF-IDF

> **Scope:** Controlled, single-variable comparison of Phase 5.2 word-only TF-IDF `(1, 2)` vs. combined `word (1, 2)` + `char_wb (3, 5)` TF-IDF (`build_combined_tfidf()`), using **only** `LogisticRegression(class_weight="balanced")` and `LinearSVC(class_weight="balanced")` with unchanged Phase 5.2 hyperparameters and default thresholds (`0.5` / `0.0`). No E2/E3/E4 changes were introduced.
>
> **Isolation & anti-leakage:** Primary comparison uses **5-fold group-aware CV strictly inside Train (`folds 2–6`, `11,338` rows, `8,273` groups, `510` suspicious)**. Every vectorizer and classifier is fit independently inside each CV training fold. All four predetermined configs were evaluated **once** on **Validation (`fold 1`, `2,266` rows, `1,651` groups, `101` suspicious)** as a sanity check. Test fold `0` (`2,268` rows) was excluded from fitting, CV, validation evaluation, and reporting (note: `load_train_and_validation_only` transiently reads the full normalized CSV/manifest solely to verify alignment and zero cross-split group overlap before dropping test fold `0`).

## 1. Feature & Classifier Setup

- **Word TF-IDF (`word_only`):** `analyzer='word'`, `ngram_range=(1, 2)`, `min_df=3`, `max_df=0.9`, `max_features=50,000`, `sublinear_tf=True`
- **Combined TF-IDF (`combined_word_char`):** `FeatureUnion` reusing `build_combined_tfidf()` — word `(1, 2)` (`min_df=3`, `max_features=50,000`) + `char_wb (3, 5)` (`min_df=5`, `max_features=50,000`)
- **Classifiers (unchanged from Phase 5.2):** `LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)` (`predict_proba`, threshold `0.5`) and `LinearSVC(class_weight='balanced', random_state=42)` (`decision_function` margin, threshold `0.0` — **not** a calibrated probability)
- **Phase 5.2 baseline reproduction (word-only validation check):**
  - `logreg_balanced`: **EXACT MATCH**
  - `linear_svc_balanced`: **EXACT MATCH**

## 2. Primary Evaluation: 5-Fold Group-Aware CV Inside Train (`folds 2–6`, Mean ± Std)

| Configuration | Score Type | PR-AUC (AP) | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | OOF FN / FP | Fit (s) | Infer (s) | Avg Features (Word / Char) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| **LogReg (balanced)** — `word_only` | `predict_proba` | **0.8026 ± 0.0337** | 0.7461 ± 0.0458 | **0.7489 ± 0.0541** | 0.7453 ± 0.0255 | 0.9663 ± 0.0093 | **128** / 133 | 21.80 ± 0.23 | 3.10 ± 0.54 | 50,000 (50,000 / 0) |
| **LinearSVC (balanced)** — `word_only` | `decision_function` | **0.8337 ± 0.0391** | 0.9201 ± 0.0226 | **0.6587 ± 0.0742** | 0.7661 ± 0.0570 | 0.9681 ± 0.0090 | **174** / 29 | 24.31 ± 0.41 | 3.12 ± 0.54 | 50,000 (50,000 / 0) |
| **LogReg (balanced)** — `combined_word_char` | `predict_proba` | **0.8083 ± 0.0327** | 0.7206 ± 0.0365 | **0.7489 ± 0.0571** | 0.7335 ± 0.0370 | 0.9671 ± 0.0060 | **128** / 149 | 94.24 ± 4.55 | 19.83 ± 3.15 | 100,000 (50,000 / 50,000) |
| **LinearSVC (balanced)** — `combined_word_char` | `decision_function` | **0.8311 ± 0.0384** | 0.8927 ± 0.0293 | **0.6587 ± 0.0406** | 0.7571 ± 0.0263 | 0.9661 ± 0.0086 | **174** / 41 | 110.31 ± 3.55 | 19.91 ± 3.16 | 100,000 (50,000 / 50,000) |

### Per-Fold CV Breakdown (PR-AUC / Recall / Precision / FN / FP)

| Configuration | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Fold 6 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `word_only__logreg_balanced` | AP=0.816<br>R=0.752, P=0.792<br>FN=25, FP=20 | AP=0.805<br>R=0.772, P=0.729<br>FN=23, FP=29 | AP=0.813<br>R=0.798, P=0.675<br>FN=21, FP=40 | AP=0.745<br>R=0.657, P=0.770<br>FN=35, FP=20 | AP=0.833<br>R=0.765, P=0.765<br>FN=24, FP=24 |
| `word_only__linear_svc_balanced` | AP=0.836<br>R=0.693, P=0.959<br>FN=31, FP=3 | AP=0.855<br>R=0.663, P=0.918<br>FN=34, FP=6 | AP=0.858<br>R=0.702, P=0.912<br>FN=31, FP=7 | AP=0.765<br>R=0.529, P=0.900<br>FN=48, FP=6 | AP=0.855<br>R=0.706, P=0.911<br>FN=30, FP=7 |
| `combined_word_char__logreg_balanced` | AP=0.827<br>R=0.752, P=0.768<br>FN=25, FP=23 | AP=0.818<br>R=0.782, P=0.752<br>FN=22, FP=26 | AP=0.830<br>R=0.808, P=0.694<br>FN=20, FP=37 | AP=0.751<br>R=0.657, P=0.698<br>FN=35, FP=29 | AP=0.817<br>R=0.745, P=0.691<br>FN=26, FP=34 |
| `combined_word_char__linear_svc_balanced` | AP=0.828<br>R=0.673, P=0.932<br>FN=33, FP=5 | AP=0.856<br>R=0.673, P=0.895<br>FN=33, FP=8 | AP=0.862<br>R=0.692, P=0.867<br>FN=32, FP=11 | AP=0.767<br>R=0.588, P=0.909<br>FN=42, FP=6 | AP=0.843<br>R=0.667, P=0.861<br>FN=34, FP=11 |

## 3. Secondary Sanity Check: Validation Fold `1` (`n = 2,266`, `101` Suspicious)

*(Evaluated once per predetermined configuration — NOT used to tune hyperparameters or thresholds. Remember `1` FN moves validation Recall by `~1.0` pp.)*

| Configuration | Score Type | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | TN | FP | **FN** | TP | Fit (s) | Infer (ms / doc) | Features (W / C) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **LogReg (balanced)** — `word_only` | `predict_proba` | **0.8137** | 0.7170 | **0.7525** | 0.7343 | 0.9762 | 2,135 | 30 | **25** | 76 | 26.90 | 1.46 | 50,000 (50,000 / 0) |
| **LinearSVC (balanced)** — `word_only` | `decision_function` | **0.8243** | 0.9254 | **0.6139** | 0.7381 | 0.9743 | 2,160 | 5 | **39** | 62 | 30.18 | 1.46 | 50,000 (50,000 / 0) |
| **LogReg (balanced)** — `combined_word_char` | `predict_proba` | **0.8080** | 0.7212 | **0.7426** | 0.7317 | 0.9762 | 2,136 | 29 | **26** | 75 | 117.23 | 5.68 | 100,000 (50,000 / 50,000) |
| **LinearSVC (balanced)** — `combined_word_char` | `decision_function` | **0.8216** | 0.8904 | **0.6436** | 0.7471 | 0.9715 | 2,157 | 8 | **36** | 65 | 138.67 | 5.70 | 100,000 (50,000 / 50,000) |

## 4. Paired Comparison (`combined_word_char` minus `word_only`) & Acceptance Criteria

Pre-registered E1 criteria: (CV PR-AUC gain ≥ `+0.015` **OR** CV Recall gain `> 0` with Precision drop `≥ -0.02`), consistent across `≥ 3 / 5` CV folds, **and** Validation PR-AUC not worse (`Δ >= 0`).

| Classifier | CV ΔPR-AUC | CV ΔRecall | CV ΔPrecision | CV ΔF1 | OOF ΔFN / ΔFP | Folds Improved (PR / Rec) | Val ΔPR-AUC | Val ΔFN / ΔFP | Criteria Met |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogReg (balanced)** | `+0.0057` | `-0.0000` | `-0.0254` | `-0.0118` | `+0` / `+16` | 4/5 / 2/5 | `-0.0058` | `+1` / `-1` | **NO** |
| **LinearSVC (balanced)** | `-0.0026` | `+0.0000` | `-0.0274` | `-0.0089` | `+0` / `+12` | 3/5 / 2/5 | `-0.0027` | `-3` / `+3` | **NO** |

## 5. Artifacts Saved

- Script: `src/models/experiment_e1_combined_tfidf.py`
- Tests: `tests/test_experiment_e1.py`
- JSON results: `reports/phase6_2/e1_combined_tfidf_results.json`
- Chart: `reports/phase6_2/e1_combined_tfidf_comparison.png`
- Fitted pipelines (ignored by Git): `models/phase6_2/*.joblib`
- Phase 5.2 and Phase 6.1 artifacts: **untouched**

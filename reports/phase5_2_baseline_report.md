# Phase 5.2: Baseline Model Training & Comparison Report

> **Test-set isolation status:** The loader reads the full normalized dataset and split manifest to run integrity checks (`job_id`, `dup_group_id`, `label`, and zero cross-split group overlap), then filters out `split == 'test'` (Fold `0`, **`2,268` rows / `102` suspicious**). Test rows are **excluded from model fitting, group-aware cross-validation, validation evaluation, and model selection**. All numbers below come strictly from **Train 5-fold group-aware CV (`folds 2–6`)** and **Validation (`fold 1`)**.
>
> **Scope status:** Word-level TF-IDF `(1, 2)` only (no `char_wb`), default thresholds (`0.5` / `0.0`), no hyperparameter grid search, no threshold tuning, no external data, and no Phase 6 changes yet.

## 1. Experiment Setup

- **Dataset:** `data/processed/recruitment_messages_normalized.csv` (SHA-256: `219EFACA4CFDF16B…`)
- **Text / Target / Group:** `normalized_text` / `label` / `dup_group_id`
- **Train split (`folds 2–6`):** **11,338 rows**, **8,273 groups**, **510 suspicious** (`4.50%`)
- **Validation split (`fold 1`):** **2,266 rows**, **1,651 groups**, **101 suspicious** (`4.46%`)
- **Isolated test split (`fold 0`):** **2,268 rows** filtered out after loader integrity checks (excluded from fitting, CV, validation evaluation, and selection)
- **TF-IDF settings (fit on training data ONLY):** `word`, `ngram_range=(1, 2)`, `min_df=3`, `max_df=0.9`, `max_features=50,000`, `sublinear_tf=True`, `stop_words=None`
- **Random seed:** `42`

## 2. 5-Fold Group-Aware CV Inside Train (`folds 2–6`, Mean ± Std)

| Model | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC (AP) | ROC-AUC | OOF FN / 510 | OOF FP | Fit (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **Dummy (most_frequent)** | 0.000 ± 0.000 | **0.000 ± 0.000** | 0.000 ± 0.000 | **0.045 ± 0.000** | 0.500 ± 0.000 | **510** | 0 | 19.83 |
| **LogReg (default)** | 1.000 ± 0.000 | **0.137 ± 0.033** | 0.240 ± 0.051 | **0.778 ± 0.039** | 0.959 ± 0.013 | **440** | 0 | 20.62 |
| **LogReg (balanced)** | 0.746 ± 0.046 | **0.749 ± 0.054** | 0.745 ± 0.026 | **0.803 ± 0.034** | 0.966 ± 0.009 | **128** | 133 | 20.59 |
| **MultinomialNB (α=1.0)** | 0.863 ± 0.307 | **0.059 ± 0.014** | 0.109 ± 0.027 | **0.354 ± 0.069** | 0.870 ± 0.026 | **480** | 11 | 19.90 |
| **LinearSVC (default)** | 0.971 ± 0.026 | **0.516 ± 0.073** | 0.671 ± 0.067 | **0.835 ± 0.042** | 0.965 ± 0.010 | **247** | 8 | 20.80 |
| **LinearSVC (balanced)** | 0.920 ± 0.023 | **0.659 ± 0.074** | 0.766 ± 0.057 | **0.834 ± 0.039** | 0.968 ± 0.009 | **174** | 29 | 23.13 |

## 3. Validation Set Results (`fold 1`, `n = 2,266`, `101` Suspicious)

*(Accuracy is shown strictly as secondary context — **never** as our selection metric.)*

| Model | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC (AP) | ROC-AUC | Macro F1 | Secondary Acc. | Fit (s) | Infer (ms total / doc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **Dummy (most_frequent)** | 0.000 | **0.000** | **0.000** | **0.045** | 0.500 | 0.489 | 95.54% | 24.84 | 2890.6 / 1.276 |
| **LogReg (default)** | 1.000 | **0.248** | **0.397** | **0.791** | 0.972 | 0.690 | 96.65% | 25.68 | 2899.7 / 1.280 |
| **LogReg (balanced)** | 0.717 | **0.752** | **0.734** | **0.814** | 0.976 | 0.861 | 97.57% | 25.68 | 2902.1 / 1.281 |
| **MultinomialNB (α=1.0)** | 0.900 | **0.089** | **0.162** | **0.484** | 0.900 | 0.571 | 95.90% | 24.94 | 2930.4 / 1.293 |
| **LinearSVC (default)** | 0.943 | **0.495** | **0.649** | **0.824** | 0.972 | 0.819 | 97.62% | 25.94 | 2910.5 / 1.284 |
| **LinearSVC (balanced)** | 0.925 | **0.614** | **0.738** | **0.824** | 0.974 | 0.864 | 98.06% | 28.84 | 2914.2 / 1.286 |

### Raw Validation Confusion Matrices & Error Rates (`2,165` Legit / `101` Suspicious)

| Model | TN | FP (False Alarms) | **FN (Missed Scams)** | TP (Caught Scams) | FN Rate (`FN/101`) | FPR (`FP/2165`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dummy (most_frequent)** | 2,165 | 0 | **101** | **0** | 100.0% | 0.00% |
| **LogReg (default)** | 2,165 | 0 | **76** | **25** | 75.2% | 0.00% |
| **LogReg (balanced)** | 2,135 | 30 | **25** | **76** | 24.8% | 1.39% |
| **MultinomialNB (α=1.0)** | 2,164 | 1 | **92** | **9** | 91.1% | 0.05% |
| **LinearSVC (default)** | 2,162 | 3 | **51** | **50** | 50.5% | 0.14% |
| **LinearSVC (balanced)** | 2,160 | 5 | **39** | **62** | 38.6% | 0.23% |

### Class-Wise Validation Breakdown (`class 0` Legitimate-looking vs. `class 1` Suspicious)

| Model | Class `0` Prec / Rec / F1 (`n=2,165`) | Class `1` Prec / Rec / F1 (`n=101`) | Score Type | Train Vocab Size |
| :--- | :---: | :---: | :--- | ---: |
| **Dummy (most_frequent)** | 0.955 / 1.000 / 0.977 | 0.000 / 0.000 / 0.000 | `predict_proba` | 50,000 |
| **LogReg (default)** | 0.966 / 1.000 / 0.983 | 1.000 / 0.248 / 0.397 | `predict_proba` | 50,000 |
| **LogReg (balanced)** | 0.988 / 0.986 / 0.987 | 0.717 / 0.752 / 0.734 | `predict_proba` | 50,000 |
| **MultinomialNB (α=1.0)** | 0.959 / 1.000 / 0.979 | 0.900 / 0.089 / 0.162 | `predict_proba` | 50,000 |
| **LinearSVC (default)** | 0.977 / 0.999 / 0.988 | 0.943 / 0.495 / 0.649 | `decision_function` | 50,000 |
| **LinearSVC (balanced)** | 0.982 / 0.998 / 0.990 | 0.925 / 0.614 / 0.738 | `decision_function` | 50,000 |

## 4. Key Takeaways (In Beginner-Friendly Language)

1. **Why Accuracy fails:** `Dummy (most_frequent)` scores **95.54% accuracy** while missing **all 101 / 101 scams** (`Recall = 0.000`, `PR-AUC = 0.045`).
2. **Effect of `class_weight='balanced'` on false negatives:** Compare `LogReg (default)` (**76 FN**, Recall `0.248`) vs. `LogReg (balanced)` (**25 FN**, Recall `0.752`), and `LinearSVC (default)` (**51 FN**, Recall `0.495`) vs. `LinearSVC (balanced)` (**39 FN**, Recall `0.614`). Weighting the rare suspicious class dramatically reduces missed scams at the cost of extra false alarms (`FP`).
3. **Top Validation leaders (before any tuning):**
   - **Lowest FN / Highest Recall:** `LogReg (balanced)` (`Recall = 0.752`, **`25 FN`**, `30 FP`)
   - **Highest PR-AUC (ranking quality):** `LinearSVC (balanced)` (`PR-AUC = 0.824`, `ROC-AUC = 0.974`)
   - **Highest F1 (`1`):** `LinearSVC (balanced)` (`F1 = 0.738`, `Precision = 0.925`, `Recall = 0.614`)
4. **Why `MultinomialNB` differs:** Fast baseline, typically weaker recall/F1 on imbalanced TF-IDF text with strong conditional independence assumptions — check its exact FN count above.
5. **Remember validation uncertainty:** Because `validation` has only **`101` suspicious rows**, each single false negative moves Recall by **`~1.0` percentage point**. Do not over-interpret tiny `0.01` differences before Phase 6 error analysis and threshold tuning.
6. **Important probability note:** `LinearSVC` outputs raw margin scores (`decision_function`), **not** calibrated probabilities. Do not show raw SVM margins as percentages to end users.

## 5. Saved Artifacts & Integrity

- Trained pipelines (each stores its own train-fitted TF-IDF + classifier, reload-verified, ignored by Git): `models/baselines/*.joblib`
- Metrics JSON (tracked): `reports/phase5_2_baseline_metrics.json`
- Charts (tracked): `reports/figures/09_phase5_2_baseline_comparison.png`, `reports/figures/10_phase5_2_confusion_matrices_and_pr_curves.png`
- **Test split (`fold 0`) remains isolated from modeling/evaluation** — reserved for final evaluation *only* after Phase 6 improvements and model selection are approved.

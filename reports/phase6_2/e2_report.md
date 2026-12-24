# Phase 6.2 — Experiment E2 Report: Controlled Hyperparameter Tuning (Word-Only TF-IDF)

> **Scope:** Pre-registered 18-configuration grid on the existing Phase 5.2 **word-only TF-IDF `(1, 2)`** features (`2` classifiers: `LogisticRegression`, `LinearSVC` × `C ∈ {0.5, 1.0, 2.0}` × `class_weight ∈ {'balanced', {0:1, 1:5}, {0:1, 1:10}}`). Default thresholds (`0.5` for `predict_proba`, `0.0` for `decision_function`) are unchanged. No E3/E4 features or other model families were introduced.
>
> **Isolation & anti-leakage:** Primary comparison & selection use **5-fold group-aware CV strictly inside Train (`folds 2–6`, `11,338` rows, `8,273` groups, `510` suspicious)**. TF-IDF is fit independently inside each CV training fold. All 18 pre-registered configs were evaluated **once** on **Validation (`fold 1`, `2,266` rows, `1,651` groups, `101` suspicious)** as a sanity check only. Test fold `0` (`2,268` rows) was excluded from fitting, CV, validation evaluation, selection, and reporting (note: `load_train_and_validation_only` transiently reads the full normalized CSV/manifest solely to verify ID/group/label alignment and zero cross-split group overlap before dropping test fold `0`).

## 1. Setup & Phase 5.2 Baseline Reproduction

- **TF-IDF:** `word`, `ngram_range=(1, 2)`, `min_df=3`, `max_df=0.9`, `max_features=50,000`, `sublinear_tf=True`
- **Random seed:** `42` | **Note on `LinearSVC`:** outputs raw margin scores (`decision_function`), **not** calibrated probabilities.
- **Phase 5.2 baseline exact reproduction (`C=1.0`, `balanced`):**
  - `logreg_balanced`: **EXACT MATCH**
  - `linear_svc_balanced`: **EXACT MATCH**

## 2. Primary Results: 5-Fold Group-Aware CV (`folds 2–6`, Mean ± Std)

| Config ID | Base | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | OOF FN / FP | ΔPR-AUC | ΔF1 | Folds Up (PR/F1/Rec) | Warn | Fit (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `logreg__C0p5__balanced` |  | **0.7870 ± 0.0335** | 0.6979 ± 0.0497 | 0.7605 ± 0.0612 | **0.7259 ± 0.0352** | 0.9634 ± 0.0104 | 122 / 171 | `-0.0156` | `-0.0194` | 0/0/3 | 0 | 12.63 |
| `logreg__C0p5__w5` |  | **0.7911 ± 0.0348** | 0.9436 ± 0.0257 | 0.4611 ± 0.0582 | **0.6179 ± 0.0565** | 0.9632 ± 0.0110 | 275 / 14 | `-0.0115` | `-0.1275` | 0/0/0 | 0 | 12.87 |
| `logreg__C0p5__w10` |  | **0.7973 ± 0.0344** | 0.8589 ± 0.0394 | 0.6272 ± 0.0715 | **0.7222 ± 0.0475** | 0.9649 ± 0.0102 | 190 / 54 | `-0.0053` | `-0.0231` | 0/1/0 | 0 | 12.93 |
| `logreg__C1p0__balanced` | BASE | **0.8026 ± 0.0337** | 0.7461 ± 0.0458 | 0.7489 ± 0.0541 | **0.7453 ± 0.0255** | 0.9663 ± 0.0093 | 128 / 133 | `+0.0000` | `+0.0000` | 0/0/0 | 0 | 12.72 |
| `logreg__C1p0__w5` |  | **0.8057 ± 0.0318** | 0.9322 ± 0.0335 | 0.5275 ± 0.0545 | **0.6722 ± 0.0476** | 0.9669 ± 0.0083 | 241 / 20 | `+0.0031` | `-0.0731` | 5/0/0 | 0 | 12.97 |
| `logreg__C1p0__w10` |  | **0.8084 ± 0.0375** | 0.8667 ± 0.0220 | 0.6586 ± 0.0668 | **0.7468 ± 0.0453** | 0.9669 ± 0.0098 | 174 / 52 | `+0.0058` | `+0.0015` | 4/2/0 | 0 | 12.88 |
| `logreg__C2p0__balanced` |  | **0.8095 ± 0.0334** | 0.7713 ± 0.0476 | 0.7410 ± 0.0495 | **0.7536 ± 0.0184** | 0.9682 ± 0.0083 | 132 / 115 | `+0.0069` | `+0.0083` | 5/3/0 | 0 | 12.57 |
| `logreg__C2p0__w5` |  | **0.8155 ± 0.0378** | 0.9403 ± 0.0309 | 0.5743 ± 0.0687 | **0.7109 ± 0.0555** | 0.9678 ± 0.0094 | 217 / 19 | `+0.0129` | `-0.0344` | 5/1/0 | 0 | 12.91 |
| `logreg__C2p0__w10` |  | **0.8173 ± 0.0359** | 0.8879 ± 0.0292 | 0.6586 ± 0.0726 | **0.7541 ± 0.0497** | 0.9688 ± 0.0080 | 174 / 43 | `+0.0147` | `+0.0088` | 5/4/0 | 0 | 13.00 |
| `linear_svc__C0p5__balanced` |  | **0.8318 ± 0.0379** | 0.8958 ± 0.0250 | 0.6783 ± 0.0590 | **0.7712 ± 0.0460** | 0.9697 ± 0.0083 | 164 / 40 | `-0.0020` | `+0.0052` | 0/2/5 | 0 | 13.93 |
| `linear_svc__C0p5__w5` |  | **0.8347 ± 0.0388** | 0.9478 ± 0.0153 | 0.6331 ± 0.0782 | **0.7567 ± 0.0586** | 0.9680 ± 0.0089 | 187 / 18 | `+0.0010` | `-0.0094` | 4/2/0 | 0 | 13.20 |
| `linear_svc__C0p5__w10` |  | **0.8345 ± 0.0393** | 0.9320 ± 0.0157 | 0.6488 ± 0.0699 | **0.7635 ± 0.0533** | 0.9682 ± 0.0090 | 179 / 24 | `+0.0007` | `-0.0026` | 5/3/0 | 0 | 13.57 |
| `linear_svc__C1p0__balanced` | BASE | **0.8337 ± 0.0391** | 0.9201 ± 0.0226 | 0.6587 ± 0.0742 | **0.7661 ± 0.0570** | 0.9681 ± 0.0090 | 174 / 29 | `+0.0000` | `+0.0000` | 0/0/0 | 0 | 14.30 |
| `linear_svc__C1p0__w5` |  | **0.8338 ± 0.0403** | 0.9490 ± 0.0203 | 0.6253 ± 0.0784 | **0.7518 ± 0.0626** | 0.9660 ± 0.0097 | 191 / 17 | `+0.0000` | `-0.0143` | 2/1/0 | 0 | 13.32 |
| `linear_svc__C1p0__w10` |  | **0.8330 ± 0.0402** | 0.9418 ± 0.0204 | 0.6429 ± 0.0721 | **0.7626 ± 0.0572** | 0.9660 ± 0.0097 | 182 / 20 | `-0.0008` | `-0.0035` | 2/2/0 | 0 | 13.82 |
| `linear_svc__C2p0__balanced` |  | **0.8326 ± 0.0402** | 0.9422 ± 0.0206 | 0.6488 ± 0.0758 | **0.7668 ± 0.0600** | 0.9658 ± 0.0098 | 179 / 20 | `-0.0012` | `+0.0007` | 1/3/0 | 0 | 14.77 |
| `linear_svc__C2p0__w5` |  | **0.8312 ± 0.0424** | 0.9536 ± 0.0187 | 0.6176 ± 0.0723 | **0.7480 ± 0.0602** | 0.9637 ± 0.0107 | 195 / 15 | `-0.0025` | `-0.0181` | 2/1/0 | 0 | 13.62 |
| `linear_svc__C2p0__w10` |  | **0.8308 ± 0.0421** | 0.9485 ± 0.0220 | 0.6293 ± 0.0686 | **0.7553 ± 0.0574** | 0.9637 ± 0.0107 | 189 / 17 | `-0.0030` | `-0.0107` | 2/0/0 | 0 | 14.17 |

## 3. Secondary Sanity Check: Validation Fold `1` (`n = 2,266`, `101` Suspicious)

*(Evaluated once per pre-registered config — **NOT** used for selection. Remember `1` FN shifts validation Recall by `~1.0` pp.)*

| Config ID | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | TN | FP | **FN** | TP | Val ΔPR-AUC | Val ΔFN / ΔFP | Size (MB) | Infer (ms/doc) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `logreg__C0p5__balanced` | **0.8052** | 0.6724 | 0.7723 | **0.7189** | 0.9753 | 2,127 | 38 | **23** | 78 | `-0.0085` | `-2` / `+8` | 1.975 | 1.38 |
| `logreg__C0p5__w5` | **0.8045** | 0.9412 | 0.4752 | **0.6316** | 0.9745 | 2,162 | 3 | **53** | 48 | `-0.0092` | `+28` / `-27` | 1.975 | 1.38 |
| `logreg__C0p5__w10` | **0.8093** | 0.8551 | 0.5842 | **0.6941** | 0.9756 | 2,155 | 10 | **42** | 59 | `-0.0044` | `+17` / `-20` | 1.975 | 1.38 |
| `logreg__C1p0__balanced` | **0.8137** | 0.7170 | 0.7525 | **0.7343** | 0.9762 | 2,135 | 30 | **25** | 76 | `+0.0000` | `+0` / `+0` | 1.975 | 1.38 |
| `logreg__C1p0__w5` | **0.8161** | 0.9455 | 0.5149 | **0.6667** | 0.9758 | 2,162 | 3 | **49** | 52 | `+0.0024` | `+24` / `-27` | 1.975 | 1.38 |
| `logreg__C1p0__w10` | **0.8203** | 0.8667 | 0.6436 | **0.7386** | 0.9766 | 2,155 | 10 | **36** | 65 | `+0.0065` | `+11` / `-20` | 1.975 | 1.38 |
| `logreg__C2p0__balanced` | **0.8218** | 0.7812 | 0.7426 | **0.7614** | 0.9768 | 2,144 | 21 | **26** | 75 | `+0.0081` | `+1` / `-9` | 1.975 | 1.38 |
| `logreg__C2p0__w5` | **0.8233** | 0.9455 | 0.5149 | **0.6667** | 0.9764 | 2,162 | 3 | **49** | 52 | `+0.0095` | `+24` / `-27` | 1.975 | 1.38 |
| `logreg__C2p0__w10` | **0.8233** | 0.8571 | 0.6535 | **0.7416** | 0.9769 | 2,154 | 11 | **35** | 66 | `+0.0095` | `+10` / `-19` | 1.975 | 1.38 |
| `linear_svc__C0p5__balanced` | **0.8258** | 0.8933 | 0.6634 | **0.7614** | 0.9752 | 2,157 | 8 | **34** | 67 | `+0.0015` | `-5` / `+3` | 2.166 | 1.38 |
| `linear_svc__C0p5__w5` | **0.8260** | 0.9375 | 0.5941 | **0.7273** | 0.9737 | 2,161 | 4 | **41** | 60 | `+0.0017` | `+2` / `-1` | 2.166 | 1.38 |
| `linear_svc__C0p5__w10` | **0.8252** | 0.9231 | 0.5941 | **0.7229** | 0.9741 | 2,160 | 5 | **41** | 60 | `+0.0009` | `+2` / `+0` | 2.166 | 1.38 |
| `linear_svc__C1p0__balanced` | **0.8243** | 0.9254 | 0.6139 | **0.7381** | 0.9743 | 2,160 | 5 | **39** | 62 | `+0.0000` | `+0` / `+0` | 2.166 | 1.38 |
| `linear_svc__C1p0__w5` | **0.8244** | 0.9231 | 0.5941 | **0.7229** | 0.9730 | 2,160 | 5 | **41** | 60 | `+0.0001` | `+2` / `+0` | 2.166 | 1.38 |
| `linear_svc__C1p0__w10` | **0.8235** | 0.9231 | 0.5941 | **0.7229** | 0.9731 | 2,160 | 5 | **41** | 60 | `-0.0008` | `+2` / `+0` | 2.166 | 1.38 |
| `linear_svc__C2p0__balanced` | **0.8231** | 0.9254 | 0.6139 | **0.7381** | 0.9731 | 2,160 | 5 | **39** | 62 | `-0.0013` | `+0` / `+0` | 2.166 | 1.38 |
| `linear_svc__C2p0__w5` | **0.8226** | 0.9219 | 0.5842 | **0.7152** | 0.9722 | 2,160 | 5 | **42** | 59 | `-0.0017` | `+3` / `+0` | 2.166 | 1.38 |
| `linear_svc__C2p0__w10` | **0.8222** | 0.9231 | 0.5941 | **0.7229** | 0.9722 | 2,160 | 5 | **41** | 60 | `-0.0021` | `+2` / `+0` | 2.166 | 1.38 |

## 4. Selection Criteria Check & Recommendation (CV-Only Basis)

Criteria (non-baseline configs, vs. matched Phase 5.2 baseline): CV PR-AUC Δ ≥ `+0.015` (≥3/5 folds up), **OR** CV F1(`1`) Δ ≥ `+0.015` (≥3/5 folds up, FPR ≤ `0.02`, ΔPrec ≥ `-0.02`), **OR** CV Recall(`1`) Δ > `0` (≥3/5 folds up, FPR ≤ `0.02`, ΔPrec ≥ `-0.02`), **AND** CV std not inflated (`ΔPR-AUC std ≤ +0.015`, `ΔF1 std ≤ +0.020`).

- **`logreg` (baseline: `logreg_balanced`):**
  - Best CV PR-AUC config: `logreg__C2p0__w10`
  - Best CV F1(`1`) config: `logreg__C2p0__w10`
  - Qualifying configs meeting CV criteria: `NONE`
  - **Recommendation:** Keep Phase 5.2 baseline (no config met CV selection criteria).
- **`linear_svc` (baseline: `linear_svc_balanced`):**
  - Best CV PR-AUC config: `linear_svc__C0p5__w5`
  - Best CV F1(`1`) config: `linear_svc__C0p5__balanced`
  - Qualifying configs meeting CV criteria: `NONE`
  - **Recommendation:** Keep Phase 5.2 baseline (no config met CV selection criteria).

## 5. Artifacts Saved

- Script: `src/models/experiment_e2_hyperparameter_tuning.py`
- Tests: `tests/test_experiment_e2.py`
- JSON results: `reports/phase6_2/e2_results.json`
- Chart: `reports/phase6_2/e2_comparison.png`
- Fitted pipelines (ignored by Git): `models/phase6_2/e2_*.joblib`
- Phase 5.2, Phase 6.1, and E1 artifacts: **untouched**

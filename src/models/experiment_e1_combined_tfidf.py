"""
Phase 6.2 — Experiment E1: Word-Only vs. Combined Word + Character TF-IDF
--------------------------------------------------------------------------
Controlled, single-variable experiment comparing the Phase 5.2 word-only TF-IDF
baseline against combined Word (1,2) + Character `char_wb` (3,5) TF-IDF using
ONLY the two balanced linear baselines:

1. `logreg_balanced`     : LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
2. `linear_svc_balanced` : LinearSVC(class_weight="balanced", random_state=42)

Rules & guarantees:
- Reuses `build_word_tfidf`, `build_combined_tfidf`, `build_classifier`,
  `load_train_and_validation_only`, and `evaluate_predictions` unchanged.
- Primary comparison: 5-fold group-aware CV strictly inside Train (`folds 2-6`),
  keeping every `dup_group_id` together and fitting every vectorizer + classifier
  independently inside each CV training fold (zero vocabulary leakage).
- Secondary sanity check: evaluates the four predetermined configurations ONCE
  on Validation (`fold 1`) without tuning hyperparameters or thresholds.
- Test fold `0` is excluded from fitting, CV, validation evaluation, and reports
  (note: `load_train_and_validation_only` transiently reads the full normalized
  CSV and split manifest solely to verify ID/group/label alignment and zero
  cross-split group overlap before dropping test fold `0`).
- Zero changes to Phase 5.2 or Phase 6.1 files/artifacts. All E1 outputs go
  strictly under `models/phase6_2/` and `reports/phase6_2/`.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import time
from typing import Literal

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data.create_splits import (
    GROUP_COL,
    NORMALIZED_DATA_PATH,
    SPLIT_ASSIGNMENTS_PATH,
    SPLIT_SUMMARY_JSON_PATH,
    TARGET_COL,
    TEXT_COL,
)
from src.evaluation.metrics import evaluate_predictions, get_continuous_scores
from src.features.tfidf_features import build_combined_tfidf, build_word_tfidf
from src.models.train_baselines import (
    METRICS_JSON_PATH as BASELINE_METRICS_JSON_PATH,
    RANDOM_STATE,
    TRAIN_FOLDS,
    VAL_FOLD,
    WORD_TFIDF_PARAMS,
    build_classifier,
    load_train_and_validation_only,
)


FeatureSetName = Literal["word_only", "combined_word_char"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
E1_MODELS_DIR = PROJECT_ROOT / "models" / "phase6_2"
E1_REPORTS_DIR = PROJECT_ROOT / "reports" / "phase6_2"
E1_RESULTS_JSON_PATH = E1_REPORTS_DIR / "e1_combined_tfidf_results.json"
E1_REPORT_MD_PATH = E1_REPORTS_DIR / "e1_combined_tfidf_report.md"
E1_CHART_PATH = E1_REPORTS_DIR / "e1_combined_tfidf_comparison.png"

E1_FEATURE_SETS: tuple[tuple[FeatureSetName, str], ...] = (
    ("word_only", "Word TF-IDF (1,2)"),
    ("combined_word_char", "Word (1,2) + Char_wb (3,5)"),
)
E1_CLASSIFIERS: tuple[tuple[str, str], ...] = (
    ("logreg_balanced", "LogReg (balanced)"),
    ("linear_svc_balanced", "LinearSVC (balanced)"),
)
COMBINED_TFIDF_PARAMS = {
    "word_max_features": 50_000,
    "char_max_features": 50_000,
    "word_min_df": 3,
    "char_min_df": 5,
}
DEFAULT_THRESHOLDS: dict[str, float] = {
    "predict_proba": 0.5,
    "decision_function": 0.0,
}
ACCEPTANCE_THRESHOLDS = {
    "min_cv_pr_auc_gain": 0.015,
    "max_cv_precision_drop_if_recall_gain": -0.02,
    "min_folds_improved": 3,
}
FLOAT_TOL = 1e-9


def build_e1_vectorizer(feature_set: FeatureSetName):
    """Return a fresh, UNFITTED vectorizer matching the E1 specification."""
    if feature_set == "word_only":
        return build_word_tfidf(**WORD_TFIDF_PARAMS)
    if feature_set == "combined_word_char":
        return build_combined_tfidf(**COMBINED_TFIDF_PARAMS)
    raise ValueError(f"Unsupported E1 feature set: {feature_set!r}.")


def build_e1_pipeline(
    feature_set: FeatureSetName,
    model_name: str,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Return a fresh, UNFITTED E1 Pipeline (`tfidf` + balanced linear `clf`)."""
    valid_models = {name for name, _ in E1_CLASSIFIERS}
    if model_name not in valid_models:
        raise ValueError(f"Unsupported E1 classifier {model_name!r}; expected one of {sorted(valid_models)}.")
    return Pipeline(
        [
            ("tfidf", build_e1_vectorizer(feature_set)),
            ("clf", build_classifier(model_name, random_state=random_state)),
        ]
    )


def get_vectorizer_feature_dims(vectorizer) -> dict[str, int]:
    """Return exact fitted feature dimensions for word-only or combined vectorizers."""
    if isinstance(vectorizer, FeatureUnion):
        word_vec = dict(vectorizer.transformer_list)["word"]
        char_vec = dict(vectorizer.transformer_list)["char"]
        word_n = int(len(word_vec.vocabulary_))
        char_n = int(len(char_vec.vocabulary_))
        return {
            "total_features": word_n + char_n,
            "word_features": word_n,
            "char_features": char_n,
        }
    word_n = int(len(vectorizer.vocabulary_))
    return {
        "total_features": word_n,
        "word_features": word_n,
        "char_features": 0,
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def _summarize_cv_folds(
    fold_results: list[dict],
    y_true_all: np.ndarray,
    oof_pred: np.ndarray,
    oof_score: np.ndarray,
    score_type: str,
) -> dict:
    return {
        "score_type": score_type,
        "precision_1": _mean_std([r["class_1"]["precision"] for r in fold_results]),
        "recall_1": _mean_std([r["class_1"]["recall"] for r in fold_results]),
        "f1_1": _mean_std([r["class_1"]["f1"] for r in fold_results]),
        "pr_auc": _mean_std([r["pr_auc"] for r in fold_results if r["pr_auc"] is not None]),
        "roc_auc": _mean_std([r["roc_auc"] for r in fold_results if r["roc_auc"] is not None]),
        "macro_f1": _mean_std([r["macro_f1"] for r in fold_results]),
        "accuracy_secondary": _mean_std([r["accuracy_secondary"] for r in fold_results]),
        "fn": _mean_std([r["fn"] for r in fold_results]),
        "fp": _mean_std([r["fp"] for r in fold_results]),
        "fn_rate": _mean_std([r["fn_rate"] for r in fold_results]),
        "fpr": _mean_std([r["fpr"] for r in fold_results]),
        "fit_seconds": _mean_std([r["fit_seconds"] for r in fold_results]),
        "infer_seconds": _mean_std([r["infer_seconds"] for r in fold_results]),
        "vec_fit_seconds": _mean_std([r["vec_fit_seconds"] for r in fold_results]),
        "vec_infer_seconds": _mean_std([r["vec_infer_seconds"] for r in fold_results]),
        "clf_fit_seconds": _mean_std([r["clf_fit_seconds"] for r in fold_results]),
        "clf_infer_seconds": _mean_std([r["clf_infer_seconds"] for r in fold_results]),
        "total_features": _mean_std([r["feature_dims"]["total_features"] for r in fold_results]),
        "word_features": _mean_std([r["feature_dims"]["word_features"] for r in fold_results]),
        "char_features": _mean_std([r["feature_dims"]["char_features"] for r in fold_results]),
        "oof_metrics": evaluate_predictions(y_true_all, oof_pred, oof_score),
    }


def evaluate_acceptance_criteria(word_entry: dict, comb_entry: dict) -> dict:
    """Evaluate E1 paired comparison against pre-registered Phase 6.2 acceptance criteria."""
    w_cv = word_entry["train_cv"]
    c_cv = comb_entry["train_cv"]
    w_oof = w_cv["oof_metrics"]
    c_oof = c_cv["oof_metrics"]
    w_val = word_entry["validation"]
    c_val = comb_entry["validation"]

    w_folds = {int(r["fold"]): r for r in word_entry["train_cv_folds"]}
    c_folds = {int(r["fold"]): r for r in comb_entry["train_cv_folds"]}
    common_folds = sorted(set(w_folds).intersection(c_folds))

    fold_deltas = []
    for f in common_folds:
        wf, cf = w_folds[f], c_folds[f]
        d_pr = (
            float(cf["pr_auc"] - wf["pr_auc"])
            if (cf["pr_auc"] is not None and wf["pr_auc"] is not None)
            else None
        )
        fold_deltas.append(
            {
                "fold": f,
                "delta_pr_auc": d_pr,
                "delta_recall_1": float(cf["class_1"]["recall"] - wf["class_1"]["recall"]),
                "delta_precision_1": float(cf["class_1"]["precision"] - wf["class_1"]["precision"]),
                "delta_f1_1": float(cf["class_1"]["f1"] - wf["class_1"]["f1"]),
                "delta_fn": int(cf["fn"] - wf["fn"]),
                "delta_fp": int(cf["fp"] - wf["fp"]),
            }
        )

    cv_delta_pr = float(c_cv["pr_auc"]["mean"] - w_cv["pr_auc"]["mean"])
    cv_delta_rec = float(c_cv["recall_1"]["mean"] - w_cv["recall_1"]["mean"])
    cv_delta_prec = float(c_cv["precision_1"]["mean"] - w_cv["precision_1"]["mean"])
    cv_delta_f1 = float(c_cv["f1_1"]["mean"] - w_cv["f1_1"]["mean"])
    cv_delta_roc = float(c_cv["roc_auc"]["mean"] - w_cv["roc_auc"]["mean"])

    val_delta_pr = (
        float(c_val["pr_auc"] - w_val["pr_auc"])
        if (c_val["pr_auc"] is not None and w_val["pr_auc"] is not None)
        else None
    )
    val_delta_rec = float(c_val["class_1"]["recall"] - w_val["class_1"]["recall"])
    val_delta_prec = float(c_val["class_1"]["precision"] - w_val["class_1"]["precision"])
    val_delta_f1 = float(c_val["class_1"]["f1"] - w_val["class_1"]["f1"])
    val_delta_roc = (
        float(c_val["roc_auc"] - w_val["roc_auc"])
        if (c_val["roc_auc"] is not None and w_val["roc_auc"] is not None)
        else None
    )

    folds_pr_improved = sum(1 for d in fold_deltas if d["delta_pr_auc"] is not None and d["delta_pr_auc"] > 0)
    folds_rec_improved = sum(1 for d in fold_deltas if d["delta_recall_1"] > 0)

    pr_gain_pass = cv_delta_pr >= ACCEPTANCE_THRESHOLDS["min_cv_pr_auc_gain"]
    recall_no_collapse_pass = (
        cv_delta_rec > 0.0
        and cv_delta_prec >= ACCEPTANCE_THRESHOLDS["max_cv_precision_drop_if_recall_gain"]
    )
    consistency_pass = (
        folds_pr_improved >= ACCEPTANCE_THRESHOLDS["min_folds_improved"]
        if pr_gain_pass
        else folds_rec_improved >= ACCEPTANCE_THRESHOLDS["min_folds_improved"]
    )
    val_not_worse_pr = val_delta_pr is not None and val_delta_pr >= 0.0
    overall_pass = (pr_gain_pass or recall_no_collapse_pass) and consistency_pass and val_not_worse_pr

    return {
        "model_name": word_entry["model_name"],
        "display_name": word_entry["display_name"],
        "cv_deltas": {
            "delta_pr_auc": cv_delta_pr,
            "delta_recall_1": cv_delta_rec,
            "delta_precision_1": cv_delta_prec,
            "delta_f1_1": cv_delta_f1,
            "delta_roc_auc": cv_delta_roc,
            "oof_delta_fn": int(c_oof["fn"] - w_oof["fn"]),
            "oof_delta_fp": int(c_oof["fp"] - w_oof["fp"]),
            "folds_pr_auc_improved": int(folds_pr_improved),
            "folds_recall_improved": int(folds_rec_improved),
            "n_folds": int(len(common_folds)),
            "fold_deltas": fold_deltas,
        },
        "validation_deltas": {
            "delta_pr_auc": val_delta_pr,
            "delta_recall_1": val_delta_rec,
            "delta_precision_1": val_delta_prec,
            "delta_f1_1": val_delta_f1,
            "delta_roc_auc": val_delta_roc,
            "delta_fn": int(c_val["fn"] - w_val["fn"]),
            "delta_fp": int(c_val["fp"] - w_val["fp"]),
        },
        "checks": {
            "cv_pr_auc_gain_ge_0_015": bool(pr_gain_pass),
            "cv_recall_up_and_prec_drop_le_0_02": bool(recall_no_collapse_pass),
            "consistent_across_ge_3_of_5_folds": bool(consistency_pass),
            "validation_pr_auc_not_worse": bool(val_not_worse_pr),
            "meets_acceptance_criteria": bool(overall_pass),
        },
    }


def _verify_word_baseline_reproduction(
    word_entries: dict[str, dict],
    baseline_metrics_path: Path,
    tol: float = FLOAT_TOL,
) -> dict[str, dict]:
    """Read-only check confirming `word_only` reproduces stored Phase 5.2 baselines."""
    if not baseline_metrics_path.exists():
        return {}
    stored = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    by_name = {m["model_name"]: m for m in stored["models"]}
    checks: dict[str, dict] = {}
    for model_name, entry in word_entries.items():
        if model_name not in by_name:
            continue
        s_val = by_name[model_name]["validation"]
        e_val = entry["validation"]
        mismatches = []
        for k in ("n_samples", "tn", "fp", "fn", "tp"):
            if int(e_val[k]) != int(s_val[k]):
                mismatches.append(f"{k}: got {e_val[k]}, expected {s_val[k]}")
        for k in ("pr_auc", "roc_auc", "fn_rate", "fpr"):
            if abs(float(e_val[k]) - float(s_val[k])) > tol:
                mismatches.append(f"{k}: got {e_val[k]}, expected {s_val[k]}")
        for sub in ("precision", "recall", "f1"):
            if abs(float(e_val["class_1"][sub]) - float(s_val["class_1"][sub])) > tol:
                mismatches.append(f"class_1.{sub}: got {e_val['class_1'][sub]}, expected {s_val['class_1'][sub]}")
        checks[model_name] = {
            "exact_match": len(mismatches) == 0,
            "mismatches": mismatches,
        }
    return checks


def save_e1_comparison_chart(
    configs: list[dict],
    output_path: Path = E1_CHART_PATH,
) -> Path:
    """Plot separate 5-fold CV and Validation fold 1 comparisons for E1."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0))

    labels = [f"{c['display_name']}\n({c['feature_set_label']})" for c in configs]
    x = np.arange(len(configs))
    colors = ["#457B9D", "#2A9D8F", "#E76F51", "#D1495B"]

    # Panel A: CV PR-AUC (mean ± std)
    ax = axes[0, 0]
    cv_pr_m = [c["train_cv"]["pr_auc"]["mean"] for c in configs]
    cv_pr_s = [c["train_cv"]["pr_auc"]["std"] for c in configs]
    bars = ax.bar(x, cv_pr_m, yerr=cv_pr_s, capsize=5, color=colors, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, min(1.08, max(cv_pr_m) + max(cv_pr_s) + 0.14))
    ax.set_ylabel("PR-AUC (mean ± std)")
    ax.set_title("5-Fold Group-Aware CV: PR-AUC (Folds 2–6)", fontweight="bold")
    for b, m, s in zip(bars, cv_pr_m, cv_pr_s):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.015, f"{m:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.grid(axis="x", visible=False)

    # Panel B: CV Recall (1), Precision (1), F1 (1)
    ax = axes[0, 1]
    w = 0.25
    rec_m = [c["train_cv"]["recall_1"]["mean"] for c in configs]
    prec_m = [c["train_cv"]["precision_1"]["mean"] for c in configs]
    f1_m = [c["train_cv"]["f1_1"]["mean"] for c in configs]
    ax.bar(x - w, prec_m, w, label="Precision (1)", color="#457B9D")
    ax.bar(x, rec_m, w, label="Recall (1)", color="#D1495B")
    ax.bar(x + w, f1_m, w, label="F1 (1)", color="#2A9D8F")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Score across 5 Folds")
    ax.set_title("5-Fold Group-Aware CV: Class 1 Metrics (Folds 2–6)", fontweight="bold")
    ax.legend(loc="upper center", ncol=3, fontsize=8.3, frameon=True)
    ax.grid(axis="x", visible=False)

    # Panel C: Validation Fold 1 PR-AUC & Class 1 Metrics (Sanity Check)
    ax = axes[1, 0]
    v_pr = [c["validation"]["pr_auc"] or 0.0 for c in configs]
    v_rec = [c["validation"]["class_1"]["recall"] for c in configs]
    v_prec = [c["validation"]["class_1"]["precision"] for c in configs]
    v_f1 = [c["validation"]["class_1"]["f1"] for c in configs]
    w4 = 0.19
    ax.bar(x - 1.5 * w4, v_prec, w4, label="Precision (1)", color="#457B9D")
    ax.bar(x - 0.5 * w4, v_rec, w4, label="Recall (1)", color="#D1495B")
    ax.bar(x + 0.5 * w4, v_f1, w4, label="F1 (1)", color="#2A9D8F")
    ax.bar(x + 1.5 * w4, v_pr, w4, label="PR-AUC", color="#F4A261")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Score")
    ax.set_title("Validation Sanity Check: Fold 1 (n=2,266, 101 Susp.)", fontweight="bold")
    ax.legend(loc="upper center", ncol=4, fontsize=7.8, frameon=True)
    ax.grid(axis="x", visible=False)

    # Panel D: Pooled OOF FN/FP Counts (Train Folds 2-6, n=510 susp.)
    ax = axes[1, 1]
    oof_fn = [c["train_cv"]["oof_metrics"]["fn"] for c in configs]
    oof_fp = [c["train_cv"]["oof_metrics"]["fp"] for c in configs]
    w2 = 0.34
    b_fn = ax.bar(x - w2 / 2, oof_fn, w2, label="OOF FN (missed / 510)", color="#D1495B")
    b_fp = ax.bar(x + w2 / 2, oof_fp, w2, label="OOF FP (false alarms)", color="#F4A261")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Count")
    ax.set_title("5-Fold OOF Error Counts (Train Folds 2–6)", fontweight="bold")
    ax.set_ylim(0, max(max(oof_fn), max(oof_fp), 1) * 1.25)
    for bar, val in zip(b_fn, oof_fn):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val), ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    for bar, val in zip(b_fp, oof_fp):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2, str(val), ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax.grid(axis="x", visible=False)

    fig.suptitle(
        "Phase 6.2 — E1: Word-Only vs. Combined Word + Char_wb TF-IDF (Test Fold 0 Excluded)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return output_path


def write_e1_markdown_report(results: dict, output_path: Path = E1_REPORT_MD_PATH) -> Path:
    """Write the Phase 6.2 E1 Markdown report clearly separating CV vs. Validation."""
    lines: list[str] = []
    add = lines.append
    meta = results["data_meta"]

    add("# Phase 6.2 — Experiment E1 Report: Word-Only vs. Combined Word + Character TF-IDF")
    add("")
    add("> **Scope:** Controlled, single-variable comparison of Phase 5.2 word-only TF-IDF `(1, 2)` vs. combined `word (1, 2)` + `char_wb (3, 5)` TF-IDF (`build_combined_tfidf()`), using **only** `LogisticRegression(class_weight=\"balanced\")` and `LinearSVC(class_weight=\"balanced\")` with unchanged Phase 5.2 hyperparameters and default thresholds (`0.5` / `0.0`). No E2/E3/E4 changes were introduced.")
    add(">")
    add(f"> **Isolation & anti-leakage:** Primary comparison uses **5-fold group-aware CV strictly inside Train (`folds 2–6`, `{meta['train_rows']:,}` rows, `{meta['train_groups']:,}` groups, `{meta['train_suspicious']}` suspicious)**. Every vectorizer and classifier is fit independently inside each CV training fold. All four predetermined configs were evaluated **once** on **Validation (`fold 1`, `{meta['validation_rows']:,}` rows, `{meta['validation_groups']:,}` groups, `{meta['validation_suspicious']}` suspicious)** as a sanity check. Test fold `0` (`{meta['locked_test_rows_excluded']:,}` rows) was excluded from fitting, CV, validation evaluation, and reporting (note: `load_train_and_validation_only` transiently reads the full normalized CSV/manifest solely to verify alignment and zero cross-split group overlap before dropping test fold `0`).")
    add("")

    add("## 1. Feature & Classifier Setup")
    add("")
    add(f"- **Word TF-IDF (`word_only`):** `analyzer='word'`, `ngram_range={tuple(WORD_TFIDF_PARAMS['ngram_range'])}`, `min_df={WORD_TFIDF_PARAMS['min_df']}`, `max_df={WORD_TFIDF_PARAMS['max_df']}`, `max_features={WORD_TFIDF_PARAMS['max_features']:,}`, `sublinear_tf={WORD_TFIDF_PARAMS['sublinear_tf']}`")
    add(f"- **Combined TF-IDF (`combined_word_char`):** `FeatureUnion` reusing `build_combined_tfidf()` — word `(1, 2)` (`min_df=3`, `max_features=50,000`) + `char_wb (3, 5)` (`min_df=5`, `max_features=50,000`)")
    add(f"- **Classifiers (unchanged from Phase 5.2):** `LogisticRegression(class_weight='balanced', max_iter=1000, random_state={RANDOM_STATE})` (`predict_proba`, threshold `0.5`) and `LinearSVC(class_weight='balanced', random_state={RANDOM_STATE})` (`decision_function` margin, threshold `0.0` — **not** a calibrated probability)")
    add(f"- **Phase 5.2 baseline reproduction (word-only validation check):**")
    for m_name, chk in results.get("phase5_2_word_reproduction", {}).items():
        add(f"  - `{m_name}`: **{'EXACT MATCH' if chk['exact_match'] else 'MISMATCH'}**")
    add("")

    add("## 2. Primary Evaluation: 5-Fold Group-Aware CV Inside Train (`folds 2–6`, Mean ± Std)")
    add("")
    add("| Configuration | Score Type | PR-AUC (AP) | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | OOF FN / FP | Fit (s) | Infer (s) | Avg Features (Word / Char) |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |")
    for c in results["configurations"]:
        cv = c["train_cv"]
        oof = cv["oof_metrics"]
        add(
            f"| **{c['display_name']}** — `{c['feature_set']}` | `{c['score_type']}` | "
            f"**{cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f}** | "
            f"{cv['precision_1']['mean']:.4f} ± {cv['precision_1']['std']:.4f} | "
            f"**{cv['recall_1']['mean']:.4f} ± {cv['recall_1']['std']:.4f}** | "
            f"{cv['f1_1']['mean']:.4f} ± {cv['f1_1']['std']:.4f} | "
            f"{cv['roc_auc']['mean']:.4f} ± {cv['roc_auc']['std']:.4f} | "
            f"**{oof['fn']}** / {oof['fp']} | "
            f"{cv['fit_seconds']['mean']:.2f} ± {cv['fit_seconds']['std']:.2f} | "
            f"{cv['infer_seconds']['mean']:.2f} ± {cv['infer_seconds']['std']:.2f} | "
            f"{cv['total_features']['mean']:,.0f} ({cv['word_features']['mean']:,.0f} / {cv['char_features']['mean']:,.0f}) |"
        )
    add("")

    add("### Per-Fold CV Breakdown (PR-AUC / Recall / Precision / FN / FP)")
    add("")
    add("| Configuration | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Fold 6 |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for c in results["configurations"]:
        fmap = {int(r["fold"]): r for r in c["train_cv_folds"]}
        cells = []
        for f in TRAIN_FOLDS:
            r = fmap[f]
            cells.append(f"AP={r['pr_auc']:.3f}<br>R={r['class_1']['recall']:.3f}, P={r['class_1']['precision']:.3f}<br>FN={r['fn']}, FP={r['fp']}")
        add(f"| `{c['config_id']}` | " + " | ".join(cells) + " |")
    add("")

    add("## 3. Secondary Sanity Check: Validation Fold `1` (`n = 2,266`, `101` Suspicious)")
    add("")
    add("*(Evaluated once per predetermined configuration — NOT used to tune hyperparameters or thresholds. Remember `1` FN moves validation Recall by `~1.0` pp.)*")
    add("")
    add("| Configuration | Score Type | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | TN | FP | **FN** | TP | Fit (s) | Infer (ms / doc) | Features (W / C) |")
    add("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for c in results["configurations"]:
        v = c["validation"]
        fd = c["full_train_feature_dims"]
        ms_doc = (v["infer_seconds"] * 1000.0) / v["n_samples"]
        add(
            f"| **{c['display_name']}** — `{c['feature_set']}` | `{c['score_type']}` | "
            f"**{v['pr_auc']:.4f}** | "
            f"{v['class_1']['precision']:.4f} | "
            f"**{v['class_1']['recall']:.4f}** | "
            f"{v['class_1']['f1']:.4f} | "
            f"{v['roc_auc']:.4f} | "
            f"{v['tn']:,} | {v['fp']} | **{v['fn']}** | {v['tp']} | "
            f"{v['fit_seconds']:.2f} | {ms_doc:.2f} | "
            f"{fd['total_features']:,} ({fd['word_features']:,} / {fd['char_features']:,}) |"
        )
    add("")

    add("## 4. Paired Comparison (`combined_word_char` minus `word_only`) & Acceptance Criteria")
    add("")
    add("Pre-registered E1 criteria: (CV PR-AUC gain ≥ `+0.015` **OR** CV Recall gain `> 0` with Precision drop `≥ -0.02`), consistent across `≥ 3 / 5` CV folds, **and** Validation PR-AUC not worse (`Δ >= 0`).")
    add("")
    add("| Classifier | CV ΔPR-AUC | CV ΔRecall | CV ΔPrecision | CV ΔF1 | OOF ΔFN / ΔFP | Folds Improved (PR / Rec) | Val ΔPR-AUC | Val ΔFN / ΔFP | Criteria Met |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for comp in results["paired_comparisons"]:
        cd = comp["cv_deltas"]
        vd = comp["validation_deltas"]
        chk = comp["checks"]
        add(
            f"| **{comp['display_name']}** | "
            f"`{cd['delta_pr_auc']:+.4f}` | "
            f"`{cd['delta_recall_1']:+.4f}` | "
            f"`{cd['delta_precision_1']:+.4f}` | "
            f"`{cd['delta_f1_1']:+.4f}` | "
            f"`{cd['oof_delta_fn']:+d}` / `{cd['oof_delta_fp']:+d}` | "
            f"{cd['folds_pr_auc_improved']}/{cd['n_folds']} / {cd['folds_recall_improved']}/{cd['n_folds']} | "
            f"`{vd['delta_pr_auc']:+.4f}` | "
            f"`{vd['delta_fn']:+d}` / `{vd['delta_fp']:+d}` | "
            f"**{'YES' if chk['meets_acceptance_criteria'] else 'NO'}** |"
        )
    add("")

    add("## 5. Artifacts Saved")
    add("")
    add("- Script: `src/models/experiment_e1_combined_tfidf.py`")
    add("- Tests: `tests/test_experiment_e1.py`")
    add("- JSON results: `reports/phase6_2/e1_combined_tfidf_results.json`")
    add("- Chart: `reports/phase6_2/e1_combined_tfidf_comparison.png`")
    add("- Fitted pipelines (ignored by Git): `models/phase6_2/*.joblib`")
    add("- Phase 5.2 and Phase 6.1 artifacts: **untouched**")
    add("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_e1_experiment(
    data_path: Path = NORMALIZED_DATA_PATH,
    splits_path: Path = SPLIT_ASSIGNMENTS_PATH,
    baseline_metrics_path: Path | None = BASELINE_METRICS_JSON_PATH,
    split_summary_path: Path | None = SPLIT_SUMMARY_JSON_PATH,
    save_outputs: bool = True,
    models_dir: Path = E1_MODELS_DIR,
    json_path: Path = E1_RESULTS_JSON_PATH,
    md_path: Path = E1_REPORT_MD_PATH,
    chart_path: Path = E1_CHART_PATH,
) -> dict:
    """Execute Phase 6.2 Experiment E1 end-to-end without touching test fold 0."""
    train_df, val_df, meta = load_train_and_validation_only(
        data_path=data_path,
        splits_path=splits_path,
    )

    X_train = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    y_train = train_df[TARGET_COL].astype(int).to_numpy()
    folds = train_df["fold"].astype(int).to_numpy()
    groups = train_df[GROUP_COL].astype(str).to_numpy()

    X_val = val_df[TEXT_COL].fillna("").astype(str).to_numpy()
    y_val = val_df[TARGET_COL].astype(int).to_numpy()

    # Check actual train folds present (supports synthetic tests with subset or all 5).
    active_folds = sorted(int(f) for f in np.unique(folds))
    if not active_folds:
        raise ValueError("No training folds found in train_df.")
    if VAL_FOLD in active_folds or 0 in active_folds:
        raise AssertionError(f"Non-train fold leaked into train_df: {active_folds}")

    # Allocate accumulators for all 4 configurations.
    config_keys: list[tuple[FeatureSetName, str, str, str]] = [
        (fs_name, fs_label, m_name, m_label)
        for fs_name, fs_label in E1_FEATURE_SETS
        for m_name, m_label in E1_CLASSIFIERS
    ]
    oof_preds = {(fs, m): np.zeros(len(train_df), dtype=int) for fs, _, m, _ in config_keys}
    oof_scores = {(fs, m): np.zeros(len(train_df), dtype=float) for fs, _, m, _ in config_keys}
    fold_records: dict[tuple[FeatureSetName, str], list[dict]] = {(fs, m): [] for fs, _, m, _ in config_keys}
    score_types: dict[tuple[FeatureSetName, str], str] = {}

    # 1. Primary comparison: 5-fold group-aware CV strictly inside train folds.
    for val_fold in active_folds:
        inner_val_mask = folds == val_fold
        inner_train_mask = ~inner_val_mask
        assert set(groups[inner_train_mask]).isdisjoint(set(groups[inner_val_mask])), (
            f"CV group leakage detected in fold {val_fold}!"
        )

        for fs_name, _ in E1_FEATURE_SETS:
            vec = build_e1_vectorizer(fs_name)
            t_v0 = time.perf_counter()
            X_in_tr = vec.fit_transform(X_train[inner_train_mask])
            vec_fit_sec = time.perf_counter() - t_v0

            t_vt0 = time.perf_counter()
            X_in_va = vec.transform(X_train[inner_val_mask])
            vec_inf_sec = time.perf_counter() - t_vt0
            fdims = get_vectorizer_feature_dims(vec)

            print(
                f"  Fold {val_fold} [{fs_name:18s}]: fit={vec_fit_sec:.2f}s, "
                f"transform={vec_inf_sec:.2f}s, features={fdims['total_features']:,} "
                f"(w={fdims['word_features']:,}, c={fdims['char_features']:,})",
                flush=True,
            )

            for m_name, _ in E1_CLASSIFIERS:
                clf = build_classifier(m_name, random_state=RANDOM_STATE)
                t0 = time.perf_counter()
                clf.fit(X_in_tr, y_train[inner_train_mask])
                clf_fit_sec = time.perf_counter() - t0

                t1 = time.perf_counter()
                y_pred = np.asarray(clf.predict(X_in_va), dtype=int)
                y_score, score_type = get_continuous_scores(clf, X_in_va)
                clf_inf_sec = time.perf_counter() - t1

                oof_preds[(fs_name, m_name)][inner_val_mask] = y_pred
                oof_scores[(fs_name, m_name)][inner_val_mask] = y_score
                score_types[(fs_name, m_name)] = score_type

                metrics = evaluate_predictions(y_train[inner_val_mask], y_pred, y_score)
                metrics["fold"] = int(val_fold)
                metrics["vec_fit_seconds"] = round(vec_fit_sec, 4)
                metrics["vec_infer_seconds"] = round(vec_inf_sec, 4)
                metrics["clf_fit_seconds"] = round(clf_fit_sec, 4)
                metrics["clf_infer_seconds"] = round(clf_inf_sec, 4)
                metrics["fit_seconds"] = round(vec_fit_sec + clf_fit_sec, 4)
                metrics["infer_seconds"] = round(vec_inf_sec + clf_inf_sec, 4)
                metrics["feature_dims"] = fdims
                fold_records[(fs_name, m_name)].append(metrics)

    # 2. Secondary sanity check: fit on full train (folds 2-6), evaluate ONCE on validation (fold 1).
    configurations: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    full_train_vecs: dict[FeatureSetName, tuple] = {}

    for fs_name, fs_label in E1_FEATURE_SETS:
        vec = build_e1_vectorizer(fs_name)
        t_v0 = time.perf_counter()
        X_tr_vec = vec.fit_transform(X_train)
        v_fit_sec = time.perf_counter() - t_v0

        t_vt0 = time.perf_counter()
        X_va_vec = vec.transform(X_val)
        v_inf_sec = time.perf_counter() - t_vt0
        fdims = get_vectorizer_feature_dims(vec)
        full_train_vecs[fs_name] = (vec, X_tr_vec, X_va_vec, v_fit_sec, v_inf_sec, fdims)
        print(
            f"  Full train [{fs_name:18s}]: fit={v_fit_sec:.2f}s, "
            f"val transform={v_inf_sec:.2f}s, features={fdims['total_features']:,} "
            f"(w={fdims['word_features']:,}, c={fdims['char_features']:,})",
            flush=True,
        )

    for fs_name, fs_label, m_name, m_label in config_keys:
        vec, X_tr_vec, X_va_vec, v_fit_sec, v_inf_sec, fdims = full_train_vecs[fs_name]
        clf = build_classifier(m_name, random_state=RANDOM_STATE)

        t0 = time.perf_counter()
        clf.fit(X_tr_vec, y_train)
        c_fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = np.asarray(clf.predict(X_va_vec), dtype=int)
        y_score, score_type = get_continuous_scores(clf, X_va_vec)
        c_inf_sec = time.perf_counter() - t1

        val_metrics = evaluate_predictions(y_val, y_pred, y_score)
        val_metrics["vec_fit_seconds"] = round(v_fit_sec, 4)
        val_metrics["vec_infer_seconds"] = round(v_inf_sec, 4)
        val_metrics["clf_fit_seconds"] = round(c_fit_sec, 4)
        val_metrics["clf_infer_seconds"] = round(c_inf_sec, 4)
        val_metrics["fit_seconds"] = round(v_fit_sec + c_fit_sec, 4)
        val_metrics["infer_seconds"] = round(v_inf_sec + c_inf_sec, 4)

        config_id = f"{fs_name}__{m_name}"
        pipe = Pipeline([("tfidf", deepcopy(vec)), ("clf", clf)])
        fitted_pipelines[config_id] = pipe

        cv_summary = _summarize_cv_folds(
            fold_records[(fs_name, m_name)],
            y_train,
            oof_preds[(fs_name, m_name)],
            oof_scores[(fs_name, m_name)],
            score_types[(fs_name, m_name)],
        )
        configurations.append(
            {
                "config_id": config_id,
                "feature_set": fs_name,
                "feature_set_label": fs_label,
                "model_name": m_name,
                "display_name": m_label,
                "score_type": score_type,
                "default_threshold": DEFAULT_THRESHOLDS[score_type],
                "full_train_feature_dims": fdims,
                "train_cv": cv_summary,
                "train_cv_folds": fold_records[(fs_name, m_name)],
                "validation": val_metrics,
            }
        )

    # 3. Paired comparisons & Phase 5.2 word-only sanity check.
    cfg_by_pair = {(c["feature_set"], c["model_name"]): c for c in configurations}
    paired_comparisons = [
        evaluate_acceptance_criteria(
            cfg_by_pair[("word_only", m_name)],
            cfg_by_pair[("combined_word_char", m_name)],
        )
        for m_name, _ in E1_CLASSIFIERS
    ]
    word_entries = {m_name: cfg_by_pair[("word_only", m_name)] for m_name, _ in E1_CLASSIFIERS}
    repro_checks = (
        _verify_word_baseline_reproduction(word_entries, baseline_metrics_path)
        if baseline_metrics_path is not None
        else {}
    )

    input_sha256 = None
    if split_summary_path is not None and split_summary_path.exists():
        input_sha256 = json.loads(split_summary_path.read_text(encoding="utf-8")).get("input_sha256")

    saved_artifacts: dict[str, dict] = {}
    if save_outputs:
        models_dir.mkdir(parents=True, exist_ok=True)
        sample_X = X_val[: min(5, len(X_val))]
        for config_id, pipe in fitted_pipelines.items():
            out_path = models_dir / f"e1_{config_id}.joblib"
            joblib.dump(pipe, out_path)
            reloaded = joblib.load(out_path)
            assert np.array_equal(pipe.predict(sample_X), reloaded.predict(sample_X)), (
                f"Reload prediction mismatch for {config_id}!"
            )
            rel_path = (
                str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
                if out_path.is_relative_to(PROJECT_ROOT)
                else str(out_path)
            )
            saved_artifacts[config_id] = {
                "path": rel_path,
                "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
                "reload_verified": True,
            }

    results = {
        "phase": "6.2",
        "experiment": "E1_combined_word_char_tfidf",
        "random_state": RANDOM_STATE,
        "train_folds_used": active_folds,
        "validation_fold_sanity_check": VAL_FOLD,
        "test_fold_0_excluded_from_modeling_and_eval": True,
        "test_fold_0_isolation_definition": (
            "Modeling and evaluation isolation only: `load_train_and_validation_only` "
            "reads the full normalized CSV and split manifest to verify ID/group/label "
            "alignment and zero cross-split group overlap, then filters out test fold 0 "
            "before fitting, CV, validation evaluation, and report generation."
        ),
        "split_summary_input_sha256": input_sha256,
        "data_meta": meta,
        "feature_configs": {
            "word_only": {
                **WORD_TFIDF_PARAMS,
                "ngram_range": list(WORD_TFIDF_PARAMS["ngram_range"]),
            },
            "combined_word_char": {
                "word": {**WORD_TFIDF_PARAMS, "ngram_range": list(WORD_TFIDF_PARAMS["ngram_range"])},
                "char": {
                    "analyzer": "char_wb",
                    "ngram_range": [3, 5],
                    "min_df": COMBINED_TFIDF_PARAMS["char_min_df"],
                    "max_df": 0.90,
                    "max_features": COMBINED_TFIDF_PARAMS["char_max_features"],
                    "sublinear_tf": True,
                },
            },
        },
        "acceptance_thresholds": ACCEPTANCE_THRESHOLDS,
        "phase5_2_word_reproduction": repro_checks,
        "saved_artifacts": saved_artifacts,
        "configurations": configurations,
        "paired_comparisons": paired_comparisons,
    }

    if save_outputs:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_e1_markdown_report(results, output_path=md_path)
        save_e1_comparison_chart(configurations, output_path=chart_path)

    return results


def main() -> None:
    try:
        print("=== Phase 6.2 — E1: Word-Only vs. Combined Word + Char_wb TF-IDF ===", flush=True)
        results = run_e1_experiment(save_outputs=True)
        print("\n--- 5-Fold Group-Aware CV Summary (Folds 2-6) ---")
        for c in results["configurations"]:
            cv = c["train_cv"]
            oof = cv["oof_metrics"]
            print(
                f"  [{c['config_id']:39s}] PR-AUC={cv['pr_auc']['mean']:.4f}+/-{cv['pr_auc']['std']:.4f} | "
                f"Rec={cv['recall_1']['mean']:.4f} Prec={cv['precision_1']['mean']:.4f} F1={cv['f1_1']['mean']:.4f} | "
                f"OOF FN={oof['fn']} FP={oof['fp']} | feats={cv['total_features']['mean']:,.0f}"
            )
        print("\n--- Validation Sanity Check (Fold 1) ---")
        for c in results["configurations"]:
            v = c["validation"]
            print(
                f"  [{c['config_id']:39s}] PR-AUC={v['pr_auc']:.4f} | "
                f"Rec={v['class_1']['recall']:.4f} Prec={v['class_1']['precision']:.4f} F1={v['class_1']['f1']:.4f} | "
                f"TN={v['tn']} FP={v['fp']} FN={v['fn']} TP={v['tp']}"
            )
        print("\n--- Paired Deltas (combined - word_only) & Acceptance ---")
        for comp in results["paired_comparisons"]:
            cd = comp["cv_deltas"]
            vd = comp["validation_deltas"]
            print(
                f"  [{comp['model_name']:20s}] CV dPR={cd['delta_pr_auc']:+.4f} dRec={cd['delta_recall_1']:+.4f} "
                f"dPrec={cd['delta_precision_1']:+.4f} folds_PR={cd['folds_pr_auc_improved']}/{cd['n_folds']} | "
                f"VAL dPR={vd['delta_pr_auc']:+.4f} dFN={vd['delta_fn']:+d} dFP={vd['delta_fp']:+d} | "
                f"MET={comp['checks']['meets_acceptance_criteria']}"
            )
        print(f"\nSaved JSON  : {E1_RESULTS_JSON_PATH}")
        print(f"Saved MD    : {E1_REPORT_MD_PATH}")
        print(f"Saved chart : {E1_CHART_PATH}")
        print(f"Saved models: {E1_MODELS_DIR} (ignored by Git)")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

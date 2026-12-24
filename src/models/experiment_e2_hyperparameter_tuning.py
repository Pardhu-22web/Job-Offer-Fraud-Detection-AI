"""
Phase 6.2 — Experiment E2: Controlled Hyperparameter Tuning (Word-Only TF-IDF)
------------------------------------------------------------------------------
Tests a small, pre-registered 18-configuration grid on the existing Phase 5.2
word-only TF-IDF `(1, 2)` features (E1 showed combined word + char_wb TF-IDF
did not meet acceptance criteria):

- Classifiers : `LogisticRegression`, `LinearSVC`
- `C`         : `0.5`, `1.0`, `2.0`
- `class_weight` : `"balanced"`, `{0: 1, 1: 5}`, `{0: 1, 1: 10}`
- Total       : 2 × 3 × 3 = 18 configurations

Rules & guarantees:
- Reuses `build_word_tfidf`, `WORD_TFIDF_PARAMS`, `load_train_and_validation_only`,
  `evaluate_predictions`, and `get_continuous_scores` unchanged.
- Primary comparison & selection: 5-fold group-aware CV strictly inside Train
  (`folds 2-6`), keeping every `dup_group_id` together and fitting TF-IDF
  independently inside each CV training fold (zero vocabulary leakage).
- Secondary sanity check: evaluates all 18 pre-registered configurations ONCE
  on Validation (`fold 1`) after CV completes; never tunes against validation.
- Test fold `0` is strictly excluded from fitting, CV, validation evaluation,
  selection, and reports (note: `load_train_and_validation_only` transiently
  reads the full normalized CSV and split manifest to verify alignment and zero
  cross-split group overlap before dropping test fold `0`).
- Zero modifications to Phase 5.2, Phase 6.1, or E1 artifacts/files.
- All outputs go strictly under `models/phase6_2/` and `reports/phase6_2/`.
- Captures and records any sklearn `ConvergenceWarning` per configuration
  rather than silently changing Phase 5.2 solver/iteration defaults.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.create_splits import (
    GROUP_COL,
    NORMALIZED_DATA_PATH,
    SPLIT_ASSIGNMENTS_PATH,
    SPLIT_SUMMARY_JSON_PATH,
    TARGET_COL,
    TEXT_COL,
)
from src.evaluation.metrics import evaluate_predictions, get_continuous_scores
from src.features.tfidf_features import build_word_tfidf
from src.models.train_baselines import (
    METRICS_JSON_PATH as BASELINE_METRICS_JSON_PATH,
    RANDOM_STATE,
    TRAIN_FOLDS,
    VAL_FOLD,
    WORD_TFIDF_PARAMS,
    load_train_and_validation_only,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
E2_MODELS_DIR = PROJECT_ROOT / "models" / "phase6_2"
E2_REPORTS_DIR = PROJECT_ROOT / "reports" / "phase6_2"
E2_RESULTS_JSON_PATH = E2_REPORTS_DIR / "e2_results.json"
E2_REPORT_MD_PATH = E2_REPORTS_DIR / "e2_report.md"
E2_CHART_PATH = E2_REPORTS_DIR / "e2_comparison.png"

E2_MODEL_FAMILIES: tuple[tuple[str, str, str], ...] = (
    ("logreg", "LogReg", "logreg_balanced"),
    ("linear_svc", "LinearSVC", "linear_svc_balanced"),
)
E2_C_VALUES: tuple[float, ...] = (0.5, 1.0, 2.0)
E2_CLASS_WEIGHT_SPECS: tuple[tuple[str, str | dict[int, int]], ...] = (
    ("balanced", "balanced"),
    ("w5", {0: 1, 1: 5}),
    ("w10", {0: 1, 1: 10}),
)
DEFAULT_THRESHOLDS: dict[str, float] = {
    "predict_proba": 0.5,
    "decision_function": 0.0,
}
SELECTION_THRESHOLDS = {
    "min_cv_pr_auc_gain": 0.015,
    "min_cv_f1_gain": 0.015,
    "max_cv_fpr_for_recall_gain": 0.020,
    "max_cv_precision_drop_for_recall_gain": -0.020,
    "min_folds_improved": 3,
    "max_pr_auc_std_increase": 0.015,
    "max_f1_std_increase": 0.020,
}
FLOAT_TOL = 1e-9


def build_e2_grid() -> list[dict]:
    """Return the exact pre-registered 18-configuration E2 grid."""
    grid: list[dict] = []
    for family, family_label, baseline_name in E2_MODEL_FAMILIES:
        for c_val in E2_C_VALUES:
            for w_label, w_spec in E2_CLASS_WEIGHT_SPECS:
                c_tag = str(c_val).replace(".", "p")
                config_id = f"{family}__C{c_tag}__{w_label}"
                is_baseline = (c_val == 1.0) and (w_label == "balanced")
                grid.append(
                    {
                        "config_id": config_id,
                        "model_family": family,
                        "family_label": family_label,
                        "baseline_model_name": baseline_name,
                        "C": float(c_val),
                        "class_weight_label": w_label,
                        "class_weight": w_spec,
                        "class_weight_serialized": (
                            "balanced" if w_spec == "balanced" else {str(k): int(v) for k, v in w_spec.items()}
                        ),
                        "is_phase5_2_baseline": bool(is_baseline),
                    }
                )
    return grid


def build_e2_classifier(
    model_family: str,
    C: float,
    class_weight: str | dict[int, int],
    random_state: int = RANDOM_STATE,
):
    """Build a fresh, UNFITTED E2 classifier keeping Phase 5.2 defaults unchanged."""
    if model_family == "logreg":
        return LogisticRegression(
            C=float(C),
            class_weight=class_weight,
            max_iter=1000,
            random_state=random_state,
        )
    if model_family == "linear_svc":
        return LinearSVC(
            C=float(C),
            class_weight=class_weight,
            random_state=random_state,
        )
    raise ValueError(f"Unsupported E2 model family: {model_family!r}.")


def build_e2_pipeline(spec: dict, random_state: int = RANDOM_STATE) -> Pipeline:
    """Return a fresh, UNFITTED word-only TF-IDF + E2 classifier Pipeline."""
    return Pipeline(
        [
            ("tfidf", build_word_tfidf(**WORD_TFIDF_PARAMS)),
            (
                "clf",
                build_e2_classifier(
                    model_family=spec["model_family"],
                    C=spec["C"],
                    class_weight=spec["class_weight"],
                    random_state=random_state,
                ),
            ),
        ]
    )


def _mean_std(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def _summarize_cv(
    fold_results: list[dict],
    y_true_all: np.ndarray,
    oof_pred: np.ndarray,
    oof_score: np.ndarray,
    score_type: str,
) -> dict:
    return {
        "score_type": score_type,
        "pr_auc": _mean_std([r["pr_auc"] for r in fold_results if r["pr_auc"] is not None]),
        "roc_auc": _mean_std([r["roc_auc"] for r in fold_results if r["roc_auc"] is not None]),
        "precision_1": _mean_std([r["class_1"]["precision"] for r in fold_results]),
        "recall_1": _mean_std([r["class_1"]["recall"] for r in fold_results]),
        "f1_1": _mean_std([r["class_1"]["f1"] for r in fold_results]),
        "macro_f1": _mean_std([r["macro_f1"] for r in fold_results]),
        "accuracy_secondary": _mean_std([r["accuracy_secondary"] for r in fold_results]),
        "fn": _mean_std([r["fn"] for r in fold_results]),
        "fp": _mean_std([r["fp"] for r in fold_results]),
        "fn_rate": _mean_std([r["fn_rate"] for r in fold_results]),
        "fpr": _mean_std([r["fpr"] for r in fold_results]),
        "fit_seconds": _mean_std([r["fit_seconds"] for r in fold_results]),
        "infer_seconds": _mean_std([r["infer_seconds"] for r in fold_results]),
        "clf_fit_seconds": _mean_std([r["clf_fit_seconds"] for r in fold_results]),
        "clf_infer_seconds": _mean_std([r["clf_infer_seconds"] for r in fold_results]),
        "vocab_size": _mean_std([r["vocab_size"] for r in fold_results]),
        "convergence_warnings_count": int(sum(1 for r in fold_results if r["convergence_warning"])),
        "oof_metrics": evaluate_predictions(y_true_all, oof_pred, oof_score),
    }


def compute_vs_baseline_comparison(cfg: dict, baseline_cfg: dict) -> dict:
    """Compare one E2 config against its matched Phase 5.2 word-only baseline using CV only for selection."""
    b_cv = baseline_cfg["train_cv"]
    c_cv = cfg["train_cv"]
    b_oof = b_cv["oof_metrics"]
    c_oof = c_cv["oof_metrics"]
    b_val = baseline_cfg["validation"]
    c_val = cfg["validation"]

    b_folds = {int(r["fold"]): r for r in baseline_cfg["train_cv_folds"]}
    c_folds = {int(r["fold"]): r for r in cfg["train_cv_folds"]}
    common_folds = sorted(set(b_folds).intersection(c_folds))

    folds_pr_up = sum(
        1
        for f in common_folds
        if c_folds[f]["pr_auc"] is not None
        and b_folds[f]["pr_auc"] is not None
        and c_folds[f]["pr_auc"] > b_folds[f]["pr_auc"]
    )
    folds_f1_up = sum(1 for f in common_folds if c_folds[f]["class_1"]["f1"] > b_folds[f]["class_1"]["f1"])
    folds_rec_up = sum(1 for f in common_folds if c_folds[f]["class_1"]["recall"] > b_folds[f]["class_1"]["recall"])

    d_pr = float(c_cv["pr_auc"]["mean"] - b_cv["pr_auc"]["mean"])
    d_pr_std = float(c_cv["pr_auc"]["std"] - b_cv["pr_auc"]["std"])
    d_roc = float(c_cv["roc_auc"]["mean"] - b_cv["roc_auc"]["mean"])
    d_prec = float(c_cv["precision_1"]["mean"] - b_cv["precision_1"]["mean"])
    d_rec = float(c_cv["recall_1"]["mean"] - b_cv["recall_1"]["mean"])
    d_f1 = float(c_cv["f1_1"]["mean"] - b_cv["f1_1"]["mean"])
    d_f1_std = float(c_cv["f1_1"]["std"] - b_cv["f1_1"]["std"])
    d_fpr = float(c_cv["fpr"]["mean"] - b_cv["fpr"]["mean"])

    val_d_pr = (
        float(c_val["pr_auc"] - b_val["pr_auc"])
        if (c_val["pr_auc"] is not None and b_val["pr_auc"] is not None)
        else None
    )

    pr_gain_pass = (
        d_pr >= SELECTION_THRESHOLDS["min_cv_pr_auc_gain"]
        and folds_pr_up >= SELECTION_THRESHOLDS["min_folds_improved"]
    )
    f1_gain_pass = (
        d_f1 >= SELECTION_THRESHOLDS["min_cv_f1_gain"]
        and c_cv["fpr"]["mean"] <= SELECTION_THRESHOLDS["max_cv_fpr_for_recall_gain"]
        and d_prec >= SELECTION_THRESHOLDS["max_cv_precision_drop_for_recall_gain"]
        and folds_f1_up >= SELECTION_THRESHOLDS["min_folds_improved"]
    )
    recall_gain_pass = (
        d_rec > 0.0
        and c_cv["fpr"]["mean"] <= SELECTION_THRESHOLDS["max_cv_fpr_for_recall_gain"]
        and d_prec >= SELECTION_THRESHOLDS["max_cv_precision_drop_for_recall_gain"]
        and folds_rec_up >= SELECTION_THRESHOLDS["min_folds_improved"]
    )
    std_ok = (
        d_pr_std <= SELECTION_THRESHOLDS["max_pr_auc_std_increase"]
        and d_f1_std <= SELECTION_THRESHOLDS["max_f1_std_increase"]
    )
    meets_cv_selection = (not cfg["is_phase5_2_baseline"]) and (pr_gain_pass or f1_gain_pass or recall_gain_pass) and std_ok

    return {
        "cv_deltas": {
            "delta_pr_auc": d_pr,
            "delta_pr_auc_std": d_pr_std,
            "delta_roc_auc": d_roc,
            "delta_precision_1": d_prec,
            "delta_recall_1": d_rec,
            "delta_f1_1": d_f1,
            "delta_f1_1_std": d_f1_std,
            "delta_fpr": d_fpr,
            "oof_delta_fn": int(c_oof["fn"] - b_oof["fn"]),
            "oof_delta_fp": int(c_oof["fp"] - b_oof["fp"]),
            "folds_pr_auc_improved": int(folds_pr_up),
            "folds_f1_improved": int(folds_f1_up),
            "folds_recall_improved": int(folds_rec_up),
            "n_folds": int(len(common_folds)),
        },
        "validation_deltas": {
            "delta_pr_auc": val_d_pr,
            "delta_recall_1": float(c_val["class_1"]["recall"] - b_val["class_1"]["recall"]),
            "delta_precision_1": float(c_val["class_1"]["precision"] - b_val["class_1"]["precision"]),
            "delta_f1_1": float(c_val["class_1"]["f1"] - b_val["class_1"]["f1"]),
            "delta_fn": int(c_val["fn"] - b_val["fn"]),
            "delta_fp": int(c_val["fp"] - b_val["fp"]),
        },
        "checks": {
            "cv_pr_auc_meaningful_and_consistent": bool(pr_gain_pass),
            "cv_f1_meaningful_and_consistent": bool(f1_gain_pass),
            "cv_recall_up_acceptable_prec_fpr_and_consistent": bool(recall_gain_pass),
            "cv_std_not_inflated": bool(std_ok),
            "meets_cv_selection_criteria": bool(meets_cv_selection),
        },
    }


def select_e2_recommendations(configurations: list[dict]) -> dict:
    """
    Recommend candidates strictly from 5-fold CV criteria (never validation!).
    Prefers parsimonious configs (closest to C=1.0, balanced) among ties.
    """
    def _simplicity_key(c: dict) -> tuple:
        return (
            0 if c["class_weight_label"] == "balanced" else 1,
            abs(c["C"] - 1.0),
            c["C"],
        )

    per_family: dict[str, dict] = {}
    for family, family_label, baseline_name in E2_MODEL_FAMILIES:
        fam_cfgs = [c for c in configurations if c["model_family"] == family]
        qualifying = [c for c in fam_cfgs if c["vs_baseline"]["checks"]["meets_cv_selection_criteria"]]
        best_cv_pr = max(fam_cfgs, key=lambda c: (c["train_cv"]["pr_auc"]["mean"], -_simplicity_key(c)[1]))
        best_cv_f1 = max(fam_cfgs, key=lambda c: (c["train_cv"]["f1_1"]["mean"], -_simplicity_key(c)[1]))
        if qualifying:
            winner = max(
                qualifying,
                key=lambda c: (
                    c["train_cv"]["pr_auc"]["mean"] + c["train_cv"]["f1_1"]["mean"],
                    -_simplicity_key(c)[0],
                    -_simplicity_key(c)[1],
                ),
            )
            per_family[family] = {
                "baseline_model_name": baseline_name,
                "improved_over_baseline": True,
                "recommended_config_id": winner["config_id"],
                "qualifying_config_ids": [c["config_id"] for c in qualifying],
                "best_cv_pr_auc_config_id": best_cv_pr["config_id"],
                "best_cv_f1_config_id": best_cv_f1["config_id"],
            }
        else:
            per_family[family] = {
                "baseline_model_name": baseline_name,
                "improved_over_baseline": False,
                "recommended_config_id": None,
                "qualifying_config_ids": [],
                "best_cv_pr_auc_config_id": best_cv_pr["config_id"],
                "best_cv_f1_config_id": best_cv_f1["config_id"],
            }

    any_improved = any(v["improved_over_baseline"] for v in per_family.values())
    return {
        "selection_basis": "5-fold group-aware CV on train folds 2-6 ONLY (validation fold 1 NOT used for selection)",
        "any_config_met_selection_criteria": bool(any_improved),
        "per_family": per_family,
    }


def _verify_phase5_2_reproduction(
    configurations: list[dict],
    baseline_metrics_path: Path,
    tol: float = FLOAT_TOL,
) -> dict[str, dict]:
    """Read-only check confirming the two C=1.0, balanced configs match Phase 5.2 exactly."""
    if not baseline_metrics_path.exists():
        return {}
    stored = json.loads(baseline_metrics_path.read_text(encoding="utf-8"))
    by_name = {m["model_name"]: m for m in stored["models"]}
    out: dict[str, dict] = {}
    for cfg in configurations:
        if not cfg["is_phase5_2_baseline"]:
            continue
        bname = cfg["baseline_model_name"]
        if bname not in by_name:
            continue
        s_val = by_name[bname]["validation"]
        c_val = cfg["validation"]
        mismatches = []
        for k in ("n_samples", "tn", "fp", "fn", "tp"):
            if int(c_val[k]) != int(s_val[k]):
                mismatches.append(f"{k}: got {c_val[k]}, expected {s_val[k]}")
        for k in ("pr_auc", "roc_auc", "fn_rate", "fpr"):
            if abs(float(c_val[k]) - float(s_val[k])) > tol:
                mismatches.append(f"{k}: got {c_val[k]}, expected {s_val[k]}")
        for sub in ("precision", "recall", "f1"):
            if abs(float(c_val["class_1"][sub]) - float(s_val["class_1"][sub])) > tol:
                mismatches.append(f"class_1.{sub}: got {c_val['class_1'][sub]}, expected {s_val['class_1'][sub]}")
        out[bname] = {"exact_match": len(mismatches) == 0, "mismatches": mismatches}
    return out


def save_e2_comparison_chart(
    configurations: list[dict],
    output_path: Path = E2_CHART_PATH,
) -> Path:
    """Visualize CV PR-AUC, CV F1(1), CV Recall vs Precision, and Validation PR-AUC heatmaps."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))

    c_vals = [str(c) for c in E2_C_VALUES]
    w_vals = [w for w, _ in E2_CLASS_WEIGHT_SPECS]

    def _matrix(family: str, getter) -> np.ndarray:
        mat = np.zeros((len(w_vals), len(c_vals)), dtype=float)
        for i, wl in enumerate(w_vals):
            for j, cv in enumerate(E2_C_VALUES):
                hit = next(
                    c
                    for c in configurations
                    if c["model_family"] == family and c["C"] == cv and c["class_weight_label"] == wl
                )
                mat[i, j] = float(getter(hit))
        return mat

    panels = [
        (0, 0, "logreg", lambda c: c["train_cv"]["pr_auc"]["mean"], "LogReg — 5-Fold CV PR-AUC", "YlGnBu"),
        (0, 1, "linear_svc", lambda c: c["train_cv"]["pr_auc"]["mean"], "LinearSVC — 5-Fold CV PR-AUC", "YlGnBu"),
        (1, 0, "logreg", lambda c: c["train_cv"]["f1_1"]["mean"], "LogReg — 5-Fold CV F1 (Class 1)", "YlOrRd"),
        (1, 1, "linear_svc", lambda c: c["train_cv"]["f1_1"]["mean"], "LinearSVC — 5-Fold CV F1 (Class 1)", "YlOrRd"),
    ]
    for r, col, fam, getter, title, cmap in panels:
        ax = axes[r, col]
        mat = _matrix(fam, getter)
        sns.heatmap(
            mat,
            annot=True,
            fmt=".4f",
            cmap=cmap,
            xticklabels=[f"C={c}" for c in c_vals],
            yticklabels=w_vals,
            cbar=True,
            ax=ax,
            annot_kws={"size": 10.5, "weight": "bold"},
        )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Regularization C")
        ax.set_ylabel("Class Weight")

    fig.suptitle(
        "Phase 6.2 — E2: Controlled Word-Only TF-IDF Hyperparameter Grid (Train Folds 2–6 CV)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return output_path


def write_e2_markdown_report(results: dict, output_path: Path = E2_REPORT_MD_PATH) -> Path:
    """Write the complete Phase 6.2 E2 Markdown report clearly separating CV vs. Validation."""
    lines: list[str] = []
    add = lines.append
    meta = results["data_meta"]
    recs = results["recommendations"]

    add("# Phase 6.2 — Experiment E2 Report: Controlled Hyperparameter Tuning (Word-Only TF-IDF)")
    add("")
    add("> **Scope:** Pre-registered 18-configuration grid on the existing Phase 5.2 **word-only TF-IDF `(1, 2)`** features (`2` classifiers: `LogisticRegression`, `LinearSVC` × `C ∈ {0.5, 1.0, 2.0}` × `class_weight ∈ {'balanced', {0:1, 1:5}, {0:1, 1:10}}`). Default thresholds (`0.5` for `predict_proba`, `0.0` for `decision_function`) are unchanged. No E3/E4 features or other model families were introduced.")
    add(">")
    add(f"> **Isolation & anti-leakage:** Primary comparison & selection use **5-fold group-aware CV strictly inside Train (`folds 2–6`, `{meta['train_rows']:,}` rows, `{meta['train_groups']:,}` groups, `{meta['train_suspicious']}` suspicious)**. TF-IDF is fit independently inside each CV training fold. All 18 pre-registered configs were evaluated **once** on **Validation (`fold 1`, `{meta['validation_rows']:,}` rows, `{meta['validation_groups']:,}` groups, `{meta['validation_suspicious']}` suspicious)** as a sanity check only. Test fold `0` (`{meta['locked_test_rows_excluded']:,}` rows) was excluded from fitting, CV, validation evaluation, selection, and reporting (note: `load_train_and_validation_only` transiently reads the full normalized CSV/manifest solely to verify ID/group/label alignment and zero cross-split group overlap before dropping test fold `0`).")
    add("")

    add("## 1. Setup & Phase 5.2 Baseline Reproduction")
    add("")
    add(f"- **TF-IDF:** `word`, `ngram_range={tuple(WORD_TFIDF_PARAMS['ngram_range'])}`, `min_df={WORD_TFIDF_PARAMS['min_df']}`, `max_df={WORD_TFIDF_PARAMS['max_df']}`, `max_features={WORD_TFIDF_PARAMS['max_features']:,}`, `sublinear_tf={WORD_TFIDF_PARAMS['sublinear_tf']}`")
    add(f"- **Random seed:** `{RANDOM_STATE}` | **Note on `LinearSVC`:** outputs raw margin scores (`decision_function`), **not** calibrated probabilities.")
    add("- **Phase 5.2 baseline exact reproduction (`C=1.0`, `balanced`):**")
    for bname, chk in results.get("phase5_2_baseline_reproduction", {}).items():
        add(f"  - `{bname}`: **{'EXACT MATCH' if chk['exact_match'] else 'MISMATCH'}**")
    add("")

    add("## 2. Primary Results: 5-Fold Group-Aware CV (`folds 2–6`, Mean ± Std)")
    add("")
    add("| Config ID | Base | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | OOF FN / FP | ΔPR-AUC | ΔF1 | Folds Up (PR/F1/Rec) | Warn | Fit (s) |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |")
    for c in results["configurations"]:
        cv = c["train_cv"]
        oof = cv["oof_metrics"]
        d = c["vs_baseline"]["cv_deltas"]
        btag = "BASE" if c["is_phase5_2_baseline"] else ""
        add(
            f"| `{c['config_id']}` | {btag} | "
            f"**{cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f}** | "
            f"{cv['precision_1']['mean']:.4f} ± {cv['precision_1']['std']:.4f} | "
            f"{cv['recall_1']['mean']:.4f} ± {cv['recall_1']['std']:.4f} | "
            f"**{cv['f1_1']['mean']:.4f} ± {cv['f1_1']['std']:.4f}** | "
            f"{cv['roc_auc']['mean']:.4f} ± {cv['roc_auc']['std']:.4f} | "
            f"{oof['fn']} / {oof['fp']} | "
            f"`{d['delta_pr_auc']:+.4f}` | `{d['delta_f1_1']:+.4f}` | "
            f"{d['folds_pr_auc_improved']}/{d['folds_f1_improved']}/{d['folds_recall_improved']} | "
            f"{cv['convergence_warnings_count']} | {cv['fit_seconds']['mean']:.2f} |"
        )
    add("")

    add("## 3. Secondary Sanity Check: Validation Fold `1` (`n = 2,266`, `101` Suspicious)")
    add("")
    add("*(Evaluated once per pre-registered config — **NOT** used for selection. Remember `1` FN shifts validation Recall by `~1.0` pp.)*")
    add("")
    add("| Config ID | PR-AUC | Precision (`1`) | Recall (`1`) | F1 (`1`) | ROC-AUC | TN | FP | **FN** | TP | Val ΔPR-AUC | Val ΔFN / ΔFP | Size (MB) | Infer (ms/doc) |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |")
    for c in results["configurations"]:
        v = c["validation"]
        vd = c["vs_baseline"]["validation_deltas"]
        sz = results["saved_artifacts"].get(c["config_id"], {}).get("size_mb", 0.0)
        ms_doc = (v["infer_seconds"] * 1000.0) / v["n_samples"]
        add(
            f"| `{c['config_id']}` | **{v['pr_auc']:.4f}** | "
            f"{v['class_1']['precision']:.4f} | {v['class_1']['recall']:.4f} | "
            f"**{v['class_1']['f1']:.4f}** | {v['roc_auc']:.4f} | "
            f"{v['tn']:,} | {v['fp']} | **{v['fn']}** | {v['tp']} | "
            f"`{vd['delta_pr_auc']:+.4f}` | `{vd['delta_fn']:+d}` / `{vd['delta_fp']:+d}` | "
            f"{sz:.3f} | {ms_doc:.2f} |"
        )
    add("")

    add("## 4. Selection Criteria Check & Recommendation (CV-Only Basis)")
    add("")
    add(f"Criteria (non-baseline configs, vs. matched Phase 5.2 baseline): CV PR-AUC Δ ≥ `+{SELECTION_THRESHOLDS['min_cv_pr_auc_gain']:.3f}` (≥3/5 folds up), **OR** CV F1(`1`) Δ ≥ `+{SELECTION_THRESHOLDS['min_cv_f1_gain']:.3f}` (≥3/5 folds up, FPR ≤ `{SELECTION_THRESHOLDS['max_cv_fpr_for_recall_gain']:.2f}`, ΔPrec ≥ `{SELECTION_THRESHOLDS['max_cv_precision_drop_for_recall_gain']:.2f}`), **OR** CV Recall(`1`) Δ > `0` (≥3/5 folds up, FPR ≤ `{SELECTION_THRESHOLDS['max_cv_fpr_for_recall_gain']:.2f}`, ΔPrec ≥ `{SELECTION_THRESHOLDS['max_cv_precision_drop_for_recall_gain']:.2f}`), **AND** CV std not inflated (`ΔPR-AUC std ≤ +0.015`, `ΔF1 std ≤ +0.020`).")
    add("")
    for fam, info in recs["per_family"].items():
        add(f"- **`{fam}` (baseline: `{info['baseline_model_name']}`):**")
        add(f"  - Best CV PR-AUC config: `{info['best_cv_pr_auc_config_id']}`")
        add(f"  - Best CV F1(`1`) config: `{info['best_cv_f1_config_id']}`")
        add(f"  - Qualifying configs meeting CV criteria: `{info['qualifying_config_ids'] or 'NONE'}`")
        if info["improved_over_baseline"]:
            add(f"  - **Recommendation:** **`{info['recommended_config_id']}`**")
        else:
            add("  - **Recommendation:** Keep Phase 5.2 baseline (no config met CV selection criteria).")
    add("")

    add("## 5. Artifacts Saved")
    add("")
    add("- Script: `src/models/experiment_e2_hyperparameter_tuning.py`")
    add("- Tests: `tests/test_experiment_e2.py`")
    add("- JSON results: `reports/phase6_2/e2_results.json`")
    add("- Chart: `reports/phase6_2/e2_comparison.png`")
    add("- Fitted pipelines (ignored by Git): `models/phase6_2/e2_*.joblib`")
    add("- Phase 5.2, Phase 6.1, and E1 artifacts: **untouched**")
    add("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _fit_with_warning_capture(clf, X, y) -> tuple[float, list[str]]:
    caught: list[str] = []
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(X, y)
    elapsed = time.perf_counter() - t0
    for w in wlist:
        if issubclass(w.category, ConvergenceWarning):
            caught.append(str(w.message))
    return elapsed, caught


def run_e2_experiment(
    data_path: Path = NORMALIZED_DATA_PATH,
    splits_path: Path = SPLIT_ASSIGNMENTS_PATH,
    baseline_metrics_path: Path | None = BASELINE_METRICS_JSON_PATH,
    split_summary_path: Path | None = SPLIT_SUMMARY_JSON_PATH,
    save_outputs: bool = True,
    models_dir: Path = E2_MODELS_DIR,
    json_path: Path = E2_RESULTS_JSON_PATH,
    md_path: Path = E2_REPORT_MD_PATH,
    chart_path: Path = E2_CHART_PATH,
) -> dict:
    """Execute Phase 6.2 Experiment E2 end-to-end without touching test fold 0."""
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

    active_folds = sorted(int(f) for f in np.unique(folds))
    if not active_folds:
        raise ValueError("No training folds found in train_df.")
    if VAL_FOLD in active_folds or 0 in active_folds:
        raise AssertionError(f"Non-train fold leaked into train_df: {active_folds}")

    grid = build_e2_grid()
    oof_preds = {s["config_id"]: np.zeros(len(train_df), dtype=int) for s in grid}
    oof_scores = {s["config_id"]: np.zeros(len(train_df), dtype=float) for s in grid}
    fold_records: dict[str, list[dict]] = {s["config_id"]: [] for s in grid}
    score_types: dict[str, str] = {}

    # 1. 5-fold group-aware CV strictly inside train folds (word-only TF-IDF fit once per fold).
    for val_fold in active_folds:
        inner_val_mask = folds == val_fold
        inner_train_mask = ~inner_val_mask
        assert set(groups[inner_train_mask]).isdisjoint(set(groups[inner_val_mask])), (
            f"CV group leakage detected in fold {val_fold}!"
        )

        vec = build_word_tfidf(**WORD_TFIDF_PARAMS)
        t_v0 = time.perf_counter()
        X_in_tr = vec.fit_transform(X_train[inner_train_mask])
        vec_fit_sec = time.perf_counter() - t_v0

        t_vt0 = time.perf_counter()
        X_in_va = vec.transform(X_train[inner_val_mask])
        vec_inf_sec = time.perf_counter() - t_vt0
        vocab_size = int(len(vec.vocabulary_))

        print(
            f"  Fold {val_fold}: word TF-IDF fit={vec_fit_sec:.2f}s, "
            f"transform={vec_inf_sec:.2f}s, vocab={vocab_size:,}",
            flush=True,
        )

        for spec in grid:
            cid = spec["config_id"]
            clf = build_e2_classifier(
                model_family=spec["model_family"],
                C=spec["C"],
                class_weight=spec["class_weight"],
                random_state=RANDOM_STATE,
            )
            clf_fit_sec, conv_msgs = _fit_with_warning_capture(clf, X_in_tr, y_train[inner_train_mask])

            t1 = time.perf_counter()
            y_pred = np.asarray(clf.predict(X_in_va), dtype=int)
            y_score, stype = get_continuous_scores(clf, X_in_va)
            clf_inf_sec = time.perf_counter() - t1

            oof_preds[cid][inner_val_mask] = y_pred
            oof_scores[cid][inner_val_mask] = y_score
            score_types[cid] = stype

            metrics = evaluate_predictions(y_train[inner_val_mask], y_pred, y_score)
            metrics["fold"] = int(val_fold)
            metrics["vec_fit_seconds"] = round(vec_fit_sec, 4)
            metrics["vec_infer_seconds"] = round(vec_inf_sec, 4)
            metrics["clf_fit_seconds"] = round(clf_fit_sec, 4)
            metrics["clf_infer_seconds"] = round(clf_inf_sec, 4)
            metrics["fit_seconds"] = round(vec_fit_sec + clf_fit_sec, 4)
            metrics["infer_seconds"] = round(vec_inf_sec + clf_inf_sec, 4)
            metrics["vocab_size"] = vocab_size
            metrics["convergence_warning"] = len(conv_msgs) > 0
            fold_records[cid].append(metrics)

    # 2. One-shot Validation fold 1 sanity check after fitting full train folds 2-6.
    full_vec = build_word_tfidf(**WORD_TFIDF_PARAMS)
    t_fv0 = time.perf_counter()
    X_tr_vec = full_vec.fit_transform(X_train)
    fv_fit_sec = time.perf_counter() - t_fv0

    t_fvt0 = time.perf_counter()
    X_va_vec = full_vec.transform(X_val)
    fv_inf_sec = time.perf_counter() - t_fvt0
    full_vocab = int(len(full_vec.vocabulary_))
    print(
        f"  Full train: word TF-IDF fit={fv_fit_sec:.2f}s, "
        f"val transform={fv_inf_sec:.2f}s, vocab={full_vocab:,}",
        flush=True,
    )

    configurations: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    for spec in grid:
        cid = spec["config_id"]
        clf = build_e2_classifier(
            model_family=spec["model_family"],
            C=spec["C"],
            class_weight=spec["class_weight"],
            random_state=RANDOM_STATE,
        )
        clf_fit_sec, conv_msgs = _fit_with_warning_capture(clf, X_tr_vec, y_train)

        t1 = time.perf_counter()
        y_pred = np.asarray(clf.predict(X_va_vec), dtype=int)
        y_score, stype = get_continuous_scores(clf, X_va_vec)
        clf_inf_sec = time.perf_counter() - t1

        val_metrics = evaluate_predictions(y_val, y_pred, y_score)
        val_metrics["vec_fit_seconds"] = round(fv_fit_sec, 4)
        val_metrics["vec_infer_seconds"] = round(fv_inf_sec, 4)
        val_metrics["clf_fit_seconds"] = round(clf_fit_sec, 4)
        val_metrics["clf_infer_seconds"] = round(clf_inf_sec, 4)
        val_metrics["fit_seconds"] = round(fv_fit_sec + clf_fit_sec, 4)
        val_metrics["infer_seconds"] = round(fv_inf_sec + clf_inf_sec, 4)
        val_metrics["vocab_size"] = full_vocab
        val_metrics["convergence_warning"] = len(conv_msgs) > 0
        val_metrics["convergence_warning_messages"] = conv_msgs

        fitted_pipelines[cid] = Pipeline([("tfidf", deepcopy(full_vec)), ("clf", clf)])
        cv_summary = _summarize_cv(
            fold_records[cid],
            y_train,
            oof_preds[cid],
            oof_scores[cid],
            score_types[cid],
        )

        configurations.append(
            {
                "config_id": cid,
                "model_family": spec["model_family"],
                "family_label": spec["family_label"],
                "baseline_model_name": spec["baseline_model_name"],
                "C": spec["C"],
                "class_weight_label": spec["class_weight_label"],
                "class_weight": spec["class_weight_serialized"],
                "is_phase5_2_baseline": spec["is_phase5_2_baseline"],
                "score_type": stype,
                "default_threshold": DEFAULT_THRESHOLDS[stype],
                "train_cv": cv_summary,
                "train_cv_folds": fold_records[cid],
                "validation": val_metrics,
            }
        )

    # 3. Compare every config against its matched Phase 5.2 word-only baseline.
    baseline_by_family = {
        c["model_family"]: c for c in configurations if c["is_phase5_2_baseline"]
    }
    for cfg in configurations:
        cfg["vs_baseline"] = compute_vs_baseline_comparison(cfg, baseline_by_family[cfg["model_family"]])

    recommendations = select_e2_recommendations(configurations)
    repro_checks = (
        _verify_phase5_2_reproduction(configurations, baseline_metrics_path)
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
        for cid, pipe in fitted_pipelines.items():
            out_path = models_dir / f"e2_{cid}.joblib"
            joblib.dump(pipe, out_path)
            reloaded = joblib.load(out_path)
            assert np.array_equal(pipe.predict(sample_X), reloaded.predict(sample_X)), (
                f"Reload prediction mismatch for {cid}!"
            )
            rel_path = (
                str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/")
                if out_path.is_relative_to(PROJECT_ROOT)
                else str(out_path)
            )
            saved_artifacts[cid] = {
                "path": rel_path,
                "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
                "reload_verified": True,
            }

    results = {
        "phase": "6.2",
        "experiment": "E2_controlled_hyperparameter_tuning",
        "random_state": RANDOM_STATE,
        "train_folds_used": active_folds,
        "validation_fold_sanity_check": VAL_FOLD,
        "test_fold_0_excluded_from_modeling_and_eval": True,
        "test_fold_0_isolation_definition": (
            "Modeling and evaluation isolation only: `load_train_and_validation_only` "
            "reads the full normalized CSV and split manifest to verify ID/group/label "
            "alignment and zero cross-split group overlap, then filters out test fold 0 "
            "before fitting, CV, validation evaluation, selection, and reporting."
        ),
        "split_summary_input_sha256": input_sha256,
        "data_meta": meta,
        "tfidf_params": {
            **WORD_TFIDF_PARAMS,
            "ngram_range": list(WORD_TFIDF_PARAMS["ngram_range"]),
        },
        "grid_spec": {
            "model_families": [f for f, _, _ in E2_MODEL_FAMILIES],
            "C_values": list(E2_C_VALUES),
            "class_weights": [
                {"label": wl, "value": ("balanced" if wv == "balanced" else {str(k): v for k, v in wv.items()})}
                for wl, wv in E2_CLASS_WEIGHT_SPECS
            ],
            "n_configs": len(grid),
        },
        "selection_thresholds": SELECTION_THRESHOLDS,
        "phase5_2_baseline_reproduction": repro_checks,
        "recommendations": recommendations,
        "saved_artifacts": saved_artifacts,
        "configurations": configurations,
    }

    if save_outputs:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        write_e2_markdown_report(results, output_path=md_path)
        save_e2_comparison_chart(configurations, output_path=chart_path)

    return results


def main() -> None:
    try:
        print("=== Phase 6.2 — E2: Controlled Hyperparameter Tuning (Word-Only TF-IDF) ===", flush=True)
        results = run_e2_experiment(save_outputs=True)
        print("\n--- 5-Fold CV Results (Folds 2-6, Mean +/- Std) ---")
        for c in results["configurations"]:
            cv = c["train_cv"]
            oof = cv["oof_metrics"]
            d = c["vs_baseline"]["cv_deltas"]
            met = "PASS" if c["vs_baseline"]["checks"]["meets_cv_selection_criteria"] else ("BASE" if c["is_phase5_2_baseline"] else "----")
            print(
                f"  [{c['config_id']:26s}] {met} | PR={cv['pr_auc']['mean']:.4f}({d['delta_pr_auc']:+.4f}) | "
                f"F1={cv['f1_1']['mean']:.4f}({d['delta_f1_1']:+.4f}) | "
                f"Rec={cv['recall_1']['mean']:.4f} Prec={cv['precision_1']['mean']:.4f} | "
                f"OOF FN={oof['fn']:3d} FP={oof['fp']:3d} | warn={cv['convergence_warnings_count']}"
            )
        print("\n--- CV Recommendations (Validation Fold 1 NOT used for selection) ---")
        for fam, info in results["recommendations"]["per_family"].items():
            print(
                f"  {fam:11s}: improved={info['improved_over_baseline']} | "
                f"recommended={info['recommended_config_id']} | "
                f"best_PR={info['best_cv_pr_auc_config_id']} | best_F1={info['best_cv_f1_config_id']}"
            )
        print(f"\nSaved JSON  : {E2_RESULTS_JSON_PATH}")
        print(f"Saved MD    : {E2_REPORT_MD_PATH}")
        print(f"Saved chart : {E2_CHART_PATH}")
        print(f"Saved models: {E2_MODELS_DIR} (18 pipelines, ignored by Git)")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

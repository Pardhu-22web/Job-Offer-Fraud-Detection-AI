"""
Phase 5.2: Baseline Model Training & Comparison
-----------------------------------------------
Trains and compares explainable word-level TF-IDF baseline classifiers using
the Phase 5.1 leakage-safe group-aware split:

- Train      : folds 2, 3, 4, 5, 6 (5-fold group-aware CV inside train ONLY)
- Validation : fold 1              (model comparison ONLY; zero tuning here)
- Test       : fold 0              (isolated from training/CV/validation/selection)

Models (all using word-level TF-IDF (1,2) only — no char_wb features):
1. `dummy_most_frequent` : DummyClassifier(strategy="most_frequent")
2. `logreg_default`      : TF-IDF + LogisticRegression (unweighted)
3. `logreg_balanced`     : TF-IDF + LogisticRegression (class_weight="balanced")
4. `multinomial_nb`      : TF-IDF + MultinomialNB(alpha=1.0)
5. `linear_svc_default`  : TF-IDF + LinearSVC (unweighted)
6. `linear_svc_balanced` : TF-IDF + LinearSVC (class_weight="balanced")

Anti-leakage guarantees:
- The loader reads the full normalized dataset and split manifest solely to
  verify `job_id`, `dup_group_id`, `label`, and zero-group-overlap integrity
  across all splits, then filters out test rows before returning train/val.
- Test rows are excluded from model fitting, group-aware cross-validation,
  validation evaluation, and model selection.
- Fresh unfitted `Pipeline`s fit TF-IDF vocabulary & IDF strictly on training
  data inside every CV fold and again on `train` for validation evaluation.
- Saved `.joblib` artifacts are written only after evaluation succeeds and
  verified via reload prediction checks.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data.create_splits import (
    GROUP_COL,
    NORMALIZED_DATA_PATH,
    SPLIT_ASSIGNMENTS_PATH,
    SPLIT_SUMMARY_JSON_PATH,
    TARGET_COL,
    TEXT_COL,
    validate_no_group_leakage,
)
from src.evaluation.metrics import evaluate_predictions, get_continuous_scores
from src.features.tfidf_features import build_word_tfidf


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models" / "baselines"
METRICS_JSON_PATH = PROJECT_ROOT / "reports" / "phase5_2_baseline_metrics.json"
REPORT_MD_PATH = PROJECT_ROOT / "reports" / "phase5_2_baseline_report.md"
CHART_COMPARE_PATH = PROJECT_ROOT / "reports" / "figures" / "09_phase5_2_baseline_comparison.png"
CHART_CM_PR_PATH = PROJECT_ROOT / "reports" / "figures" / "10_phase5_2_confusion_matrices_and_pr_curves.png"

RANDOM_STATE = 42
TRAIN_FOLDS = [2, 3, 4, 5, 6]
VAL_FOLD = 1

WORD_TFIDF_PARAMS = {
    "ngram_range": (1, 2),
    "min_df": 3,
    "max_df": 0.90,
    "max_features": 50_000,
    "sublinear_tf": True,
}

MODEL_SPECS: list[tuple[str, str]] = [
    ("dummy_most_frequent", "Dummy (most_frequent)"),
    ("logreg_default", "LogReg (default)"),
    ("logreg_balanced", "LogReg (balanced)"),
    ("multinomial_nb", "MultinomialNB (α=1.0)"),
    ("linear_svc_default", "LinearSVC (default)"),
    ("linear_svc_balanced", "LinearSVC (balanced)"),
]


def build_classifier(model_name: str, random_state: int = RANDOM_STATE):
    """Return a fresh, UNFITTED baseline classifier estimator."""
    if model_name == "dummy_most_frequent":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "logreg_default":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if model_name == "logreg_balanced":
        return LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    if model_name == "multinomial_nb":
        return MultinomialNB(alpha=1.0)
    if model_name == "linear_svc_default":
        return LinearSVC(random_state=random_state)
    if model_name == "linear_svc_balanced":
        return LinearSVC(class_weight="balanced", random_state=random_state)
    raise ValueError(f"Unknown baseline model name: {model_name!r}")


def build_baseline_pipeline(model_name: str, random_state: int = RANDOM_STATE) -> Pipeline:
    """Return a fresh, UNFITTED word-level TF-IDF + classifier Pipeline."""
    tfidf = build_word_tfidf(**WORD_TFIDF_PARAMS)
    clf = build_classifier(model_name, random_state=random_state)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def load_train_and_validation_only(
    data_path: Path = NORMALIZED_DATA_PATH,
    splits_path: Path = SPLIT_ASSIGNMENTS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Load ONLY `train` (folds 2–6) and `validation` (fold 1) for modeling/evaluation.
    Reads the full normalized dataset and split manifest first to run integrity
    checks (ID/group/label alignment and zero cross-split group overlap), then
    filters out `test` (fold 0) before returning train and validation frames.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Normalized dataset missing: {data_path}")
    if not splits_path.exists():
        raise FileNotFoundError(f"Split manifest missing: {splits_path}")

    df = pd.read_csv(data_path)
    splits = pd.read_csv(splits_path)

    if len(df) != len(splits) or set(df["job_id"]) != set(splits["job_id"]):
        raise ValueError("Dataset and split manifest `job_id` sets do not match!")

    # Verify zero leakage across all 3 splits BEFORE dropping test.
    validate_no_group_leakage(splits, group_col=GROUP_COL)

    merged = df[["job_id", TEXT_COL, TARGET_COL, GROUP_COL]].merge(
        splits[["job_id", GROUP_COL, TARGET_COL, "fold", "split"]],
        on="job_id",
        how="inner",
        suffixes=("", "_split"),
    )
    if not (merged[GROUP_COL] == merged[f"{GROUP_COL}_split"]).all():
        raise ValueError("`dup_group_id` mismatch between dataset and split manifest!")
    if not (merged[TARGET_COL] == merged[f"{TARGET_COL}_split"]).all():
        raise ValueError("`label` mismatch between dataset and split manifest!")

    merged = merged[["job_id", TEXT_COL, TARGET_COL, GROUP_COL, "fold", "split"]].copy()
    test_count = int((merged["split"] == "test").sum())

    # Modeling/evaluation isolation: filter out test rows after integrity checks.
    train_df = merged[merged["split"] == "train"].sort_values("job_id").reset_index(drop=True)
    val_df = merged[merged["split"] == "validation"].sort_values("job_id").reset_index(drop=True)

    # Extra assertion: train folds strictly 2..6, val fold strictly 1.
    assert set(train_df["fold"].unique()) == set(TRAIN_FOLDS), "Unexpected train folds!"
    assert set(val_df["fold"].unique()) == {VAL_FOLD}, "Unexpected validation fold!"
    assert set(train_df[GROUP_COL]).isdisjoint(set(val_df[GROUP_COL])), "Train/val group overlap!"

    meta = {
        "train_rows": int(len(train_df)),
        "train_groups": int(train_df[GROUP_COL].nunique()),
        "train_suspicious": int(train_df[TARGET_COL].sum()),
        "validation_rows": int(len(val_df)),
        "validation_groups": int(val_df[GROUP_COL].nunique()),
        "validation_suspicious": int(val_df[TARGET_COL].sum()),
        "locked_test_rows_excluded": test_count,
    }
    return train_df, val_df, meta


def run_train_group_cv(model_name: str, train_df: pd.DataFrame) -> tuple[dict, list[dict]]:
    """
    Run 5-fold group-aware cross-validation strictly inside `train` folds 2..6.
    Fits a fresh unfitted TF-IDF + classifier pipeline on each inner training set.
    """
    X = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    folds = train_df["fold"].astype(int).to_numpy()
    groups = train_df[GROUP_COL].astype(str).to_numpy()

    oof_pred = np.zeros(len(train_df), dtype=int)
    oof_score = np.zeros(len(train_df), dtype=float)
    fold_results: list[dict] = []
    score_type = ""

    for val_fold in TRAIN_FOLDS:
        inner_val_mask = folds == val_fold
        inner_train_mask = ~inner_val_mask
        assert set(groups[inner_train_mask]).isdisjoint(set(groups[inner_val_mask])), (
            f"CV group leakage in fold {val_fold}!"
        )

        pipe = build_baseline_pipeline(model_name)
        t0 = time.perf_counter()
        pipe.fit(X[inner_train_mask], y[inner_train_mask])
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = pipe.predict(X[inner_val_mask])
        y_score, score_type = get_continuous_scores(pipe, X[inner_val_mask])
        infer_sec = time.perf_counter() - t1

        oof_pred[inner_val_mask] = y_pred
        oof_score[inner_val_mask] = y_score

        metrics = evaluate_predictions(y[inner_val_mask], y_pred, y_score)
        metrics["fold"] = int(val_fold)
        metrics["fit_seconds"] = round(fit_sec, 4)
        metrics["infer_seconds"] = round(infer_sec, 4)
        metrics["vocab_size"] = int(len(pipe.named_steps["tfidf"].vocabulary_))
        fold_results.append(metrics)

    # Aggregate mean ± std across the 5 folds + pooled out-of-fold metrics.
    def _mean_std(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    summary = {
        "score_type": score_type,
        "precision_1": _mean_std([r["class_1"]["precision"] for r in fold_results]),
        "recall_1": _mean_std([r["class_1"]["recall"] for r in fold_results]),
        "f1_1": _mean_std([r["class_1"]["f1"] for r in fold_results]),
        "roc_auc": _mean_std([r["roc_auc"] for r in fold_results if r["roc_auc"] is not None]),
        "pr_auc": _mean_std([r["pr_auc"] for r in fold_results if r["pr_auc"] is not None]),
        "macro_f1": _mean_std([r["macro_f1"] for r in fold_results]),
        "accuracy_secondary": _mean_std([r["accuracy_secondary"] for r in fold_results]),
        "fit_seconds": _mean_std([r["fit_seconds"] for r in fold_results]),
        "infer_seconds": _mean_std([r["infer_seconds"] for r in fold_results]),
        "oof_metrics": evaluate_predictions(y, oof_pred, oof_score),
    }
    return summary, fold_results


def run_all_models_group_cv(train_df: pd.DataFrame) -> dict[str, tuple[dict, list[dict]]]:
    """
    Run 5-fold group-aware CV inside `train` folds 2..6 for all baseline models.

    Performance & anti-leakage note:
    - Fits a fresh word-level TF-IDF vectorizer ONCE per fold strictly on that
      fold's `inner_train` rows (never touching `inner_val`, `validation`, or `test`).
    - All 6 classifiers share that exact fold's `inner_train` / `inner_val` matrices,
      making results 100% mathematically identical to fitting 6 separate Pipelines
      per fold while cutting redundant vectorization time by 6x.
    """
    X = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
    y = train_df[TARGET_COL].astype(int).to_numpy()
    folds = train_df["fold"].astype(int).to_numpy()
    groups = train_df[GROUP_COL].astype(str).to_numpy()

    oof_preds = {name: np.zeros(len(train_df), dtype=int) for name, _ in MODEL_SPECS}
    oof_scores = {name: np.zeros(len(train_df), dtype=float) for name, _ in MODEL_SPECS}
    fold_records: dict[str, list[dict]] = {name: [] for name, _ in MODEL_SPECS}
    score_types: dict[str, str] = {}

    for val_fold in TRAIN_FOLDS:
        inner_val_mask = folds == val_fold
        inner_train_mask = ~inner_val_mask
        assert set(groups[inner_train_mask]).isdisjoint(set(groups[inner_val_mask])), (
            f"CV group leakage in fold {val_fold}!"
        )

        tfidf = build_word_tfidf(**WORD_TFIDF_PARAMS)
        t_vec0 = time.perf_counter()
        X_in_train = tfidf.fit_transform(X[inner_train_mask])
        vec_fit_sec = time.perf_counter() - t_vec0

        t_tr0 = time.perf_counter()
        X_in_val = tfidf.transform(X[inner_val_mask])
        vec_tr_sec = time.perf_counter() - t_tr0
        vocab_size = int(len(tfidf.vocabulary_))
        print(f"  Fold {val_fold}: TF-IDF fit={vec_fit_sec:.2f}s (vocab={vocab_size:,}), transform={vec_tr_sec:.2f}s", flush=True)

        for model_name, _ in MODEL_SPECS:
            clf = build_classifier(model_name)
            t0 = time.perf_counter()
            clf.fit(X_in_train, y[inner_train_mask])
            clf_fit_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            y_pred = clf.predict(X_in_val)
            y_score, score_type = get_continuous_scores(clf, X_in_val)
            clf_inf_sec = time.perf_counter() - t1

            oof_preds[model_name][inner_val_mask] = y_pred
            oof_scores[model_name][inner_val_mask] = y_score
            score_types[model_name] = score_type

            metrics = evaluate_predictions(y[inner_val_mask], y_pred, y_score)
            metrics["fold"] = int(val_fold)
            metrics["fit_seconds"] = round(vec_fit_sec + clf_fit_sec, 4)
            metrics["infer_seconds"] = round(vec_tr_sec + clf_inf_sec, 4)
            metrics["vocab_size"] = vocab_size
            fold_records[model_name].append(metrics)

    def _mean_std(vals: list[float]) -> dict:
        arr = np.asarray(vals, dtype=float)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}

    cv_outputs: dict[str, tuple[dict, list[dict]]] = {}
    for model_name, _ in MODEL_SPECS:
        fr = fold_records[model_name]
        summary = {
            "score_type": score_types[model_name],
            "precision_1": _mean_std([r["class_1"]["precision"] for r in fr]),
            "recall_1": _mean_std([r["class_1"]["recall"] for r in fr]),
            "f1_1": _mean_std([r["class_1"]["f1"] for r in fr]),
            "roc_auc": _mean_std([r["roc_auc"] for r in fr if r["roc_auc"] is not None]),
            "pr_auc": _mean_std([r["pr_auc"] for r in fr if r["pr_auc"] is not None]),
            "macro_f1": _mean_std([r["macro_f1"] for r in fr]),
            "accuracy_secondary": _mean_std([r["accuracy_secondary"] for r in fr]),
            "fit_seconds": _mean_std([r["fit_seconds"] for r in fr]),
            "infer_seconds": _mean_std([r["infer_seconds"] for r in fr]),
            "oof_metrics": evaluate_predictions(y, oof_preds[model_name], oof_scores[model_name]),
        }
        cv_outputs[model_name] = (summary, fr)
    return cv_outputs


def save_comparison_chart(results: list[dict]) -> Path:
    """Bar chart comparing Validation metrics (class 1) and raw False Negatives."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), gridspec_kw={"width_ratios": [1.6, 1.0]})

    labels = [r["display_name"] for r in results]
    x = np.arange(len(labels))
    w = 0.2

    ax1 = axes[0]
    m_specs = [
        ("Precision (1)", [r["validation"]["class_1"]["precision"] for r in results], "#457B9D"),
        ("Recall (1)", [r["validation"]["class_1"]["recall"] for r in results], "#D1495B"),
        ("F1 (1)", [r["validation"]["class_1"]["f1"] for r in results], "#2A9D8F"),
        ("PR-AUC", [r["validation"]["pr_auc"] or 0.0 for r in results], "#F4A261"),
    ]
    for idx, (m_label, vals, color) in enumerate(m_specs):
        ax1.bar(x + (idx - 1.5) * w, vals, w, label=m_label, color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("Score (0.0 to 1.0)")
    ax1.set_title("Validation Metrics on Suspicious Class (label=1)", fontweight="bold")
    ax1.legend(loc="upper center", ncol=4, fontsize=8.3, frameon=True)
    ax1.grid(axis="x", visible=False)

    ax2 = axes[1]
    fns = [r["validation"]["fn"] for r in results]
    bar_colors = ["#6C757D" if r["model_name"] == "dummy_most_frequent" else "#D1495B" for r in results]
    bars = ax2.barh(labels[::-1], fns[::-1], color=bar_colors[::-1])
    ax2.set_xlabel("False Negatives (missed suspicious out of 101)")
    ax2.set_title("Missed Suspicious Offers (Lower Is Better)", fontweight="bold")
    ax2.set_xlim(0, max(fns) * 1.22)
    ax2.grid(axis="y", visible=False)
    for bar, fn_val in zip(bars, fns[::-1]):
        ax2.text(fn_val + 1.5, bar.get_y() + bar.get_height() / 2, f"{fn_val} FN", va="center", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Phase 5.2: Baseline Word TF-IDF Comparison (Validation Fold 1, n = 2,266 | 101 Suspicious)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    CHART_COMPARE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_COMPARE_PATH, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return CHART_COMPARE_PATH


def save_cm_and_pr_chart(results: list[dict], pr_curves: dict[str, tuple], y_val: np.ndarray) -> Path:
    """Grid of raw confusion matrices (5 real models) + overlaid Validation PR curves."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8))
    axes_flat = axes.ravel()

    non_dummy = [r for r in results if r["model_name"] != "dummy_most_frequent"]
    for ax, r in zip(axes_flat[:5], non_dummy):
        v = r["validation"]
        cm = np.array([[v["tn"], v["fp"]], [v["fn"], v["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred 0\n(Legit)", "Pred 1\n(Susp.)"],
            yticklabels=["True 0\n(Legit)", "True 1\n(Susp.)"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(
            f"{r['display_name']}\nFN={v['fn']} | FP={v['fp']} | Rec={v['class_1']['recall']:.2f}",
            fontsize=10.5,
            fontweight="bold",
        )

    # Panel 6: Overlaid Precision-Recall curves
    ax_pr = axes_flat[5]
    palette = {
        "dummy_most_frequent": "#6C757D",
        "logreg_default": "#457B9D",
        "logreg_balanced": "#D1495B",
        "multinomial_nb": "#8D99AE",
        "linear_svc_default": "#2A9D8F",
        "linear_svc_balanced": "#E76F51",
    }
    for r in results:
        name = r["model_name"]
        prec, rec = pr_curves[name]
        ap = r["validation"]["pr_auc"] or 0.0
        ls = "--" if name == "dummy_most_frequent" else "-"
        ax_pr.plot(rec, prec, linestyle=ls, linewidth=2.0, color=palette[name], label=f"{r['display_name']} (AP={ap:.3f})")

    baseline_rate = float(y_val.mean())
    ax_pr.axhline(baseline_rate, color="#333333", linestyle=":", linewidth=1.2, label=f"No-skill baseline ({baseline_rate:.3f})")
    ax_pr.set_title("Validation Precision-Recall Curves", fontsize=10.5, fontweight="bold")
    ax_pr.set_xlabel("Recall (Suspicious Class)")
    ax_pr.set_ylabel("Precision (Suspicious Class)")
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.05)
    ax_pr.legend(fontsize=7.6, frameon=True, loc="lower left")

    fig.suptitle(
        "Phase 5.2: Raw Validation Confusion Matrices & Precision-Recall Curves (Test Fold 0 LOCKED)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    CHART_CM_PR_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_CM_PR_PATH, bbox_inches="tight", facecolor="white", dpi=140)
    plt.close(fig)
    return CHART_CM_PR_PATH


def write_markdown_report(results: list[dict], meta: dict, split_summary: dict) -> None:
    """Write a complete, beginner-friendly Phase 5.2 baseline comparison report."""
    lines: list[str] = []
    add = lines.append

    add("# Phase 5.2: Baseline Model Training & Comparison Report")
    add("")
    add("> **Test-set isolation status:** The loader reads the full normalized dataset and split manifest to run integrity checks (`job_id`, `dup_group_id`, `label`, and zero cross-split group overlap), then filters out `split == 'test'` (Fold `0`, **`2,268` rows / `102` suspicious**). Test rows are **excluded from model fitting, group-aware cross-validation, validation evaluation, and model selection**. All numbers below come strictly from **Train 5-fold group-aware CV (`folds 2–6`)** and **Validation (`fold 1`)**.")
    add(">")
    add("> **Scope status:** Word-level TF-IDF `(1, 2)` only (no `char_wb`), default thresholds (`0.5` / `0.0`), no hyperparameter grid search, no threshold tuning, no external data, and no Phase 6 changes yet.")
    add("")

    add("## 1. Experiment Setup")
    add("")
    add(f"- **Dataset:** `data/processed/recruitment_messages_normalized.csv` (SHA-256: `{split_summary['input_sha256'][:16]}…`)")
    add(f"- **Text / Target / Group:** `normalized_text` / `label` / `dup_group_id`")
    add(f"- **Train split (`folds 2–6`):** **{meta['train_rows']:,} rows**, **{meta['train_groups']:,} groups**, **{meta['train_suspicious']} suspicious** (`{meta['train_suspicious']/meta['train_rows']*100:.2f}%`)")
    add(f"- **Validation split (`fold 1`):** **{meta['validation_rows']:,} rows**, **{meta['validation_groups']:,} groups**, **{meta['validation_suspicious']} suspicious** (`{meta['validation_suspicious']/meta['validation_rows']*100:.2f}%`)")
    add(f"- **Isolated test split (`fold 0`):** **{meta['locked_test_rows_excluded']:,} rows** filtered out after loader integrity checks (excluded from fitting, CV, validation evaluation, and selection)")
    add(f"- **TF-IDF settings (fit on training data ONLY):** `word`, `ngram_range={WORD_TFIDF_PARAMS['ngram_range']}`, `min_df={WORD_TFIDF_PARAMS['min_df']}`, `max_df={WORD_TFIDF_PARAMS['max_df']}`, `max_features={WORD_TFIDF_PARAMS['max_features']:,}`, `sublinear_tf={WORD_TFIDF_PARAMS['sublinear_tf']}`, `stop_words=None`")
    add(f"- **Random seed:** `{RANDOM_STATE}`")
    add("")

    add("## 2. 5-Fold Group-Aware CV Inside Train (`folds 2–6`, Mean ± Std)")
    add("")
    add("| Model | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC (AP) | ROC-AUC | OOF FN / 510 | OOF FP | Fit (s) |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |")
    for r in results:
        cv = r["train_cv"]
        oof = cv["oof_metrics"]
        add(
            f"| **{r['display_name']}** | "
            f"{cv['precision_1']['mean']:.3f} ± {cv['precision_1']['std']:.3f} | "
            f"**{cv['recall_1']['mean']:.3f} ± {cv['recall_1']['std']:.3f}** | "
            f"{cv['f1_1']['mean']:.3f} ± {cv['f1_1']['std']:.3f} | "
            f"**{cv['pr_auc']['mean']:.3f} ± {cv['pr_auc']['std']:.3f}** | "
            f"{cv['roc_auc']['mean']:.3f} ± {cv['roc_auc']['std']:.3f} | "
            f"**{oof['fn']}** | {oof['fp']} | {cv['fit_seconds']['mean']:.2f} |"
        )
    add("")

    add("## 3. Validation Set Results (`fold 1`, `n = 2,266`, `101` Suspicious)")
    add("")
    add("*(Accuracy is shown strictly as secondary context — **never** as our selection metric.)*")
    add("")
    add("| Model | Precision (`1`) | Recall (`1`) | F1 (`1`) | PR-AUC (AP) | ROC-AUC | Macro F1 | Secondary Acc. | Fit (s) | Infer (ms total / doc) |")
    add("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |")
    for r in results:
        v = r["validation"]
        infer_ms = v["infer_seconds"] * 1000.0
        ms_per_doc = infer_ms / v["n_samples"]
        add(
            f"| **{r['display_name']}** | "
            f"{v['class_1']['precision']:.3f} | "
            f"**{v['class_1']['recall']:.3f}** | "
            f"**{v['class_1']['f1']:.3f}** | "
            f"**{v['pr_auc']:.3f}** | "
            f"{v['roc_auc']:.3f} | "
            f"{v['macro_f1']:.3f} | "
            f"{v['accuracy_secondary']*100:.2f}% | "
            f"{v['fit_seconds']:.2f} | "
            f"{infer_ms:.1f} / {ms_per_doc:.3f} |"
        )
    add("")

    add("### Raw Validation Confusion Matrices & Error Rates (`2,165` Legit / `101` Suspicious)")
    add("")
    add("| Model | TN | FP (False Alarms) | **FN (Missed Scams)** | TP (Caught Scams) | FN Rate (`FN/101`) | FPR (`FP/2165`) |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        v = r["validation"]
        add(
            f"| **{r['display_name']}** | {v['tn']:,} | {v['fp']:,} | **{v['fn']}** | **{v['tp']}** | "
            f"{v['fn_rate']*100:.1f}% | {v['fpr']*100:.2f}% |"
        )
    add("")

    add("### Class-Wise Validation Breakdown (`class 0` Legitimate-looking vs. `class 1` Suspicious)")
    add("")
    add("| Model | Class `0` Prec / Rec / F1 (`n=2,165`) | Class `1` Prec / Rec / F1 (`n=101`) | Score Type | Train Vocab Size |")
    add("| :--- | :---: | :---: | :--- | ---: |")
    for r in results:
        v = r["validation"]
        c0, c1 = v["class_0"], v["class_1"]
        add(
            f"| **{r['display_name']}** | {c0['precision']:.3f} / {c0['recall']:.3f} / {c0['f1']:.3f} | "
            f"{c1['precision']:.3f} / {c1['recall']:.3f} / {c1['f1']:.3f} | `{r['score_type']}` | {r['vocab_size']:,} |"
        )
    add("")

    # Plain-English takeaways grounded strictly in computed numbers.
    by_name = {r["model_name"]: r["validation"] for r in results}
    best_recall = max((r for r in results if r["model_name"] != "dummy_most_frequent"), key=lambda x: x["validation"]["class_1"]["recall"])
    best_pr_auc = max((r for r in results if r["model_name"] != "dummy_most_frequent"), key=lambda x: x["validation"]["pr_auc"] or 0.0)
    best_f1 = max((r for r in results if r["model_name"] != "dummy_most_frequent"), key=lambda x: x["validation"]["class_1"]["f1"])

    add("## 4. Key Takeaways (In Beginner-Friendly Language)")
    add("")
    add(f"1. **Why Accuracy fails:** `Dummy (most_frequent)` scores **{by_name['dummy_most_frequent']['accuracy_secondary']*100:.2f}% accuracy** while missing **all {by_name['dummy_most_frequent']['fn']} / 101 scams** (`Recall = 0.000`, `PR-AUC = {by_name['dummy_most_frequent']['pr_auc']:.3f}`).")
    add(f"2. **Effect of `class_weight='balanced'` on false negatives:** Compare `LogReg (default)` (**{by_name['logreg_default']['fn']} FN**, Recall `{by_name['logreg_default']['class_1']['recall']:.3f}`) vs. `LogReg (balanced)` (**{by_name['logreg_balanced']['fn']} FN**, Recall `{by_name['logreg_balanced']['class_1']['recall']:.3f}`), and `LinearSVC (default)` (**{by_name['linear_svc_default']['fn']} FN**, Recall `{by_name['linear_svc_default']['class_1']['recall']:.3f}`) vs. `LinearSVC (balanced)` (**{by_name['linear_svc_balanced']['fn']} FN**, Recall `{by_name['linear_svc_balanced']['class_1']['recall']:.3f}`). Weighting the rare suspicious class dramatically reduces missed scams at the cost of extra false alarms (`FP`).")
    add(f"3. **Top Validation leaders (before any tuning):**")
    add(f"   - **Lowest FN / Highest Recall:** `{best_recall['display_name']}` (`Recall = {best_recall['validation']['class_1']['recall']:.3f}`, **`{best_recall['validation']['fn']} FN`**, `{best_recall['validation']['fp']} FP`)")
    add(f"   - **Highest PR-AUC (ranking quality):** `{best_pr_auc['display_name']}` (`PR-AUC = {best_pr_auc['validation']['pr_auc']:.3f}`, `ROC-AUC = {best_pr_auc['validation']['roc_auc']:.3f}`)")
    add(f"   - **Highest F1 (`1`):** `{best_f1['display_name']}` (`F1 = {best_f1['validation']['class_1']['f1']:.3f}`, `Precision = {best_f1['validation']['class_1']['precision']:.3f}`, `Recall = {best_f1['validation']['class_1']['recall']:.3f}`)")
    add("4. **Why `MultinomialNB` differs:** Fast baseline, typically weaker recall/F1 on imbalanced TF-IDF text with strong conditional independence assumptions — check its exact FN count above.")
    add("5. **Remember validation uncertainty:** Because `validation` has only **`101` suspicious rows**, each single false negative moves Recall by **`~1.0` percentage point**. Do not over-interpret tiny `0.01` differences before Phase 6 error analysis and threshold tuning.")
    add("6. **Important probability note:** `LinearSVC` outputs raw margin scores (`decision_function`), **not** calibrated probabilities. Do not show raw SVM margins as percentages to end users.")
    add("")

    add("## 5. Saved Artifacts & Integrity")
    add("")
    add("- Trained pipelines (each stores its own train-fitted TF-IDF + classifier, reload-verified, ignored by Git): `models/baselines/*.joblib`")
    add("- Metrics JSON (tracked): `reports/phase5_2_baseline_metrics.json`")
    add("- Charts (tracked): `reports/figures/09_phase5_2_baseline_comparison.png`, `reports/figures/10_phase5_2_confusion_matrices_and_pr_curves.png`")
    add("- **Test split (`fold 0`) remains isolated from modeling/evaluation** — reserved for final evaluation *only* after Phase 6 improvements and model selection are approved.")
    add("")

    REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    try:
        train_df, val_df, meta = load_train_and_validation_only()
        split_summary = json.loads(SPLIT_SUMMARY_JSON_PATH.read_text(encoding="utf-8"))

        print("=== Phase 5.2: Baseline Model Comparison (Test Fold 0 LOCKED) ===")
        print(
            f"Train (folds 2–6): {meta['train_rows']:,} rows ({meta['train_suspicious']} susp.) | "
            f"Val (fold 1): {meta['validation_rows']:,} rows ({meta['validation_suspicious']} susp.) | "
            f"Excluded test rows: {meta['locked_test_rows_excluded']:,}"
        )

        X_train = train_df[TEXT_COL].fillna("").astype(str).to_numpy()
        y_train = train_df[TARGET_COL].astype(int).to_numpy()
        X_val = val_df[TEXT_COL].fillna("").astype(str).to_numpy()
        y_val = val_df[TARGET_COL].astype(int).to_numpy()

        print("\nRunning 5-fold group-aware CV inside train (folds 2–6)...", flush=True)
        cv_outputs = run_all_models_group_cv(train_df)

        print("\nFitting TF-IDF ONCE on full train (folds 2–6) & transforming validation (fold 1)...", flush=True)
        base_tfidf = build_word_tfidf(**WORD_TFIDF_PARAMS)
        t_v0 = time.perf_counter()
        X_train_vec = base_tfidf.fit_transform(X_train)
        val_vec_fit_sec = time.perf_counter() - t_v0
        vocab_size = int(len(base_tfidf.vocabulary_))

        t_tr0 = time.perf_counter()
        X_val_vec = base_tfidf.transform(X_val)
        val_vec_tr_sec = time.perf_counter() - t_tr0
        print(f"  Full train TF-IDF fit={val_vec_fit_sec:.2f}s (vocab={vocab_size:,}), val transform={val_vec_tr_sec:.2f}s", flush=True)

        results: list[dict] = []
        fitted_pipelines: dict[str, Pipeline] = {}
        pr_curves: dict[str, tuple] = {}

        for model_name, display_name in MODEL_SPECS:
            cv_summary, fold_details = cv_outputs[model_name]
            clf = build_classifier(model_name)

            t0 = time.perf_counter()
            clf.fit(X_train_vec, y_train)
            clf_fit_sec = time.perf_counter() - t0

            # Build standalone self-contained Pipeline for persistence & end-to-end timing.
            pipe = Pipeline([("tfidf", deepcopy(base_tfidf)), ("clf", clf)])

            t1 = time.perf_counter()
            y_pred = clf.predict(X_val_vec)
            y_score, score_type = get_continuous_scores(clf, X_val_vec)
            clf_inf_sec = time.perf_counter() - t1

            val_metrics = evaluate_predictions(y_val, y_pred, y_score)
            val_metrics["fit_seconds"] = round(val_vec_fit_sec + clf_fit_sec, 4)
            val_metrics["infer_seconds"] = round(val_vec_tr_sec + clf_inf_sec, 4)
            val_metrics["clf_fit_seconds"] = round(clf_fit_sec, 4)
            val_metrics["clf_infer_seconds"] = round(clf_inf_sec, 4)

            prec_curve, rec_curve, _ = precision_recall_curve(y_val, y_score)
            pr_curves[model_name] = (prec_curve, rec_curve)

            results.append(
                {
                    "model_name": model_name,
                    "display_name": display_name,
                    "score_type": score_type,
                    "vocab_size": vocab_size,
                    "train_cv": cv_summary,
                    "train_cv_folds": fold_details,
                    "validation": val_metrics,
                }
            )
            fitted_pipelines[model_name] = pipe

            print(
                f"  [{model_name:20s}] VAL: Prec={val_metrics['class_1']['precision']:.3f} | "
                f"Rec={val_metrics['class_1']['recall']:.3f} | "
                f"F1={val_metrics['class_1']['f1']:.3f} | "
                f"PR-AUC={val_metrics['pr_auc']:.3f} | "
                f"ROC-AUC={val_metrics['roc_auc']:.3f} | "
                f"TN={val_metrics['tn']} FP={val_metrics['fp']} FN={val_metrics['fn']} TP={val_metrics['tp']}",
                flush=True,
            )

        # Save artifacts ONLY after all evaluations complete successfully.
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        saved_artifacts = {}
        sample_X = X_val[:5]
        for model_name, pipe in fitted_pipelines.items():
            out_path = MODELS_DIR / f"{model_name}.joblib"
            joblib.dump(pipe, out_path)
            # Reload check guarantees serialization integrity.
            reloaded = joblib.load(out_path)
            assert np.array_equal(pipe.predict(sample_X), reloaded.predict(sample_X)), (
                f"Reload mismatch for {model_name}!"
            )
            saved_artifacts[model_name] = {
                "path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
                "reload_verified": True,
            }

        save_comparison_chart(results)
        save_cm_and_pr_chart(results, pr_curves, y_val)

        payload = {
            "phase": "5.2",
            "random_state": RANDOM_STATE,
            "tfidf_params": {
                **WORD_TFIDF_PARAMS,
                "ngram_range": list(WORD_TFIDF_PARAMS["ngram_range"]),
            },
            "data_meta": meta,
            "test_split_locked": True,
            "test_split_locked_definition": (
                "Modeling and evaluation isolation only: the loader reads the full normalized "
                "dataset and split manifest to verify alignment and zero cross-split group overlap, "
                "then filters out test rows (fold 0) before fitting, CV, validation evaluation, "
                "and model selection."
            ),
            "split_summary_input_sha256": split_summary["input_sha256"],
            "saved_artifacts": saved_artifacts,
            "models": results,
        }
        METRICS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        write_markdown_report(results, meta, split_summary)

        print(f"\nSaved {len(saved_artifacts)} baseline pipelines to : {MODELS_DIR}")
        print(f"Saved metrics JSON  : {METRICS_JSON_PATH}")
        print(f"Saved report        : {REPORT_MD_PATH}")
        print(f"Saved charts        : {CHART_COMPARE_PATH.name}, {CHART_CM_PR_PATH.name}")
        print("Test split (fold 0) was excluded from fitting, CV, validation evaluation, and model selection.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

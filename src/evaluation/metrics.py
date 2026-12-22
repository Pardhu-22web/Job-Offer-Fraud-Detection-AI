"""
Reusable binary classification evaluation utilities (Phase 5.2+).

Focuses on imbalanced fraud detection:
- Reports raw confusion-matrix counts (`TN`, `FP`, `FN`, `TP`).
- Reports class-wise metrics for BOTH class 0 (legitimate-looking) and
  class 1 (suspicious).
- Highlights suspicious-class Recall, False Negatives (`FN`), Precision, F1,
  and PR-AUC (`average_precision_score`).
- Reports Accuracy strictly as secondary context — never as primary metric.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _validate_binary_labels(values: object, name: str) -> np.ndarray:
    """Validate that `values` is a non-empty 1D array containing only labels in `{0, 1}`."""
    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {raw.shape}.")
    if raw.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not (
        np.issubdtype(raw.dtype, np.integer)
        or np.issubdtype(raw.dtype, np.bool_)
        or np.issubdtype(raw.dtype, np.floating)
    ):
        raise ValueError(
            f"{name} must contain numeric binary labels in {{0, 1}}, got dtype {raw.dtype}."
        )
    if np.issubdtype(raw.dtype, np.floating) and not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite binary labels in {{0, 1}}.")
    unique_vals = set(np.unique(raw).tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(
            f"{name} must contain only binary labels in {{0, 1}}, got {sorted(unique_vals)}."
        )
    return raw.astype(int)


def get_continuous_scores(estimator, X) -> tuple[np.ndarray, str]:
    """
    Extract continuous ranking scores for the positive class (`label=1`).

    Returns `(scores, score_type)` where `score_type` is:
    - `"predict_proba"` for probabilistic estimators (LogisticRegression, NB, Dummy)
    - `"decision_function"` for margin estimators (LinearSVC)

    Raises `ValueError` if an estimator exposes `classes_` without positive class `1`
    (or exposes `predict_proba` without `classes_`).
    """
    if hasattr(estimator, "predict_proba"):
        if not hasattr(estimator, "classes_"):
            raise ValueError(
                f"Estimator {type(estimator).__name__} must expose `classes_` containing positive class 1."
            )
        classes = list(estimator.classes_)
        if 1 not in classes:
            raise ValueError(
                f"Estimator {type(estimator).__name__} classes {classes!r} do not contain positive class 1."
            )
        probs = estimator.predict_proba(X)
        pos_idx = classes.index(1)
        return np.asarray(probs[:, pos_idx], dtype=float), "predict_proba"
    if hasattr(estimator, "decision_function"):
        if hasattr(estimator, "classes_"):
            classes = list(estimator.classes_)
            if 1 not in classes:
                raise ValueError(
                    f"Estimator {type(estimator).__name__} classes {classes!r} do not contain positive class 1."
                )
        return np.asarray(estimator.decision_function(X), dtype=float), "decision_function"
    raise TypeError(
        f"Estimator {type(estimator).__name__} exposes neither `predict_proba` nor `decision_function`."
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict:
    """
    Compute complete binary metrics and raw confusion-matrix counts.
    Class labels are strictly validated as `{0, 1}` (`0` legitimate-looking, `1` suspicious).
    """
    y_t = _validate_binary_labels(y_true, "y_true")
    y_p = _validate_binary_labels(y_pred, "y_pred")
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}")

    scores: np.ndarray | None = None
    if y_score is not None:
        raw_scores = np.asarray(y_score, dtype=float)
        if raw_scores.shape != y_t.shape:
            raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_score {raw_scores.shape}")
        if not np.all(np.isfinite(raw_scores)):
            raise ValueError("y_score must contain only finite values (no NaN or inf).")
        scores = raw_scores

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    prec_cls, rec_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_t, y_p, labels=[0, 1], average=None, zero_division=0
    )

    pos_total = tp + fn
    neg_total = tn + fp
    fn_rate = float(fn / pos_total) if pos_total else 0.0
    fpr = float(fp / neg_total) if neg_total else 0.0

    roc_auc: float | None = None
    pr_auc: float | None = None
    if scores is not None and len(np.unique(y_t)) == 2:
        roc_auc = float(roc_auc_score(y_t, scores))
        pr_auc = float(average_precision_score(y_t, scores))

    return {
        "n_samples": int(len(y_t)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "class_0": {
            "precision": float(prec_cls[0]),
            "recall": float(rec_cls[0]),
            "f1": float(f1_cls[0]),
            "support": int(sup_cls[0]),
        },
        "class_1": {
            "precision": float(prec_cls[1]),
            "recall": float(rec_cls[1]),
            "f1": float(f1_cls[1]),
            "support": int(sup_cls[1]),
        },
        "fn_rate": fn_rate,
        "fpr": fpr,
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "accuracy_secondary": float(accuracy_score(y_t, y_p)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }

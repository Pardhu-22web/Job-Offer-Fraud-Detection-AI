"""
Phase 7.2: Safe ML Predictor for Approved Baseline Pipelines
------------------------------------------------------------
Loads and executes ONLY the two explicitly allowlisted Phase 5.2 balanced
word-only TF-IDF baseline pipelines and returns results using the Phase 7.1
`MLResult` contract:

- `models/baselines/logreg_balanced.joblib`     (`predict_proba` probability)
- `models/baselines/linear_svc_balanced.joblib` (`decision_function` margin; NOT a probability)

Guarantees:
- Never accepts arbitrary user-supplied file paths.
- Verifies artifact confinement, fitted state, word-only `TfidfVectorizer`
  pipeline structure, expected vocabulary size (`50,000`), and classifier
  feature-dimension compatibility.
- Reuses Phase 4 `normalize_text(..., mode="balanced")` unchanged.
- Never logs or includes raw message contents, credentials, or sensitive
  tokens in errors or returned `MLResult` notes.
- Zero rule detection, URL analysis, company verification, OOD detection,
  or composite risk scoring here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.evaluation.metrics import get_continuous_scores
from src.features.text_normalizer import normalize_text
from src.inference.schemas import (
    DEFAULT_SVM_MARGIN_NOTE,
    MAX_MESSAGE_CHARS,
    LinearSVCScore,
    LogRegScore,
    MLResult,
    ModelAgreement,
    PredictionRequest,
)


AllowedModelName = Literal["logreg_balanced", "linear_svc_balanced"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BASELINES_DIR = PROJECT_ROOT / "models" / "baselines"
ALLOWED_MODEL_PATHS: dict[str, Path] = {
    "logreg_balanced": BASELINES_DIR / "logreg_balanced.joblib",
    "linear_svc_balanced": BASELINES_DIR / "linear_svc_balanced.joblib",
}

EXPECTED_VOCAB_SIZE = 50_000
LOGREG_DEFAULT_THRESHOLD = 0.5
LINEAR_SVC_DEFAULT_THRESHOLD = 0.0


def _logreg_prob_to_heuristic_contribution(prob: float) -> float:
    """
    Map `logreg_balanced` class-weighted probability into a hand-chosen heuristic
    band in `[0.0, 1.0]`. Cutpoints loosely reflect Phase 6.1 validation score
    percentiles; output values are NOT calibrated probabilities, model
    explanations, or statistically validated weights.
    """
    if prob < 0.20:
        return 0.0
    if prob < 0.35:
        return 0.25
    if prob < 0.50:
        return 0.50
    if prob < 0.70:
        return 0.80
    return 1.00


def _svc_margin_to_heuristic_contribution(margin: float) -> float:
    """
    Map `linear_svc_balanced` raw decision margin into a hand-chosen heuristic
    band in `[0.0, 1.0]`. Cutpoints loosely reflect Phase 6.1 validation score
    percentiles; output values are NOT calibrated probabilities, model
    explanations, or statistically validated weights.
    """
    if margin < -0.75:
        return 0.0
    if margin < -0.20:
        return 0.25
    if margin < 0.00:
        return 0.50
    if margin < 0.50:
        return 0.80
    return 1.00


def _resolve_allowlisted_path(model_name: str) -> Path:
    """Return the confined, allowlisted path for `model_name` or raise `ValueError`."""
    if not isinstance(model_name, str) or model_name not in ALLOWED_MODEL_PATHS:
        raise ValueError(
            f"Model {model_name!r} is not allowlisted; expected one of {sorted(ALLOWED_MODEL_PATHS)}."
        )
    allowed_dir = BASELINES_DIR.resolve()
    candidate = ALLOWED_MODEL_PATHS[model_name].resolve()
    if candidate.parent != allowed_dir or not candidate.is_relative_to(allowed_dir):
        raise ValueError(f"Resolved artifact path for {model_name!r} is outside the allowlisted directory.")
    return candidate


def validate_loaded_pipeline(
    pipe: object,
    model_name: str,
    expected_vocab_size: int = EXPECTED_VOCAB_SIZE,
) -> tuple[Pipeline, int]:
    """Validate pipeline structure, fitted state, analyzer type, and feature dimensions."""
    if not isinstance(pipe, Pipeline):
        raise TypeError(f"Model {model_name!r} must be a scikit-learn Pipeline, got {type(pipe).__name__}.")
    for step_name in ("tfidf", "clf"):
        if step_name not in pipe.named_steps:
            raise ValueError(f"Model {model_name!r} is missing required step {step_name!r}.")

    tfidf = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]

    if not isinstance(tfidf, TfidfVectorizer):
        raise TypeError(
            f"Model {model_name!r} step 'tfidf' must be a TfidfVectorizer, got {type(tfidf).__name__}."
        )
    check_is_fitted(tfidf)
    check_is_fitted(clf)

    if tfidf.analyzer != "word":
        raise ValueError(
            f"Model {model_name!r} must use word-level TF-IDF, got analyzer={tfidf.analyzer!r}."
        )

    vocab_size = int(len(tfidf.vocabulary_))
    if vocab_size != int(expected_vocab_size):
        raise ValueError(
            f"Model {model_name!r} vocab size mismatch: expected {expected_vocab_size}, got {vocab_size}."
        )

    if hasattr(clf, "n_features_in_") and int(clf.n_features_in_) != vocab_size:
        raise ValueError(
            f"Model {model_name!r} classifier n_features_in_ ({clf.n_features_in_}) "
            f"does not match TF-IDF vocab size ({vocab_size})."
        )
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        if coef.ndim != 2 or coef.shape[0] != 1 or coef.shape[1] != vocab_size:
            raise ValueError(
                f"Model {model_name!r} classifier coef_ shape {coef.shape} "
                f"is incompatible with vocab size ({vocab_size})."
            )

    if not hasattr(clf, "classes_"):
        raise ValueError(f"Model {model_name!r} classifier must expose `classes_`.")
    classes = list(clf.classes_)
    if 0 not in classes or 1 not in classes:
        raise ValueError(f"Model {model_name!r} classifier must contain binary classes [0, 1].")

    if model_name == "logreg_balanced" and not hasattr(clf, "predict_proba"):
        raise TypeError(f"Model {model_name!r} must expose `predict_proba`.")
    if model_name == "linear_svc_balanced" and not hasattr(clf, "decision_function"):
        raise TypeError(f"Model {model_name!r} must expose `decision_function`.")

    return pipe, vocab_size


def load_approved_pipeline(
    model_name: str,
    expected_vocab_size: int = EXPECTED_VOCAB_SIZE,
) -> tuple[Pipeline, int]:
    """Safely load and validate one allowlisted Phase 5.2 baseline pipeline."""
    artifact_path = _resolve_allowlisted_path(model_name)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Approved model artifact missing for {model_name!r}.")
    pipe = joblib.load(artifact_path)
    return validate_loaded_pipeline(
        pipe,
        model_name=model_name,
        expected_vocab_size=expected_vocab_size,
    )


def _compute_agreement(lr_flagged: bool, svc_flagged: bool) -> ModelAgreement:
    if lr_flagged and svc_flagged:
        return "both_flagged"
    if not lr_flagged and not svc_flagged:
        return "both_clear"
    return "split_opinion"


class HybridMLPredictor:
    """
    Executes the two approved Phase 5.2 balanced word-only baseline pipelines
    and returns Phase 7.1 `MLResult` instances with zero raw-text leakage.
    """

    def __init__(self, expected_vocab_size: int = EXPECTED_VOCAB_SIZE) -> None:
        self._expected_vocab_size = int(expected_vocab_size)
        self._pipelines: dict[str, Pipeline] = {}
        self._vocab_sizes: dict[str, int] = {}
        self._load_errors: dict[str, str] = {}

    @property
    def is_ready(self) -> bool:
        """True when both approved baseline pipelines are loaded and validated."""
        return (
            "logreg_balanced" in self._pipelines
            and "linear_svc_balanced" in self._pipelines
        )

    @property
    def loaded_models(self) -> tuple[str, ...]:
        """Allowlisted model names currently loaded in memory."""
        return tuple(sorted(self._pipelines.keys()))

    def load_models(self, strict: bool = False) -> None:
        """
        Load and validate both allowlisted baseline pipelines.
        - If `strict=True`, raises the first load/validation error immediately.
        - If `strict=False`, records safe error descriptions so `predict()`
          can degrade cleanly to `status='unavailable'` (or partial results).
        """
        self._pipelines.clear()
        self._vocab_sizes.clear()
        self._load_errors.clear()

        for model_name in ("logreg_balanced", "linear_svc_balanced"):
            try:
                pipe, vocab_size = load_approved_pipeline(
                    model_name,
                    expected_vocab_size=self._expected_vocab_size,
                )
                self._pipelines[model_name] = pipe
                self._vocab_sizes[model_name] = vocab_size
            except Exception as exc:
                if strict:
                    raise
                self._load_errors[model_name] = f"{model_name} unavailable ({type(exc).__name__})."

        if len(self._vocab_sizes) == 2:
            if self._vocab_sizes["logreg_balanced"] != self._vocab_sizes["linear_svc_balanced"]:
                msg = "Feature dimension mismatch between logreg_balanced and linear_svc_balanced."
                self._pipelines.clear()
                self._vocab_sizes.clear()
                self._load_errors["compatibility"] = msg
                if strict:
                    raise ValueError(msg)

    def predict(self, raw_message: object) -> MLResult:
        """
        Normalize `raw_message` with Phase 4 `normalize_text(..., mode='balanced')`
        and score it with loaded allowlisted baseline models.
        """
        if not isinstance(raw_message, str):
            return MLResult(
                status="skipped_empty",
                notes=("Invalid or non-string message input; ML scoring skipped.",),
            )
        if len(raw_message) > MAX_MESSAGE_CHARS:
            raise ValueError(
                f"raw_message exceeds maximum allowed length of {MAX_MESSAGE_CHARS} characters."
            )

        if not raw_message.strip():
            return MLResult(
                status="skipped_empty",
                notes=("Empty message input; ML scoring skipped.",),
            )

        normalized = normalize_text(raw_message, mode="balanced")
        if not normalized.strip():
            return MLResult(
                status="skipped_empty",
                notes=("Message contains no analyzable text after normalization.",),
            )

        if not self._pipelines:
            notes = tuple(self._load_errors.values()) or (
                "Approved ML baseline models are not loaded.",
            )
            return MLResult(status="unavailable", notes=notes)

        lr_score: LogRegScore | None = None
        svc_score: LinearSVCScore | None = None
        notes: list[str] = list(self._load_errors.values())
        runtime_errors: list[str] = []

        if "logreg_balanced" in self._pipelines:
            try:
                lr_pipe = self._pipelines["logreg_balanced"]
                scores, score_type = get_continuous_scores(lr_pipe, [normalized])
                if score_type != "predict_proba":
                    raise ValueError("Expected predict_proba from logreg_balanced.")
                prob = float(scores[0])
                if not np.isfinite(prob) or prob < 0.0 or prob > 1.0:
                    raise ValueError("Non-finite or out-of-range probability output.")
                lr_score = LogRegScore(
                    probability_suspicious=prob,
                    default_threshold=LOGREG_DEFAULT_THRESHOLD,
                    # Match scikit-learn binary predict() semantics (strict `>`).
                    flagged=bool(prob > LOGREG_DEFAULT_THRESHOLD),
                    heuristic_contribution=_logreg_prob_to_heuristic_contribution(prob),
                )
            except Exception as exc:
                runtime_errors.append(
                    f"logreg_balanced prediction failed safely ({type(exc).__name__})."
                )

        if "linear_svc_balanced" in self._pipelines:
            try:
                svc_pipe = self._pipelines["linear_svc_balanced"]
                scores, score_type = get_continuous_scores(svc_pipe, [normalized])
                if score_type != "decision_function":
                    raise ValueError("Expected decision_function from linear_svc_balanced.")
                margin = float(scores[0])
                if not np.isfinite(margin):
                    raise ValueError("Non-finite decision margin output.")
                svc_score = LinearSVCScore(
                    decision_margin=margin,
                    default_threshold=LINEAR_SVC_DEFAULT_THRESHOLD,
                    # Match scikit-learn binary predict() semantics (strict `>`).
                    flagged=bool(margin > LINEAR_SVC_DEFAULT_THRESHOLD),
                    heuristic_contribution=_svc_margin_to_heuristic_contribution(margin),
                    note=DEFAULT_SVM_MARGIN_NOTE,
                )
            except Exception as exc:
                runtime_errors.append(
                    f"linear_svc_balanced prediction failed safely ({type(exc).__name__})."
                )

        notes.extend(runtime_errors)

        if lr_score is None and svc_score is None:
            return MLResult(status="unavailable", notes=tuple(notes))

        if lr_score is not None:
            notes.append(
                "logreg_balanced predict_proba comes from a class_weight='balanced' model "
                "and is NOT a calibrated real-world fraud probability."
            )
        notes.append(
            "heuristic_contribution values are hand-chosen heuristic bands "
            "(not calibrated probabilities, model explanations, or statistically validated weights)."
        )
        notes.append("Text-only word TF-IDF (1,2) baseline predictions; term attributions omitted.")

        is_partial = (lr_score is None) != (svc_score is None)
        agreement: ModelAgreement | None = None
        if not is_partial:
            assert lr_score is not None and svc_score is not None
            agreement = _compute_agreement(lr_score.flagged, svc_score.flagged)
            notes.append(
                "model_agreement reflects two correlated models sharing the same "
                "word-only TF-IDF representation; agreement is NOT independent confirmation."
            )
        else:
            notes.append("Partial ML result: only one approved baseline model produced a score.")

        return MLResult(
            status="partial" if is_partial else "ok",
            logreg_balanced=lr_score,
            linear_svc_balanced=svc_score,
            model_agreement=agreement,
            top_terms_filtered=(),
            notes=tuple(notes),
        )

    def predict_from_request(self, request: PredictionRequest) -> MLResult:
        """Execute ML prediction for a validated Phase 7.1 `PredictionRequest`."""
        if not isinstance(request, PredictionRequest):
            raise TypeError(f"Expected PredictionRequest, got {type(request).__name__}.")
        return self.predict(request.raw_message)

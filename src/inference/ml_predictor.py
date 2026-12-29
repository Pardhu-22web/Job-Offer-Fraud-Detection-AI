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
- Treats committed `models/baselines/manifest.json` as the integrity trust
  anchor (hash verification does NOT defend against an attacker able to modify
  both the manifest and model artifacts; deployment must supply both via a
  trusted, access-controlled process).
- Rejects symlinks, enforces directory confinement and regular-file checks on
  both the manifest and model artifacts, strictly validates manifest schema,
  and verifies exact byte size and SHA-256 digest on a single read buffer
  BEFORE calling `joblib.load(io.BytesIO(...))` (zero TOCTOU / pre-check
  pickle deserialization).
- Treats `verified_runtime_versions` in the manifest as informational runtime
  observations only (not training-time claims or version-equality gates).
- Verifies fitted state, word-only `TfidfVectorizer` pipeline structure,
  expected vocabulary size (`50,000`), and classifier feature-dimension
  compatibility after loading.
- Reuses Phase 4 `normalize_text(..., mode="balanced")` unchanged.
- Never logs or includes raw message contents, credentials, or sensitive
  tokens in errors or returned `MLResult` notes.
- Zero rule detection, URL analysis, company verification, OOD detection,
  or composite risk scoring here.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import stat
from typing import Any, Literal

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

MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
MAX_MANIFEST_BYTES = 65_536  # 64 KiB
_SHA256_LOWER_HEX_RE = re.compile(r"^[0-9a-f]{64}\Z")
_SHA256_ANY_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}\Z")
_MANIFEST_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "baseline_phase",
        "provenance",
        "verified_runtime_versions",
        "artifacts",
    }
)
_MANIFEST_PROVENANCE_KEYS: frozenset[str] = frozenset(
    {"metrics_report", "split_summary_input_sha256", "expected_vocab_size"}
)
_MANIFEST_RUNTIME_VERSION_KEYS: frozenset[str] = frozenset(
    {"python", "scikit-learn", "joblib", "numpy"}
)
_MANIFEST_ARTIFACT_KEYS: frozenset[str] = frozenset({"filename", "size_bytes", "sha256"})


@dataclass(frozen=True)
class ArtifactIntegritySpec:
    """Strict manifest expectation for one allowlisted runtime model artifact."""

    filename: str
    size_bytes: int
    sha256: str


def _is_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Model manifest contains duplicate JSON keys.")
        obj[key] = value
    return obj


def _reject_non_standard_json_constant(_token: str) -> None:
    raise ValueError("Model manifest contains non-standard JSON constants.")


def _check_confined_non_symlink(raw_path: Path, allowed_dir: Path, *, label: str) -> Path:
    """
    Reject symlinks before resolving and enforce direct confinement inside
    `allowed_dir`. Returns the resolved path without exposing absolute paths
    in error messages.
    """
    if raw_path.is_symlink():
        raise ValueError(f"{label} must not be a symbolic link.")
    try:
        lstat_mode = os.lstat(raw_path).st_mode
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing.") from None
    except OSError:
        raise ValueError(f"{label} could not be inspected safely.") from None
    if stat.S_ISLNK(lstat_mode):
        raise ValueError(f"{label} must not be a symbolic link.")
    if not stat.S_ISREG(lstat_mode):
        raise ValueError(f"{label} must be a regular file.")

    resolved = raw_path.resolve()
    if resolved.parent != allowed_dir or not resolved.is_relative_to(allowed_dir):
        raise ValueError(f"{label} is outside the allowlisted directory.")
    return resolved


def _read_regular_file_bounded(path: Path, max_bytes: int, *, label: str) -> bytes:
    """
    Open `path` once with `O_NOFOLLOW` when supported, verify via `os.fstat`
    that the open handle refers to a regular file (closing the TOCTOU window),
    and read at most `max_bytes` without leaking filesystem paths on error.
    """
    if path.is_symlink():
        raise ValueError(f"{label} must not be a symbolic link.")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise FileNotFoundError(f"{label} is missing.") from None
    except OSError as exc:
        if getattr(exc, "errno", None) == getattr(os, "ELOOP", None):
            raise ValueError(f"{label} must not be a symbolic link.") from None
        raise ValueError(f"{label} could not be read safely.") from None

    try:
        fh = os.fdopen(fd, "rb")
    except Exception:
        os.close(fd)
        raise ValueError(f"{label} could not be read safely.") from None

    try:
        with fh:
            fstat_mode = os.fstat(fh.fileno()).st_mode
            if not stat.S_ISREG(fstat_mode):
                raise ValueError(f"{label} must be a regular file.")
            return fh.read(max_bytes)
    except ValueError:
        raise
    except OSError:
        raise ValueError(f"{label} could not be read safely.") from None


def load_model_manifest(
    baselines_dir: Path | None = None,
) -> dict[str, ArtifactIntegritySpec]:
    """
    Load and strictly validate `models/baselines/manifest.json`.

    Enforces exact top-level, provenance, informational runtime-version, and
    artifact schemas; rejects duplicate JSON keys, symlinks, unknown model
    entries, unexpected fields, and unexpected filenames.
    """
    target_dir = BASELINES_DIR if baselines_dir is None else baselines_dir
    allowed_dir = target_dir.resolve()
    manifest_raw = target_dir / MANIFEST_FILENAME
    manifest_path = _check_confined_non_symlink(
        manifest_raw,
        allowed_dir,
        label="Model manifest",
    )
    raw_bytes = _read_regular_file_bounded(
        manifest_path,
        MAX_MANIFEST_BYTES + 1,
        label="Model manifest",
    )
    if len(raw_bytes) > MAX_MANIFEST_BYTES:
        raise ValueError("Model manifest exceeds maximum allowed size.")

    try:
        data = json.loads(
            raw_bytes.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_non_standard_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Model manifest is not valid UTF-8 JSON ({type(exc).__name__}).") from None

    if not isinstance(data, dict) or set(data.keys()) != _MANIFEST_TOP_LEVEL_KEYS:
        raise ValueError("Model manifest top-level schema is invalid.")

    schema_version = data["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != MANIFEST_SCHEMA_VERSION
    ):
        raise ValueError("Unsupported model manifest schema_version.")

    baseline_phase = data["baseline_phase"]
    if not isinstance(baseline_phase, str) or not baseline_phase.strip():
        raise ValueError("Model manifest baseline_phase must be a non-empty string.")

    provenance = data["provenance"]
    if not isinstance(provenance, dict) or set(provenance.keys()) != _MANIFEST_PROVENANCE_KEYS:
        raise ValueError("Model manifest provenance schema is invalid.")
    if not isinstance(provenance["metrics_report"], str) or not provenance["metrics_report"].strip():
        raise ValueError("Model manifest metrics_report must be a non-empty string.")
    if (
        not isinstance(provenance["split_summary_input_sha256"], str)
        or not _SHA256_ANY_HEX_RE.fullmatch(provenance["split_summary_input_sha256"])
    ):
        raise ValueError("Model manifest split_summary_input_sha256 must be a valid SHA-256 digest.")
    if not _is_positive_int(provenance["expected_vocab_size"]):
        raise ValueError("Model manifest expected_vocab_size must be a positive integer.")

    # Informational runtime observations only (not enforced for version equality).
    runtime_versions = data["verified_runtime_versions"]
    if (
        not isinstance(runtime_versions, dict)
        or set(runtime_versions.keys()) != _MANIFEST_RUNTIME_VERSION_KEYS
        or any(not isinstance(v, str) or not v.strip() for v in runtime_versions.values())
    ):
        raise ValueError("Model manifest verified_runtime_versions schema is invalid.")

    artifacts = data["artifacts"]
    expected_models = set(ALLOWED_MODEL_PATHS.keys())
    if not isinstance(artifacts, dict) or set(artifacts.keys()) != expected_models:
        raise ValueError("Model manifest artifacts must contain exactly the approved baseline models.")

    specs: dict[str, ArtifactIntegritySpec] = {}
    for model_name, entry in artifacts.items():
        if not isinstance(entry, dict) or set(entry.keys()) != _MANIFEST_ARTIFACT_KEYS:
            raise ValueError(f"Model manifest entry for {model_name!r} has an invalid schema.")
        expected_filename = ALLOWED_MODEL_PATHS[model_name].name
        filename = entry["filename"]
        if not isinstance(filename, str) or filename != expected_filename:
            raise ValueError(f"Model manifest filename for {model_name!r} is not approved.")
        size_bytes = entry["size_bytes"]
        if not _is_positive_int(size_bytes):
            raise ValueError(f"Model manifest size_bytes for {model_name!r} must be a positive integer.")
        sha256 = entry["sha256"]
        if not isinstance(sha256, str) or not _SHA256_LOWER_HEX_RE.fullmatch(sha256):
            raise ValueError(f"Model manifest sha256 for {model_name!r} must be 64 lowercase hex chars.")
        specs[model_name] = ArtifactIntegritySpec(
            filename=filename,
            size_bytes=size_bytes,
            sha256=sha256,
        )

    return specs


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
    raw_path = ALLOWED_MODEL_PATHS[model_name]
    label = f"Approved model artifact for {model_name!r}"
    if raw_path.is_symlink():
        raise ValueError(f"{label} must not be a symbolic link.")
    try:
        lstat_mode = os.lstat(raw_path).st_mode
    except FileNotFoundError:
        # Defer missing-artifact handling so load_model_manifest() runs first
        # and _check_confined_non_symlink() enforces missing/regular-file checks.
        lstat_mode = None
    except OSError:
        raise ValueError(f"{label} could not be inspected safely.") from None
    if lstat_mode is not None and stat.S_ISLNK(lstat_mode):
        raise ValueError(f"{label} must not be a symbolic link.")

    allowed_dir = BASELINES_DIR.resolve()
    candidate = raw_path.resolve()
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
    """
    Safely verify and load one allowlisted Phase 5.2 baseline pipeline.

    Enforces allowlist confinement, rejects symlinks and non-regular files,
    validates `manifest.json` strictly, verifies exact byte size and SHA-256
    digest from a single bounded read buffer BEFORE `joblib.load()`, and then
    runs post-load structural validation.
    """
    artifact_path = _resolve_allowlisted_path(model_name)
    allowed_dir = BASELINES_DIR.resolve()
    manifest_specs = load_model_manifest(BASELINES_DIR)
    spec = manifest_specs.get(model_name)
    if spec is None or artifact_path.name != spec.filename:
        raise ValueError(f"Model artifact {model_name!r} does not match approved manifest entry.")

    verified_path = _check_confined_non_symlink(
        ALLOWED_MODEL_PATHS[model_name],
        allowed_dir,
        label=f"Approved model artifact for {model_name!r}",
    )
    raw_bytes = _read_regular_file_bounded(
        verified_path,
        spec.size_bytes + 1,
        label=f"Approved model artifact for {model_name!r}",
    )
    if len(raw_bytes) != spec.size_bytes:
        raise ValueError(
            f"Model artifact integrity check failed for {model_name!r} (size mismatch)."
        )
    actual_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha256, spec.sha256):
        raise ValueError(
            f"Model artifact integrity check failed for {model_name!r} (digest mismatch)."
        )

    pipe = joblib.load(io.BytesIO(raw_bytes))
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

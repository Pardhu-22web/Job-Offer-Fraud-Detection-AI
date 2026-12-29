"""
Phase 8.4: Versioned FastAPI Endpoints (`/api/v1`)
--------------------------------------------------
Exposes the offline Phase 7 Hybrid Detection Pipeline over HTTP:

- `GET /api/v1/health`  : Readiness & degraded-mode check (HTTP 200 / 503).
- `POST /api/v1/analyze`: Single-offer analysis using `AnalyzeRequest` /
                          `AnalyzeResponse` (synchronous `def` endpoint so
                          FastAPI executes CPU-bound inference in its threadpool).

Security & privacy guarantees:
- Enforces `Content-Type: application/json` (optional UTF-8 charset) before
  reading request body bytes (HTTP 415 otherwise).
- Enforces `APISettings.max_request_body_bytes` via bounded streaming read
  (never buffers an unbounded request body; HTTP 413 on overflow).
- Sanitizes JSON/schema validation errors so raw messages, `input`, and `ctx`
  values are never echoed in HTTP 422 responses.
- Never exposes exception messages, tracebacks, filesystem paths, model paths,
  or trusted registry contents in HTTP 500 or 503 responses.
- Never logs raw user messages or credentials.
- Never exposes or accepts public `reference_domains`.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Literal, NoReturn

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from src.api.config import DEFAULT_MAX_REQUEST_BODY_BYTES
from src.api.schemas import AnalyzeRequest, AnalyzeResponse


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["v1"])

_ALLOWED_STARTUP_PREFIXES = ("registry_load_failed", "pipeline_init_failed")
MAX_VALIDATION_ERRORS = 25
_KNOWN_REQUEST_FIELDS: frozenset[str] = frozenset(
    {"raw_message", "claimed_company", "sender_email", "application_url"}
)
_SAFE_LOC_ROOTS: frozenset[str] = frozenset({"body", "query", "path", "header", "cookie"})


class HealthResponse(BaseModel):
    """Explicit non-sensitive readiness contract for `GET /api/v1/health`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "degraded", "unavailable"]
    pipeline_ready: bool
    analysis_mode: Literal["operational", "degraded", "unavailable"]
    api_version: str
    startup_status: Literal[
        "ready",
        "registry_load_failed",
        "pipeline_init_failed",
        "not_initialized",
    ]
    ml_models_ready: bool | None = None


def _sanitize_error_loc(raw_loc: object, err_type: str) -> list[str | int]:
    """Preserve known field locations while masking arbitrary caller-supplied keys."""
    if not isinstance(raw_loc, (list, tuple)):
        return []
    safe_loc: list[str | int] = []
    for item in raw_loc:
        if isinstance(item, int) and not isinstance(item, bool):
            safe_loc.append(item)
        elif isinstance(item, str):
            if item in _SAFE_LOC_ROOTS or item in _KNOWN_REQUEST_FIELDS:
                safe_loc.append(item)
            elif err_type == "extra_forbidden":
                safe_loc.append("<unexpected_field>")
            else:
                safe_loc.append("<field>")
    return safe_loc


def _extract_raw_validation_errors(exc: ValidationError | Any) -> list[dict[str, Any]]:
    if not hasattr(exc, "errors"):
        return []
    try:
        return list(exc.errors(include_input=False, include_context=False, include_url=False))
    except TypeError:
        return list(exc.errors())


def sanitize_validation_errors(exc: ValidationError | Any) -> list[dict[str, Any]]:
    """
    Extract capped, safe validation error metadata without echoing raw `input`,
    `ctx`, or arbitrary caller-supplied JSON key names.
    """
    raw_errors = _extract_raw_validation_errors(exc)
    sanitized: list[dict[str, Any]] = []
    for err in raw_errors[:MAX_VALIDATION_ERRORS]:
        err_type = str(err.get("type", "validation_error"))
        sanitized.append(
            {
                "loc": _sanitize_error_loc(err.get("loc", ()), err_type),
                "type": err_type,
                "msg": str(err.get("msg", "Invalid field value.")),
            }
        )
    return sanitized


def build_validation_error_detail(exc: ValidationError | Any) -> dict[str, Any]:
    """Build a bounded, non-leaking 422 `detail` payload with truncation notice."""
    raw_errors = _extract_raw_validation_errors(exc)
    sanitized = [
        {
            "loc": _sanitize_error_loc(err.get("loc", ()), str(err.get("type", "validation_error"))),
            "type": str(err.get("type", "validation_error")),
            "msg": str(err.get("msg", "Invalid field value.")),
        }
        for err in raw_errors[:MAX_VALIDATION_ERRORS]
    ]
    detail: dict[str, Any] = {
        "message": "Request validation failed.",
        "errors": sanitized,
    }
    omitted = len(raw_errors) - len(sanitized)
    if omitted > 0:
        detail["truncated"] = True
        detail["omitted_count"] = omitted
    return detail


def _classify_startup_status(
    startup_error: object,
    pipeline: object,
) -> Literal["ready", "registry_load_failed", "pipeline_init_failed", "not_initialized"]:
    if isinstance(startup_error, str) and startup_error:
        prefix = startup_error.split(":", 1)[0]
        if prefix in _ALLOWED_STARTUP_PREFIXES:
            return prefix  # type: ignore[return-value]
        return "pipeline_init_failed"
    if pipeline is None:
        return "not_initialized"
    return "ready"


def _inspect_pipeline_readiness(pipeline: object) -> tuple[bool, bool | None]:
    """
    Fail-closed readiness check returning `(is_degraded, ml_models_ready)`.

    Any missing or uninspectable component readiness state is treated as
    `degraded` so `GET /api/v1/health` never falsely reports `"ok"` /
    `"operational"`. Does not expose internal paths or exception details.
    """
    if pipeline is None:
        return True, False

    has_ml_attr = hasattr(pipeline, "_ml_predictor")
    has_ood_attr = hasattr(pipeline, "_ood_detector")

    if not has_ml_attr or not has_ood_attr:
        # Unknown/uninspectable pipeline state must never fail open to "ok".
        return True, None

    degraded = False
    ml_ready: bool | None = None

    ml_predictor = getattr(pipeline, "_ml_predictor")
    if ml_predictor is None:
        ml_ready = False
        degraded = True
    else:
        raw_ready = getattr(ml_predictor, "is_ready", None)
        if isinstance(raw_ready, bool):
            ml_ready = raw_ready
            if not raw_ready:
                degraded = True
        else:
            ml_ready = None
            degraded = True

    ood_detector = getattr(pipeline, "_ood_detector")
    if ood_detector is None:
        degraded = True
    else:
        has_vocab = getattr(ood_detector, "has_vocabulary", None)
        if not isinstance(has_vocab, bool) or not has_vocab:
            degraded = True

    return degraded, ml_ready


def _validate_json_content_type(content_type_header: str | None) -> None:
    if not content_type_header:
        raise HTTPException(
            status_code=415,
            detail="Unsupported content type. Expected application/json.",
        )
    parts = [part.strip() for part in content_type_header.split(";")]
    media_type = parts[0].lower()
    if media_type != "application/json":
        raise HTTPException(
            status_code=415,
            detail="Unsupported content type. Expected application/json.",
        )
    for param in parts[1:]:
        if not param:
            continue
        if "=" not in param:
            raise HTTPException(
                status_code=415,
                detail="Unsupported content type parameter. Expected application/json.",
            )
        key, val = param.split("=", 1)
        if key.strip().lower() == "charset":
            raw_val = val.strip()
            if raw_val.startswith('"') or raw_val.endswith('"'):
                if not (len(raw_val) >= 2 and raw_val.startswith('"') and raw_val.endswith('"')):
                    raise HTTPException(
                        status_code=415,
                        detail="Malformed charset parameter. Expected UTF-8 JSON.",
                    )
                charset = raw_val[1:-1].lower()
            else:
                charset = raw_val.lower()
            if charset not in {"utf-8", "utf8"}:
                raise HTTPException(
                    status_code=415,
                    detail="Unsupported charset. Expected UTF-8 JSON.",
                )


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate JSON keys are not permitted.")
        obj[key] = value
    return obj


def _reject_non_standard_json_constant(_token: str) -> NoReturn:
    raise ValueError("Non-standard JSON constants are not permitted.")


async def _parse_analyze_request(request: Request) -> AnalyzeRequest:
    """
    Validate content type, enforce bounded wire-byte limit before buffering,
    parse strict UTF-8 JSON, and validate against `AnalyzeRequest` without
    echoing raw input values on failure.
    """
    ct_headers = request.headers.getlist("content-type")
    if len(ct_headers) > 1:
        raise HTTPException(
            status_code=415,
            detail="Duplicate Content-Type headers are not permitted.",
        )
    _validate_json_content_type(ct_headers[0] if ct_headers else None)

    settings = getattr(request.app.state, "settings", None)
    max_bytes = getattr(settings, "max_request_body_bytes", DEFAULT_MAX_REQUEST_BODY_BYTES)

    cl_headers = request.headers.getlist("content-length")
    if cl_headers:
        cleaned_lengths: list[str] = []
        for raw_len in cl_headers:
            cleaned_len = raw_len.strip()
            if not cleaned_len or not cleaned_len.isascii() or not cleaned_len.isdigit():
                raise HTTPException(status_code=422, detail="Invalid Content-Length header.")
            cleaned_lengths.append(cleaned_len)
        if len(set(int(v) for v in cleaned_lengths)) > 1:
            raise HTTPException(status_code=422, detail="Invalid Content-Length header.")
        if int(cleaned_lengths[0]) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
            )

    chunks: list[bytes] = []
    total_bytes = 0
    async for chunk in request.stream():
        total_bytes += len(chunk)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
            )
        chunks.append(chunk)

    raw_body = b"".join(chunks)

    try:
        decoded = raw_body.decode("utf-8")
        parsed = json.loads(
            decoded,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_non_standard_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        raise HTTPException(status_code=422, detail="Invalid JSON request body.")

    try:
        return AnalyzeRequest.model_validate(parsed)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=build_validation_error_detail(exc),
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(request: Request) -> Any:
    """
    Report API and pipeline readiness without exposing internal configuration,
    paths, exception messages, or trusted registry contents.
    """
    settings = getattr(request.app.state, "settings", None)
    api_version = getattr(settings, "api_version", "0.1.0")
    pipeline = getattr(request.app.state, "pipeline", None)
    startup_error = getattr(request.app.state, "startup_error", None)
    startup_status = _classify_startup_status(startup_error, pipeline)

    if pipeline is None or startup_error is not None:
        payload = HealthResponse(
            status="unavailable",
            pipeline_ready=False,
            analysis_mode="unavailable",
            api_version=api_version,
            startup_status=startup_status,
            ml_models_ready=False,
        )
        return JSONResponse(status_code=503, content=payload.model_dump())

    is_degraded, ml_models_ready = _inspect_pipeline_readiness(pipeline)
    payload = HealthResponse(
        status="degraded" if is_degraded else "ok",
        pipeline_ready=True,
        analysis_mode="degraded" if is_degraded else "operational",
        api_version=api_version,
        startup_status="ready",
        ml_models_ready=ml_models_ready,
    )
    return payload


@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": AnalyzeRequest.model_json_schema(),
                }
            },
        }
    },
    responses={
        413: {"description": "Request body exceeds configured byte limit."},
        415: {"description": "Unsupported content type."},
        422: {"description": "Invalid JSON or request schema (input values omitted)."},
        429: {"description": "Rate limit exceeded (check Retry-After header)."},
        500: {"description": "Unexpected internal analysis error."},
        503: {"description": "Detection pipeline is unavailable or temporarily busy."},
    },
)
def analyze_offer(
    request: Request,
    payload: AnalyzeRequest = Depends(_parse_analyze_request),
) -> AnalyzeResponse:
    """
    Analyze a single job or internship offer using the shared offline
    `HybridDetectionPipeline`. Executed synchronously so FastAPI runs
    CPU-bound inference in its worker threadpool.
    """
    pipeline = getattr(request.app.state, "pipeline", None)
    startup_error = getattr(request.app.state, "startup_error", None)
    if pipeline is None or startup_error is not None:
        raise HTTPException(
            status_code=503,
            detail="Detection pipeline is unavailable.",
        )

    semaphore = getattr(request.app.state, "analysis_semaphore", None)
    acquired = False
    if semaphore is not None:
        acquired = semaphore.acquire(blocking=False)
        if not acquired:
            raise HTTPException(
                status_code=503,
                detail="Analysis service is temporarily busy. Please retry shortly.",
                headers={"Retry-After": "1"},
            )

    try:
        prediction_request = payload.to_prediction_request()
        result = pipeline.analyze(prediction_request)
        result_dict = result.to_dict()
        return AnalyzeResponse.model_validate(result_dict)
    except Exception as exc:
        logger.error("Analyze request failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail="Internal analysis error.",
        )
    finally:
        if acquired and semaphore is not None:
            semaphore.release()

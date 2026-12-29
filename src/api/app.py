"""
Phase 8.3: FastAPI Application Factory & Lifespan Initialization
----------------------------------------------------------------
Provides `create_app()` to construct and configure the FastAPI application
without loading models at module import time and mounts the versioned
`/api/v1` routes from `src/api/routes.py`.

Lifecycle guarantees:
- Loads the operator-controlled trusted domain registry strictly from
  `src/api/registry.py` during FastAPI `lifespan` startup.
- Calls `HybridDetectionPipeline.from_approved_baselines(
  strict=settings.fail_on_degraded_startup, trusted_reference_domains=...)`
  exactly once at startup and stores the reused instance on `app.state.pipeline`.
- Handles startup failures safely by recording only a generic non-sensitive
  status string on `app.state.startup_error` (never filesystem paths, model
  paths, raw messages, or tracebacks).
- Never initializes models at module import time.
- Supports dependency injection (`pipeline`, `pipeline_factory`,
  `registry_loader`, `settings`) for lightweight unit testing.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import threading

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.config import APISettings, load_api_settings
from src.api.registry import load_trusted_reference_registry
from src.api.routes import (
    _inspect_pipeline_readiness,
    build_validation_error_detail,
    router as api_v1_router,
)
from src.api.security import (
    RateLimitMiddleware,
    RateLimitRule,
    SecurityHeadersMiddleware,
    TokenBucketRateLimiter,
    build_strict_security_headers,
)
from src.inference.pipeline import HybridDetectionPipeline


logger = logging.getLogger(__name__)

RegistryLoader = Callable[[Path | None], dict[str, tuple[str, ...]]]
PipelineFactory = Callable[..., HybridDetectionPipeline]


def create_app(
    settings: APISettings | None = None,
    *,
    pipeline: HybridDetectionPipeline | None = None,
    pipeline_factory: PipelineFactory | None = None,
    registry_loader: RegistryLoader = load_trusted_reference_registry,
    rate_limiter: TokenBucketRateLimiter | None = None,
) -> FastAPI:
    """
    Build a configured FastAPI application with single-load `lifespan` startup.

    Parameters
    ----------
    settings:
        Optional pre-validated `APISettings`. When omitted, loaded from
        process environment variables via `load_api_settings()` inside
        `create_app()` (never at module import time).
    pipeline:
        Optional pre-built `HybridDetectionPipeline` for tests/embedding.
        When supplied, neither `registry_loader` nor `pipeline_factory` runs.
    pipeline_factory:
        Optional factory replacing `HybridDetectionPipeline.from_approved_baselines`.
    registry_loader:
        Optional callable replacing `load_trusted_reference_registry`.
    """
    resolved_settings = settings if settings is not None else load_api_settings()
    factory = pipeline_factory if pipeline_factory is not None else HybridDetectionPipeline.from_approved_baselines

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.pipeline = None
        app.state.startup_error = None
        app.state.registry_entry_count = 0

        if pipeline is not None:
            if resolved_settings.fail_on_degraded_startup:
                is_degraded, _ml_ready = _inspect_pipeline_readiness(pipeline)
                if is_degraded:
                    logger.error("API startup aborted because injected pipeline is degraded.")
                    raise RuntimeError(
                        "Startup aborted: required detection components are degraded or unavailable."
                    )
            app.state.pipeline = pipeline
            yield
            return

        # 1. Load operator-controlled trusted reference registry (server-side only).
        try:
            trusted_registry = registry_loader(resolved_settings.trusted_registry_path)
            app.state.registry_entry_count = len(trusted_registry)
        except Exception as exc:
            # Never store or log filesystem paths, raw file contents, or tracebacks.
            app.state.startup_error = f"registry_load_failed:{type(exc).__name__}"
            logger.error("API startup failed while loading trusted registry (%s).", type(exc).__name__)
            if resolved_settings.fail_on_degraded_startup:
                raise RuntimeError(
                    "Startup aborted: trusted registry failed to load."
                ) from None
            yield
            return

        # 2. Initialize HybridDetectionPipeline once and reuse across all requests.
        try:
            initialized_pipeline = factory(
                strict=resolved_settings.fail_on_degraded_startup,
                trusted_reference_domains=trusted_registry,
            )
        except Exception as exc:
            app.state.startup_error = f"pipeline_init_failed:{type(exc).__name__}"
            logger.error("API startup failed while initializing pipeline (%s).", type(exc).__name__)
            if resolved_settings.fail_on_degraded_startup:
                raise RuntimeError(
                    "Startup aborted: detection pipeline failed to initialize."
                ) from None
            yield
            return

        if resolved_settings.fail_on_degraded_startup:
            is_degraded, _ml_ready = _inspect_pipeline_readiness(initialized_pipeline)
            if is_degraded:
                app.state.startup_error = "pipeline_init_failed:DegradedPipeline"
                logger.error("API startup aborted because detection pipeline is degraded.")
                raise RuntimeError(
                    "Startup aborted: required detection components are degraded or unavailable."
                )

        app.state.pipeline = initialized_pipeline

        yield

    docs_url = "/docs" if resolved_settings.api_docs_enabled else None
    redoc_url = "/redoc" if resolved_settings.api_docs_enabled else None
    openapi_url = "/openapi.json" if resolved_settings.api_docs_enabled else None

    app = FastAPI(
        title="Job Offer Fraud Detection API",
        version=resolved_settings.api_version,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )

    # Pre-populate settings and security state before lifespan runs.
    resolved_rate_limiter = (
        rate_limiter
        if rate_limiter is not None
        else TokenBucketRateLimiter(
            rules=(
                RateLimitRule(
                    name="analyze",
                    rpm=resolved_settings.analyze_rate_limit_rpm,
                    burst=resolved_settings.analyze_rate_limit_burst,
                ),
                RateLimitRule(
                    name="health",
                    rpm=resolved_settings.health_rate_limit_rpm,
                    burst=resolved_settings.health_rate_limit_burst,
                ),
            ),
            max_clients=resolved_settings.rate_limit_max_clients,
        )
    )
    app.state.settings = resolved_settings
    app.state.pipeline = None
    app.state.startup_error = None
    app.state.registry_entry_count = 0
    app.state.rate_limiter = resolved_rate_limiter
    app.state.analysis_semaphore = threading.BoundedSemaphore(
        resolved_settings.max_concurrent_analyses
    )

    # Starlette executes middleware in LIFO order (last added = outermost):
    #   SecurityHeadersMiddleware -> CORSMiddleware -> RateLimitMiddleware -> Router
    app.add_middleware(
        RateLimitMiddleware,
        rate_limiter=resolved_rate_limiter,
        endpoint_policies={
            ("POST", "/api/v1/analyze"): "analyze",
            ("GET", "/api/v1/health"): "health",
        },
        trusted_proxy_cidrs=resolved_settings.trusted_proxy_cidrs,
        enabled=resolved_settings.rate_limit_enabled,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        expose_headers=["Retry-After"],
    )
    app.add_middleware(
        SecurityHeadersMiddleware,
        hsts_enabled=resolved_settings.hsts_enabled,
    )

    @app.exception_handler(RequestValidationError)
    async def _safe_validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": build_validation_error_detail(exc)},
        )

    @app.exception_handler(Exception)
    async def _safe_unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("Unhandled server error (%s).", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error."},
            headers=build_strict_security_headers(
                hsts_enabled=resolved_settings.hsts_enabled,
            ),
        )

    app.include_router(api_v1_router)

    return app

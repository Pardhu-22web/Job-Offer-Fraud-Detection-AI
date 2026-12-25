"""
Phase 8.3: FastAPI Application Factory & Lifespan Initialization
----------------------------------------------------------------
Provides `create_app()` to construct and configure the FastAPI application
without loading models at module import time and mounts the versioned
`/api/v1` routes from `src/api/routes.py`.

Lifecycle guarantees:
- Loads the operator-controlled trusted domain registry strictly from
  `src/api/registry.py` during FastAPI `lifespan` startup.
- Calls `HybridDetectionPipeline.from_approved_baselines(strict=False,
  trusted_reference_domains=...)` exactly once at startup and stores the
  reused instance on `app.state.pipeline`.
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

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.config import APISettings, load_api_settings
from src.api.registry import load_trusted_reference_registry
from src.api.routes import build_validation_error_detail, router as api_v1_router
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
            yield
            return

        # 2. Initialize HybridDetectionPipeline once and reuse across all requests.
        try:
            initialized_pipeline = factory(
                strict=False,
                trusted_reference_domains=trusted_registry,
            )
            app.state.pipeline = initialized_pipeline
        except Exception as exc:
            app.state.startup_error = f"pipeline_init_failed:{type(exc).__name__}"
            logger.error("API startup failed while initializing pipeline (%s).", type(exc).__name__)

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

    # Pre-populate settings attribute before lifespan runs for inspection safety.
    app.state.settings = resolved_settings
    app.state.pipeline = None
    app.state.startup_error = None
    app.state.registry_entry_count = 0

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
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

    app.include_router(api_v1_router)

    return app

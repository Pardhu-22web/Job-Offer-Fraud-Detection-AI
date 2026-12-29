"""
Phase 8.5: Local Uvicorn Entry Point for the FastAPI Backend
------------------------------------------------------------
Thin launcher that loads validated environment settings via
`load_api_settings()` and starts Uvicorn with the existing
`src.api.app:create_app` application factory (`factory=True`).

Guarantees:
- No module-level FastAPI application instance.
- Zero model loading or side effects on module import.
- Honors `API_HOST` and `API_PORT` from process environment variables.
  (`.env` files are NOT automatically loaded.)
"""

from __future__ import annotations

import uvicorn

from src.api.config import load_api_settings


def main() -> None:
    """Load validated settings and start Uvicorn using the app factory."""
    settings = load_api_settings()
    uvicorn.run(
        "src.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()

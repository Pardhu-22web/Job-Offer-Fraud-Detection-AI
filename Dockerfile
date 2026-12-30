# Production FastAPI backend image (multi-stage, non-root, no model binaries baked in).
# Note: Verify the exact patch tag and optionally pin @sha256:<digest> from Docker Hub
# before production promotion (see docs/deployment.md). Do not invent digests.

FROM python:3.15.3-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN python -m venv /opt/venv
COPY requirements-runtime.txt ./
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements-runtime.txt \
    && /opt/venv/bin/pip check


FROM python:3.15.3-slim AS runtime

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    API_HOST=0.0.0.0 \
    API_PORT=8000 \
    FAIL_ON_DEGRADED_STARTUP=true \
    API_DOCS_ENABLED=false

# Create dedicated unprivileged runtime user (UID/GID 10001).
RUN groupadd --system --gid 10001 appuser \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src/ /app/src/
COPY models/baselines/manifest.json /app/models/baselines/manifest.json

# Keep code and integrity manifest owned by root and read-only to appuser.
# Remove pip from the runtime image (unneeded after builder installs wheels; also eliminates
# pip's stripped vendored setuptools==70.3.0 SBOM entry flagged as CVE-2025-47273).
# Runtime .joblib binaries are mounted read-only at runtime (never baked into the image).
RUN /opt/venv/bin/python -m pip uninstall -y pip \
    && /usr/local/bin/python -m pip uninstall -y pip \
    && chmod 0755 /app/models /app/models/baselines \
    && chmod -R a+rX,go-w /app/src /app/models/baselines/manifest.json

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
  CMD ["/opt/venv/bin/python", "-c", "import json, sys, urllib.request; opener = urllib.request.build_opener(urllib.request.ProxyHandler({})); r = opener.open('http://127.0.0.1:8000/api/v1/health', timeout=3); d = json.loads(r.read()); sys.exit(0 if r.status == 200 and d.get('status') == 'ok' and d.get('ml_models_ready') is True else 1)"]

CMD ["python", "-m", "src.api.main"]

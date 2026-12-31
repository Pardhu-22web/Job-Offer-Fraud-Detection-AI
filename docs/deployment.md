# Production Deployment Runbook (Docker Compose + Caddy)

This guide covers deploying the Job Offer Fraud Detection System with the two-container architecture:

- **`proxy`** (`caddy:2.11-alpine` + built React/Vite SPA): terminates HTTPS, redirects HTTP→HTTPS, serves static assets, and proxies `/api/*` to the private backend.
- **`backend`** (`python:3.15.3-slim`, non-root UID `10001`, read-only root filesystem): runs FastAPI + offline hybrid detection on an unexposed internal network (`port 8000` is never published).

> **Validation status:** The Docker images were successfully built and tested on a Docker-capable host. Compose configuration and Caddy syntax validation passed, and the deployment verification checks were exercised locally. Production DNS, live HTTPS certificate issuance, and public-host operation must still be verified on the actual production host before launch.

---

## 1. Prerequisites & Pre-Flight Checks

### 1.1 Check for Docker subnet conflicts
Before choosing `DOCKER_SUBNET` and `PROXY_STATIC_IP`, inspect existing host routes and Docker networks:

```bash
ip route
docker network ls
docker network inspect $(docker network ls -q) --format '{{.Name}}: {{range .IPAM.Config}}{{.Subnet}} {{end}}'
```

If `172.28.0.0/24` overlaps any LAN, VPN, or existing Docker network, choose an unused RFC 1918 `/24` and update **both** `DOCKER_SUBNET` and `PROXY_STATIC_IP` in `.env.production`. `docker-compose.yml` derives `TRUSTED_PROXY_CIDRS=${PROXY_STATIC_IP}/32` directly so the proxy IP and backend trust allowlist cannot drift.

Never set `TRUSTED_PROXY_CIDRS` to `0.0.0.0/0` or `::/0`.

### 1.2 Provision and verify model artifacts on the host
Both `.joblib` binaries are excluded from Git and `.dockerignore` and are mounted **read-only** into the backend container. Follow [artifact_provisioning.md](./artifact_provisioning.md) to place the approved regular files (not symlinks!) in an access-controlled directory readable by UID `10001` (e.g., `chmod 0444`):

```bash
sha256sum models/baselines/logreg_balanced.joblib models/baselines/linear_svc_balanced.joblib
```

Compare byte sizes and SHA-256 digests against `models/baselines/manifest.json`. With `FAIL_ON_DEGRADED_STARTUP=true`, any missing, symlinked, wrong-size, or tampered file aborts backend startup immediately.

### 1.3 Create `.env.production`
```bash
cp .env.production.example .env.production
chmod 0600 .env.production
```

Set at minimum:
- `SITE_ADDRESS` (public domain whose DNS A/AAAA points to this host)
- `CORS_ALLOWED_ORIGINS` (matching `https://<SITE_ADDRESS>`)
- `DOCKER_SUBNET` and `PROXY_STATIC_IP` (conflict-free)
- `MODEL_LOGREG_HOST_PATH` and `MODEL_SVC_HOST_PATH` (if stored outside `./models/baselines/`)

Never commit `.env.production`.

---

## 2. Important Compose Rule: Always Pass `--env-file .env.production`

`env_file:` inside `docker-compose.yml` only injects variables **into the container**. It does **not** drive Compose-level `${...}` interpolation for `DOCKER_SUBNET`, `PROXY_STATIC_IP`, `SITE_ADDRESS`, or volume paths. Always pass `--env-file .env.production` on every command.

---

## 3. Build, Validate, and Launch (Docker Host)

### 3.1 Validate Compose interpolation and Caddy syntax
```bash
docker compose --env-file .env.production config
docker compose --env-file .env.production build
docker run --rm --env SITE_ADDRESS=app.example.com \
  "$(docker compose --env-file .env.production images -q proxy)" \
  caddy validate --config /etc/caddy/Caddyfile
```

The current Caddyfile has been validated with Caddy 2.11 using the built proxy image. If validation fails after changing the Caddy image version or configuration, treat it as a deployment blocker. Review the exact validation error and update the configuration without removing privacy protections or API security headers. Re-run validation before starting the services.

### 3.2 Start services
```bash
docker compose --env-file .env.production up -d
docker compose --env-file .env.production ps
```

`proxy` waits until `backend` passes its proxy-safe Python healthcheck (`status == "ok"` and `ml_models_ready is True`).

---

## 4. Base-Image Version Pinning & Updates

The Dockerfiles use explicit version tags (`python:3.15.3-slim`, `node:26.15.1-alpine`, `caddy:2.11-alpine`) without invented SHA-256 digests. Confirm tag availability on your registry during the first pull. To pin immutable digests and update safely:

```bash
docker buildx imagetools inspect python:3.15.3-slim
docker buildx imagetools inspect node:26.15.1-alpine
docker buildx imagetools inspect caddy:2.11-alpine
```

After verifying digests from the live registry, optionally append `@sha256:<digest>` in `Dockerfile` and `deploy/Dockerfile.proxy`. On every update, re-run `pip check`, backend/frontend tests, image builds, and the verification checklist below.

---

## 5. Docker-Host Verification Checklist

1. **Runtime-only dependency isolation (closes Phase 10.8A limitation):**
   ```bash
   docker compose --env-file .env.production exec backend python -c "import importlib.util as u; assert all(u.find_spec(p) is None for p in ('pandas','matplotlib','seaborn','httpx')); print('SLIM_RUNTIME_OK')"
   docker compose --env-file .env.production exec backend id
   ```
   Confirm UID/GID is `10001`.
2. **Backend port isolation:** Confirm port `8000` is unreachable from the host/public network (`curl http://localhost:8000/api/v1/health` must fail).
3. **HTTPS, redirect & headers:**
   - `curl -I http://<SITE_ADDRESS>/` redirects to HTTPS.
   - `curl -I https://<SITE_ADDRESS>/` returns `200` with SPA CSP (`script-src 'self'`, `style-src 'self' 'unsafe-inline'`), `HSTS`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`.
   - `curl -i https://<SITE_ADDRESS>/api/v1/health` returns `200`, `status="ok"`, `ml_models_ready=true`, `Cache-Control: no-store`, `Pragma: no-cache`, and `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`.
   - `/docs`, `/redoc`, and `/openapi.json` return `404`.
4. **Limits & rate limiting:**
   - Body `> 256 KiB` (`> 262144` bytes) returns `413`.
   - Burst `> 10` rapid `POST /api/v1/analyze` requests returns `429` with `Retry-After`, even with a spoofed `X-Forwarded-For` header.
   - `/api/v1/health` continues returning `200` while `analyze` quota is exhausted.
5. **Fail-closed model integrity:** Temporarily point `MODEL_LOGREG_HOST_PATH` to a modified copy and confirm `backend` refuses to start (non-zero exit, never healthy). Restore immediately.
6. **Recovery & privacy logs:**
   - `docker compose --env-file .env.production restart backend` returns to `healthy`.
   - `docker compose --env-file .env.production logs` contains **zero** raw offer messages, emails, URLs, query strings, request/response headers, `remote_ip`, or `client_ip`.

---

## 6. Operational Commands & Rollback

```bash
# Status and logs
docker compose --env-file .env.production ps
docker compose --env-file .env.production logs --tail=100 proxy backend

# Graceful restart
docker compose --env-file .env.production restart backend

# Stop stack (preserves TLS cert volumes caddy_data / caddy_config)
docker compose --env-file .env.production down
```

To roll back, check out the previous verified Git commit/tag, keep the matching approved `.joblib` artifacts, and run `docker compose --env-file .env.production up -d --build`.

---

## 7. Known Limitations

- **Stock Caddy lacks built-in L7 per-IP rate limiting:** Initial single-instance protection relies on Phase 10.7's in-memory backend token bucket + global concurrency cap (`MAX_CONCURRENT_ANALYSES=8`). Multi-replica scaling requires edge rate limiting (e.g., WAF/CDN/Nginx or custom `caddy-ratelimit` build).
- **Caddy runs as default `root` user:** Required for simple `:80`/`:443` binding (`NET_BIND_SERVICE`) and read-write `caddy_data`/`caddy_config` ACME persistence. `read_only: true` is enforced on `backend` only; test live ACME issuance/renewal before enabling `read_only: true` on `proxy`.
- **Single-host trust boundary:** `manifest.json` protects against corruption or single-file tampering, not an attacker with write access to both the manifest and model binaries.
- **Container image scanning is currently report-only:** CI/CD automation (`.github/workflows/ci.yml`) runs backend tests, frontend checks/tests/build, Docker/Compose/Caddy validation, `pip-audit`, `npm audit`, Gitleaks secret scanning, and report-only Trivy `v0.77.0` image scans (`HIGH,CRITICAL`, `ignore-unfixed: false`, `exit-code: "0"`). Blocking enforcement (`exit-code: "1"`) is not yet enabled.
- **HSTS on local HTTP tests:** Production HSTS is intentionally configured in Caddy and the backend. Setting `HSTS_ENABLED=false` disables only the backend-controlled HSTS header; it does not remove Caddy's independently configured HSTS headers. For local HTTP-only testing, use `http://127.0.0.1` with `SITE_ADDRESS=:80`. Browsers may retain previously cached HSTS state for `localhost`; use `127.0.0.1` or clear the browser's local HSTS state if HTTPS redirection persists. Do not disable production HSTS.

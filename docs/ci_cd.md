# CI/CD Automation Guide

> **Status:** Connected to GitHub (`origin`: `https://github.com/Pardhu-22web/Job-Offer-Fraud-Detection-AI.git`). GitHub Actions CI runs automatically on `push` and `pull_request` to `master` (and `main`), plus manual `workflow_dispatch`.
>
> **Production deployment remains manual.** No deployment credentials, SSH keys, or automatic deploy steps are included in CI.

---

## 1. Workflow Overview (`.github/workflows/ci.yml`)

Triggered on `push` and `pull_request` to `master` and `main`, plus manual `workflow_dispatch`. Uses least-privilege `permissions` (`contents: read`; `pull-requests: read` scoped only to `secret-scan`), concurrency cancellation per branch/ref, and full-SHA-pinned third-party GitHub Actions.

| Job | What It Verifies |
|---|---|
| **`backend`** | Python `3.15.3`, `pip install -r requirements.txt`, `pip check`, full `unittest` suite, strict `pip-audit -r requirements-runtime.txt`, and `pip-audit -r requirements.txt --ignore-vuln GHSA-rr9w-vmjp-9cg9` (see Section 6). |
| **`frontend`** | Node `26.15.1`, `npm ci --no-fund`, `npm run typecheck`, `npm test`, `npm run build`, and `npm audit --omit=dev --audit-level=high`. |
| **`docker-validate`** | Copies `.env.production.example` to a temporary `.env.production`, runs `docker compose --env-file .env.production config --quiet`, builds `backend` and `proxy` images, validates `deploy/Caddyfile` via `--entrypoint caddy`, verifies backend UID/GID `10001`, verifies runtime-only isolation (`pandas`, `matplotlib`, `seaborn`, `httpx` absent), confirms no `.joblib`, `.pkl`, `.pickle`, `.env*`, `.pem`, `.key`, or `.p12` files entered either image (while `manifest.json` is present in `backend`), and runs separate **report-only** Trivy `v0.77.0` vulnerability scans (`HIGH,CRITICAL`, `ignore-unfixed: false`, `exit-code: "0"`) on `ci-validate-backend` and `ci-validate-proxy`. |
| **`secret-scan`** | Runs Gitleaks against repository history (`fetch-depth: 0`) with summary/artifact uploads disabled. |

---

## 2. Model Artifact Exclusions & Conditional Test Skips

Trained `.joblib` model binaries are intentionally excluded from Git (`.gitignore`) and from Docker build contexts (`.dockerignore`). They are **never** uploaded into CI.

- **Always run in CI (never skipped):** All unit tests, API schema/validation/security tests, synthetic model-integrity tests (`manifest.json` schema, 1-byte tampering, size mismatch, missing file, symlink rejection, zero pre-check `joblib.load()`, `FAIL_ON_DEGRADED_STARTUP`), and the static network-import check inside `tests/test_pipeline.py`.
- **Skipped only when approved `.joblib` (or `data/`) files are absent:**
  - `tests/test_api_routes.py` — `test_real_pipeline_smoke_test_end_to_end`
  - `tests/test_pipeline.py` — live-baseline portion of `test_no_network_imports_and_live_baseline_smoke` (after the network-import check passes)
  - `tests/test_baseline_pipeline.py` — `test_loader_excludes_locked_test_split` (synthetic `test_loader_excludes_locked_test_split_synthetic` always runs)
  - `tests/test_ml_predictor.py` — real baseline prediction test
  - `tests/test_model_integrity.py` — real approved artifact load test
  - `tests/test_ood_detector.py` — real baseline vocabulary test
  - `tests/test_error_analysis.py` — real baseline artifact test
  - `tests/test_splits.py` — local normalized dataset test

When the approved `.joblib` binaries are present locally (or on a deployment host), all real-model tests execute automatically without weakening assertions.

---

## 3. Running CI Checks Locally

**Backend:**
```bash
python -m pip check
python -m unittest discover -s tests -v
```

**Frontend (from `frontend/`):**
```bash
npm ci --no-fund
npm run typecheck
npm test
npm run build
npm audit --omit=dev --audit-level=high
```

**Docker & Caddy (on a Docker-capable host):**
```bash
cp .env.production.example .env.production
COMPOSE_PROJECT_NAME=ci-validate docker compose --env-file .env.production config --quiet
COMPOSE_PROJECT_NAME=ci-validate docker compose --env-file .env.production build
docker image inspect ci-validate-proxy >/dev/null
docker run --rm --entrypoint caddy --env SITE_ADDRESS=app.example.com ci-validate-proxy validate --config /etc/caddy/Caddyfile
```

*(On a machine where `.env.production` already exists with real settings, do **not** overwrite it with `.env.production.example`.)*

---

## 4. GitHub Connection & Branch Protection

> **Current repository state:** `origin` is already connected to `https://github.com/Pardhu-22web/Job-Offer-Fraud-Detection-AI.git`, and classic branch protection is **enabled** on `master` (PR required, `0` approving reviews for solo maintainer, all four `github-actions` status checks required with strict up-to-date enforcement, conversation resolution required, `enforce_admins` enabled, force pushes and branch deletion disabled).

Reference setup steps (for forks or if protecting `main`):

1. Create a GitHub repository (private or public).
2. Add the remote and push your branch (never force-push unless intended):
   ```bash
   git remote add origin https://github.com/<owner>/<repo>.git
   git push -u origin master
   ```
3. Confirm the first CI run succeeds on GitHub under **Actions → CI**.
4. In **Settings → Branches → Branch protection rules** for `master` (and `main` if used), enable:
   - Require a pull request before merging.
   - Require status checks to pass:
     - `Backend Tests & Dependency Audit`
     - `Frontend Checks, Tests & Build`
     - `Docker, Compose & Caddy Validation`
     - `Secret Scan (Gitleaks)`
   - Require branches to be up to date before merging.
   - Restrict force pushes and deletions.
5. **Organization repos note:** `gitleaks/gitleaks-action` requires a `GITLEAKS_LICENSE` repository/org secret on GitHub organization accounts (free on personal accounts).

---

## 5. Dependabot (`.github/dependabot.yml`)

Configured for weekly Monday update PRs across:
- `pip` (`/`)
- `npm` (`/frontend`)
- `docker` (`/` and `/deploy`)
- `github-actions` (`/`)

**No auto-merge is enabled.** Always re-verify approved `.joblib` model loading, output parity, and `models/baselines/manifest.json` before merging any `numpy`, `scikit-learn`, or `joblib` update PR.

---

## 6. Dependency Audit Policy (`pip-audit`)

The `backend` CI job runs **two separate `pip-audit` checks** so production vulnerabilities can never be masked by a dev-only exception:

1. **Production runtime (strict, zero ignores):**
   ```bash
   pip-audit -r requirements-runtime.txt
   ```
   Any vulnerability in production runtime dependencies fails CI immediately.

2. **Development, research, and test dependencies (narrow temporary exception):**
   ```bash
   pip-audit -r requirements.txt --ignore-vuln GHSA-rr9w-vmjp-9cg9
   ```
   - **Advisory:** `GHSA-rr9w-vmjp-9cg9` (`CVE-2026-137940`) in `Pillow 13.0.0`.
   - **Why it exists:** `Pillow 13.0.0` is pulled in transitively by `matplotlib==3.11.2` (and `seaborn==0.13.2` → `matplotlib`) for offline chart generation (`fig.savefig()`). Pillow is **absent** from `requirements-runtime.txt` and the production Docker backend image (enforced by `docker-validate`). The application accepts only `application/json` and contains zero `PIL`, `ImageMath`, `lambda_eval`, `unsafe_eval`, or untrusted image-decoding code.
   - **Other dev vulnerabilities still fail CI:** Only the single `GHSA-rr9w-vmjp-9cg9` identifier is ignored; all other findings in `requirements.txt` remain blocking.
   - **Removal condition:** Remove `--ignore-vuln GHSA-rr9w-vmjp-9cg9` from `.github/workflows/ci.yml` and this section as soon as a verified patched Pillow release (e.g. `>= 13.1.0`) is published on PyPI and resolves cleanly in CI.

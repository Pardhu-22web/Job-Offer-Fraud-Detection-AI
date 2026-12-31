# Job Offer Fraud Detection System

An end-to-end, explainable Machine Learning & NLP portfolio project designed to help students and job seekers flag potentially suspicious recruitment messages.

> **Important Disclaimer:** Predictions from this system are **risk assessments, not guarantees**. An ML model can never prove that an offer is definitively genuine or fraudulent. Outputs will use calibrated risk framing such as **Suspicious**, **Legitimate-looking**, and **Needs further verification**.

> **Current Status:** **Phases 1–7 (ML & Hybrid Detection Pipeline)**, **Phase 8 (FastAPI Backend)**, **Phase 9 (React + TypeScript + Vite Frontend)**, and **Phase 10.7–10.8 (Security Hardening, Model Integrity, Docker Compose/Caddy Deployment Config, and GitHub Actions CI + Report-Only Trivy Scanning)** are implemented. **Locked test fold `0` (`2,268` rows, `102` suspicious) has NOT been evaluated yet** — all reported ML metrics come strictly from Train 5-fold CV (`folds 2–6`) and Validation (`fold 1`). Live real-browser visual/responsive QA and public-host production DNS/HTTPS verification remain outstanding.

---

## Project Scope & Long-Term Goal

Planned message types (phased rollout):
- Internship offers
- Full-time and part-time job offers
- Training and certification programs
- Placement-related messages
- Recruitment emails and other messages

Initial baseline scope (text-only binary classification on EMSCAD):
- `0` = legitimate-looking recruitment posting
- `1` = suspicious recruitment posting

---

## Technology Stack

Verified in Docker & CI (**Python 3.15.3**; local Windows `.venv` remains on **Python 3.14.2**; pinned in `requirements.txt` and `requirements-runtime.txt`):
- **ML & Data:** Pandas (`3.1.2`), NumPy (`2.5.5`), Scikit-learn (`1.10.0`), Joblib (`1.6.0`), Matplotlib (`3.11.2`), Seaborn (`0.13.2`)
- **Backend API (Phase 8):** FastAPI (`0.168.5`), Uvicorn (`0.58.0`), Pydantic (`2.14.4`), Starlette (`1.11.2`), HTTPX (`0.29.0`)
- **Frontend (Phase 9):** React (`19.x`), TypeScript, Vite (`8.x`), Tailwind CSS (`4.x`), Vitest + React Testing Library (Node.js `26.15.1` in Docker & CI; local `npm 11.12.1`)

---

## Project Structure

```text
job-offer-fraud-detection/
├── data/
│   ├── raw/                     # Original untouched datasets (never edit manually)
│   ├── processed/               # Cleaned, deduplicated baseline CSV & splits (reproducible)
│   └── external/                # Future additional datasets with documented provenance
├── models/
│   └── baselines/               # Saved trained pipelines (.joblib, ignored by Git)
├── reports/                     # EDA, feature, split, baseline, error-analysis & E1/E2 reports
│   ├── figures/                 # Saved EDA and error-analysis PNG charts
│   └── phase6_2/                # Controlled TF-IDF & hyperparameter experiment outputs
├── notebooks/                   # Optional exploratory notebooks (placeholder)
├── src/
│   ├── data/                    # Phase 1–3 & 5.1: prep, EDA, duplicate audit, group splits
│   ├── features/                # Phase 4: text normalization & TF-IDF builders
│   ├── models/                  # Phase 5.2 & 6.2: baseline training & E1/E2 experiments
│   ├── evaluation/              # Phase 5.2 & 6.1: metrics & validation error analysis
│   ├── inference/               # Phase 7: ML, rules, URL, company, OOD, risk & pipeline
│   └── api/                     # Phase 8: FastAPI config, registry, schemas, app, routes & main
├── tests/                       # 20 Python unittest modules covering Phases 3–10
├── frontend/                    # Phase 9: React + TypeScript + Vite + Tailwind SPA
│   ├── src/                     # Components, hooks, typed API client, validation, demo presets
│   ├── tests/                   # 5 Vitest + React Testing Library test modules
│   ├── .env.example             # Optional VITE_API_BASE_URL override template
│   └── vite.config.ts           # Port 5173 + `/api` proxy to http://127.0.0.1:8000
├── deploy/                      # Caddy reverse-proxy Dockerfile and Caddyfile
├── docs/                        # Deployment, artifact provisioning, and CI/CD guides
├── .github/                     # GitHub Actions CI workflow and Dependabot config
├── Dockerfile                   # Hardened multi-stage backend production image
├── docker-compose.yml           # Two-container production topology (proxy + private backend)
├── .dockerignore                # Excludes .env*, datasets, .joblib, and review artifacts
├── .env.example                 # Backend environment variable template (not auto-loaded; no secrets)
├── .env.production.example      # Production Docker Compose env template (no secrets)
├── .gitignore                   # Excludes venv, node_modules, dist, datasets, models, secrets
├── requirements-runtime.txt     # Slim production runtime Python dependencies
├── requirements.txt             # Full pinned Python ML, dev, and test dependencies
└── README.md                    # Documentation & dataset provenance
```

---

## Dataset Documentation & Provenance

This project strictly separates **public real-world data**, **manually curated examples**, and **synthetic examples**. Datasets are never silently mixed.

### Baseline Dataset: EMSCAD (`data/raw/fake_job_postings.csv`)

| Field | Details |
| :--- | :--- |
| **Dataset Name** | Employment Scam Aegean Dataset (EMSCAD) |
| **Original Source** | Laboratory of Information & Communication Systems Security, University of the Aegean (originally published via `http://emscad.samos.aegean.gr/`) |
| **Foundational Citation** | Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). *Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset*. **Future Internet**, 9(1), 6. |
| **Collection Method** | Real-life job advertisements posted between **2012 and 2014**, collected from Workable (a recruiting/ATS platform) and manually annotated using client suspicious-activity records, false contact details, and candidate complaints. |
| **Download Mirror Used** | Kaggle mirror by `shivamb`: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction |
| **License Status** | **Verify before commercial redistribution.** The accompanying MDPI *Future Internet* (2017) **paper** is open-access under **CC BY 4.0**. The **Kaggle mirror** is tagged **CC0: Public Domain** by the uploader. However, we have **not** independently verified a standalone upstream CC0 waiver on the original University of the Aegean dataset portal, so treat EMSCAD as a **public academic/research benchmark** rather than assuming unrestricted commercial licensing. |
| **Usage Restrictions** | No upstream license file is bundled inside the CSV. Review original academic/institutional terms and Kaggle terms before redistributing the raw CSV or using it commercially. Raw and processed CSVs are excluded from Git via `.gitignore`. |
| **Size (Raw)** | `17,880` rows × `18` columns (`17,014` legitimate [95.16%], `866` fraudulent [4.84%]) |
| **Label Definitions** | Original `fraudulent` column: `0` = legitimate job advertisement, `1` = job advertisement identified as fraudulent in EMSCAD. Mapped to `label` in the processed CSV. |
| **Preservation** | `data/raw/fake_job_postings.csv` is kept **completely unchanged**. |

### Processed Baseline Schema (`data/processed/recruitment_messages.csv`)

Generated reproducibly by `src/data/prepare_data.py` (`15,872` unique rows: `15,159` legitimate-looking [95.51%], `713` suspicious [4.49%]):

| Column | Description |
| :--- | :--- |
| `job_id` | Original ID from `fake_job_postings.csv` for traceability |
| `message_text` | Combined text from `title`, `company_profile`, `description`, `requirements`, and `benefits` |
| `label` | `0` = legitimate-looking, `1` = suspicious (from `fraudulent`) |
| `category` | `job_offer` (explicitly marks EMSCAD as job postings) |
| `source_type` | `real_public` (keeps public data distinct from future `manually_curated` or `synthetic` data) |
| `source_name` | `EMSCAD_fake_job_postings` |

### Key Dataset Limitations & Risks (Verified via EDA)

1. **Domain gap:** EMSCAD contains formal job-board advertisements (2012–2014), not short WhatsApp/SMS internship offers, college placement forwards, paid training scams, or modern Telegram/UPI/crypto scams.
2. **Severe class imbalance (21.26 : 1 after deduplication):** A dummy classifier predicting `0` for every posting gets **95.51% accuracy** while catching **0% of scams**. Evaluation must emphasize Recall (especially minimizing false negatives), Precision, F1-score, Confusion Matrix, ROC-AUC, and PR-AUC.
3. **Missing `company_profile` bias (+48.69 pp):** `65.78%` of suspicious ads lack a `company_profile` (vs. `17.09%` of legitimate ads). This makes suspicious ads shorter on average (`244` vs. `370` median words). Real-world legitimate short messages also lack company profiles, creating a false-positive risk.
4. **HTML entities & anonymized placeholders:** `40.81%` of postings contain HTML entities (`&amp;` → `amp` appears in `46.1%` of suspicious ads), and `33.73%` contain EMSCAD-specific placeholders (`#URL_`, `#EMAIL_`, `#PHONE_`). Future preprocessing must handle these deliberately so the model does not rely on corpus artifacts that won't appear verbatim in real user inputs.
5. **Near-duplicate scam campaigns (mitigated in splits; test fold still locked):** Exact case/whitespace deduplication removed `2,008` rows, and bigrams like `leveraging career` (`78` suspicious, `0` legitimate) and `candidates encouraged` (`75` suspicious, `2` legitimate) indicate repeated templates. Phase 3 (`src/data/audit_duplicates.py`) and Phase 5.1 (`src/data/create_splits.py`, `StratifiedGroupKFold(n_splits=7, random_state=42)` on `dup_group_id`) resolved cross-split near-duplicate leakage. **Locked test fold `0` (`2,268` rows / `102` suspicious) has NOT been evaluated**; all Phase 5.2 and Phase 6 metrics come strictly from Train 5-fold CV (`folds 2–6`) and Validation (`fold 1`).
6. **Dropped structured metadata:** Columns like `has_company_logo`, `has_questions`, `telecommuting`, and `salary_range` are excluded from the text-only baseline v1.

---

## Setup & Verification (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd C:\Users\gpart\.gemini\antigravity\scratch\job-offer-fraud-detection

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Verify installed ML packages
python -c "import pandas, numpy, sklearn, matplotlib, seaborn, joblib; print('All imports OK')"

# 4. Re-run Phase 1 data preparation (optional; overwrites data/processed/)
#    Requires original fake_job_postings.csv in data/raw/
python src/data/prepare_data.py

# 5. Re-run Phase 2 EDA (optional; overwrites reports/eda_summary.txt and charts)
python src/data/eda.py
```

---

## Backend API (Phase 8 — Local Runtime)

The FastAPI backend is a thin, offline HTTP layer over the Phase 7 Hybrid Detection Pipeline.

### Prerequisites

- **Python:** `3.15.3` (verified in Docker and GitHub Actions CI; local Windows `.venv` remains on `3.14.2`)
- **Virtual environment setup & dependency installation (Windows PowerShell):**

```powershell
cd C:\Users\gpart\.gemini\antigravity\scratch\job-offer-fraud-detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Required Model Artifacts

Full ML operational mode requires these two local, Git-ignored Phase 5.2 balanced baseline artifacts, verified against the committed integrity anchor `models/baselines/manifest.json`:

- `models/baselines/logreg_balanced.joblib` (class-weighted Logistic Regression; `predict_proba` and OOD vocabulary)
- `models/baselines/linear_svc_balanced.joblib` (class-weighted LinearSVC; raw `decision_function` margin, **not** a probability)

`src/inference/ml_predictor.py` rejects symlinks, enforces directory confinement and regular-file checks, strictly validates the manifest schema, and verifies byte size and SHA-256 digest before calling `joblib.load(io.BytesIO(...))`. Do **not** commit or copy model binaries into Git. By default (`FAIL_ON_DEGRADED_STARTUP=false`), if either artifact is missing or fails validation, the backend starts in **degraded** mode (`ml_models_ready: false`) and continues running offline rule, URL, and company checks. In production (`FAIL_ON_DEGRADED_STARTUP=true`), startup aborts immediately. See [docs/artifact_provisioning.md](./docs/artifact_provisioning.md).

### Start and Stop the Backend (Windows PowerShell)

Recommended launcher (honors `API_HOST` and `API_PORT` from process environment variables):

```powershell
.\.venv\Scripts\python.exe -m src.api.main
```

Alternative direct Uvicorn factory command (uses `--host`, `--port`, and `--no-proxy-headers` CLI flags instead of `API_HOST`/`API_PORT`; `src/api/main.py` sets `proxy_headers=False` automatically):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000 --no-proxy-headers
```

Stop the server cleanly with `Ctrl+C` in the terminal running Uvicorn.

### Environment Configuration

All settings are read strictly from `os.environ`. **`.env.example` is a template only — `.env` files are NOT automatically loaded.** Export variables in PowerShell before launching, for example:

```powershell
$env:API_HOST = "127.0.0.1"
$env:API_PORT = "8000"
.\.venv\Scripts\python.exe -m src.api.main
```

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `API_HOST` | `127.0.0.1` | Hostname, IPv4, or bare IPv6 bind address for `src.api.main` |
| `API_PORT` | `8000` | TCP port (`1`–`65535`, ASCII digits only) for `src.api.main` |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173` | Comma-separated exact `http://` or `https://` origins (no wildcards) |
| `MAX_REQUEST_BODY_BYTES` | `262144` (256 KiB) | Bounded wire-byte limit (`1024`–`10485760` bytes) for `POST /api/v1/analyze` |
| `TRUSTED_REGISTRY_PATH` | unset (`{}`) | Operator-only JSON file mapping company names to trusted non-free domains |
| `API_DOCS_ENABLED` | `true` | Enables or disables `/docs`, `/redoc`, and `/openapi.json` |
| `FAIL_ON_DEGRADED_STARTUP` | `false` | Aborts startup if registry/model integrity or OOD readiness fails (`true` in production) |
| `RATE_LIMIT_ENABLED` | `true` | Enables in-memory per-client token-bucket rate limiting |
| `ANALYZE_RATE_LIMIT_RPM` / `_BURST` | `30` / `10` | Per-client refill rate (req/min) and burst for `POST /api/v1/analyze` |
| `HEALTH_RATE_LIMIT_RPM` / `_BURST` | `120` / `30` | Per-client refill rate (req/min) and burst for `GET /api/v1/health` |
| `RATE_LIMIT_MAX_CLIENTS` | `10000` | Bounded memory cap on tracked rate-limit client buckets |
| `MAX_CONCURRENT_ANALYSES` | `8` | Global concurrency cap on simultaneous `POST /api/v1/analyze` requests |
| `TRUSTED_PROXY_CIDRS` | unset (`()`) | Explicit proxy IP/CIDR allowlist for right-to-left `X-Forwarded-For` parsing |
| `HSTS_ENABLED` | `false` | Emits backend `Strict-Transport-Security` header (`true` in production) |

### API Endpoints

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/v1/health` | Pipeline readiness check (`operational`, `degraded`, or `unavailable`) |
| `POST /api/v1/analyze` | Single-message offline hybrid risk assessment (`AnalyzeRequest` → `AnalyzeResponse`) |
| `GET /docs` | Swagger UI (when `API_DOCS_ENABLED=true`) |
| `GET /redoc` | ReDoc documentation (when `API_DOCS_ENABLED=true`) |

Health states:
- **Operational (`HTTP 200`, `status: "ok"`):** Pipeline initialized, both ML models loaded (`ml_models_ready: true`), and OOD vocabulary loaded.
- **Degraded (`HTTP 200`, `status: "degraded"`):** Pipeline initialized, but one or more ML models, OOD vocabulary, or readiness attributes are missing/unavailable. Non-ML checks still execute.
- **Unavailable (`HTTP 503`, `status: "unavailable"`):** Pipeline is not initialized or startup failed (for example, an invalid configured `TRUSTED_REGISTRY_PATH`).

Error statuses on `POST /api/v1/analyze`: `413` (body exceeds `MAX_REQUEST_BODY_BYTES`), `415` (unsupported/malformed `Content-Type` or charset), `422` (malformed JSON or schema error, sanitized without echoing `input`, `ctx`, or arbitrary extra key names), `429` (rate limit exceeded, with `Retry-After`), `503` (pipeline unavailable or concurrency cap saturated), `500` (unexpected internal error without sensitive details).

### Sample Request (Windows PowerShell)

```powershell
$body = @{
    raw_message     = "Hello, Northwind Software is hiring a Junior Python Developer. Please apply via our official careers portal."
    claimed_company = "Northwind Software"
    sender_email    = "careers@northwind.example"
    application_url = "https://careers.northwind.example/jobs/101"
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/analyze" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

> **Risk Assessment Notice:** Outputs are **heuristic risk assessments (`0–100`), not calibrated fraud probabilities or guarantees** that an offer is genuine or fraudulent. Logistic Regression probabilities (class-weighted, uncalibrated) and LinearSVC decision margins (raw margins, not probabilities) are kept structurally distinct.

### Security & Limitations

- **Offline local inference only:** No live DNS lookups, URL fetching, or external API calls.
- **No raw-message persistence:** Submitted messages are not stored in a database or logged in error responses.
- **Server-controlled trusted domains:** `reference_domains` is never accepted on public requests (`extra="forbid"`). Only operator-configured `TRUSTED_REGISTRY_PATH` entries act as trusted references.
- **Local backend security scope:** Includes in-memory per-client token-bucket rate limiting (`RATE_LIMIT_ENABLED=true`) and concurrency capping (`MAX_CONCURRENT_ANALYSES=8`), plus security headers and manifest integrity checks. TLS termination, authentication, and distributed multi-replica rate limiting/workers are handled outside the single backend process (see [docs/deployment.md](./docs/deployment.md) for the Caddy + Docker Compose production setup).

---

## Frontend (Phase 9 — Local Runtime)

The frontend is a responsive React + TypeScript + Vite single-page app inside `frontend/` with strict in-memory state (no browser storage or analytics).

### Prerequisites

- Node.js `v24.15.0` and npm `11.12.1` on the verified Windows host (`Node.js 26.15.1` in Docker and GitHub Actions CI)
- Backend API running on `http://127.0.0.1:8000` (optional for running mocked frontend tests)

### Setup, Run, Test & Build (Windows PowerShell)

```powershell
cd C:\Users\gpart\.gemini\antigravity\scratch\job-offer-fraud-detection\frontend

# Install dependencies
npm install

# Start Vite dev server (http://localhost:5173, proxies /api -> http://127.0.0.1:8000)
npm run dev

# Run TypeScript check, Vitest unit/component tests, and production build
npm run typecheck
npm test
npm run build
```

### API Base URL & Vite Proxy Configuration

- By default, requests use relative `/api/v1/...` paths so the Vite dev server (`frontend/vite.config.ts`) proxies them to `http://127.0.0.1:8000` without CORS issues.
- For non-proxy builds or direct cross-origin requests, set optional `VITE_API_BASE_URL` (documented in `frontend/.env.example`, e.g., `http://127.0.0.1:8000`) and ensure the backend's `CORS_ALLOWED_ORIGINS` matches your frontend origin.
- **Oversized-request proxy note:** Direct Uvicorn requests exceeding `MAX_REQUEST_BODY_BYTES` (`262,144` bytes) return HTTP `413` JSON cleanly. When raw non-UI clients send oversized bodies through Vite's Node `http-proxy`, an early backend `413` response can close the proxied connection before forwarding the JSON body. The frontend UI prevents this in normal use by validating UTF-8 payload byte length client-side before calling `fetch()`.

### Current Verification Status

- Automated TypeScript, Vitest/RTL, and production build checks pass.
- **Outstanding:** Real-browser visual, responsive (`1280×800`, `768×1024`, `375×812`), and live keyboard/screen-reader QA were blocked in this environment because Chrome DevTools remote debugging (`DevToolsActivePort`) was unavailable.

---

## Development Roadmap

- [x] **Phase 1:** Environment and project setup (including baseline dataset prep & Git init)
- [x] **Phase 2:** Exploratory Data Analysis (EDA)
- [x] **Phase 3:** Data preparation & near-duplicate audit (see `reports/duplicate_audit_report.md`; 6 mixed-label groups were subsequently inspected in Phase 5.1 and preserved intact inside single splits)
- [x] **Phase 4:** NLP text normalization and TF-IDF feature engineering
- [x] **Phase 5:** Model development (Logistic Regression, Naive Bayes, Linear SVM; evaluated strictly on Train 5-fold CV `folds 2–6` and Validation `fold 1` — **locked test fold `0` NOT yet evaluated**)
- [x] **Phase 6:** Validation error analysis and controlled E1/E2 experiments (**locked test fold `0` NOT yet evaluated**)
- [x] **Phase 7:** Hybrid prediction system with interpretable indicators
- [x] **Phase 8 (8.1–8.5):** Backend development (FastAPI config, registry, schemas, endpoints, and local Uvicorn launcher)
- [x] **Phase 9 (9.1–9.10):** Frontend development (React + TypeScript + Vite + Tailwind CSS; *real-browser visual QA pending*)
- [ ] **Phase 10:** Production hardening & integration (security headers/rate limits, manifest integrity, Docker Compose/Caddy config, and GitHub Actions CI + report-only Trivy scanning are implemented; live DNS/HTTPS host validation, blocking Trivy enforcement, and final test-fold evaluation remain pending)
- [ ] **Phase 11:** Advanced capabilities (PDF/OCR, URL/domain checks, new datasets)
- [ ] **Phase 12:** Final release testing, documentation, and public production launch

---

## Collaboration & Security Rules

- **Three-assistant workflow:** Antigravity (primary developer), Claude (independent reviewer), ChatGPT (project mentor). One assistant edits a given file at a time.
- **No secrets in code or Git:** Never commit `.env`, `.env.production`, passwords, tokens, or API keys. Local overrides are exported via shell environment variables (`.env` files are not auto-loaded); production Compose uses `.env.production` copied from `.env.production.example` and passed explicitly with `--env-file .env.production`.

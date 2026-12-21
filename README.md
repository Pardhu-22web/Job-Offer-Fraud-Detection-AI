# Job Offer Fraud Detection System

An end-to-end, explainable Machine Learning & NLP portfolio project designed to help students and job seekers flag potentially suspicious recruitment messages.

> **Important Disclaimer:** Predictions from this system are **risk assessments, not guarantees**. An ML model can never prove that an offer is definitively genuine or fraudulent. Outputs will use calibrated risk framing such as **Suspicious**, **Legitimate-looking**, and **Needs further verification**.

> **Current Status:** **Phase 1 (Setup & Alignment)**, **Phase 2 (Exploratory Data Analysis)**, and **Phase 3 (Data Preparation & Near-Duplicate Audit)** are complete. No Phase 4 preprocessing, TF-IDF vectorization, model training, or backend/frontend code has been implemented yet.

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

## Technology Stack (Current Phase Only)

Only initial ML dependencies are installed right now in `.venv`:
- **Python 3.14.2**
- **Pandas (`3.1.2`)** — loading, validation, deduplication, and EDA tables
- **NumPy (`2.5.5`)** — numerical operations
- **Scikit-learn (`1.10.0`)** — exploratory vectorization now; pipelines, TF-IDF, linear classifiers, and evaluation later
- **Matplotlib (`3.11.2`) & Seaborn (`0.13.2`)** — EDA charts and evaluation visualizations
- **Joblib (`1.6.0`)** — model persistence (installed with scikit-learn)

Planned for later phases (not installed yet): FastAPI + Pydantic (Phase 8), React + Vite + Tailwind CSS (Phase 9), PostgreSQL (only if needed).

---

## Project Structure

```text
job-offer-fraud-detection/
├── data/
│   ├── raw/                     # Original untouched datasets (never edit manually)
│   ├── processed/               # Cleaned, deduplicated baseline CSV (reproducible)
│   └── external/                # Future additional datasets with documented provenance
├── models/                      # Saved trained pipelines (.joblib, ignored by Git)
├── reports/
│   ├── eda_summary.txt          # Phase 2 reproducible EDA report
│   └── figures/                 # Phase 2 saved EDA visualizations (6 PNG charts)
├── notebooks/                   # Optional exploratory notebooks (placeholder)
├── src/
│   ├── data/
│   │   ├── prepare_data.py      # Phase 1: Schema check, dedup, provenance tagging
│   │   └── eda.py               # Phase 2: Read-only EDA & visualization generation
│   ├── features/                # Phase 4 (planned): Text normalization & TF-IDF
│   ├── models/                  # Phase 5 (planned): Model training & comparison
│   ├── evaluation/              # Phase 6 (planned): Metrics, error & threshold analysis
│   └── inference/               # Phase 7 (planned): Prediction & explanation interface
├── tests/                       # Automated tests (planned)
├── .env.example                 # Environment variable template (no secrets)
├── .gitignore                   # Excludes venv, datasets, models, secrets, temp files
├── requirements.txt             # Pinned Python ML dependencies
└── README.md                    # Documentation & dataset provenance
```

*(Note: `backend/` and `frontend/` directories will be created when Phases 8–9 begin.)*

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
5. **Potential near-duplicate scam campaigns:** Exact case/whitespace deduplication removed `2,008` rows, but bigrams like `leveraging career` (`78` suspicious, `0` legitimate) and `candidates encouraged` (`75` suspicious, `2` legitimate) suggest repeated scam templates with slight edits. Near-duplicate leakage across train/test splits must be investigated before trusting evaluation metrics.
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

## Development Roadmap

- [x] **Phase 1:** Environment and project setup (including baseline dataset prep & Git init)
- [x] **Phase 2:** Exploratory Data Analysis (EDA)
- [x] **Phase 3:** Data preparation & near-duplicate audit (see `reports/duplicate_audit_report.md`; 6 mixed-label groups flagged for manual review before Phase 5)
- [ ] **Phase 4:** NLP text normalization and TF-IDF feature engineering
- [ ] **Phase 5:** Model development (Logistic Regression, Naive Bayes, Linear SVM)
- [ ] **Phase 6:** Evaluation, error analysis, and threshold tuning
- [ ] **Phase 7:** Prediction system with interpretable indicators
- [ ] **Phase 8:** Backend development (FastAPI)
- [ ] **Phase 9:** Frontend development (React + Vite + Tailwind CSS)
- [ ] **Phase 10:** Full application integration
- [ ] **Phase 11:** Advanced capabilities (PDF/OCR, URL/domain checks, new datasets)
- [ ] **Phase 12:** Testing, documentation, and deployment

---

## Collaboration & Security Rules

- **Three-assistant workflow:** Antigravity (primary developer), Claude (independent reviewer), ChatGPT (project mentor). One assistant edits a given file at a time.
- **No secrets in code or Git:** Copy `.env.example` to `.env` for local overrides when later phases need them. Never commit passwords, tokens, or API keys.

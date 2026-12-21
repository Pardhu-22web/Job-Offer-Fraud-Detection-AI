# Phase 3: Data Preparation & Near-Duplicate Audit Report

This report documents:
1. Exact deduplication steps that reduced EMSCAD from **17,880 → 15,872** records.
2. Separate audits for **exact duplicates**, **exact duplicate descriptions**, and **near-duplicates** (5-word shingle Jaccard similarity — no TF-IDF or ML training used).
3. **Conflicting labels** across identical and near-duplicate records.
4. **Lightly edited scam templates** and representative examples.
5. Leakage-safe **group IDs (`dup_group_id`)** saved without deleting near-duplicates.

> **Raw data status:** `data/raw/fake_job_postings.csv` and `data/processed/recruitment_messages.csv` were **never modified**. No near-duplicate rows were deleted.

## 1. Exact Deduplication Reconciliation (17,880 → 15,872)

| Step | Rows | Legit (`0`) | Suspicious (`1`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| Raw EMSCAD (`fake_job_postings.csv`) | 17,880 | 17,014 | 866 | Original untouched dataset |
| Invalid / missing `fraudulent` label | -0 | — | — | Only `0` and `1` kept |
| Empty combined text (all 5 fields blank) | -0 | — | — | Nothing to analyze |
| Conflicting-label exact duplicates dropped | -0 | — | — | 0 group(s) had both `0` and `1` |
| Exact normalized duplicates (`keep='first'`) | -2,008 | -1,855 | -153 | Lowercase + collapsed whitespace |
| **Final processed CSV (`recruitment_messages.csv`)** | **15,872** | **15,159** | **713** | **Verified 100% `job_id` match: `True`** |

**Raw exact vs. normalized exact breakdown (before dropping conflicts):**
- Exact raw `message_text` duplicates: **1,959** (1,807 legit, 152 suspicious)
- Extra duplicates found only after lowercase + whitespace normalization: **49**
- Total normalized duplicates: **2,008**

### Exact Conflicting-Label Groups Dropped in Phase 1
None found.

## 2. Exact `description` Duplicate Audit (Inside 15,872 Rows)

Checking rows that share the **exact same normalized `description`** (≥ 20 words) catches copy-pasted job bodies with swapped titles or blanked sections:

- Multi-member exact-description groups: **795**
- Rows inside those groups: **2,202** (169 suspicious)
- Legitimate-only groups: **725**
- Suspicious-only groups: **69**
- **Mixed-label (conflicting) exact-description groups: 1**

## 3. Near-Duplicate Audit (5-Word Shingle Jaccard Similarity)

**Exact Tokenization & Similarity Calculation (audit-only; `message_text` is never modified):**
1. **HTML decoding:** `html.unescape(text)` converts entities such as `&amp;` → `&` so formatting variants still match.
2. **Lowercasing & tokenization:** `re.findall(r"[a-z0-9]+", unescaped.lower())` extracts lowercase alphanumeric tokens (punctuation and whitespace dropped).
3. **5-word shingling:** Each token list is converted to a unique set of consecutive 5-token tuples (shingles). Messages shorter than 5 tokens become a single tuple.
4. **Candidate lookup:** An inverted index skips 134 ultra-common boilerplate shingles (`df > 400`) *only* during candidate retrieval, requiring `>= 4` shared non-boilerplate shingles (with a fallback for very short texts `< 4` shingles).
5. **Exact similarity score:** Every candidate pair is verified against the **full unpruned shingle sets** using exact Jaccard similarity: `|A ∩ B| / |A ∪ B|`, where `1.0` means identical shingle sets and `0.0` means zero overlap.
6. **Transitive grouping:** Pairs meeting `Jaccard >= 0.60` OR sharing an exact normalized `description` (`>= 20` tokens) are merged into connected components (`dup_group_id`) via Union-Find. Because grouping is transitive, two indirectly linked members inside a large group can have a direct pair similarity below `0.60`.

> **Important interpretation:** `0.60` is a **conservative audit threshold for leakage prevention, NOT proof of duplication or fraud.** It flags textually overlapping postings so they cannot silently split across train and test sets.

- Unique 5-word shingles across 15,872 rows: **2,915,718**
- Ultra-common boilerplate shingles skipped *during candidate lookup only* (`df > 400`): **134**
- Candidate pairs verified on full unpruned shingle sets: **431,635**
- Verified pairs with 5-word Jaccard ≥ `0.50`: **46,497**
- Top skipped boilerplate shingles (common legal/HR phrasing): `we are looking for a` (998), `you will be responsible for` (700), `but are not limited to` (614), `include but are not limited` (610), `is an equal opportunity employer` (593)

### Threshold Sensitivity Table (Jaccard-Only)

| Threshold | Pairs | Groups (size≥2) | Rows in Groups | % of All | Susp. in Groups | % of Susp. (713) | Susp.-Only Groups | Legit-Only Groups | Mixed-Label Groups | Largest Group |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0.50` | 46,497 | 1,794 | 7,000 | 44.10% | 333 | 46.70% | 109 | 1,679 | 6 | 248 |
| `0.60` | 30,055 | 1,676 | 5,880 | 37.05% | 277 | 38.85% | 92 | 1,578 | 6 | 216 |
| `0.70` | 21,614 | 1,479 | 4,978 | 31.36% | 234 | 32.82% | 82 | 1,393 | 4 | 143 |
| `0.80` | 16,103 | 1,252 | 4,084 | 25.73% | 179 | 25.11% | 66 | 1,184 | 2 | 131 |
| `0.90` | 9,355 | 963 | 3,075 | 19.37% | 144 | 20.20% | 54 | 909 | 0 | 98 |

**Why `0.60` (+ exact-description matches) was chosen for `dup_group_id`:** Lowering to `0.50` adds broader template/boilerplate overlap, whereas stricter `0.80`–`0.90` leaves lightly edited template variants split across separate groups. `0.60` balances catching real template clones without chaining unrelated company postings together.

## 4. Final Leakage-Safe Duplicate Groups (`Jaccard >= 0.60` OR Exact `description`)

| Metric | Value |
| :--- | ---: |
| Total rows preserved (zero deletions) | **15,872** |
| Total unique `dup_group_id` values | **11,569** |
| Singleton groups (`size = 1`) | 9,850 |
| Multi-member groups (`size >= 2`) | **1,719** |
| Rows inside multi-member groups | **6,022** (37.94% of dataset) |
| Suspicious rows inside multi-member groups | **303 / 713 (42.50%)** |
| Legitimate rows inside multi-member groups | 5,719 / 15,159 (37.73%) |
| Suspicious-only multi-member groups | **103** |
| Legitimate-only multi-member groups | 1,610 |
| **Mixed-label (conflicting) groups** | **6** |
| Largest single group size | 216 |
| Match reason breakdown | `{'jaccard_5w': 1102, 'jaccard_and_exact_desc': 567, 'exact_desc_only': 50}` |

## 5. Conflicting-Label Near-Duplicate Groups (`0` AND `1` in Same Group)

Found **6** mixed-label group(s) (**27 rows total**). These are critical because either (a) a scammer cloned a real company's posting, or (b) EMSCAD contains an inconsistent label.

> **Approved Decision:** All 6 groups stay **grouped together** via `dup_group_id` during future train/test splitting to prevent leakage. No rows have been deleted or relabeled; all 6 are flagged below for **manual review before Phase 5**.

### Manual Review Queue (Before Phase 5)

| Group ID | Status | Legit `job_id`s (`label=0`) | Suspicious `job_id`s (`label=1`) |
| :--- | :--- | :--- | :--- |
| `GRP_0079` | `PENDING_MANUAL_REVIEW` | `2741, 2841, 2853, 2865, 5130, 5177, 5179` | `3147, 5451` |
| `GRP_0146` | `PENDING_MANUAL_REVIEW` | `1659, 1747, 1824` | `1923, 2978, 17651` |
| `GRP_0164` | `PENDING_MANUAL_REVIEW` | `9318, 10274, 11890, 12937, 15237` | `9139` |
| `GRP_1036` | `PENDING_MANUAL_REVIEW` | `4084` | `17745` |
| `GRP_1208` | `PENDING_MANUAL_REVIEW` | `6523` | `17741` |
| `GRP_1306` | `PENDING_MANUAL_REVIEW` | `9029` | `8058` |

| Group ID | Size | Legit (`0`) | Susp. (`1`) | Reason | Min–Max Jaccard | Sample Titles |
| :--- | ---: | ---: | ---: | :--- | :---: | :--- |
| `GRP_0079` | 9 | 7 | 2 | `jaccard_and_exact_desc` | 0.60–0.98 | Demonstrator | Retail Associate | Bilingual Retail Demonstrator | Retail Demonstrator |
| `GRP_0146` | 6 | 3 | 3 | `jaccard_and_exact_desc` | 0.60–1.00 | Data Entry | Data entry | Administrative Assistant/Customer Service |
| `GRP_0164` | 6 | 5 | 1 | `jaccard_and_exact_desc` | 0.63–0.98 | Front-End/JavaScript Engineer | Rails Developer | Java Software Engineer | Developer (Front-end team) | Java developer | Developer |
| `GRP_1036` | 2 | 1 | 1 | `jaccard_5w` | 0.87–0.87 | Accounting Assistant | Required Assistant Accountant |
| `GRP_1208` | 2 | 1 | 1 | `jaccard_5w` | 0.65–0.65 | Brand & Logo Design Contest!!! | Brand & Logo Design Contest |
| `GRP_1306` | 2 | 1 | 1 | `jaccard_5w` | 0.62–0.62 | Marketing/sales Coordinator | Appointment coordinator |

### Representative Mixed-Label Examples

- **Pair `job_id=2741` (label=0) vs. `job_id=3147` (label=1)** — 5-word Jaccard: `0.600` | word SequenceMatcher: `0.784` | CONFLICTING LABELS
  - Titles: *Demonstrator* **vs.** *Bilingual Retail Demonstrator*
  - Text A: "Demonstrator As one of the world’s leading staffing companies, our primary objective is clear-cut: To perfectly align the best people with appropriate positions f..."
  - Text B: "Bilingual Retail Demonstrator Dyson demonstrators work part-time as members of the Field Sales team to engage consumers in an energetic and confident manner and p..."
- **Pair `job_id=1659` (label=0) vs. `job_id=1923` (label=1)** — 5-word Jaccard: `exact description match` | word SequenceMatcher: `0.786` | CONFLICTING LABELS
  - Titles: *Data Entry* **vs.** *Data entry*
  - Text A: "Data Entry Prepares source data for computer entry by compiling and sorting information; establishing entry priorities. •Processes customer and account source doc..."
  - Text B: "Data entry Data Entry ClerkData Entry Clerk Job Purpose: Maintains database by entering new and updated customer and account information.Data Entry Clerk Job Duti..."
- **Pair `job_id=9318` (label=0) vs. `job_id=9139` (label=1)** — 5-word Jaccard: `0.764` | word SequenceMatcher: `0.891` | CONFLICTING LABELS
  - Titles: *Rails Developer* **vs.** *Front-End/JavaScript Engineer*
  - Text A: "Rails Developer Workable is a venture-backed startup making cloud-based recruitment software for fast-growing companies around the world. We're looking for people..."
  - Text B: "Front-End/JavaScript Engineer Workable is a product-driven software company. With thousands of enterprise users and millions in venture funding, we're building th..."
- **Pair `job_id=4084` (label=0) vs. `job_id=17745` (label=1)** — 5-word Jaccard: `0.868` | word SequenceMatcher: `0.748` | CONFLICTING LABELS
  - Titles: *Accounting Assistant* **vs.** *Required Assistant Accountant*
  - Text A: "Accounting Assistant We know your career is among the most important things in your life. Our company is currently seeking a Assistant Accountant.The role will in..."
  - Text B: "Required Assistant Accountant We know your career is among the most important things in your life. Our company is currently seeking a Assistant Accountant.The rol..."
- **Pair `job_id=6523` (label=0) vs. `job_id=17741` (label=1)** — 5-word Jaccard: `0.650` | word SequenceMatcher: `0.862` | CONFLICTING LABELS
  - Titles: *Brand & Logo Design Contest!!!* **vs.** *Brand & Logo Design Contest*
  - Text A: "Brand & Logo Design Contest!!! Insight Riot! is a Digital Marketing Company that helps businesses understand and execute Lead Generation strategies through Awaren..."
  - Text B: "Brand & Logo Design Contest Calling all hungry, young & fresh designers!!!! We want you for a brand & logo design contest. Local startup business is looking for i..."

## 6. Lightly Edited Suspicious Template Clusters (Top 15)

| Group ID | Size | Reason | Min–Max Jaccard | Sample `job_id`s | Sample Titles |
| :--- | ---: | :--- | :---: | :--- | :--- |
| `GRP_0022` | 20 | `jaccard_and_exact_desc` | 0.92–0.99 | `7655;7657;7658;7659;7660;7661;7662;7663;7664;7666` | Admin Clerk Remote Position | Remote Admin Clerk | Entry Level Online Data Entry/Typist | Admin Clerical Data Processor | Entry Level Office Receptionist | Full/PartTime Data En... |
| `GRP_0025` | 18 | `jaccard_5w` | 0.60–0.77 | `8394;10738;11711;14002;17330;17341;17400;17564;17579;17585` | Weekly CASH Jobs, Hiring Part Time Workers. | CASH In Hand Job (Part-Time Staff Needed) | Part Time Staff Needed, Weekend Cash Job. | Urgent Jobs (Part Time Workers Needed) | We... |
| `GRP_0082` | 9 | `jaccard_5w` | 0.61–0.86 | `7478;7481;8586;8588;8592;8594;17551;17733;17737` | Medical Surgical RN | Operating Room RN | ER Trauma RN | PACU RN | Med Surg RN | ICU RN | Tele RN | NICU RN |
| `GRP_0142` | 6 | `jaccard_and_exact_desc` | 0.65–0.99 | `860;3368;5445;6636;7203;9060` | Executive/Head Chef | Executive Chef |
| `GRP_0156` | 6 | `jaccard_and_exact_desc` | 0.96–0.98 | `3882;4738;5721;6550;17652;17811` | Earn a nice part time PAY! | We need 25 Agents growing company-See below | Part Time Opportunity for Professionals | Looking for go getters that want to receiv... | Part time Ag... |
| `GRP_0194` | 5 | `jaccard_and_exact_desc` | 0.89–0.98 | `1844;4053;4566;17606;17765` | Customer Service Representative | Administrative Assitstant | Customer Service Rep | Data Entry Clerk / Administrative Assistant | Admin Clerk,Office Assistant,Customer |
| `GRP_0201` | 5 | `jaccard_and_exact_desc` | 0.83–0.96 | `2434;5505;9834;10397;14180` | Director of Technical Operations | Director of Software Engineering |
| `GRP_0212` | 5 | `jaccard_and_exact_desc` | 0.86–0.98 | `3609;3615;3619;17597;17812` | Account Sales Managers $80-$130,000/yr | Agency Sales Managers $150-$175,000/yr | Account Manager $80-$130,000/yr |
| `GRP_0246` | 4 | `jaccard_and_exact_desc` | 0.64–0.98 | `99;216;9264;9879` | IC&E Technician | IC&E Technician Mt Poso |
| `GRP_0249` | 4 | `jaccard_and_exact_desc` | 0.71–1.00 | `174;817;11508;17558` | Technician Instrument & Controls |
| `GRP_0260` | 4 | `jaccard_and_exact_desc` | 0.60–0.60 | `815;3934;3948;11390` | Project Manager: Engineer | Project Manager: Mechanical |
| `GRP_0284` | 4 | `jaccard_and_exact_desc` | 0.63–0.87 | `1961;9089;9116;11549` | Mobile Developer-Back End |
| `GRP_0317` | 4 | `jaccard_5w` | 0.67–0.76 | `5567;5698;5699;14097` | Administrative Assistant | Construction Engineer | Contract Engineer | Document Controller |
| `GRP_0321` | 4 | `jaccard_and_exact_desc` | 0.96–0.97 | `6334;11629;11673;12434` | Sales Professional- Mid Market | Sales Professional- SMB (Full-Time) | Sales Professional- SMB Division | Sales Professional- SMB |
| `GRP_0334` | 4 | `jaccard_5w` | 0.60–0.70 | `9972;10565;11543;11573` | Director of Engineering HMA Security Products | Director of Engineering \| HMA Security Pr... | Director of Engineering |

### Representative Suspicious Template Pairs

- **Pair `job_id=7655` (label=1) vs. `job_id=7657` (label=1)** — 5-word Jaccard: `0.945` | word SequenceMatcher: `0.988` | suspicious template cluster (size=20)
  - Titles: *Admin Clerk Remote Position* **vs.** *Remote Admin Clerk*
  - Text A: "Admin Clerk Remote Position We are seeking individuals to be connected with companies who are hiring employees directly to work from their homes. You will find bo..."
  - Text B: "Remote Admin Clerk We are seeking individuals to be connected with companies who are hiring employees directly to work from their homes. You will find both full-t..."
- **Pair `job_id=8394` (label=1) vs. `job_id=10738` (label=1)** — 5-word Jaccard: `0.632` | word SequenceMatcher: `0.795` | suspicious template cluster (size=18)
  - Titles: *Weekly CASH Jobs, Hiring Part Time Workers.* **vs.** *CASH In Hand Job (Part-Time Staff Needed)*
  - Text A: "Weekly CASH Jobs, Hiring Part Time Workers. Weekly CASH Jobs, Hiring Part Time Workers.You can do it all from home, in your free time, at your own place.Spend 30..."
  - Text B: "CASH In Hand Job (Part-Time Staff Needed) CASH In Hand Job (Part-Time Staff Needed)You can do it all from home, in your free time, at your own place.Spend 30 minu..."
- **Pair `job_id=7478` (label=1) vs. `job_id=7481` (label=1)** — 5-word Jaccard: `0.616` | word SequenceMatcher: `0.902` | suspicious template cluster (size=9)
  - Titles: *Medical Surgical RN* **vs.** *Operating Room RN*
  - Text A: "Medical Surgical RN Find more jobs at #URL_4708e598004bb0a85bf09f9eecc0a8f1fdc0f496e68deb05ee2432ff63e13767#Apply with below link#URL_6f8cb24d580e88d19d1863709df5..."
  - Text B: "Operating Room RN Find more jobs at #URL_1efb08d6a6da1c56afb2d0c686e1ed0dc14d0fbcb22482369e8a69999aa0d278#Apply using below link#URL_bddd35b9fb09bf1a2a3ad4c66649f..."
- **Pair `job_id=860` (label=1) vs. `job_id=5445` (label=1)** — 5-word Jaccard: `0.649` | word SequenceMatcher: `0.942` | suspicious template cluster (size=6)
  - Titles: *Executive/Head Chef* **vs.** *Executive Chef*
  - Text A: "Executive/Head Chef Le Meridien is situated in the heart of kuala lumpur's tourist centre. We provide and exciting and entertaining experience for people who are..."
  - Text B: "Executive Chef Le Meridien is situated in the heart of kuala lumpur's tourist centre. We provide and exciting and entertaining experience for people who are looki..."
- **Pair `job_id=3882` (label=1) vs. `job_id=4738` (label=1)** — 5-word Jaccard: `0.974` | word SequenceMatcher: `0.987` | suspicious template cluster (size=6)
  - Titles: *Earn a nice part time PAY!* **vs.** *We need 25 Agents growing company-See below*
  - Text A: "Earn a nice part time PAY! We have the demand. We are looking for people that are quick learners, and are very efficient, to handle the demand. We have the best m..."
  - Text B: "We need 25 Agents growing company-See below We have the demand. We are looking for people that are quick learners, and are very efficient, to handle the demand. W..."

## 7. Why Near-Duplicates Were NOT Deleted (Legitimate-Only Examples)

| Group ID | Size | Reason | Min–Max Jaccard | Sample Titles |
| :--- | ---: | :--- | :---: | :--- |
| `GRP_0001` | 216 | `jaccard_and_exact_desc` | 0.60–0.99 | WF17 9LU Customer Service Apprenticeship u... | Gatwick Customer Service Apprenticeship 16... | Birmingham Business Admin Apprenticeship U... | DN4 Apprentice Admin Assistant Un... |
| `GRP_0002` | 153 | `jaccard_and_exact_desc` | 0.60–1.00 | Customer Service Associate - Part Time | Customer Service Associate | Service Delivery Associate - On Call | Customer Service Associate - On Call | Customer Service Associate (P... |
| `GRP_0003` | 54 | `jaccard_and_exact_desc` | 0.60–0.99 | Edinburgh Fragrance and Beauty Promotional... | Milton Keynes Fragrance and Beauty Promoti... | Newcastle Fragrance and Beauty Promotional... | Reading Fragrance/Beauty Promotio... |
| `GRP_0004` | 50 | `jaccard_and_exact_desc` | 0.93–0.99 | International Broadcaster, Sango Language | International Broadcaster, Somali Language | International Broadcaster, Bangla Language | International Broadcaster, Hausa Language |... |
| `GRP_0005` | 34 | `jaccard_and_exact_desc` | 0.60–1.00 | Middle School Spanish Teacher | High School Mathematics Teacher | Music Teacher | Secondary Science Teacher | Secondary Earth Science Teacher | Social Worker | Secondary Biology... |
| `GRP_0006` | 33 | `jaccard_and_exact_desc` | 0.60–0.99 | Outside Sales Professional-St. Cloud | Outside Sales Professional-Oronoco | Outside Sales Professional | Outside Sales Professional-Macomb | Outside Sales Professional-Windsor |... |
| `GRP_0007` | 33 | `jaccard_and_exact_desc` | 0.93–0.99 | Driver - Medium Duty (Phoenix) | Driver - Light Duty (LA/OC) | Driver - Heavy Duty (Anaheim) | Driver - Medium Duty (Anaheim) | Driver - Light Duty (Anaheim) | Driver - Medium D... |
| `GRP_0008` | 32 | `jaccard_and_exact_desc` | 0.60–0.99 | Title Closer/Agent | Title Closer / Settlement Agent | Real Estate Title Closer | Escrow Officer / Title Closer | Title/Escrow Closer | Title Closer | Escrow Officer / Sales Rep... |

**Technical justification:**
1. Real employers legitimately reuse job templates when hiring for the same role in multiple cities or teams.
2. Scam campaigns also reuse slightly tweaked templates — deleting them hides natural template variation.
3. **The real ML bug is train/test leakage, not the existence of similar rows.** If one copy of a template sits in `train` and a near-identical copy sits in `test`, the model looks artificially brilliant by memorizing templates.
4. Therefore, we **keep all 15,872 rows** and attach `dup_group_id` in `data/processed/recruitment_messages_grouped.csv`. In **Phase 5**, we will split using **group-aware stratified splitting** (`StratifiedGroupKFold` / grouped holdout) so every posting from the same `dup_group_id` stays strictly on the same side of the train/test boundary!

## 8. Phase 3 Output Artifacts

- `data/processed/recruitment_messages_grouped.csv` — All **15,872** rows preserved + `dup_group_id`, `dup_group_size`, `is_near_dup_group`, `group_legit_count`, `group_suspicious_count`, `group_has_label_conflict`, `group_match_reason`, `max_jaccard_in_group` (ignored by Git).
- `reports/duplicate_groups_summary.csv` — Compact metadata table of multi-member clusters (tracked in Git; no full posting text).
- `reports/duplicate_audit_report.md` — This full audit report.
- `reports/figures/07_near_duplicate_audit.png` — Threshold sensitivity & cluster composition chart.

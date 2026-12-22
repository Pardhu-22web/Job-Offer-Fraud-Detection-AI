# Phase 4: NLP Text Normalization & TF-IDF Feature Engineering Report

> **Anti-leakage & scope status:** No classification models were trained or evaluated, and **no fitted vectorizer was saved to `models/`**. Exploratory TF-IDF stats below were fitted strictly on an **80% group-aware train-only slice** (`GroupShuffleSplit` on `dup_group_id`), never on the full dataset.
>
> **Preservation status:** Raw CSV, `recruitment_messages.csv`, `recruitment_messages_grouped.csv`, original `message_text`, all `15,872` rows, all `11,569` `dup_group_id`s, and all **6 mixed-label groups (`27` rows)** remain intact.

## 1. Normalization Mode Comparison (Descriptive Only, `n = 15,872`)

> **Metric definition:** `URLs / Emails / Phones Present` counts **both** raw contacts (including EMSCAD `#URL_` / `#EMAIL_` / `#PHONE_` placeholders in `minimal` mode) **and** canonical tokens (`__url__`, `__email__`, `__phone__` in `balanced` mode) so representation changes are not misread as lost signals. Canonical-token coverage (`__url__`/`__email__`/`__phone__`) is shown separately below.

| Mode | Unique Tokens | Avg Tokens | Median Tokens | Zero-Token Rows | `&amp;`/`amp` Rows | `#URL_`/`#EMAIL_` Hash Leaks | URLs Present | Emails Present | Phones Present | Currency % | Numbers % | `%` Sign % | `!!`/`??` % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`minimal`** | 225,219 | 391.2 | 365 | 0 | 2 (0.0%) | 5,352 | 29.1% | 7.3% | 3.6% | 15.0% | 91.6% | 11.2% | 2.0% |
| **`balanced`** | 103,647 | 405.9 | 379 | 0 | 2 (0.0%) | 0 | 29.1% | 7.3% | 3.6% | 15.0% | 88.9% | 11.2% | 2.0% |
| **`aggressive`** | 94,337 | 390.8 | 365 | 0 | 2 (0.0%) | 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### Canonical Token Coverage (`__url__`, `__email__`, `__phone__` Only)

| Mode | `__url__` % | `__email__` % | `__phone__` % |
| :--- | ---: | ---: | ---: |
| **`minimal`** | 0.0% | 0.0% | 0.0% |
| **`balanced`** | 29.1% | 7.3% | 3.5% |
| **`aggressive`** | 0.0% | 0.0% | 0.0% |

**Key takeaways in simple language:**
- **`minimal`** preserves raw contacts and decodes HTML entities, **but** leaves thousands of random 64-character `#URL_<hash>#` tokens in the raw vocabulary (canonical coverage is `0.0%`), which will not match live user URLs later.
- **`balanced` (selected default)** keeps equivalent contact presence while unifying raw hashes and real URLs/emails/phones into 3 canonical tokens (`__url__`, `__email__`, `__phone__`), eliminating hash bloat (`225k -> 104k`), removing HTML `&amp;`/`&nbsp;` artifacts, fixing `\xa0` and zero-width spaces, **and keeping** numbers, currency symbols (`$`, `£`, `€`, `₹`, `¥`), `%`, and repeated urgency punctuation (`!!`, `??`).
- **`aggressive`** throws away URLs, emails, phones, currency symbols, numbers, `%`, and `!!`/`??` (`0.0%` across all) — useful as a comparison baseline, NOT blindly better because scams frequently involve money amounts, contact links, and urgency cues.

> **Important design note on suspicious links/domains:** EMSCAD already replaced ~97% of URLs with opaque hashes (`#URL_<hex>#`), so its domains are gone. Therefore, we normalize all URLs to `__url__` during Phase 4 text modeling to avoid train/inference mismatch. Real-world domain, shortened-URL, and free-email checks belong in **Phase 7/11** reading the untouched original `message_text`.

## 2. Sample Before / After Transformations

### Example: HTML entities (`&amp;`) + NBSP (`job_id=2`, `label=0`, `dup_group_id=GRP_0606`)
- **Original `message_text`:** Customer Service - Cloud Video Production 90 Seconds, the worlds Cloud Video Production Service.90 Seconds is the worlds Cloud Video Production Service enabling brands and agencies to get high qual...
- **`minimal`:** customer service - cloud video production 90 seconds, the worlds cloud video production service.90 seconds is the worlds cloud video production service enabling brands and agencies to get...
- **`balanced`:** customer service cloud video production 90 seconds the worlds cloud video production service 90 seconds is the worlds cloud video production service enabling brands and agencies to get hi...
- **`aggressive`:** customer service cloud video production seconds the worlds cloud video production service seconds is the worlds cloud video production service enabling brands and agencies to get high qua...

### Example: EMSCAD `#URL_` + `#EMAIL_` + `#PHONE_` (`job_id=174`, `label=1`, `dup_group_id=GRP_0249`)
- **Original `message_text`:** Technician Instrument & Controls Edison International and Refined Resources have partnered up in an effort to streamline the hiring process and provide a more efficient and effective recruitng mode...
- **`minimal`:** technician instrument & controls edison international and refined resources have partnered up in an effort to streamline the hiring process and provide a more efficient and effective recr...
- **`balanced`:** technician instrument controls edison international and refined resources have partnered up in an effort to streamline the hiring process and provide a more efficient and effective recrui...
- **`aggressive`:** technician instrument controls edison international and refined resources have partnered up in an effort to streamline the hiring process and provide more efficient and effective recruitn...

### Example: Currency symbols (`$` / `£` / `€`) + numbers (`job_id=79`, `label=0`, `dup_group_id=SGL_00038`)
- **Original `message_text`:** 200K + MANAGEMENT POSITION FOR EXPERIENCED MERCHANT CASH ADVANCE REPS Our name is not in this ad to prevent us from showing up in Google indexing under our company name, which would then let our ex...
- **`minimal`:** 200k + management position for experienced merchant cash advance reps our name is not in this ad to prevent us from showing up in google indexing under our company name, which would then...
- **`balanced`:** 200k management position for experienced merchant cash advance reps our name is not in this ad to prevent us from showing up in google indexing under our company name which would then let...
- **`aggressive`:** management position for experienced merchant cash advance reps our name is not in this ad to prevent us from showing up in google indexing under our company name which would then let our...

### Example: Urgency punctuation (`!!`) + suspicious template (`job_id=2015`, `label=1`, `dup_group_id=SGL_01145`)
- **Original `message_text`:** Assistant Account position!!! An exciting opportunity exists to fill a part-time position as an Assistant Accountant for an immediate start in Sydney region.In this role you will be a key member of...
- **`minimal`:** assistant account position!!! an exciting opportunity exists to fill a part-time position as an assistant accountant for an immediate start in sydney region.in this role you will be a key...
- **`balanced`:** assistant account position !! an exciting opportunity exists to fill a part time position as an assistant accountant for an immediate start in sydney region in this role you will be a key...
- **`aggressive`:** assistant account position an exciting opportunity exists to fill part time position as an assistant accountant for an immediate start in sydney region in this role you will be key member...

## 3. Exploratory TF-IDF Matrix Characteristics (NOT Model Evaluation Metrics)

> **Important:** These numbers describe **feature matrix size, sparsity, and memory only**. No classifier was trained, and **no precision, recall, F1, ROC-AUC, or PR-AUC evaluation has been run yet** (those belong to Phases 5–6).

- Exploratory train slice: **12,469 rows** across **9,255 groups** (`565` suspicious)
- Untouched holdout slice: **3,403 rows** across **2,314 groups** (`148` suspicious) — **group overlap verified: `0`**
- *Discarded after printing stats; Phase 5 will fit fresh pipelines strictly inside official train/CV folds.*

| Vectorizer Configuration | Rows | Features | Non-Zero Entries | Avg Active / Doc | Sparsity | CSR Size (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word TF-IDF (1,1), min_df=3 | 12,469 | 28,012 | 2,609,896 | 209.3 | 99.253% | 19.96 |
| Word TF-IDF (1,2), min_df=3, max_feat=50k | 12,469 | 50,000 | 5,388,369 | 432.1 | 99.136% | 41.16 |
| Char_wb TF-IDF (3,5), min_df=5, max_feat=50k | 12,469 | 50,000 | 30,300,267 | 2430.0 | 95.140% | 231.22 |
| Combined FeatureUnion (word + char_wb) | 12,469 | 100,000 | 35,688,636 | 2862.2 | 97.138% | 272.33 |

### Preserved Key Tokens in Exploratory Word TF-IDF Vocabulary

| Token / Bigram | Train Docs Containing Token | IDF Weight |
| :--- | ---: | ---: |
| `__url__` | 3,681 | 2.220 |
| `__email__` | 856 | 3.678 |
| `__phone__` | 430 | 4.365 |
| `$` | 1,520 | 3.104 |
| `£` | 369 | 4.518 |
| `€` | 34 | 6.876 |
| `%` | 1,445 | 3.155 |
| `!!` | 257 | 4.878 |
| `??` | 27 | 7.099 |
| `data entry` | 238 | 4.955 |
| `signing bonus` | 41 | 6.693 |
| `work home` | 0 | not in vocab |
| `earn` | 270 | 4.829 |
| `no experience` | 99 | 5.826 |

## 4. Feature Settings & Trade-Offs

| Setting | Chosen Default | Why & Trade-Off |
| :--- | :--- | :--- |
| `token_pattern` (word) | Custom Unicode + `__url__`/`__email__`/`__phone__` + `[$£€₹¥%]` + `!!`/`??` | Scikit-learn's default `\b\w\w+\b` silently drops single-char tokens (`$`, `₹`, `%`, `5`) and strips urgency punctuation. Custom pattern keeps them at negligible vocab cost. |
| `ngram_range` (word) | `(1, 2)` | Unigrams + bigrams capture phrases (`data entry`, `signing bonus`, `no experience`) without the huge sparse explosion of trigrams. |
| `stop_words` (word) | `None` | Removing stop words drops negations (`no`, `not`, `without`) and direct address (`your`, `you`) that distinguish phrasing like `no experience` or `your bank`. Trade-off: slightly larger vocab. |
| `min_df` / `max_df` (word) | `3` / `0.90` | Drops one-off typos (`<3` docs) and ubiquitous filler (`>90%` docs), reducing overfitting and memory. |
| `char_wb` (`analyzer`) | `(3, 5)`, `min_df=5`, `max_features=50k` | Captures typos (`assitstant`), stems (`recruit*`), and punctuation inside word boundaries without noisy cross-word fragments. Trade-off: adds ~50k sparse columns and higher memory. |
| `sublinear_tf` | `True` | Applies `1 + log(tf)` so repeating a word 20x does not overpower a posting that mentions it twice. |
| `max_features` | `50,000` per block | Caps memory & keeps linear training fast and reproducible. Trade-off: drops the rarest tail n-grams. |

## 5. Output Artifacts

- `src/features/text_normalizer.py` — Stateless `normalize_text()` + sklearn `TextNormalizer` transformer.
- `src/features/tfidf_features.py` — Unfitted word, char_wb, and combined `FeatureUnion` TF-IDF builders.
- `src/features/run_phase4_audit.py` — Reproducible comparison & exploratory feature audit script.
- `tests/test_text_normalizer.py` — Unit tests for edge cases, entities, URLs, Unicode, and unfitted TF-IDF.
- `data/processed/recruitment_messages_normalized.csv` — All 15,872 rows, all 14 Phase 3 columns intact + `normalized_text` (ignored by Git).
- `reports/figures/08_phase4_preprocessing_comparison.png` — Visual comparison of preprocessing modes.

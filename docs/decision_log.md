# IA-US-01 Intelligence Audience Segmentation – Decision Log
Owner: Aaryaman Sandhir | Supervisors: Kabeer & Bhanu | Started: 21 Oct 2026

Each entry records the question, the options considered, pros and cons, my choice, why I made it, and the evidence.

---

## D1 – Where does the PostgreSQL database run?
**Date:** 21 Oct 2026  **Status:** Decided (revised the same day)

**Options considered**
| Option | Pros | Cons |
|---|---|---|
| A. Native install on Windows | Free, offline, fast, simplest | Tied to one laptop; resetting means dropping and recreating the schema; no official Redis for Windows |
| B. Docker (Docker Desktop + WSL2) | Postgres version fixed in a file; one-command reset; isolated from Windows; Redis runs easily | More setup on Windows (WSL2, virtualisation); another tool to learn; uses more RAM on my 8 GB laptop; Docker Desktop licence needs checking for larger companies |
| C. Free cloud (e.g. Neon, Supabase) | No install; reachable anywhere; easy to demo | Needs internet; free-tier storage limits; may pause when idle; may need approval to put work data outside |
| SQLite (also considered) | Single file, zero setup | Story requires PostgreSQL; no schemas like `app_data`; loose typing; weak at concurrent writes from the batch job and the API |

**First choice:** B – Docker, because I wanted the setup to be easy to reproduce.

**Revised choice:** A – native PostgreSQL install on Windows.

**Why I changed my mind:** After talking with my senior, I realised Docker isn't what makes this project reproducible. The table script and the data generator are. With synthetic data, what matters is that the data behaves the same, with the same personas and patterns, so the segments come out the same. Exact rows don't matter, and a fixed seed reproduces them anyway. Docker's real benefits, like a pinned Postgres version, a clean reset and isolation, matter little for a solo project, and they cost setup time and RAM on my 8 GB laptop.

**Tools:** pgAdmin (installed with PostgreSQL) to browse the database. DBeaver is an alternative viewer, not an alternative database.

**What makes the project reproducible:**
1. a schema SQL script for the tables
2. a data generator with a fixed random seed **and** a fixed reference date (not "today")
3. pinned library versions in `requirements.txt`

**Open items**
- Redis caching is postponed. I'll build the API without a cache first, measure response time against the 200 ms target, and only add Redis if it's needed (most likely running inside WSL2). The API will treat the cache as optional and fall back to the database.
- Scale: the plan mentions millions of customers. That's limited by my laptop's RAM and the clustering approach, not by Docker versus local, so I'll revisit it in the research phase.

---

## D2 – Do I follow the story's three-table design?
**Date:** 23 Oct 2026  **Status:** Decided

**Options considered**
| Option | Pros | Cons |
|---|---|---|
| A. Follow the story as written (`app_data`: customer_features, segment_predictions, model_versions) | Matches AC and Definition of Done; predictions keep a feature snapshot for audit | More columns and SQL upfront |
| B. Don't copy features into predictions; join back to customer_features | Smaller tables; one place to update a feature | Loses "what did the model see?"; drifts from the story's result columns |
| C. Start with a tiny schema and grow later | Faster first demo | Rewrites mid-project; weak for Friday checkpoints against the story |

**My choice:** A – follow the story as written.

**Why:** This isn't really a free design choice. The user story *is* the brief: three tables and the features I must generate data for. Doing B or C would mean not delivering IA-US-01 as written. I still listed B and C so I can say I considered them and rejected them for failing AC / losing the audit snapshot — not because I was tempted to skip the story.

**Next (still under table design):** constraints and keys inside these three tables (PKs, FKs, NOT NULL, uniqueness per batch).

---

## D4 – Which features go into clustering?
**Date:** 4 Nov 2026  **Status:** Decided

**Options considered**
| Option | Pros | Cons |
|---|---|---|
| A. All numeric columns including categoricals encoded + model scores | Uses everything; nothing left on the table | Categoricals need encoding; churn / predicted CLV / segment label leak future or answer-key signal; noise and double-counting |
| B. Numeric behaviour + engagement scores only; hold out label and model scores; skip categoricals for v1 | Segments explained by observed behaviour; simple for K-Means; matches marketing RFM-style thinking; leave-one-out not needed | Misses income/channel/device until a later pass; some money/frequency columns overlap in meaning |
| C. RFM only (recency, frequency, monetary) | Tiny, classic, easy to name | Ignores engagement/loyalty the story data already has; weaker personas |

**My choice:** B.

**What I put in X (v1):** age, purchase_frequency, browse_depth, email_engagement_rate, price_sensitivity, promotion_response_rate, basket_size_avg, brand_loyalty_score, premium_preference_score, referral_count, engagement_score, days_since_purchase, total_purchases, total_spend, total_sessions, total_time_spent_minutes, cart_abandonment_rate, review_participation_rate, customer_lifetime_value.

**What I keep out of X:** subject_id, create_user, update_user, create_timestamp, update_timestamp; registration_timestamp, last_purchase_timestamp (recency already in days_since_purchase); all categoricals (income_level, location, primary_interests, device_preference, preferred_channel); customer_segment (held for agreement check only); churn_probability and predicted_clv_12m (held for after-the-fact checks, not training).

**Why:** IDs and audit fields aren't behaviour. Categoricals need encoding I'm skipping for v1. customer_segment is the synthetic answer key — using it would cheat. churn and predicted CLV are model-ish scores; I want segments from observed behaviour first, then I can ask whether VIPs look lower-churn. Overlapping money/frequency fields aren't literal duplicates; they can overweight "value," but for v1 I'd rather keep them and prune later from the cluster-average table if a column is flat across segments.

**Next:** scale features, then choose k (elbow + sanity checks).

---

## D5 – Algorithm and number of clusters (k)
**Date:** 4 Nov 2026  **Status:** Decided

**Options considered**
| Option | Pros | Cons |
|---|---|---|
| A. K-Means with k from elbow + validation metrics | Inductive (.predict); everyone labeled; story-friendly; simple to explain | Assumes compact blobs; need to choose k |
| B. GMM | Soft membership; handles stretched blobs better | Slightly harder to explain; still need k |
| C. BIRCH | Scales; inductive | Less common in marketing write-ups; still need k |
| D. DBSCAN | Finds weird shapes; no k | Not inductive; noise labels; awkward for “every customer gets a segment” |

**Shortlist to try:** A primary; B and C as comparison later. D out for the live pipeline.

**Choosing k:** Elbow on inertia for k=2..12, then silhouette (higher better), Davies–Bouldin (lower better), Calinski–Harabasz (higher better). k=6 had the best silhouette (0.37), strong CH, and a clear elbow region; k=7+ got worse on silhouette/DB while inertia gains flattened.

**My choice:** K-Means, **k=6**, random_state=42, features from D4, StandardScaler before fit.

**Segment names (from cluster-average table):**
| cluster_id | name |
|---|---|
| 4 | VIP / champions |
| 1 | Loyal regulars |
| 5 | High-value cooling |
| 0 | Deal hunters |
| 2 | Engaged browsers |
| 3 | At-risk / dormant |

**Why:** Metrics and business naming both supported 6. Names come from high/low averages (spend, recency, engagement, price sensitivity), not from the algorithm internals. GMM/BIRCH stay as optional A/B on the same scaled matrix.

**Next:** write one model_versions row + segment_predictions for this batch; then API later.

---

## D6 – How do we expose segments via an API?
**Date:** 4 Nov 2026  **Status:** Decided

**Options considered**
| Option | Pros | Cons |
|---|---|---|
| A. FastAPI | Already in requirements; auto docs; clear GET routes | New framework to learn |
| B. Flask | Very simple | Not in requirements; weaker built-in docs |
| C. No API yet (SQL only) | Fast short-term | Misses story AC / Definition of Done |

**My choice:** A – FastAPI.

**Why:** The project already pins FastAPI/uvicorn; the story needs `GET /segments/latest`; I can learn the framework on a single endpoint. Redis stays off until we measure latency.

**Next:** minimal app with one route reading the newest batch from Postgres.

---

## D7 – How are missing values filled at training vs scoring time?
**Date:** 26 Nov 2026  **Status:** Decided

**Problem:** The notebook filled gaps with medians/modes computed on the whole dataset and never saved them. Any later scoring (a new customer, a re-score) would recompute medians on different data, so the model would see different inputs than it was trained on (train/serve skew).

| Option | Pros | Cons |
|---|---|---|
| A. Learn fill values in `clean()`, store them in the joblib bundle | Explicit; the dict is readable in the bundle; also covers the two categorical mode fills | Hand-rolled; must remember to pass `fill_values` when scoring |
| B. sklearn `Pipeline(SimpleImputer, StandardScaler, KMeans)` | One object to save; impossible to forget a step | Imputer only sees the 15 model columns, but `predicted_clv_12m`, `income_level`, `primary_interests` also need filling for the prediction rows |

**Choice:** A. `src/features.py::fit_fill_values` learns them; `train.py` saves them as `bundle["fill_values"]`; `clean(df, fill_values=...)` reuses them. Test: `test_clean_reuses_saved_fill_values_instead_of_refitting`.

---

## D8 – How are clusters named?
**Date:** 26 Nov 2026  **Status:** Decided

**Problem:** The hard-coded `{cluster_id: name}` map broke silently. The notebook comment said `1 = VIP, 4 = High value coolers, 5 = loyal regulars`; D5 said `4 = VIP, 1 = Loyal regulars, 5 = High-value cooling`; the 26 Nov run put VIP at cluster 1 again with others moved. K-Means numbers clusters arbitrarily.

**Choice:** Rule-based naming in `src/model.py::NAMING_RULES`. Each cluster's mean is divided by the population mean (a ratio, 1.0 = average); rules are checked in order and the first match wins:

| Order | Name | Rule (ratio to population mean) |
|---|---|---|
| 1 | At-risk / dormant | days_since_purchase ≥ 2.0 |
| 2 | VIP / champions | total_spend ≥ 2.5 and days_since_purchase ≤ 0.5 |
| 3 | High-value cooling | total_spend ≥ 1.2 and days_since_purchase ≥ 1.2 |
| 4 | Loyal regulars | total_spend ≥ 1.1 and brand_loyalty_score ≥ 1.2 |
| 5 | Deal hunters | price_sensitivity ≥ 1.3 and promotion_response_rate ≥ 1.3 |
| 6 | Engaged browsers | engagement_score ≥ 1.1 and total_spend ≤ 0.8 |
| – | Mainstream | fallback; duplicates get a numeric suffix |

`segment_id` is now a slug of the name (`vip_champions`), so it means the same thing across batches; `cluster_id` does not.

**Evidence:** On the 26 Nov batch, every segment had stability 1.0 against the previous hand-named batch, so the rules reproduce my manual naming. Thresholds were set from the 26 Nov cluster-ratio table; dormant is checked first because its spend ratio (0.05) would otherwise never matter.

---

## D9 – Choosing k automatically; feature drift
**Date:** 26 Nov 2026  **Status:** k decided; age **open for me to confirm**

**k:** `select_k` uses silhouette (sampled, 10k rows, fixed seed) with Davies–Bouldin as the tie-break within 0.005. ARI against `customer_segment` is no longer used to pick k: that column is the synthetic answer key, and choosing k by it is a form of leakage.

On the 15 features silhouette alone prefers k=4 (0.370 vs 0.360 at k=6). The range is therefore set from the requirements, not the data: TC2.1 asks for 5–10 segments and AC2.1 for at least 5, so `k_range = 5..10`. Within that range silhouette picks k=6.

**Feature drift:** D4 listed 19 features; the code uses 15. The four dropped (customer_lifetime_value, total_sessions, email_engagement_rate, browse_depth) were removed for correlation > 0.85 with a kept column (notebook cell 21). D4's list is superseded by `src/features.py::FEATURE_COLS` (`feature_set_version = reduced_15_v1`).

**Open – age:** the story says age is "Profile. Not used for clustering", but it is in the 15. Evidence from 26 Nov (k=6, same seed):

| Feature set | silhouette | Davies–Bouldin | ARI (check only) |
|---|---|---|---|
| 15 with age | 0.360 | 1.123 | 0.956 |
| 14 without age | 0.401 | 1.031 | 0.945 |

Dropping age improves both unsupervised metrics and matches the story. To change it, remove `"age"` from `FEATURE_COLS` and bump `FEATURE_SET_VERSION`; the config hash changes so the next run retrains.

---

## D10 – Change detection (AC2 / AC3)
**Date:** 26 Nov 2026  **Status:** Decided

- `training_data_hash` = SHA-256 over `pandas.util.hash_pandas_object` of the raw `customer_features`, sorted by `subject_id` and by column name. Sorting matters: Postgres does not guarantee row order without `ORDER BY`, so an unsorted hash would trigger retraining on unchanged data.
- `config_hash` = SHA-256 of the `TrainConfig` (features, k range, seed, naming rules). Changing a naming threshold is a real change and must produce a new version.
- The job retrains if either hash differs from the latest `model_versions` row; otherwise it logs and exits 0. `--force` overrides.
- The hash is taken on raw data, before filling, so a change in which values are missing is also detected.

---

## D11 – Filling the previously NULL result columns
**Date:** 26 Nov 2026  **Status:** Decided

| Column | Definition |
|---|---|
| confidence_score | `1 - d1/d2`, where d1/d2 are distances to the nearest and second-nearest centroid. 0 = on a border, near 1 = clearly inside its cluster |
| predicted_clv | `predicted_clv_12m` (after fill) |
| segment_stability | Share of the segment's customers who had the same `segment_name` in the previous batch. NULL on the first batch. Compared by name, not cluster_id (see D8) |
| metadata | `{"distance_to_centroid", "runner_up_cluster_id"}` per row |

---

## D12 – API structure and latency (NFR3: < 200 ms)
**Date:** 26 Nov 2026  **Status:** Decided

- Routes in `api/main.py`, SQL in `api/repository.py`, response models in `api/schemas.py`. Routes get the repository through `Depends`, so tests swap in a fake with `app.dependency_overrides` and need no database.
- One pooled SQLAlchemy engine for the process instead of a new psycopg2 connection per request. Schema-qualified table names replace the f-string `SET search_path`.
- **Measured** (`python -m scripts.measure_latency`, 100 calls each, local Postgres, 150k prediction rows): `/segments/latest` p95 was 156 ms because "latest batch" sorted the whole table. Adding `idx_app_data_seg_pred_batch_ts (batch_timestamp DESC, batch_id DESC)` brought it to 16 ms. Every route is under 200 ms p95; `/batches` (145 ms) is the slowest because it groups all rows; acceptable for an admin route.
- **Redis:** not added. D1 said only add it if the target is missed; it isn't.

---

## D13 – Lookalike rule format and query safety (IA-US-02)
**Date:** 26 Nov 2026  **Status:** Decided

**Rule format:** one condition per line in the WHERE clause, ending in `-- hard` or `-- soft`; unlabelled = hard (AC7, so eligibility is never relaxed by mistake). Columns use aliases `c` (customers) and `f` (customer_features). An `OR` must be wrapped in parentheses so it stays one rule; a bare top-level `OR` is rejected because splitting it into lines would silently change its meaning.

**Seed vs pool in one query:** `WHERE <hard rules>` defines the eligible pool, and `COALESCE(<soft rules>, FALSE) AS is_seed` marks the seed inside it. Every returned customer passes the hard rules by construction (AC1), and seed ⊆ pool, so segment 2 ≥ segment 1 (AC2).

**Safety (AC4) — two layers:**
| Layer | What it does | Why it is not enough alone |
|---|---|---|
| Validator (`validate_query`) | Single SELECT, no subqueries, only `customers` / `customer_features`, no write/DDL keywords, no comments except rule labels; string literals are masked first so `'Do'` or `'delete'` in a value is fine | Blocklists always miss something |
| `SET TRANSACTION READ ONLY` + `statement_timeout = 10s` | Postgres itself refuses any write and kills slow queries | Doesn't stop reading other tables, hence layer 1 |

Tested: `test_read_only_transaction_blocks_writes_even_if_validator_is_bypassed` runs a DELETE directly through the read-only path and Postgres rejects it.

---

## D14 – Lookalike similarity
**Date:** 26 Nov 2026  **Status:** Decided

- **Profile:** numeric age, total_sessions, total_time_spent_minutes, browse_depth, engagement_score, days_since_purchase; categorical person_gender, location, primary_interests, device_preference (the comparable attributes listed in the story).
- **Scaling:** StandardScaler fitted on the eligible pool. Categoricals are one-hot encoded, standardised, and each block divided by √(number of levels), so `location` (10 levels) weighs the same as one numeric column instead of ten. Without this the categoricals would dominate the cosine.
- **Score:** cosine similarity to the seed centroid; keep candidates with score ≥ threshold (default 0.75). Raising the threshold can only remove candidates (AC3).
- **Warnings:** empty seed returns 0/0 with an explanation (AC5); a seed under 30 customers gets a reliability warning (story risk: small seeds make similarity unreliable).
- **Evidence (26 Nov, real data):** seed "marketing consent + Active, spend > 15k" = 279 customers. Lookalikes at 0.5 / 0.6 / 0.75 / 0.9 = 2159 / 1635 / 877 / 198. At 0.75 lookalike mean spend 10.1k vs seed 17.3k vs population 2.5k; sessions 194 vs 224 vs 72; recency 8.9 vs 7.3 vs 76.9 days. So lookalikes genuinely resemble the seed.

---

## D15 – Scoring new customers without retraining
**Date:** 1 Dec 2026  **Status:** Decided

**Why scoring is separate from training.** Training *decides what the segments are* (k, centroids, names, fill values). Scoring *puts a customer into one of those existing segments*. If every new customer triggered `train.py`, the centroids would shift, names could move to different clusters and every existing customer could change segment. Marketing would see segments change without any real change in behaviour. `score.py` loads a frozen bundle (`models/<version>.joblib`) and only calls `predict`, so existing assignments never change. It reuses `clean()` with the saved `fill_values` (D7), the saved scaler and `train.build_predictions` / `write_predictions`, so scored rows are identical in shape to training rows.

**Why "customers with no prediction for this model version" and not "since last batch".**
- *Idempotent:* running it twice scores 0 the second time; a double click or a retried cron job can't create duplicates.
- *Self-healing:* if a run crashes halfway (the insert is one transaction, so it writes all or nothing), the next run picks up everyone still missing. A "since last batch timestamp" rule would skip customers that arrived during a failed run, or customers loaded with an older `created_at`.
- *No bookkeeping:* no watermark table or timestamp to store and keep correct; the database itself is the record of who is scored. Supported by the index `(model_version, subject_id)`.
- *Per version:* after a retrain, scoring with the new version naturally covers everybody not yet in it.

**Why synchronous.** Scoring 25k rows is a scaler transform plus a distance calculation, then one bulk insert; it takes a few seconds. A background queue (Celery/RQ + job status endpoint) would add infrastructure and failure modes for no user-visible gain. Revisit if scoring ever exceeds ~30 s (the typical HTTP timeout).

**Consequence: "current segments" now means the current model version, not the newest batch.** Before, `/segments/latest`, train-time stability and lookalike segment scope all read the single newest `batch_id`. A scoring batch of 300 new customers would then become "the latest" and the API would report 300 customers instead of 25,300. Now the current view = all rows of the newest trained model version that has predictions (its training batch + every scoring batch). `/segments/latest` returns `model_version` and the list of `batch_ids` it covers; lookalike scope with an explicit `batch_id` still filters by that batch.

**Details.** Scoring batches are named `score_YYYYMMDD_HHMMSS` so they are distinguishable from training batches (`batch_...`). `segment_stability` is NULL on scored rows: the model didn't change, so there is no "previous assignment" to compare against. An unknown or malformed version (anything not matching `[A-Za-z0-9_-]+`, which also blocks `../` paths) raises `ModelNotFoundError` before touching the database; the API maps it to 404.

---

## D16 – Model health check (confidence-based drift signal)
**Date:** 3 Dec 2026  **Status:** Decided

**Problem.** After D15 separated scoring from retraining, the frozen model keeps assigning new customers until someone decides to retrain it. We need an automatic, label-free signal in the API (`GET /models/health`) and UI telling the user when incoming customers no longer fit the existing clusters well.

**Why confidence scores (`low_confidence_share` and `avg_confidence`).**
- In production there is no ground-truth persona label (unlike ARI in offline tests).
- Every scored row already computes `confidence_score = 1 - d1/d2` (D11), so tracking it requires zero extra model inference or schema changes.
- In our 26 Nov noise stress test (`docs/noise_stress_test_report.md`, 100k unseen customers), confidence moved sharply and monotonically as data degraded: `low_confidence_share` (< 0.2) rose from **6% → 16% → 29% → 51%** and `mean_confidence` fell from **0.52 → 0.40 → 0.32 → 0.22** across 1×–3× noise.

**Thresholds (judgement calls, to be tuned on real data).** Defined as named constants at the top of `src/health.py`:
- `LOW_CONFIDENCE_THRESHOLD = 0.2`: matches `scripts/evaluate_model.py`; customers below 0.2 sit close to a cluster boundary.
- `LOW_CONF_SHARE_MULTIPLIER = 2.0` with `LOW_CONF_SHARE_FLOOR = 0.05`: flags when borderline customers more than double relative to training (roughly equivalent to ~1.5× noise in our stress test, where share jumped from 6% to 16%). The 5% floor prevents a 0%-baseline model from triggering on a single borderline customer.
- `AVG_CONF_MAX_DROP = 0.10`: catches broad confidence erosion across all customers even if few cross the 0.2 cliff (again matching ~1.5× noise, where average dropped from 0.52 to 0.40).
- `MIN_SCORED_FOR_HEALTH = 30`: prevents small-batch false alarms (matching the 30-customer reliability cutoff in D14); returns `"unknown"` until a scoring batch has at least 30 rows.
- Scoring batches (`score_%`) are compared strictly against the training baseline (saved in `model_versions.metrics_payload` going forward via `src/train.py`, with a read-only fallback to the `batch_%` training rows for older models trained before `low_confidence_share` was recorded).

**Alternatives considered.**

| Option | Pros | Cons / Why not primary |
|---|---|---|
| A. Confidence-based health check (**chosen**) | Label-free, uses existing `confidence_score`, proved sensitive in stress test, fast SQL aggregation | Thresholds are judgement calls until real drift is observed; does not tell *which* feature drifted |
| B. Scheduled retraining only (e.g. monthly cron) | Simple to operate | Blind to sudden drift between runs, and retrains needlessly when data hasn't shifted (shifting centroids/segments for marketing) |
| C. Feature-level drift tests (KS / PSI per column) | Pinpoints which input column shifted | Sensitive to harmless shifts in low-impact features, requires storing reference histograms per feature, more moving parts; good future addition alongside confidence |
| D. Silhouette score tracking | Standard clustering metric | Expensive ($O(n^2)$ unless sampled) and **misleading under noise**: in our stress test a refit improved silhouette while *worsening* true persona alignment (ARI) |

---

## D17 – CSV export for segments and lookalike audiences
**Date:** 3 Dec 2026  **Status:** Decided

**Why CSV.** Every major email, CRM, and ad platform (Braze, HubSpot, Salesforce, Meta/Google custom audiences, spreadsheets) ingests flat CSV files directly with zero custom connector work. Returning a streamed CSV (`GET /segments/{segment_id}/export`) with `Content-Disposition: attachment` and `Cache-Control: no-store` lets both the Streamlit UI and downstream scripts pull ready-to-upload audience lists.

**Why include confidence / similarity scores (and sort best-first).**
- Segment exports include `confidence` (`0–1`) plus an optional `min_confidence` filter so marketing can tighten a campaign to unambiguous members (e.g., high-budget VIP offers) or inspect borderline customers separately.
- Lookalike exports include `audience_role` (`seed` vs. `lookalike`) and `similarity_score`, sorted best match first so a team with a campaign budget cap can simply take the top *N* rows. Lookalike similarity scores are returned on the main `POST /lookalike/segments` call only when `include_subject_ids=true` (omitted on threshold-curve calls to avoid transferring redundant ID lists).

**Consent and privacy.**
- **IDs only — no PII:** Exports contain only `subject_id` (plus segment/role, confidence/similarity, and `scored_at`). Names, emails, phone numbers, and addresses are never exported; downstream activation tools join on `subject_id` inside the governed CRM/CDP.
- **Consent on by default (`consented_only=true`):** Segment exports default to `consent_marketing = true AND customer_status = 'Active'` so marketing cannot accidentally email opted-out or inactive customers under privacy regulations (GDPR/PECR). Analysts can pass `consented_only=false` (or uncheck the box) when exporting the full segment for internal analysis.
- **Empty filter vs. missing segment:** Filtering a valid segment down to 0 rows via `min_confidence` or `consented_only` returns `200 OK` with a header-only CSV; only a nonexistent `segment_id` returns `404`.

---

## D18 – Candidate model training and background jobs
**Date:** 3 Dec 2026  **Status:** Decided

**Why train-then-review instead of one-click retrain-and-replace.**
Retraining K-Means on new data can change `k`, move centroids, or flip segment definitions (e.g., a cluster falling back to `"Mainstream"` as seen at 3× noise in our stress test). Automatically making every freshly trained model live would silently reshuffle every customer's segment across dashboards, exports, and marketing campaigns before anyone inspects quality. Saving new runs as **`candidate`** models keeps the live model completely untouched until a human compares metrics side by side.

**Why store status in `model_tags` JSONB (and skip `segment_predictions` for candidates).**
- `model_versions` already has a `model_tags JSONB` column, and schema tests (`validate_data.py`, `test_phase1_data_and_schema.py`) assert the exact 16-column contract. Storing `status` (`"live"`, `"candidate"`, `"retired"`) inside `model_tags` needs zero schema migration.
- Legacy rows with no status tag are resolved cleanly: only the single newest non-candidate/non-retired row counts as `"live"`, and older untagged rows display as `"retired"`. Every live-model query (`current_model_version_sql`, `live_model_version_sql`, `/models/latest`, `/models/health`, `src/train.py`) explicitly excludes `"candidate"` and `"retired"` models.
- Candidates save `models/<version>.joblib` and 1 row in `model_versions`, **without** writing 25k+ rows into `segment_predictions` — keeping training fast, avoiding throwaway DB bloat, and providing a second safeguard against candidates leaking into live reads.

**Why background jobs with a single-job lock.**
Training `select_k` (k = 5..10) plus K-Means across tens of thousands of customers can take seconds to minutes. Running it synchronously inside an HTTP request would hit browser/proxy timeouts and freeze the Streamlit UI. `POST /models/train` returns `202 Accepted` with a `job_id` immediately, runs in a daemon thread guarded by a `threading.Lock` (returning `409 Conflict` if a job is already active, and releasing the lock on failure), and the UI polls `GET /models/train/{job_id}` inside a `@st.fragment(run_every="2s")` so navigation stays responsive. In a multi-worker production deployment, this in-process registry would be replaced with a shared queue (Celery/RQ) and a DB/Redis lock.

---

## D19 – Human-approved model promotion and retirement
**Date:** 3 Dec 2026  **Status:** Decided

**Why a human approves promotion.**
Automated clustering metrics cannot capture business continuity: even a model with slightly better silhouette might merge two marketing personas, change `k`, or reshuffle 30% of VIP customers right before a major campaign. Requiring explicit human review (comparison table + confirmation checkbox) prevents silent downstream disruption.

**Why old models are retired, never deleted.**
When `POST /models/promote/{model_version}` promotes a candidate to `"live"`, prior live models are tagged `"retired"` while keeping their `model_versions` metadata, historical `segment_predictions`, and `.joblib` bundle intact. That preserves a full audit trail of which model produced past campaigns and makes emergency rollback straightforward (the previous live model's artifact and predictions still exist).

**Atomic promotion with `batch_` predictions.**
Because candidates do not pre-write `segment_predictions` (D18), promotion validates the `.joblib` bundle first, scores all current `customer_features` using a **`batch_YYYYMMDD_HHMMSS`** batch ID (computing `segment_stability` against the outgoing live model), and runs the status updates (`old -> retired`, `candidate -> live`) plus bulk insert inside **one database transaction** (with `SELECT ... FOR UPDATE`). Using `batch_` (not `score_`) means `/models/health` cleanly resets to `"unknown"` until new incoming customers are scored via `POST /segments/score`.

**Why factual metric diffs instead of a "Recommended / Not recommended" verdict.**
An earlier draft considered a boolean `recommended` flag (`candidate.silhouette >= live.silhouette` and `low_confidence_share <= live`). We deliberately replaced it with neutral, factual metric differences (`higher` / `lower` / `unchanged` plus any change in `k` or segment names):
- Unsupervised clustering metrics measure **geometric separation and assignment certainty**, not business accuracy.
- In our 26 Nov noise stress test (`docs/noise_stress_test_report.md`), a refitted model at 3× noise achieved a **higher silhouette** (`0.161` vs `0.134`) while recovering the true customer personas **worse** (ARI `0.483` vs `0.538`).
- Putting a green "Recommended" badge on higher silhouette risks giving false confidence when a candidate merely carved cleaner geometric boundaries that don't match real customer behaviour. Stating the plain metric movements keeps the judgement with the human reviewer.




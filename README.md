# Intelligent Audience Segmentation

A marketing team usually builds an audience with one or two hand-written rules, such as "spent more than $500". That misses people who are similar in many small ways, and loosening the rule by hand pulls in the wrong people.

This project groups every customer into one business-named segment, then finds more people who behave like a described set of best customers. A small web app lets a marketer look at the segments, download a contact list, score new customers without retraining, and replace the live model only after reviewing a candidate.

All customers are synthetic. No real customer information is used.

## Features

- Six segments with plain names (for example VIP / champions, Deal hunters, At-risk / dormant), chosen from behaviour rather than a cluster number.
- New customers are scored into the current segments. Existing customers stay put until someone approves a new model.
- A health check compares the confidence of newly scored customers with the training baseline and returns healthy, warning, or unknown.
- Lookalike audiences from hard rules (consent, account status) and soft rules (the ideal customer). Hard rules are never relaxed.
- CSV download of a segment or a lookalike audience. Customer IDs only, no names or email addresses. Marketing consent and an active account are on by default.
- Candidate training in the background. A comparison states which metrics moved. Promotion retires the previous live model and assigns every customer in one database step.

## Screenshots

Screenshots are not in the repo yet. Add an Overview capture and a Model management capture here when you have them.

## Architecture

PostgreSQL holds the customers, the trained model records, and each customer's segment. A batch job trains K-Means, names the segments from written rules, and saves the model file. Scoring uses that file and does not move people already assigned. FastAPI reads and writes the database. The Streamlit app calls the API only. It never opens a database connection.

```text
PostgreSQL (app_data)
    -> training and scoring (src/)
    -> saved model (models/*.joblib, created locally, not committed)
    -> FastAPI (api/)
    -> Streamlit (ui/app.py)
```

The model file and the database are created when you run the steps below. They are not stored in git.

## Project structure

| Path | Purpose |
|---|---|
| `intelligence_audience_segmentation/` | Setup: config from `.env`, DDL, synthetic data generators, data validation |
| `src/db.py` | SQLAlchemy engine and reads from `app_data` |
| `src/features.py` | Cleaning, fill values, range checks, the 14 clustering features |
| `src/model.py` | Choice of k, K-Means, confidence, rule-based segment naming |
| `src/train.py` | Batch job: change detection, train, save bundle, write `model_versions` + `segment_predictions` |
| `src/score.py` | Assign new customers to segments with a saved model, without retraining |
| `src/health.py` | Confidence-based model health check (baseline vs. latest scoring batch) |
| `src/lifecycle.py` | Candidate background training jobs, live-vs-candidate comparison, atomic promotion |
| `src/lookalike.py` | Rule parsing, query safety, centroid cosine similarity |
| `src/generate.py` | Demo helper: append synthetic customers to both tables in one transaction |
| `api/` | FastAPI routes, repository (SQL), response models |
| `ui/app.py` | Streamlit demo UI; calls the API only |
| `docs/` | Decision log, noise and drift stress-test reports, test evidence |

## Run locally

You need PostgreSQL and Python 3.12 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env   # then set DB_PASSWORD to your local Postgres password
```

From the project folder, in order:

```powershell
# 1. Schema and the four tables (safe to run again)
.\.venv\Scripts\python.exe -m intelligence_audience_segmentation.db_setup

# 2. Synthetic customer_features (25,000 customers, 6 personas, seed 42), then validate
.\.venv\Scripts\python.exe -m intelligence_audience_segmentation.synthetic_data
.\.venv\Scripts\python.exe -m intelligence_audience_segmentation.validate_data

# 3. Synthetic customers table for lookalike (consent, status, gender)
.\.venv\Scripts\python.exe -m intelligence_audience_segmentation.synthetic_customers

# 4. Segmentation batch job (skips when data and config are unchanged; --force to retrain)
.\.venv\Scripts\python.exe -m src.train

# 4b. Score customers added since training (no retrain; prints 0 if none are new)
.\.venv\Scripts\python.exe -m src.score <model_version>
```

Then start the API and the demo app in two terminals. Start the API first.

```powershell
# Terminal 1: API. http://127.0.0.1:8000 opens the interactive docs.
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: UI. Open http://127.0.0.1:8501
.\.venv\Scripts\python.exe -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 8501
```

Use `127.0.0.1`, not `localhost`. On Windows, `localhost` tries IPv6 first and each call waits about two seconds. If the API is on another machine, set `SEGMENTS_API_URL` before starting the app.

Pages:

- **Overview**: headline numbers, share donut, value vs churn bubble chart, one card per segment, and the model health banner.
- **Customer insights**: segment vs average heatmap, mix of device, channel, income, interests, location, and gender, a zoom-in on one segment, and CSV export.
- **Find lookalike customers**: build rules with controls, or write the rule query in the SQL tab. Shows audience size, make-up, how it grows as the match loosens, and CSV export.
- **Score new customers**: places customers who arrived after training into the live model. The list marks `(live)` and `(retired)` and hides candidates. "Generate customers" inserts rows into the database.
- **Model management**: train a candidate in the background, read the factual comparison, and promote it with a confirmation checkbox. Promotion retires the previous live model.

## Docker

Docker starts Postgres, creates the tables, generates the synthetic customers, trains the model, and serves the API and the demo app. The image reads those settings from the environment. It does not copy `.env` into the image.

```powershell
copy .env.example .env
docker compose up --build
```

On macOS or Linux, use `cp .env.example .env` instead of `copy`.

The first start takes a few minutes. Later starts keep the database and skip training when the data has not changed. The API is at http://127.0.0.1:8000 and the app is at http://127.0.0.1:8501. Inside the app container, `SEGMENTS_API_URL` is `http://api:8000` and the database host is `postgres`, even if `.env` still says `localhost` for a local run.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest              # all (integration tests skip if Postgres is down)
.\.venv\Scripts\python.exe -m pytest -m "not integration"
.\.venv\Scripts\python.exe -m scripts.measure_latency   # p50/p95 per route vs the 200 ms target
```

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | 200 if the database answers, 503 otherwise |
| GET | `/segments/latest` | Current model version (training + scoring batches): per segment name, count, share, avg CLV, avg churn |
| GET | `/segments/latest/profile` | Per segment and overall: behaviour averages, consent shares, category mixes |
| GET | `/segments/latest/customers?segment_id=&limit=&offset=` | Paginated customers under the current model version |
| GET | `/segments/{segment_id}/export?min_confidence=0&consented_only=true` | Streamed CSV export (IDs, segment, confidence, `scored_at`; no PII; active + marketing-consented by default) |
| GET | `/customers/{subject_id}/segment` | One customer's segment under the current model version |
| POST | `/segments/score` | Body `{"model_version": "..."}`; assigns customers without a prediction for that version; 404 if unknown |
| GET | `/models/latest` | Active live model version and its metrics |
| GET | `/models/health?model_version=` | Confidence-based health check (`healthy`, `warning`, `unknown`) vs. training baseline |
| GET | `/models` | All model versions with status (`live` / `candidate` / `retired`); `can_score` = saved bundle and not a candidate |
| POST | `/models/train` | Start candidate training in the background (202 + `job_id`; 409 if already running); never replaces live |
| GET | `/models/train/{job_id}` | Poll background training status (`running` / `done` / `failed`) and candidate metrics |
| GET | `/models/compare?candidate=` | Side-by-side factual live vs. candidate metrics, segment sizes, and plain metric differences |
| POST | `/models/promote/{model_version}` | Promote a candidate to `live`, retire prior live, and assign all customers atomically (400 if not a candidate) |
| POST | `/customers/generate` | Demo only. Body `{"count": 500}` (1 to 10,000); appends synthetic customers with no segment yet |
| GET | `/batches` | Recent batches with sizes |
| POST | `/lookalike/segments` | Seed count and seed + lookalike count for a rule query |

Lookalike request example:

```json
{
  "query": "SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\nWHERE c.consent_marketing = true -- hard\n  AND c.customer_status = 'Active' -- hard\n  AND f.total_spend > 15000 -- soft",
  "similarity_threshold": 0.75,
  "segment_id": "vip_champions",
  "include_subject_ids": false
}
```

## Documentation

Longer write-ups live in [`docs/`](docs/):

- [`docs/decision_log.md`](docs/decision_log.md) records each design choice.
- [`docs/noise_stress_test_report.md`](docs/noise_stress_test_report.md) and [`docs/drift_stress_test_report.md`](docs/drift_stress_test_report.md) show how the frozen model behaves when the data gets messier or shifts.
- [`docs/as_is_test_evidence.md`](docs/as_is_test_evidence.md) maps the project-plan test cases to what was run.

## License

[MIT](LICENSE). Copyright 2026 Aaryaman Sandhir.

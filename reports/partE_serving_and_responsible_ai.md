# Part E — Serving, MLOps, monitoring and responsible AI

## Day 1 evidence — Tasks 1 and 2

Implemented `app/main.py`, `tests/api_checks.py`, `Dockerfile`, `.dockerignore`, pinned API dependencies, and prediction-log ignores. The API loads both saved pipelines and `models/cancel_threshold.json` once in a FastAPI lifespan. Both saved pipelines were verified to start with `FunctionTransformer(build_features, ...)`; requests pass raw order-time fields directly to the saved pipelines.

### API verification

Command (PowerShell, repository root):

```powershell
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe tests\api_checks.py
```

Exit code: `0`.

The five paired offline/API results were:

```text
{"offline_eta": 49.53631827610297, "api_eta": 49.53631827610297, "eta_abs_error": 0.0, "offline_cancel": 0.17474482953548431, "api_cancel": 0.17474482953548431, "cancel_abs_error": 0.0}
{"offline_eta": 57.325214908946094, "api_eta": 57.325214908946094, "eta_abs_error": 0.0, "offline_cancel": 0.5780529379844666, "api_cancel": 0.5780529379844666, "cancel_abs_error": 0.0}
{"offline_eta": 58.63385977410443, "api_eta": 58.63385977410443, "eta_abs_error": 0.0, "offline_cancel": 0.20664523541927338, "api_cancel": 0.20664523541927338, "cancel_abs_error": 0.0}
{"offline_eta": 35.297009799957706, "api_eta": 35.297009799957706, "eta_abs_error": 0.0, "offline_cancel": 0.028600335121154785, "api_cancel": 0.028600335121154785, "cancel_abs_error": 0.0}
{"offline_eta": 58.57400726541659, "api_eta": 58.57400726541659, "eta_abs_error": 0.0, "offline_cancel": 0.8977890610694885, "api_cancel": 0.8977890610694885, "cancel_abs_error": 0.0}
api_checks: PASS
```

The latest run also printed and verified invalid `weather` (`422`), a missing `distance_km` (`422`), an empty support question (`422`), a normal customer support answer (`200` with exact policy grounding), a known Part D injection refusal (`200`, `refused: true`), the safe Part D refusal from an isolated empty ChromaDB `EphemeralClient` (`200`, `component: chromadb_collection`, `error_type: NotFoundError`), and an unexpected support exception as HTTP `500`. It verified saved restaurant frequency counts, model metadata, valid ETA/cancellation requests, `items=0` returning `422`, and the saved threshold flag. `PARTD_EVAL_CACHE` was unset.

The latest run's API evidence included:

```text
validation items=0: 422
validation invalid weather: 422
validation missing distance_km: 422
validation empty support question: 422
prompt injection refusal: 200 ... refused=True
normal support question: 200 ... grounding=exact_policy_quote
support resource outage refusal: 200 ... refused=True
support unexpected error: 500
model metadata: 200
```

### Dependency and local Uvicorn verification

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Exit code: `0`; output: `No broken requirements found.`

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8001/health
```

The live response was HTTP `200` with body `{"status":"ok"}`. Port 8000 was already occupied by another local service, so verification used 8001 and the service was stopped afterward.

### Docker verification

Intended commands:

```powershell
docker build -t zomato-order-intelligence:parte-day1 .
docker run --rm -d --name zomato-parte-day1 -p 8000:8000 zomato-order-intelligence:parte-day1
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health
```

Docker verification is **PENDING** because `docker` is not installed or available on this machine (`docker=unavailable`, exit code `127`). The Dockerfile, dependency-layer ordering, build exclusions, model/data copies, and Uvicorn command are present for a Docker-capable environment.

## Later Part E tasks

Day 3 responsible-AI work and Part F UI work remain **PENDING**. Day 2 evidence follows below.



## Day 2: release gates, monitoring and drift (tasks 3-5)

| Check | Result | Exit code |
|---|---|---:|
| Original release gates | PASS | 0 |
| Constant-input release gates | PASS | 1 |
| Drift comparison | PASS | 0 |
| Monitoring benchmark | PASS | 0 |
| Day 1 API regression | PASS | 0 |

The default minimum minority share is configurable with `--minority-min`. A lower threshold can be appropriate when a representative dataset contains a naturally rare event.

Each POST to either prediction route counts once in total predictions, including validation errors and exceptions; total errors counts HTTP 4xx/5xx and exceptions. Latency is middleware elapsed time through response creation for all these attempts, excluding JSONL write time; the process-local distribution is in milliseconds. The gauge is the fraction flagged among the latest 100 successful cancellation requests, with fewer used until 100 are available. Metrics reset per process and are not aggregated across workers.

The cancellation log prediction is the thresholded flag and confidence is the model’s positive-class probability, not a validated calibration guarantee. ETA confidence is null because the saved model supplies no defensible uncertainty estimate. Error records use null prediction and confidence; no request data, identifiers, support text or secrets are logged. P99 reveals tail latency that averages can hide. See the verification log for actual percentiles and 20 synthetic-request records.

Reference quantile edges are deduplicated, outer bins include out-of-range values, empty shares receive 1e-4, and a single numeric bin has PSI zero. Weather uses four categories including missing. All six numeric inputs are in these saved serving models.

Benchmark latency: P50=12.092800 ms P95=14.817330 ms P99=18.654503 ms

rows=2392, heavy_rain before=184, relabeled=414 (missing=5), after=598, target=598

### Unshifted comparison

| feature | serving status | KS | p-value | PSI | bins | classification |
|---|---|---:|---:|---:|---:|---|
| items | model feature | 0.008048 | 0.99962 | 0.000744 | 6 | no drift |
| order_value_inr | model feature | 0.013273 | 0.886114 | 0.001676 | 10 | no drift |
| distance_km | model feature | 0.014177 | 0.847073 | 0.003085 | 10 | no drift |
| prep_time_min | model feature | 0.014361 | 0.832381 | 0.002971 | 10 | no drift |
| rider_load | model feature | 0.004769 | 1 | 0.000899 | 5 | no drift |
| promo_used | model feature | 0.008048 | 0.99962 | 0.000000 | 1 | no drift |
| weather | model feature | - | - | 0.000682 | 4 | no drift |

### Shifted comparison

| feature | serving status | KS | p-value | PSI | bins | classification |
|---|---|---:|---:|---:|---:|---|
| items | model feature | 0.008048 | 0.99962 | 0.000744 | 6 | no drift |
| order_value_inr | model feature | 0.013273 | 0.886114 | 0.001676 | 10 | no drift |
| distance_km | model feature | 0.617845 | 3.40905e-321 | 4.894525 | 10 | significant drift |
| prep_time_min | model feature | 0.014361 | 0.832381 | 0.002971 | 10 | no drift |
| rider_load | model feature | 0.004769 | 1 | 0.000899 | 5 | no drift |
| promo_used | model feature | 0.008048 | 0.99962 | 0.000000 | 1 | no drift |
| weather | model feature | - | - | 0.232559 | 4 | significant drift |

PASS expected drift classifications

Investigate significant or sustained monitored drift, including data quality and changing outcomes, before deciding whether retraining is warranted. Retrain on recent representative labeled data when the investigation confirms material degradation or a persistent distribution shift, then validate against the existing release gates before deployment.

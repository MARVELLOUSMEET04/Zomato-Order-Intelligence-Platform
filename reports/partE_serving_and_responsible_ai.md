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

Day 2/3 monitoring, release gates, logging, drift analysis, and extended responsible-AI work are **PENDING**. Part F UI work is **PENDING** and intentionally not included in Day 1.

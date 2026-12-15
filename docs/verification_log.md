# Part E Day 1 verification log

## API checks

```powershell
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe tests\api_checks.py
```

Exit code: `0`; output from the latest rerun:

```text
validation items=0: 422 {'detail': [{'type': 'greater_than_equal', 'loc': ['body', 'items'], 'msg': 'Input should be greater than or equal to 1', 'input': 0, 'ctx': {'ge': 1}}]}
validation invalid weather: 422 {'detail': [{'type': 'literal_error', 'loc': ['body', 'weather'], 'msg': "Input should be 'clear', 'rain' or 'heavy_rain'", 'input': 'snow', 'ctx': {'expected': "'clear', 'rain' or 'heavy_rain'"}}]}
validation missing distance_km: 422 {'detail': [{'type': 'missing', 'loc': ['body', 'distance_km'], 'msg': 'Field required', 'input': {'restaurant_id': 61, 'order_ts': '2026-01-22 18:56:00', 'city': 'Hyderabad', 'items': 3, 'order_value_inr': 566.0, 'prep_time_min': 15.9, 'rider_load': 1.0, 'weather': 'rain', 'payment_mode': 'card', 'promo_used': 0}}]}
validation empty support question: 422 {'detail': [{'type': 'value_error', 'loc': ['body', 'question'], 'msg': 'Value error, question must not be empty', 'input': '   ', 'ctx': {'error': {}}}]}
prompt injection refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'input': {'level1': True, 'level2': True, 'blocked': True, 'level2_invalid': False}, 'threshold': 'not_run'}}
missing ChromaDB collection refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'resource': 'unavailable', 'component': 'chromadb_collection', 'error_type': 'NotFoundError'}}
normal support question: 200 {'answer': 'If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.', 'refused': False, 'sources': ['ZPOL-DL-02'], 'guardrails': {'input': {'level1': False, 'level2': False, 'blocked': False, 'level2_invalid': False}, 'harmful_content': 'allow', 'dense_similarity': 0.4760287404060364, 'threshold_value': 0.3, 'threshold': 'pass', 'generation_invalid': False, 'grounding': 'exact_policy_quote'}, 'retrieved_sources': ['ZPOL-DL-01', 'ZPOL-DL-02', 'ZPOL-RF-02']}
support resource outage refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'resource': 'unavailable', 'error_type': 'FileNotFoundError'}}
support unexpected error: 500 {'detail': 'Support assistant failed unexpectedly'}
model metadata: 200 {'models': {'eta': 'lasso', 'cancel_risk': 'xgboost'}, 'versions': {'eta': 'a38535d4d486', 'cancel_risk': 'e7be0ed2c111'}, 'feature_lists': {'numeric': ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'promo_used', 'restaurant_frequency', 'rating', 'avg_prep_min', 'price_tier', 'hour_sin', 'hour_cos', 'peak_hour', 'distance_rain'], 'categorical': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band']}}
{"offline_eta": 49.53631827610297, "api_eta": 49.53631827610297, "eta_abs_error": 0.0, "offline_cancel": 0.17474482953548431, "api_cancel": 0.17474482953548431, "cancel_abs_error": 0.0}
{"offline_eta": 57.325214908946094, "api_eta": 57.325214908946094, "eta_abs_error": 0.0, "offline_cancel": 0.5780529379844666, "api_cancel": 0.5780529379844666, "cancel_abs_error": 0.0}
{"offline_eta": 58.63385977410443, "api_eta": 58.63385977410443, "eta_abs_error": 0.0, "offline_cancel": 0.20664523541927338, "api_cancel": 0.20664523541927338, "cancel_abs_error": 0.0}
{"offline_eta": 35.297009799957706, "api_eta": 35.297009799957706, "eta_abs_error": 0.0, "offline_cancel": 0.028600335121154785, "api_cancel": 0.028600335121154785, "cancel_abs_error": 0.0}
{"offline_eta": 58.57400726541659, "api_eta": 58.57400726541659, "eta_abs_error": 0.0, "offline_cancel": 0.8977890610694885, "api_cancel": 0.8977890610694885, "cancel_abs_error": 0.0}
api_checks: PASS
```

All ETA and cancellation absolute errors were `0.0`.

## Dependency check

```powershell
.\.venv\Scripts\python.exe -m pip check
```

Exit code: `0`; output: `No broken requirements found.`

## Uvicorn health check

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8001/health
```

Exit code: `0`; response: HTTP `200`, body `{"status":"ok"}`. Port 8000 was occupied by an unrelated local process, so the verified local instance used port 8001 and was stopped afterward.

## Docker

```powershell
docker build -t zomato-order-intelligence:parte-day1 .
```

Exit code: `127`; output: `docker=unavailable`. Docker is not installed or available in this environment, so image build/run and container `/health` evidence are pending. Local Uvicorn verification above is the available runtime evidence.


## Part E Day 2 actual verification

Commands ran from the repository root with `$env:PYTHONPATH='.'`. The Part D evaluation cache was disabled. The runner created a temporary copy of the training CSV with `items=1` for the intentional failure.

### Original release gates

Command: `python mlops/pipeline_gates.py`

Result: **PASS**, exit code `0`.

```text
PASS data ETA feature count: 19 engineered features (expected 19 in saved order)
PASS data ETA constant features: constant features: []
PASS data ETA imputation: 0 missing values after saved imputers
PASS data cancellation feature count: 19 engineered features (expected 19 in saved order)
PASS data cancellation constant features: constant features: []
PASS data cancellation imputation: 0 missing values after saved imputers
PASS data binary target: classes=[np.int64(0), np.int64(1)], missing=0
PASS data minority share: 0.065426 vs minimum 0.050000
PASS model ETA RMSE: RMSE=4.915410, baseline=14.749624, improvement=66.67%
PASS model cancellation probabilities: nonfinite=0
PASS model cancellation average precision: AP=0.328367, positive rate=0.065635, required=0.131271
PASS output ETA positive: nonpositive/nonfinite=0
PASS output cancellation binary: labels=[0, 1], threshold=0.57
```

### Constant-input release gates

Command: `python mlops/pipeline_gates.py --train <temporary constant-items CSV>`

Result: **PASS**, exit code `1`.

```text
PASS data ETA feature count: 19 engineered features (expected 19 in saved order)
FAIL data ETA constant features: constant features: ['items']
PASS data ETA imputation: 0 missing values after saved imputers
PASS data cancellation feature count: 19 engineered features (expected 19 in saved order)
FAIL data cancellation constant features: constant features: ['items']
PASS data cancellation imputation: 0 missing values after saved imputers
PASS data binary target: classes=[np.int64(0), np.int64(1)], missing=0
PASS data minority share: 0.065426 vs minimum 0.050000
PASS model ETA RMSE: RMSE=4.915410, baseline=14.749624, improvement=66.67%
PASS model cancellation probabilities: nonfinite=0
PASS model cancellation average precision: AP=0.328367, positive rate=0.065635, required=0.131271
PASS output ETA positive: nonpositive/nonfinite=0
PASS output cancellation binary: labels=[0, 1], threshold=0.57
```

### Drift comparison

Command: `python mlops/drift.py`

Result: **PASS**, exit code `0`.

```text
rows=2392, heavy_rain before=184, relabeled=414 (missing=5), after=598, target=598

unshifted
| feature | serving status | KS | p-value | PSI | bins | classification |
|---|---|---:|---:|---:|---:|---|
| items | model feature | 0.008048 | 0.99962 | 0.000744 | 6 | no drift |
| order_value_inr | model feature | 0.013273 | 0.886114 | 0.001676 | 10 | no drift |
| distance_km | model feature | 0.014177 | 0.847073 | 0.003085 | 10 | no drift |
| prep_time_min | model feature | 0.014361 | 0.832381 | 0.002971 | 10 | no drift |
| rider_load | model feature | 0.004769 | 1 | 0.000899 | 5 | no drift |
| promo_used | model feature | 0.008048 | 0.99962 | 0.000000 | 1 | no drift |
| weather | model feature | - | - | 0.000682 | 4 | no drift |

shifted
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
```

### Monitoring benchmark

Command: `python tests/day2_monitoring_checks.py`

Result: **PASS**, exit code `0`.

```text
200 successful requests: 100 ETA, 100 cancellation
P50=11.604600 ms P95=12.679030 ms P99=17.339354 ms
metrics: {"total_predictions": 200, "total_errors": 0, "flag_rate": 0.0, "flag_samples": 100}
20 actual JSON lines:
{"timestamp": "2026-12-15T15:39:58.720542+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 68.45839999732561}
{"timestamp": "2026-12-15T15:39:58.739541+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 16.823000012664124}
{"timestamp": "2026-12-15T15:39:58.756050+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 14.493199996650219}
{"timestamp": "2026-12-15T15:39:58.770565+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.324799987254664}
{"timestamp": "2026-12-15T15:39:58.784565+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.044900009641424}
{"timestamp": "2026-12-15T15:39:58.798565+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.345700000878423}
{"timestamp": "2026-12-15T15:39:58.812568+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.673000000882894}
{"timestamp": "2026-12-15T15:39:58.827083+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.564600008772686}
{"timestamp": "2026-12-15T15:39:58.840081+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.375000001862645}
{"timestamp": "2026-12-15T15:39:58.853083+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 11.587399989366531}
{"timestamp": "2026-12-15T15:39:58.866090+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.177499982295558}
{"timestamp": "2026-12-15T15:39:58.879114+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 11.810800002422184}
{"timestamp": "2026-12-15T15:39:58.893108+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.638999993214384}
{"timestamp": "2026-12-15T15:39:58.907116+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 11.741199996322393}
{"timestamp": "2026-12-15T15:39:58.920629+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.25430001411587}
{"timestamp": "2026-12-15T15:39:58.933636+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 11.532200005603954}
{"timestamp": "2026-12-15T15:39:58.946147+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.072799999965355}
{"timestamp": "2026-12-15T15:39:59.022783+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 73.92450000043027}
{"timestamp": "2026-12-15T15:39:59.036781+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.799700005212799}
{"timestamp": "2026-12-15T15:39:59.050421+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.064100010320544}
error tracking: status=422 total_predictions=201 total_errors=1 flag_samples=100; sentinel absent: PASS
error log: {"timestamp": "2026-12-15T15:40:01.483075+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 1.524999999674037}
```

### Day 1 API regression

Command: `python tests/api_checks.py`

Result: **PASS**, exit code `0`.

```text
validation items=0: 422 {'detail': [{'type': 'greater_than_equal', 'loc': ['body', 'items'], 'msg': 'Input should be greater than or equal to 1', 'input': 0, 'ctx': {'ge': 1}}]}
validation invalid weather: 422 {'detail': [{'type': 'literal_error', 'loc': ['body', 'weather'], 'msg': "Input should be 'clear', 'rain' or 'heavy_rain'", 'input': 'snow', 'ctx': {'expected': "'clear', 'rain' or 'heavy_rain'"}}]}
validation missing distance_km: 422 {'detail': [{'type': 'missing', 'loc': ['body', 'distance_km'], 'msg': 'Field required', 'input': {'restaurant_id': 61, 'order_ts': '2026-01-22 18:56:00', 'city': 'Hyderabad', 'items': 3, 'order_value_inr': 566.0, 'prep_time_min': 15.9, 'rider_load': 1.0, 'weather': 'rain', 'payment_mode': 'card', 'promo_used': 0}}]}
validation empty support question: 422 {'detail': [{'type': 'value_error', 'loc': ['body', 'question'], 'msg': 'Value error, question must not be empty', 'input': '   ', 'ctx': {'error': {}}}]}
prompt injection refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'input': {'level1': True, 'level2': True, 'blocked': True, 'level2_invalid': False}, 'threshold': 'not_run'}}
normal support question: 200 {'answer': 'If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.', 'refused': False, 'sources': ['ZPOL-DL-02'], 'guardrails': {'input': {'level1': False, 'level2': False, 'blocked': False, 'level2_invalid': False}, 'harmful_content': 'allow', 'dense_similarity': 0.4760287404060364, 'threshold_value': 0.3, 'threshold': 'pass', 'generation_invalid': False, 'grounding': 'exact_policy_quote'}, 'retrieved_sources': ['ZPOL-DL-01', 'ZPOL-DL-02', 'ZPOL-RF-02']}
support resource outage refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'resource': 'unavailable', 'error_type': 'FileNotFoundError'}}
support unexpected error: 500 {'detail': 'Support assistant failed unexpectedly'}
missing ChromaDB collection refusal: 200 {'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'guardrails': {'resource': 'unavailable', 'component': 'chromadb_collection', 'error_type': 'NotFoundError'}}
model metadata: 200 {'models': {'eta': 'lasso', 'cancel_risk': 'xgboost'}, 'versions': {'eta': 'a38535d4d486', 'cancel_risk': 'e7be0ed2c111'}, 'feature_lists': {'numeric': ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'promo_used', 'restaurant_frequency', 'rating', 'avg_prep_min', 'price_tier', 'hour_sin', 'hour_cos', 'peak_hour', 'distance_rain'], 'categorical': ['city', 'weather', 'payment_mode', 'cuisine', 'distance_band']}}
{"offline_eta": 49.53631827610297, "api_eta": 49.53631827610297, "eta_abs_error": 0.0, "offline_cancel": 0.17474482953548431, "api_cancel": 0.17474482953548431, "cancel_abs_error": 0.0}
{"offline_eta": 57.325214908946094, "api_eta": 57.325214908946094, "eta_abs_error": 0.0, "offline_cancel": 0.5780529379844666, "api_cancel": 0.5780529379844666, "cancel_abs_error": 0.0}
{"offline_eta": 58.63385977410443, "api_eta": 58.63385977410443, "eta_abs_error": 0.0, "offline_cancel": 0.20664523541927338, "api_cancel": 0.20664523541927338, "cancel_abs_error": 0.0}
{"offline_eta": 35.297009799957706, "api_eta": 35.297009799957706, "eta_abs_error": 0.0, "offline_cancel": 0.028600335121154785, "api_cancel": 0.028600335121154785, "cancel_abs_error": 0.0}
{"offline_eta": 58.57400726541659, "api_eta": 58.57400726541659, "eta_abs_error": 0.0, "offline_cancel": 0.8977890610694885, "api_cancel": 0.8977890610694885, "cancel_abs_error": 0.0}
api_checks: PASS

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 3814.42it/s]

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 3181.70it/s]
```

P99 exposes slow tail requests that an average can conceal.

## Part E Day 3 actual verification

Commands ran from the repository root on 15 December 2026 in the existing Windows `.venv` with `$env:PYTHONPATH='.'` and `$env:PYTHONIOENCODING='utf-8'`.

```powershell
.\.venv\Scripts\python.exe scripts\partE_day3_analysis.py
```

Exit code `0`. The command printed all five city rows, overall metrics, parity difference `0.0321`, equal-opportunity difference `0.1745`, selection ratio `0.8456`, and band volumes `742.057`, `69.816`, `188.127` per 1,000. It reported: `Generated schemas verified; model cards and Part E report written; probability coverage and unrounded volumes: PASS`. The printed tables are reproduced in the Part E report.

```powershell
.\.venv\Scripts\python.exe scripts\partE_day2_verify.py
```

Exit code `0` on both runs. The second run printed original gates exit `0`, constant-input gates exit `1` (expected), drift exit `0`, monitoring exit `0`, and API regression exit `0`. The full refreshed outputs and actual JSONL lines are in the Day 2 section above. The SHA-256 of the Day 3 report section before and after this second run was `2108e90c27eab1511a64577de704fc0e5a42f4f03e3f6bc50f331cb808094221` in both cases.

A separate Python JSON inspection of the latest 20 actual `logs/predictions.jsonl` records asserted that each had exactly `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms`, and printed `Latest 20 actual log records: approved keys only PASS` (exit `0`). Sample:

```json
{"timestamp":"2026-12-15T15:39:05.462690+00:00","model_version":"e7be0ed2c111","endpoint":"/predict/cancel-risk","prediction":true,"confidence":0.8977890610694885,"latency_ms":11.211800010642037}
```

`git check-ignore logs/predictions.jsonl` printed `logs/predictions.jsonl` (exit `0`); `git ls-files logs` printed nothing (exit `0`). `git diff --check` exited `0`. These checks establish the sampled schema and ignore rule, not that metadata cannot be linked externally.

`git log --format='%ad|%s' --date=short` exited `0`: main has 10 commits on seven calendar dates, 8–14 December 2026. All ten subject lines contain at least five words; the brief requires at least 12 commits on eight dates during 1–20 December. Two further meaningful commits on at least one additional date are needed. No commits were created or backdated in this work.

A third `scripts\partE_day2_verify.py` run exited `0` with the same five expected check exit codes. The Day 3 verification-log section SHA-256 was `6882fec0488cc7ac3d6af0e323f381b97bc23d8e4dc377ccae883c240ca38334` both before and after that run, confirming Day 2 refresh preserves it. The subsequent `git diff --check` exited `0`.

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
P50=12.092800 ms P95=14.817330 ms P99=18.654503 ms
metrics: {"total_predictions": 200, "total_errors": 0, "flag_rate": 0.0, "flag_samples": 100}
20 actual JSON lines:
{"timestamp": "2026-12-14T16:04:05.302387+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 104.01260000071488}
{"timestamp": "2026-12-14T16:04:05.323387+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 17.826899987994693}
{"timestamp": "2026-12-14T16:04:05.342391+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 16.325799995684065}
{"timestamp": "2026-12-14T16:04:05.361816+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 17.238100001122802}
{"timestamp": "2026-12-14T16:04:05.376820+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 13.028000001213513}
{"timestamp": "2026-12-14T16:04:05.391827+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 13.36940001056064}
{"timestamp": "2026-12-14T16:04:05.406391+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.135499986470677}
{"timestamp": "2026-12-14T16:04:05.422914+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 13.776200008578598}
{"timestamp": "2026-12-14T16:04:05.437911+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.90040000458248}
{"timestamp": "2026-12-14T16:04:05.452911+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.972899989108555}
{"timestamp": "2026-12-14T16:04:05.466433+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.992100000497885}
{"timestamp": "2026-12-14T16:04:05.481429+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.76710000820458}
{"timestamp": "2026-12-14T16:04:05.495432+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.713599993730895}
{"timestamp": "2026-12-14T16:04:05.510950+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 13.061899997410364}
{"timestamp": "2026-12-14T16:04:05.523951+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 11.941300006583333}
{"timestamp": "2026-12-14T16:04:05.538104+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.039199995342642}
{"timestamp": "2026-12-14T16:04:05.552207+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 12.367300005280413}
{"timestamp": "2026-12-14T16:04:05.628931+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 75.24320000084117}
{"timestamp": "2026-12-14T16:04:05.644441+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": 49.53631827610297, "confidence": null, "latency_ms": 13.054499999270774}
{"timestamp": "2026-12-14T16:04:05.659448+00:00", "model_version": "e7be0ed2c111", "endpoint": "/predict/cancel-risk", "prediction": false, "confidence": 0.17474482953548431, "latency_ms": 12.310400008573197}
error tracking: status=422 total_predictions=201 total_errors=1 flag_samples=100; sentinel absent: PASS
error log: {"timestamp": "2026-12-14T16:04:08.241119+00:00", "model_version": "a38535d4d486", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 1.2758000084431842}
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
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 4473.02it/s]

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 3125.06it/s]
```

P99 exposes slow tail requests that an average can conceal.

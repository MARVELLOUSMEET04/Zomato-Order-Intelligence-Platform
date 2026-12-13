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

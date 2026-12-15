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

## Remaining work

Part F UI work remains **PENDING**. Day 2 and Day 3 evidence follows below.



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

Benchmark latency: P50=11.604600 ms P95=12.679030 ms P99=17.339354 ms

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

## Day 3: responsible AI (task 6)

### Fairness at the saved API threshold

Held-out test: 2392 orders; flag when probability >= 0.57, matching the API. Each cell shows numerator/denominator (rate); selection = flags/orders, TPR = true positives/actual cancellations, FPR = false positives/actual non-cancellations, precision = true positives/flags. A zero denominator is explicitly undefined and excluded from comparisons.

| City | Orders | Actual cancellations | Selection | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 95/518 (0.1834) | 17/33 (0.5152) | 78/485 (0.1608) | 17/95 (0.1789) |
| Mumbai | 525 | 29 | 109/525 (0.2076) | 20/29 (0.6897) | 89/496 (0.1794) | 20/109 (0.1835) |
| Delhi | 450 | 25 | 79/450 (0.1756) | 16/25 (0.6400) | 63/425 (0.1482) | 16/79 (0.2025) |
| Hyderabad | 426 | 29 | 78/426 (0.1831) | 19/29 (0.6552) | 59/397 (0.1486) | 19/78 (0.2436) |
| Pune | 473 | 41 | 89/473 (0.1882) | 24/41 (0.5854) | 65/432 (0.1505) | 24/89 (0.2697) |
| Overall | 2392 | 157 | 450/2392 (0.1881) | 96/157 (0.6115) | 354/2235 (0.1584) | 96/450 (0.2133) |

Demographic parity difference (max minus min selection): **0.0321**; equal-opportunity difference (max minus min applicable TPR): **0.1745**; selection ratio (min/max): **0.8456**, not flagged at 0.80. These descriptive disparities do not establish discrimination or causality. Small city samples and especially few positive cases make TPR and precision unstable; one outcome can noticeably change a rate. Synthetic data and a single held-out split limit generalisation. Review uncertainty and more representative labeled data before operational use. A possible mitigation is to collect representative data and retrain/revalidate with city-level monitoring; this costs time and may change overall accuracy and false-positive/false-negative rates without guaranteeing parity.

### Privacy inventory (original generator outputs)

Pseudonymisation replaces direct identifiers with tokens while a separately held mapping or other information can reconnect them to a person. Anonymisation irreversibly removes or transforms identifying information so people are no longer reasonably identifiable, including through linkage.

The synthetic IDs below identify records or entities within this dataset and are treated conservatively as direct identifiers, even though they are not real people. Quasi-identifiers can contribute to linkage in combination; these labels are contextual rather than a guarantee of anonymity. Public synthetic policy content and fixed generator template text are non-identifying in this dataset; real free text could contain identifiers and would need separate screening.

| Generated file | Direct identifiers | Quasi-identifiers | Non-identifying |
|---|---|---|---|
| restaurants.csv | restaurant_id | cuisine, rating, avg_prep_min, price_tier | none |
| customers.csv | customer_id | city, monthly_orders, avg_order_value_inr, promo_share, late_night_share | none |
| orders.csv | order_id, customer_id, restaurant_id | order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued | none |
| anomaly_truth.csv | order_id | none | none |
| interactions.csv | user_id, restaurant_id | rating | none |
| tickets.csv | ticket_id | none | text, category |
| help_center.json | none | none | doc_id, text |
| golden_set.json | none | none | question, expected_doc_id |

Order time, location, amount and outcomes together can single out a transaction; customer behaviour can similarly link records. Restaurant IDs identify establishments, not people; panel user IDs are separate from customer IDs. Prediction logs exclude identifiers entirely: pseudonyms enable linkage and are unnecessary for aggregate latency and error monitoring. Logs still carry timestamp, model version and prediction and therefore require access and retention controls: their combination can be linkable with external operational records. The Day 2 verification samples actual JSONL records and tests that request bodies and a secret marker are absent; see the verification log.

### Human oversight policy

The saved training out-of-fold binary cost sweep estimates INR 5,946.38 per 1,000 at 0.50 and INR 5,614.03 at 0.57, its minimum. The lower cutoff is proposed for a pilot to reach additional orders for confirmation; it is not an optimized intervention threshold. Its binary classification cost is INR 332.36 per 1,000 higher in the sweep, which does not estimate the cost or benefit of contacting anyone. The middle band adds 69.816 (about 70) messages per 1,000 held-out orders. The message budget per 1,000 orders is 69.816 × cost per message; the unit cost and intervention benefits are unknown. Volumes below use held-out probabilities, not training sweep counts.

| Probability | Action | Test orders | Expected per 1,000 | Cost implication |
| --- | --- | --- | --- | --- |
| [0, 0.50) | No action | 1775 | 742.057 | No intervention expense; missed cancellations remain possible |
| [0.50, 0.57) | Proactive confirmation message | 167 | 69.816 | Message cost per order unknown |
| [0.57, 1] | Human support call | 450 | 188.127 | Call cost per order unknown |

The bands are disjoint and cover [0, 1]; unrounded volumes sum to 1000.000000000000 per 1,000 (display values rounded independently). Part B's assumed false positive cost is INR 15 and false negative cost INR 120. No intervention cost or effectiveness was estimated: budget message and call volumes separately, pilot with consent and evaluate outcomes before claiming savings. The API continues to use 0.57; the lower cutoff is a proposed human workflow, not implemented automation.

### Acceptance checklist (Part E)

| Task | Status | Evidence |
|---|---|---|
| 1 API serving and validation | PASS | Day 1 and Day 2 regression evidence below/in verification log |
| 2 Docker packaging | PENDING build | Docker unavailable; permitted local Uvicorn fallback verified |
| 3 Release gates | PASS | Passing original and intentional failing fixture, Day 2 log |
| 4 Monitoring | PASS | 200 requests, percentiles and 20 actual records, Day 2 log |
| 5 Drift | PASS | Both tables and actual bin counts, Day 2 section |
| 6 Responsible AI | PASS | Fairness, privacy, cards, decisions and oversight above |
| 7 Version control and README | PASS | README updated; Local main: 12 qualifying commits across 8 committer calendar days, 1–20 December 2026; 0 in-window subjects have fewer than five words. Requires at least 12 commits across 8 days; message meaningfulness requires review. |

Part F remains for later. **Author review:** interpret fairness differences, proposed mitigation, privacy classification and the operational cutoff in your own words; they are judgments based on this synthetic sample, not proven deployment outcomes.

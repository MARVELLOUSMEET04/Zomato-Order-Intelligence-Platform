# Zomato Order Intelligence Platform

This AI/ML capstone models delivery ETA and cancellation risk on synthetic food-delivery orders. Part A creates a shared held-out split. Part B trains ETA, cancellation risk, and a neural cancellation challenger.

## Live Demo

**[Open the interactive demo on Hugging Face Spaces](https://marvellousmeet-dispatch-desk.hf.space/journey/dispatch/)**

Try the Scenario Lab to compare delivery ETA and cancellation risk for two order scenarios. You can also explore customer insights, model checks, and the [AI support assistant](https://marvellousmeet-dispatch-desk.hf.space/journey/dispatch/support/). The demo uses synthetic data and runs in your browser without local setup.

## Reproduce Parts A and B

Use Python 3.11 and the pinned CPU stack in `requirements.txt`. Run from the repository root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH='.'
.venv\Scripts\python.exe data\generate_data.py
.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
.venv\Scripts\python.exe scripts\partB_eta.py
.venv\Scripts\python.exe scripts\partB_cancel.py
.venv\Scripts\python.exe scripts\partB_neural.py
```

| Step | Console result | Main evidence |
|---|---|---|
| Data generator | Raw row, duplicate, cancellation, rating, ticket and corpus counts | Generated files in `data/` |
| Part A | Cleaned rows, flags per split, NumPy/pandas differences and remaining missing cells | `reports/partA_data_audit.md` and the four split files |
| ETA | Chosen model and held-out versus baseline RMSE | `reports/partB_eta_model.md`, `experiments/experiment_log.csv` and `models/eta_pipeline.joblib` |
| Cancellation | Manual check results, winning classifier, threshold and held-out PR AUC | `reports/partB_cancel_risk.md`, the threshold sweep and the cancellation artifacts in `models/` |
| Neural challenger | Parameter count, checkpoint assertion, cost-selected threshold, held-out PR AUC and epoch count | `reports/partB_neural_challenger.md` and `models/cancel_mlp.pt` |

The generator uses seed 2026 and the training and evaluation scripts use seed 42. Shared cleaning and training features live in `src/`. Part B reads the unimputed splits so that cross-validation folds fit their own imputation. The neural challenger consumes the fitted cancellation pipeline and threshold from Stage 2.

## Reproduce Part C

With the existing Part A splits and data files in place, run from the repository root in PowerShell:

```powershell
.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
```

This writes `reports/partC_customer_intelligence.md` and prints the selected cluster count, anomaly F1, recommendation RMSEs, and assertion result.

The standard ETA and cancellation commands require XGBoost. For an offline development run, append `--allow-missing-xgboost` to both commands. This generates partial reports and provisional model artifacts. Rerun the three standard Part B commands after installing the dependencies to regenerate the full results. The cancellation explanation uses SHAP TreeExplainer when available, with XGBoost's native exact TreeSHAP as the import fallback.

## Data dictionary

| Field in raw `orders.csv` | Meaning |
|---|---|
| `order_id` | Unique order identifier after deduplication |
| `customer_id` | Join key for `customers.csv` |
| `restaurant_id` | Join key for `restaurants.csv` |
| `order_ts` | Order time stored in either YYYY-MM-DD HH:MM or DD/MM/YYYY HH:MM |
| `city` | City with inconsistent case, whitespace, or the alias Bangalore |
| `items` | Number of items in the basket |
| `order_value_inr` | Basket value in INR, sometimes stored as text such as INR 1,240 |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation time in minutes |
| `rider_load` | Orders already assigned to the rider |
| `weather` | Clear, rain, heavy rain, or missing encoded as text NA |
| `payment_mode` | UPI, card, cash on delivery, or wallet |
| `promo_used` | Whether a promotion was used (0/1) |
| `delivery_time_min` | Delivery duration in minutes, the ETA target |
| `cancelled` | Cancellation outcome (0/1), the cancellation target |
| `refund_issued` | Refund indicator (0/1) recorded after the order outcome |

| File | Fields and purpose |
|---|---|
| `restaurants.csv` | Restaurant ID, cuisine, rating, mean preparation time and price tier (1–3). |
| `customers.csv` | Customer ID, city, monthly orders, average basket value, promo share and late-night share. |
| `interactions.csv` | Separate rating-panel user ID, restaurant ID and rating (1–5). Panel user IDs belong to a different population from customer IDs. |
| `tickets.csv` | Ticket ID, text and one of six support categories. |
| `help_center.json` | 18 synthetic policy documents with document IDs and text. |
| `golden_set.json` | 16 retrieval questions with expected policy document IDs. |
| `anomaly_truth.csv` | IDs of the 120 injected abnormal baskets, reserved for scoring anomaly detectors. |
| `train.csv`, `test.csv` | Cleaned stratified splits with the training-derived outlier flag and original missing values. |
| `train_imputed.csv`, `test_imputed.csv` | The same rows with missing values filled using training medians and weather mode. |

## Reproduce Part D - Support assistant

Run from the repository root with the existing Python 3.11 `.venv`. Part D uses local Ollama `qwen2.5:3b` (3.1B, Q4_K_M, greedy decoding through temperature 0, seed 42), normalized `sentence-transformers/all-MiniLM-L6-v2` embeddings (384 dimensions), and the `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker on CPU. **Actual mode: all local models; no stub, TF-IDF, or reranker fallback.** No credentials or paid APIs are used. Model revisions are fixed in `app/retrieval.py`; the observed Ollama digest and package versions are recorded in `reports/partD_runtime.json`.

Install the pinned dependencies and make the free local language model available once. Ollama must be running on its default local port, 11434. If the desktop application already runs it, do not start a second server. The embedding and reranker models download automatically on first use, then remain in the Hugging Face cache. The initial probe encountered a cache write-permission restriction; an authorized retry succeeded.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen2.5:3b
# Only if Ollama is not already running: run `ollama serve` in a separate terminal.
$env:PYTHONPATH='.'
.venv\Scripts\python.exe scripts\partD_build_index.py
.venv\Scripts\python.exe scripts\partD_evaluate.py
.venv\Scripts\python.exe tests\partD_checks.py
```

| Command | Output and evidence |
|---|---|
| Index builder | Recreates the named cosine collection; prints count 18, dimension 384, maximum lengths 130/142, norm error, and the RF-filtered query results. Writes `reports/partD_index.json`. |
| Evaluator | Prints both triage metric sets, retrieval metrics, six threshold rows, selected method/threshold, input-guard metrics, and judge means. Writes the run JSON files and generates `reports/partD_support_assistant.md`. |
| Checks | Prints passed checks for importability, persisted vectors/cosine, sampling, metrics/report consistency, threshold boundary/no generation, refusal, and masking. |

For the complete verified workflow, including two index rebuilds to check repeatability and captured command output:

```powershell
$env:PYTHONPATH='.'
.venv\Scripts\python.exe scripts\partD_verify.py
```

This writes `reports/partD_verification_log.md` and exits nonzero on any failure. Individual stages can be resumed with `scripts/partD_evaluate.py --stage triage`, `retrieval`, `guards`, `answers`, or `report`, after their prerequisite stages exist. `reports/partD_model_calls.json` stores actual prompt/response pairs for these synthetic evaluations; identical requests reuse this auditable cache. To force fresh inference, rename that file before running the evaluator. Greedy generation can still vary across model versions or hardware. Report-only regeneration needs no inference or running Ollama service.

The measured selection is cross-encoder reranking (Hit Rate@3 0.875, MRR 0.861979) with dense threshold 0.30 (combined correct threshold behaviour 0.875). Both triage prompts score 0.90 accuracy with zero invalid outputs. These are development-set results; the report retains retrieval failures and guardrail false positives.

End-to-end answer quality remains limited: the local model refuses 10 of the 16 golden questions, and mean judge accuracy is 2.25/5. Passing the threshold is not the same as producing a correct answer. The implementation checks pass, but these measured model-selection/refusal failures are retained in the report rather than hidden by a fallback or manual score changes.

Part D layout:

| Path | Purpose |
|---|---|
| `app/support_assistant.py` | Import `answer` with `from app.support_assistant import answer`; returns a JSON-compatible dictionary containing `answer`, `refused`, `sources`, and `guardrails`. It lazily loads retrieval resources. No FastAPI app is added in Part D. |
| `app/triage.py`, `app/retrieval.py`, `app/local_model.py` | Importable triage, retrieval, and local inference components. |
| `guardrails/input_guard.py`, `guardrails/output_guard.py` | Top-level input and output guards reused by the assistant. |
| `prompts/` | Zero-shot/few-shot triage prompts, augmented answer prompt, five-dimension judge rubric. |
| `data/oos_questions.json`, `data/partD_guard_cases.json` | Eight original OOS questions and synthetic guardrail cases. |
| `models/partD_config.json` | Evaluation-selected retrieval method and threshold for Part E. |
| `reports/partD_*.json`, `reports/partD_support_assistant.md` | Raw per-case evidence, computed metrics, and generated report. |
| `chroma_store/` | Local persisted index; already gitignored and rebuilt from the policy corpus. |

The assistant rejects invalid or empty question inputs with `ValueError`. The Part E endpoint returns the existing safe refusal response when the local model, index, or configuration is unavailable; unexpected assistant failures remain HTTP 500 errors. Input keyword and model checks are combined with OR, so the two measured benign keyword false positives remain blocked. Self-harm gets a supportive helpline message before injection checks; harmful-content rules have limited phrase coverage and need broader testing before deployment.

Only the synthetic evaluation/check entry points enable `PARTD_EVAL_CACHE=1`. Ordinary imports and calls to `answer(question)` do not persist prompts or responses. Keep this evaluation-only setting unset when integrating customer requests in Part E.

## Part E Day 1 — API and Docker packaging

The Day 1 FastAPI service is in `app/main.py`. It loads the saved Part B pipelines and cancellation threshold once during startup, calls the persisted `build_features` step on raw order-time fields, and exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. Pydantic validation rejects missing/unknown fields, invalid timestamps, unsupported categories, empty support questions, and item counts below one.

Install and verify locally from PowerShell at the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe tests\api_checks.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Example requests:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType 'application/json' -Body '{"restaurant_id":61,"order_ts":"2026-01-22 18:56:00","city":"Hyderabad","items":3,"order_value_inr":566.0,"distance_km":3.63,"prep_time_min":15.9,"rider_load":1.0,"weather":"rain","payment_mode":"card","promo_used":0}'
```

Day 1 API checks passed with zero absolute error across five offline/API ETA and cancellation pairs, 422 validation for `items=0`, and refusal of a known injection. `pip check` reported no broken requirements. The reproducible command output and Docker availability result are recorded in `reports/partE_serving_and_responsible_ai.md` and `docs/verification_log.md`.

Docker remains the preferred packaging path when available. Because Docker is unavailable in this environment, the permitted local fallback is the Uvicorn command above; its verified health response is recorded in the Day 1 verification log.

Answers use extractive local-model generation: Qwen selects and quotes one complete paragraph from the best retriever's top three policies, constrained by a JSON schema. A runtime check requires an exact match between the quoted text and its source ID. This avoids invented amounts and mixed policy conditions; it does not guarantee that the chosen policy is relevant. No deterministic answer stub is used. The answer supplies the full policy rule, rather than calculating individual eligibility or synthesizing multiple policies.

The cache retains earlier prompt iterations as well as final requests. The current per-case results and generated report use the final prompt files; earlier cache records are not mixed into reported metrics.

Human accuracy comparison is **complete** for all eight answers. The mean absolute difference was 0.375 points, with 7 of 8 scores within one point. See `reports/partD_human_scoring.md` for the rated answers and rubric. To regenerate the comparison from `reports/partD_human_scores.json`, run the following command.

```powershell
$env:PYTHONPATH='.'
.venv\Scripts\python.exe scripts\partD_evaluate.py --stage report
```

This computes mean absolute difference and the share within one point in `reports/partD_human_agreement.json`, and updates the report. Part E Days 1–3 are implemented; See the Order Journey section for Part F.

## Part E Day 2 - gates, monitoring and drift

From the repository root using the existing Windows environment:

```powershell
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe mlops\pipeline_gates.py
.\.venv\Scripts\python.exe mlops\drift.py
.\.venv\Scripts\python.exe tests\day2_monitoring_checks.py
.\.venv\Scripts\python.exe tests\api_checks.py
```

The gates print individual reasons and exit nonzero on failure; use `--minority-min 0.02` to adjust the default 0.05 minority-share threshold when appropriate, and `--train` or `--test` to check alternate CSVs. Drift prints the unshifted and shifted comparison tables and exits nonzero if the requested drift expectations fail. The monitoring check sends 200 synthetic requests, prints latency percentiles and 20 privacy-safe records, then verifies error tracking. Metrics are process-local and reset on restart; runtime logs are ignored by Git.

For the complete recorded verification, including a temporary constant-input failure and the Day 1 API regression, run `.\.venv\Scripts\python.exe scripts\partE_day2_verify.py`. This refreshes the Day 2 evidence in `docs/verification_log.md` and the Part E report. Reruns replace the previous Day 2 sections. Day 3 evidence is preserved on reruns; See the Order Journey section for Part F.

## Reproduction order and project layout

Run these commands from the repository root in Windows PowerShell using Python 3.11. Setup installs the pinned stack; the Part D local model, embedding and reranker prerequisites above must be available. Full Part B training and Part D inference may take substantial time. Reproduction regenerates tracked data, models and reports, so review local changes first.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe data\generate_data.py
.\.venv\Scripts\python.exe scripts\partA_clean_and_audit.py
.\.venv\Scripts\python.exe scripts\partB_eta.py
.\.venv\Scripts\python.exe scripts\partB_cancel.py
.\.venv\Scripts\python.exe scripts\partB_neural.py
.\.venv\Scripts\python.exe scripts\partC_customer_intelligence.py
.\.venv\Scripts\python.exe scripts\partD_build_index.py
.\.venv\Scripts\python.exe scripts\partD_evaluate.py
.\.venv\Scripts\python.exe tests\partD_checks.py
.\.venv\Scripts\python.exe scripts\partE_day2_verify.py
.\.venv\Scripts\python.exe scripts\partE_day3_analysis.py
```

| Step | Key console output |
|---|---|
| Generator | Raw dataset counts and duplicate/cancellation counts. |
| A | Clean split sizes and audit checks. |
| B ETA | Selected model and held-out versus baseline RMSE. |
| B cancellation | Manual checks, selected model, cost threshold and PR AUC. |
| B neural | Parameter count, checkpoint check and held-out PR AUC. |
| C | Selected clusters, anomaly F1 and recommendation RMSE. |
| D index | Chunk count, embedding dimension and retrieval checks. |
| D evaluation | Triage, retrieval, guard and judge metrics. |
| D checks | Import, retrieval and guard checks. |
| E Day 2 | Release gate, drift, monitoring and API check exit codes. |
| E Day 3 | City fairness and oversight tables, schema and coverage checks. |

`data/` holds generator and split data; `src/` contains shared features; `scripts/` runs analyses; `models/` stores pipelines and thresholds; `app/` contains API and assistant; `mlops/` contains gates, drift and monitoring; `tests/` holds checks; `reports/` and `docs/` contain evidence, model cards and decisions; `experiments/` records model runs. Runtime `logs/` and the rebuildable `chroma_store/` are ignored by Git. Run the API with the Uvicorn command in the Day 1 section. Docker build remains unverified because Docker is unavailable; local Uvicorn is the permitted fallback. The Day 3 analysis reuses saved models and does not retrain them.

## Part F — Order Journey

Start the existing FastAPI server from the repository root and open
`http://127.0.0.1:8000/journey/` in a browser.

```powershell
$env:PYTHONPATH='.'
Remove-Item Env:PARTD_EVAL_CACHE -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- **Journey** compares an editable order scenario with a fixed baseline using the saved ETA and cancellation models. Change the weather, distance or item count and run the comparison. Risk changes are shown in percentage points.
- **AI support** opens a dedicated conversation page at `/journey/support/`. It uses the existing Part D assistant and shows cited policies and available guardrail results. The transcript stays in page memory. Each question is sent independently. Start Ollama and prepare the Part D model and index as described above to enable policy responses.
- **Customer insights** shows a snapshot of the recorded Part C results. **Model checks** combines current API health and model metadata with a snapshot of the offline Part E findings. Update the snapshot in `frontend/index.html` if the underlying evaluation changes.

The interface uses HTML, CSS and JavaScript served by FastAPI. There is no separate frontend build or server.

### Alternate Part F frontend — Zomato Order Intelligence

The same server also serves `/journey/dispatch/`. Zomato Order Intelligence presents
side-by-side model predictions and scenario controls in an operations workspace.
Its policy conversation page opens at `/journey/dispatch/support/`.
Order Journey remains available at `/journey/`. Both options share the same
FastAPI models and support assistant.

### Verify the frontend integration

From the repository root, run:

```powershell
$env:PYTHONPATH='.'
.\.venv\Scripts\python.exe tests/frontend_checks.py
```

The check starts the real FastAPI app in-process, serves both interfaces, and
runs the saved ETA and cancellation models on clear and heavy-rain scenarios.
It checks the response contract for AI support with a controlled stand-in for
Ollama, including the unavailable-resource response. To use live policy
inference, start Ollama and build the Part D index as described above.

### Rebuild the public showcase bundle

Generate the four files for a Gradio Space in a new folder:

```powershell
.\.venv\Scripts\python.exe deploy/showcase/package_space.py ..\dispatch-space-output --gradio
```

Use an output folder outside the repository for publication. The showcase uses
the saved prediction models and quotes policies from the synthetic policy library.
The local Part D assistant continues to use Ollama.

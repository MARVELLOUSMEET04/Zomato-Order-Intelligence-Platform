# Decision records and risk register

## 1. Reuse saved order-time pipelines

**Context:** Serving must reproduce the Part B held-out predictions without leakage from outcomes.

**Decision:** Load the saved ETA and cancellation pipelines and pass raw order-time inputs through their embedded feature steps.

**Consequences:** API and offline predictions can be checked for equality; model and training feature dependencies must remain compatible, and availability of preparation time and rider load must be verified in a real deployment.

## 2. Retain the cost-selected cancellation threshold

**Context:** Missing cancellations and unnecessary flags carry different assumed costs.

**Decision:** Retain the training out-of-fold cost-minimizing 0.57 threshold for the API; use 0.50 only as a proposed lower message band.

**Consequences:** The binary rule remains reproducible. The message cutoff and intervention effectiveness are not optimized or validated; a pilot and operational budget are needed.

## 3. Exclude identifiers from prediction logs

**Context:** Monitoring needs aggregate latency, error and flag statistics, not identifiable customer histories.

**Decision:** Do not log request bodies or identifiers, even pseudonymised ones; retain only operational prediction metadata.

**Consequences:** Reduced direct identification and simpler data minimisation, but individual request tracing is limited and timestamps and predictions can still be linkable. Control access and retention.

## 4. Use local models and permitted Docker fallback

**Context:** The support assistant requires free local inference and this machine lacks Docker.

**Decision:** Use the recorded local Qwen and embedding models and verify the API with Uvicorn while retaining the Dockerfile.

**Consequences:** Reproduction requires local model availability and resources; a Docker build and health check remain pending on a Docker-capable machine.

## Risk register

| Risk | Practical mitigation |
|---|---|
| Synthetic training data do not represent customers | Validate with representative consented data before use; monitor drift and outcome metrics. |
| Uneven error rates and few positive examples | Track city denominators and uncertainty; investigate sustained differences and retrain with representative data. |
| Unwanted contact or ineffective intervention | Pilot with consent, measure outcomes and opt-outs, cap contact and allow human override. |
| Prediction metadata can be linked to other records | Restrict access, set retention limits and avoid request bodies and identifiers. |
| Support assistant gives irrelevant or refused answers | Preserve guardrails, evaluate failures, provide a human escalation path and monitor quality. |

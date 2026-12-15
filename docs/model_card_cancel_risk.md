# Cancellation-risk model card

**Intended use:** support prioritisation using estimated cancellation risk, with human review; not automatic denial of service. Saved XGBoost pipeline uses order-time features and training-only restaurant frequencies. Training: 9568 synthetic cleaned training orders; held-out test: 2392 orders from Part A. The positive target is cancelled; post-outcome refund and delivery duration are excluded. The API flags probability >= 0.57, selected from training out-of-fold costs.

## Held-out metrics by city

| City | Orders | Actual cancellations | Precision TP/flags | Recall TP/positives | PR AUC | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 17/95 (0.1789) | 17/33 (0.5152) | 0.2163 | 0.7964 |
| Mumbai | 525 | 29 | 20/109 (0.1835) | 20/29 (0.6897) | 0.3397 | 0.8014 |
| Delhi | 450 | 25 | 16/79 (0.2025) | 16/25 (0.6400) | 0.4475 | 0.7996 |
| Hyderabad | 426 | 29 | 19/78 (0.2436) | 19/29 (0.6552) | 0.3284 | 0.8266 |
| Pune | 473 | 41 | 24/89 (0.2697) | 24/41 (0.5854) | 0.4272 | 0.7883 |
| Overall | 2392 | 157 | 96/450 (0.2133) | 96/157 (0.6115) | 0.3284 | 0.8003 |

See the Part E report for false-positive rates and all denominators. Scores are not guaranteed calibrated; PR AUC is average precision. Small positive counts make segment metrics unstable. Synthetic data and one split limit generalisation; labels may reflect historical conditions. False positives can cause unwanted contact and false negatives missed support; monitor groups and outcomes, validate calibration and effectiveness, and provide a human override before deployment.

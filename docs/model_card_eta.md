# ETA model card

**Intended use:** order-time delivery-duration estimate in minutes for operational planning; not a guarantee or sole basis for decisions affecting customers. Saved Lasso pipeline uses order-time features and training-only restaurant frequencies. Training: 9568 synthetic cleaned training orders; held-out test: 2392 orders from the Part A split. The training target is delivery_time_min; estimates assume preparation time and rider load are available at prediction time. Post-outcome fields are excluded.

## Held-out metrics by city

| City | Orders | MAE (min) | RMSE (min) | R² |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 3.4706 | 4.6151 | 0.8974 |
| Mumbai | 525 | 3.5577 | 4.8187 | 0.8896 |
| Delhi | 450 | 3.3680 | 4.7442 | 0.8869 |
| Hyderabad | 426 | 3.4050 | 4.9227 | 0.8957 |
| Pune | 473 | 3.8281 | 5.4634 | 0.8754 |
| Overall | 2392 | 3.5294 | 4.9154 | 0.8889 |

## Limitations and ethics

Synthetic distributions and a single split do not represent production conditions; sample sizes differ and city-level errors are uncertain. Errors can affect expectations unevenly, so monitor actual outcomes and segments, communicate uncertainty and allow human correction. Do not use this estimate to penalize individuals. Test data were used for evaluation, not model selection.

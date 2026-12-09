# Part B - Cancellation risk

Positive means cancelled. Training counts: {0: 8942, 1: 626}; test counts: {0: 2235, 1: 157}. Never-cancel accuracy: 0.9344; no-skill PR AUC: 0.0656.
Accuracy is dominated by completed orders. ROC AUC can appear favorable despite many false positives; PR AUC focuses on the rare positive class.

## Training cross-validation

| model                  |   precision |    recall |        f1 |   pr_auc |   roc_auc |   pr_auc_std |
|:-----------------------|------------:|----------:|----------:|---------:|----------:|-------------:|
| XGBoost                |    0.166165 | 0.651759  | 0.264547  | 0.263803 |  0.778265 |    0.0288766 |
| logistic               |    0.510278 | 0.0526857 | 0.0949032 | 0.259647 |  0.778077 |    0.0342478 |
| SMOTE logistic         |    0.150704 | 0.682197  | 0.246763  | 0.250738 |  0.774708 |    0.029836  |
| weighted logistic      |    0.149018 | 0.674197  | 0.244     | 0.249115 |  0.77609  |    0.0303737 |
| weighted random forest |    0.198091 | 0.520762  | 0.286407  | 0.248559 |  0.766088 |    0.0452194 |

Selected XGBoost by mean training-fold PR AUC. Top-two difference 0.0042; top fold standard deviation 0.0289.

SMOTE, when available, runs inside the training fold after preprocessing. The test set is never resampled.

logistic at 0.5: confusion matrix [[2228, 7], [145, 12]]; precision 0.6316, recall 0.0764, F1 0.1364. Manual metric assertions passed.

|   probability |   class |
|--------------:|--------:|
|    0.0214918  |       0 |
|    0.212962   |       0 |
|    0.00985726 |       0 |
|    0.00714137 |       0 |
|    0.523455   |       1 |

weighted logistic at 0.5: confusion matrix [[1651, 584], [41, 116]]; precision 0.1657, recall 0.7389, F1 0.2707. Manual metric assertions passed.

|   probability |   class |
|--------------:|--------:|
|     0.204474  |       0 |
|     0.787248  |       1 |
|     0.121692  |       0 |
|     0.0896683 |       0 |
|     0.93869   |       1 |

Threshold 0.57: confusion matrix [[1881, 354], [61, 96]], precision 0.2133, recall 0.6115, F1 0.3163, cost INR 5280.10 per 1,000.

Threshold 0.50: confusion matrix [[1726, 509], [49, 108]], precision 0.1750, recall 0.6879, F1 0.2791, cost INR 5650.08 per 1,000.

Leakage demonstration ROC AUC: 0.9975. Refund and delivery duration are post-outcome fields and are excluded from the production feature set.

## Interpretable tree

unpruned: train PR AUC 1.0000; test PR AUC 0.0782. Root Gini assertion passed (0.122292).

pruned: train PR AUC 0.2136; test PR AUC 0.2102. Root Gini assertion passed (0.122292).

```
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- numeric__order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- numeric__order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- numeric__order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.27
|   |   |   |--- categorical__cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- categorical__cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0

```

The train-minus-test PR AUC gap changed from 0.9218 to 0.0034 with pruning.
Selected model held-out PR AUC: 0.3284.
The top two CV results are a near-tie using one top-model fold standard deviation.

## Leakage register

| Excluded field | Reason |
|---|---|
| order_id, customer_id | Raw identifiers |
| restaurant_id, order_ts | Replaced by restaurant and time features |
| is_value_outlier | Audit flag omitted from model inputs |
| cancelled | Target |
| refund_issued | Recorded after the outcome |
| delivery_time_min | Observed after the order-time decision |

Preparation time and rider load are retained as order-time operational estimates.

## XGBoost native exact TreeSHAP

Global importance across held-out orders, in log-odds units.

|                               |   Mean absolute SHAP value |
|:------------------------------|---------------------------:|
| numeric__rider_load           |                   0.435354 |
| numeric__distance_km          |                   0.415887 |
| categorical__payment_mode_cod |                   0.393561 |
| numeric__order_value_inr      |                   0.386124 |
| numeric__promo_used           |                   0.218896 |

### Highest risk (order 107570)

Base margin 0.000256. Base plus contributions 2.834049; model margin 2.834050. Additivity assertion passed.

|                                 |   Signed SHAP contribution |
|:--------------------------------|---------------------------:|
| numeric__distance_km            |                   0.811377 |
| categorical__weather_heavy_rain |                   0.70362  |
| categorical__payment_mode_cod   |                   0.524582 |

For this order the model attributes the largest changes to these inputs: distance_km raises the risk score, weather_heavy_rain raises the risk score, payment_mode_cod raises the risk score.

### Median risk (order 105048)

Base margin 0.000256. Base plus contributions -0.802149; model margin -0.802149. Additivity assertion passed.

|                                 |   Signed SHAP contribution |
|:--------------------------------|---------------------------:|
| numeric__rider_load             |                  -1.23662  |
| categorical__payment_mode_cod   |                   0.696276 |
| categorical__weather_heavy_rain |                   0.645097 |

For this order the model attributes the largest changes to these inputs: rider_load lowers the risk score, payment_mode_cod raises the risk score, weather_heavy_rain raises the risk score.

### Lowest risk (order 104266)

Base margin 0.000256. Base plus contributions -3.738045; model margin -3.738045. Additivity assertion passed.

|                               |   Signed SHAP contribution |
|:------------------------------|---------------------------:|
| numeric__rider_load           |                  -1.15104  |
| numeric__promo_used           |                  -0.795673 |
| numeric__restaurant_frequency |                  -0.498678 |

For this order the model attributes the largest changes to these inputs: rider_load lowers the risk score, promo_used lowers the risk score, restaurant_frequency lowers the risk score.

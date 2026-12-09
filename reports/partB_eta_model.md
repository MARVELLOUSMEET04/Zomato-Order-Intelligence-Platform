# Part B - ETA regression

Predict delivery_time_min in minutes at order time. The success criterion is test RMSE at least 30% below the training-mean baseline. Test results do not select models.

Training-only restaurant frequency counts use no target and are embedded in the pipeline. Preparation time and rider load are assumed available as operational estimates at prediction time.

| Excluded column | Reason |
|---|---|
| order_id | identifier |
| customer_id | identifier |
| restaurant_id | replaced by restaurant attributes and training frequency |
| order_ts | replaced by time features |
| delivery_time_min | target |
| cancelled | outcome unavailable at prediction |
| refund_issued | post-outcome leakage |
| is_value_outlier | Part A audit flag; avoid redundant derived input |

Linear matrix rank including intercept: 31 of 31 columns.

Largest linear coefficients in minutes. Numeric coefficients are per training standard deviation. Weather dummy coefficients compare with clear weather, holding other inputs fixed.

|                                 |   minutes per standard deviation or category contrast |
|:--------------------------------|------------------------------------------------------:|
| categorical__weather_heavy_rain |                                               14.0766 |
| numeric__distance_km            |                                               11.3176 |
| categorical__weather_rain       |                                                6.0256 |

## KNN five-fold CV

|   k |   mean RMSE |
|----:|------------:|
|   3 |     7.7212  |
|   5 |     7.27457 |
|   7 |     7.11888 |
|   9 |     7.04504 |
|  11 |     6.99457 |
|  13 |     6.9828  |
|  15 |     6.97635 |
|  17 |     6.97369 |
|  19 |     6.98472 |
|  21 |     6.99515 |
|  23 |     7.00804 |
|  25 |     7.02681 |
|  27 |     7.04532 |
|  29 |     7.06035 |
|  31 |     7.072   |

Selected alpha for ridge by training CV: 1.9307.

## ridge alpha grid

|         alpha |   CV RMSE |
|--------------:|----------:|
|   0.0001      |   4.79614 |
|   0.000719686 |   4.79614 |
|   0.00517947  |   4.79614 |
|   0.0372759   |   4.79614 |
|   0.26827     |   4.79613 |
|   1.9307      |   4.79613 |
|  13.895       |   4.79831 |
| 100           |   4.86883 |

Selected alpha for lasso by training CV: 0.00517947.

## lasso alpha grid

|         alpha |   CV RMSE |
|--------------:|----------:|
|   0.0001      |   4.79609 |
|   0.000719686 |   4.79578 |
|   0.00517947  |   4.79404 |
|   0.0372759   |   4.7987  |
|   0.26827     |   5.15315 |
|   1.9307      |   6.93395 |
|  13.895       |  14.5551  |
| 100           |  14.5551  |

Lasso set 4 coefficients to zero: numeric__hour_sin, categorical__city_Mumbai, categorical__cuisine_Pizza, categorical__distance_band_short. A zero dummy indicates no difference from its baseline. L1 regularisation can force exact zeros; Ridge's L2 penalty generally only shrinks coefficients.

Selected alpha for elastic_net by training CV: 0.000719686.

## elastic_net alpha grid

|         alpha |   CV RMSE |
|--------------:|----------:|
|   0.0001      |   4.7961  |
|   0.000719686 |   4.79599 |
|   0.00517947  |   4.80048 |
|   0.0372759   |   4.92685 |
|   0.26827     |   5.60492 |
|   1.9307      |   8.76536 |
|  13.895       |  14.1232  |
| 100           |  14.5551  |

Randomized forest search evaluated 20 sampled configurations; best parameters: `{'model__n_estimators': 100, 'model__min_samples_leaf': 1, 'model__max_depth': 12}`.

Forest OOB R²: 0.8653; fixed validation R²: 0.8625.

Impurity importance:

|                        |   importance |
|:-----------------------|-------------:|
| numeric__distance_km   |    0.675088  |
| numeric__prep_time_min |    0.150421  |
| numeric__distance_rain |    0.0587077 |
| numeric__rider_load    |    0.0244892 |
| numeric__peak_hour     |    0.0233124 |

Permutation importance of original columns:

|               |   RMSE increase |
|:--------------|----------------:|
| distance_km   |       10.9264   |
| prep_time_min |        3.36776  |
| weather       |        2.46693  |
| order_ts      |        0.818682 |
| rider_load    |        0.660607 |

The methods can disagree because correlated inputs share predictive information and impurity importance favors frequently split variables.

XGBoost stopped on the fixed ETA validation split. Best iteration 261 (zero-based), using 262 trees for CV and any final refit.

## Final evaluation

Selected lasso by CV. Baseline RMSE 14.7496; final RMSE 4.9154, MAE 3.5294, R² 0.8889. Reduction: 66.7%.
Residual mean -0.0447, standard deviation 4.9162 minutes.

### By city

| city      |   count |   residual_std |    RMSE |
|:----------|--------:|---------------:|--------:|
| Bengaluru |     518 |        4.6194  | 4.61511 |
| Delhi     |     450 |        4.74795 | 4.74424 |
| Hyderabad |     426 |        4.92812 | 4.92272 |
| Mumbai    |     525 |        4.82333 | 4.81874 |
| Pune      |     473 |        5.45853 | 5.46336 |

### By band

| band             |   count |   residual_std |     RMSE |
|:-----------------|--------:|---------------:|---------:|
| distance missing |      91 |       13.8449  | 13.804   |
| long >6          |     485 |        5.23581 |  5.23042 |
| medium 3-6       |     866 |        4.15492 |  4.15262 |
| short <=3        |     950 |        3.58874 |  3.5912  |

A typical ETA misses by about 3.5 minutes on average. Residual spread is wider for long trips (5.24 min) than short trips (3.59 min), which helps determine whether distance-specific ETA ranges would be useful.
ETAs are least reliable in the 'distance missing' group by residual standard deviation. Performance on synthetic orders may differ from live traffic and dispatch conditions.

Saved model SHA-256: `a38535d4d486f3fe8e1aba37856ab4e70f243378a1910f8e4a827124606446c7`; size 3436 bytes. Never load a model file from an untrusted source.

# Part C - Customer intelligence

## Customer segmentation

StandardScaler fitted to all 1,800 customers; Euclidean K-Means uses 10 initialisations and seed 42. Dunn is the minimum point-to-point distance across clusters divided by the maximum point-to-point distance within any cluster, on standardized features.

|        K |   Within-cluster sum of squares |   Dunn index |
|---------:|--------------------------------:|-------------:|
| 2.000000 |                     3587.042519 |     0.174048 |
| 3.000000 |                      900.642647 |     0.334182 |
| 4.000000 |                      811.790502 |     0.010842 |
| 5.000000 |                      741.751326 |     0.013770 |
| 6.000000 |                      702.148664 |     0.028165 |
| 7.000000 |                      667.213076 |     0.028165 |

Choose K=3: the largest reduction after K=2 is to K=3 (2686.40); later reductions are much smaller. Dunn also peaks at K=3 (0.334182), supporting the elbow and more separated groups.

|   Segment | Name                         |   Size |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | Action                                                           |
|----------:|:-----------------------------|-------:|-----------------:|----------------------:|--------------:|-------------------:|:-----------------------------------------------------------------|
|         0 | High-value late-night diners |    338 |            5.076 |               647.268 |         0.150 |              0.402 | Offer a late-night bundle with participating restaurants.        |
|         1 | Occasional value diners      |    842 |            3.063 |               280.618 |         0.101 |              0.054 | Send a modest second-order incentive to encourage another order. |
|         2 | Frequent promotion seekers   |    620 |            9.008 |               421.314 |         0.451 |              0.097 | Offer a targeted loyalty reward after a repeat order.            |

PCA is fitted to the same standardized features. The first 3 components retain at least 95% of variance.

|   Component |   Explained variance ratio |
|------------:|---------------------------:|
| 1.000000000 |                0.534105293 |
| 2.000000000 |                0.404573496 |
| 3.000000000 |                0.033699143 |
| 4.000000000 |                0.027622068 |

Centroids are the chosen standardized K-Means centers transformed by PCA:

|   Segment |       PC1 |       PC2 |
|----------:|----------:|----------:|
|  0.000000 |  1.433960 |  2.230463 |
|  1.000000 | -1.510578 |  0.039807 |
|  2.000000 |  1.269723 | -1.270023 |

PCA captures linear variance, so it can miss nonlinear customer structure. The first two coordinates omit the remaining variance and can conceal separation present in other components.

## Anomaly detection

The 11,960 clean Part A train and test orders are combined; missing numeric inputs are filled with medians calculated on the combined orders. The z-score uses the population standard deviation; the IQR fences are -583.50 and 2052.50 INR. Truth IDs are used only for scoring; 120 of 120 truth IDs occur in the cleaned orders.

| Method                  |   Flagged |   True positives |   Precision |   Recall |       F1 |
|:------------------------|----------:|-----------------:|------------:|---------:|---------:|
| Absolute z > 3          |       120 |              120 |    1.000000 | 1.000000 | 1.000000 |
| 1.5 x IQR               |       156 |              120 |    0.769231 | 1.000000 | 0.869565 |
| Isolation Forest (0.01) |       120 |              117 |    0.975000 | 0.975000 | 0.975000 |

Isolation Forest uses the five specified numeric features and seed 42. Contamination changes the decision threshold.

|   Contamination |   Flagged |   True positives |   Precision |   Recall |       F1 |
|----------------:|----------:|-----------------:|------------:|---------:|---------:|
|        0.005000 |        60 |               60 |    1.000000 | 0.500000 | 0.666667 |
|        0.010000 |       120 |              117 |    0.975000 | 0.975000 | 0.975000 |
|        0.020000 |       240 |              120 |    0.500000 | 1.000000 | 0.666667 |

Recommend the z-score rule for this labeled dataset: it flags 120 orders with precision 1.000, recall 1.000, and F1 1.000, exceeding the other methods. Z-scores can fail on strongly skewed values, and many extremes can inflate the mean and standard deviation, masking anomalies. Part A's imputed training basket-value skewness is 10.577801, so strong skew is present, but the perfect recall here does not demonstrate masking. Monitor performance on future labeled orders as the distribution changes.

## Restaurant recommendations

The 2,996 by 80 user-restaurant matrix has 19,694 observed ratings and sparsity 91.783211%. A random 20% rating holdout (seed 42) leaves 15,755 training and 3,939 test ratings. User means and cosine similarities of user-mean-centered restaurant columns (unrated entries set to zero) are fitted on training ratings only.

| Predictor | Held-out RMSE |
|:--|--:|
| Global training mean | 1.175105 |
| Item-based | 1.005450 |

The item-based method has lower RMSE on this split. At 91.78% sparsity, few shared ratings support each similarity, limiting its reliability despite the improvement.

For a target restaurant, take at most 10 positively similar restaurants the user rated, ordering equal similarities by smaller restaurant ID. Add their similarity-weighted centered ratings divided by the sum of absolute similarities to the user's training mean; use that mean with no positive neighbor and the global training mean for a user with no training ratings. No rating clipping is applied.

The following lists refit on all ratings, exclude every already-rated restaurant, and sort predicted scores after rounding to six decimals, breaking ties by smaller restaurant ID.

|     User |     Rank |   Restaurant |   Predicted rating |
|---------:|---------:|-------------:|-------------------:|
| 1.000000 | 1.000000 |    71.000000 |           2.469076 |
| 1.000000 | 2.000000 |    58.000000 |           2.343936 |
| 1.000000 | 3.000000 |    56.000000 |           2.288605 |
| 1.000000 | 4.000000 |    46.000000 |           2.282392 |
| 1.000000 | 5.000000 |     6.000000 |           2.278685 |
| 2.000000 | 1.000000 |    42.000000 |           4.781524 |
| 2.000000 | 2.000000 |    68.000000 |           4.723649 |
| 2.000000 | 3.000000 |    10.000000 |           4.698831 |
| 2.000000 | 4.000000 |     8.000000 |           4.680101 |
| 2.000000 | 5.000000 |    59.000000 |           4.644614 |
| 3.000000 | 1.000000 |     1.000000 |           4.000000 |
| 3.000000 | 2.000000 |    11.000000 |           4.000000 |
| 3.000000 | 3.000000 |    12.000000 |           4.000000 |
| 3.000000 | 4.000000 |    13.000000 |           4.000000 |
| 3.000000 | 5.000000 |    14.000000 |           4.000000 |

Recommender assertions passed: exclusion and final ordering for all three lists, smaller-ID neighbor tie-breaking at the ten-neighbor cutoff, rounded-score tie-breaking, and both fallback paths.

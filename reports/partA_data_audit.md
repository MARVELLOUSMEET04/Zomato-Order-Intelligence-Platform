# Part A - Data audit

## Cleaning log

| Step                                      |   Rows |   Missing cells |
|:------------------------------------------|-------:|----------------:|
| raw                                       |  12400 |            1245 |
| cleaning step 1: remove exact duplicates  |  12000 |            1200 |
| cleaning step 2: standardise strings      |  12000 |            1440 |
| cleaning step 3: correct types            |  12000 |            1440 |
| cleaning step 4: remove impossible values |  11960 |            1437 |
| Flag outliers (train)                     |   9568 |            1148 |
| Flag outliers (test)                      |   2392 |             289 |
| Impute (train)                            |   9568 |               0 |
| Impute (test)                             |   2392 |               0 |

## Split and imputation

Stratification by cancellation with seed 42 split 11,960 clean orders into 9,568 training and 2,392 held-out orders.
Training-only quartiles were 404.00 and 1066.00 INR. The fences [-589.00, 2059.00] flagged 124 training and 30 test orders, all retained.
Training medians and weather mode (clear) filled missing values in both splits.

## Pandas and NumPy checks

Maximum absolute differences were 3.55e-15 for the city percentages and 1.07e-13 for the city-weather means. Both joins matched all training orders.

| city      | weather    |   mean_delivery_time |   order_count |   cancellation_rate |
|:----------|:-----------|---------------------:|--------------:|--------------------:|
| Bengaluru | clear      |              51.683  |          1332 |           0.0593093 |
| Bengaluru | heavy_rain |              65.6164 |           140 |           0.164286  |
| Bengaluru | rain       |              57.9879 |           420 |           0.052381  |
| Delhi     | clear      |              51.3877 |          1304 |           0.0521472 |
| Delhi     | heavy_rain |              64.7141 |           149 |           0.134228  |
| Delhi     | rain       |              57.2132 |           409 |           0.0464548 |
| Hyderabad | clear      |              51.418  |          1249 |           0.0568455 |
| Hyderabad | heavy_rain |              65.8387 |           119 |           0.117647  |
| Hyderabad | rain       |              56.6504 |           365 |           0.0630137 |
| Mumbai    | clear      |              51.4955 |          1502 |           0.0732357 |
| Mumbai    | heavy_rain |              64.6113 |           186 |           0.134409  |
| Mumbai    | rain       |              58.1499 |           431 |           0.0742459 |
| Pune      | clear      |              51.6214 |          1372 |           0.0510204 |
| Pune      | heavy_rain |              67.6938 |           162 |           0.160494  |
| Pune      | rain       |              57.2152 |           428 |           0.0560748 |

| city      |   pct_over_60 |
|:----------|--------------:|
| Bengaluru |       30.2854 |
| Delhi     |       30.7197 |
| Hyderabad |       29.1979 |
| Mumbai    |       30.1085 |
| Pune      |       30.0204 |

## Exploratory analysis

|                   |    Before |   After log1p |
|:------------------|----------:|--------------:|
| delivery_time_min |  0.717260 |     -0.073006 |
| order_value_inr   | 10.577801 |      0.674052 |

|               |   Signed Pearson correlation with delivery time |
|:--------------|------------------------------------------------:|
| distance_km   |                                        0.782005 |
| prep_time_min |                                        0.370282 |
| rider_load    |                                        0.191450 |

| Dimension    | Finding                                                                                |   Affected orders | Step                                  |
|:-------------|:---------------------------------------------------------------------------------------|------------------:|:--------------------------------------|
| Accuracy     | 25 zero-item and 15 negative-distance orders                                           |                40 | Remove impossible values              |
| Completeness | 1440 missing cells, including text NA weather                                          |              1382 | Standardise strings, then impute      |
| Consistency  | 2400 day-first dates, 1438 noncanonical city strings, and 1200 formatted basket values |              4408 | Standardise strings and correct types |
| Timeliness   | Timestamps outside the January to April 2026 window                                    |                 0 | Validate parsed timestamps            |

## Hypothesis tests

- Shapiro-Wilk (clear, n=500). H₀: delivery times are normally distributed. H₁: they depart from normality. W=0.965823, p=2.17467e-09, α=0.05. We reject H₀.
- Shapiro-Wilk (rain, n=500). H₀: delivery times are normally distributed. H₁: they depart from normality. W=0.982344, p=9.23174e-06, α=0.05. We reject H₀.
- Mann-Whitney U. At least one sample rejects normality. H₀: the clear and rain delivery-time distributions are equal. H₁: they differ. Statistic=89128.500000, p=3.99596e-15, α=0.05. Delivery times differ between clear and rainy weather.
- Kruskal-Wallis. H₀: all five cities have equal delivery-time distributions. H₁: at least one differs. Statistic=2.993592, p=0.558898, α=0.05. The sample gives insufficient evidence for city-specific delivery times.
- Chi-square independence. H₀: payment mode and cancellation are independent. H₁: they are associated. χ²=182.224912, df=3, p=2.91723e-39, α=0.05. Cancellation rates differ by payment mode. An association alone cannot establish causation.

### Observed payment and cancellation frequencies

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected frequencies under independence

| payment_mode   |        0 |       1 |
|:---------------|---------:|--------:|
| card           | 1810.269 | 126.731 |
| cod            | 1701.858 | 119.142 |
| upi            | 4577.541 | 320.459 |
| wallet         |  852.331 |  59.669 |

### Mean delivery time

The normal-approximation 95% confidence interval is [53.624911, 54.208304] minutes using the sample mean plus or minus 1.96 times its standard error.
Across repeated samples, approximately 95% of intervals built this way would cover the population mean.
For the weather comparison, a Type I error means reporting a difference when none exists. A Type II error means missing a real difference.

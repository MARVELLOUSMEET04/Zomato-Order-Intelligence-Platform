"""Reproduce Part A from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import MISSING_COLUMNS, clean_orders, flag_outliers, hypothesis_tests, impute_train_test, merged_training_table, validate_cleaned


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "partA_data_audit.md"


def format_hypotheses(tests):
    alpha = 0.05
    weather = tests["comparison"]
    city = tests["city_test"]
    chi2, chi_p, dof, _ = tests["chi_square"]
    normal = tests["normal"]
    weather_test = "Welch t-test" if normal else "Mann-Whitney U"
    city_test = "One-way ANOVA" if normal else "Kruskal-Wallis"
    endpoint = "means" if normal else "delivery-time distributions"
    lines = []
    for label in ("clear", "rain"):
        result = tests[f"shapiro_{label}"]
        decision = "reject" if result.pvalue < alpha else "fail to reject"
        lines.append(
            f"- Shapiro-Wilk ({label}, n=500). H₀: delivery times are normally distributed. "
            f"H₁: they depart from normality. W={result.statistic:.6f}, p={result.pvalue:.6g}, "
            f"α={alpha}. We {decision} H₀."
        )
    reason = "Both samples pass the normality check" if normal else "At least one sample rejects normality"
    weather_decision = "Delivery times differ between clear and rainy weather." if weather.pvalue < alpha else "The sample gives insufficient evidence of a weather difference."
    city_decision = "At least one city differs in delivery time." if city.pvalue < alpha else "The sample gives insufficient evidence for city-specific delivery times."
    chi_decision = "Cancellation rates differ by payment mode. An association alone cannot establish causation." if chi_p < alpha else "The sample gives insufficient evidence that cancellation depends on payment mode."
    return lines + [
        f"- {weather_test}. {reason}. H₀: the clear and rain {endpoint} are equal. "
        f"H₁: they differ. Statistic={weather.statistic:.6f}, p={weather.pvalue:.6g}, α={alpha}. {weather_decision}",
        f"- {city_test}. H₀: all five cities have equal {endpoint}. H₁: at least one differs. "
        f"Statistic={city.statistic:.6f}, p={city.pvalue:.6g}, α={alpha}. {city_decision}",
        f"- Chi-square independence. H₀: payment mode and cancellation are independent. "
        f"H₁: they are associated. χ²={chi2:.6f}, df={dof}, p={chi_p:.6g}, α={alpha}. {chi_decision}",
    ]


def main():
    raw = pd.read_csv(ROOT / "data/orders.csv", keep_default_na=False, na_values=[""])
    audit = []
    cleaned = clean_orders(raw, audit)
    validate_cleaned(cleaned)
    train, test = train_test_split(cleaned, test_size=0.2, random_state=42, stratify=cleaned["cancelled"])
    train, test, fences = flag_outliers(train, test)
    train_imp, test_imp, impute_info = impute_train_test(train, test)
    train.to_csv(ROOT / "data/train.csv", index=False)
    test.to_csv(ROOT / "data/test.csv", index=False)
    train_imp.to_csv(ROOT / "data/train_imputed.csv", index=False)
    test_imp.to_csv(ROOT / "data/test_imputed.csv", index=False)

    merged = merged_training_table(train_imp)
    grouped = merged.groupby(["city", "weather"], observed=True).agg(mean_delivery_time=("delivery_time_min", "mean"), order_count=("order_id", "size"), cancellation_rate=("cancelled", "mean")).reset_index()
    city_pct = merged.assign(over_60=merged.delivery_time_min > 60).groupby("city", observed=True).over_60.mean().mul(100).reset_index(name="pct_over_60")
    cities, weathers = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"], ["clear", "rain", "heavy_rain"]
    eta = merged.delivery_time_min.to_numpy()
    city_mask = merged.city.to_numpy()[:, None] == np.asarray(cities)
    weather_mask = merged.weather.to_numpy()[:, None] == np.asarray(weathers)
    group_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    matrix = (eta[:, None, None] * group_mask).sum(axis=0) / group_mask.sum(axis=0)
    numpy_pct = 100 * ((eta > 60)[:, None] & city_mask).sum(axis=0) / city_mask.sum(axis=0)
    pandas_matrix = grouped.pivot(index="city", columns="weather", values="mean_delivery_time").reindex(index=cities, columns=weathers).to_numpy()
    np.testing.assert_allclose(matrix, pandas_matrix, atol=1e-6, rtol=0)
    np.testing.assert_allclose(numpy_pct, city_pct.set_index("city").loc[cities, "pct_over_60"], atol=1e-6, rtol=0)
    pct_diff = float(np.max(np.abs(numpy_pct - city_pct.set_index("city").reindex(cities)["pct_over_60"].to_numpy())))
    matrix_diff = float(np.nanmax(np.abs(matrix - pandas_matrix)))
    tests = hypothesis_tests(train_imp)

    numeric = train_imp.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)["delivery_time_min"].drop(["delivery_time_min", "order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued"])
    corr = corr.loc[corr.abs().nlargest(3).index]
    skew = {"delivery_time_min": (train_imp.delivery_time_min.skew(), np.log1p(train_imp.delivery_time_min).skew()), "order_value_inr": (train_imp.order_value_inr.skew(), np.log1p(train_imp.order_value_inr).skew())}
    dedup = raw.drop_duplicates()
    zero_items = dedup["items"].eq(0)
    negative_distance = dedup["distance_km"].lt(0)
    missing = dedup[MISSING_COLUMNS].isna()
    missing["weather"] |= dedup["weather"].eq("NA")
    city_variants = dedup.city.ne(dedup.city.str.strip().str.title()) | dedup.city.eq("Bangalore")
    alternate_dates = dedup.order_ts.str.contains("/", regex=False)
    currency_text = dedup.order_value_inr.str.startswith("INR ")
    for label, frame in [
        ("Flag outliers (train)", train), ("Flag outliers (test)", test),
        ("Impute (train)", train_imp), ("Impute (test)", test_imp),
    ]:
        audit.append((label, len(frame), int(frame[MISSING_COLUMNS].isna().sum().sum())))

    quality = [
        ("Accuracy", f"{zero_items.sum()} zero-item and {negative_distance.sum()} negative-distance orders",
         int((zero_items | negative_distance).sum()), "Remove impossible values"),
        ("Completeness", f"{int(missing.sum().sum())} missing cells, including text NA weather",
         int(missing.any(axis=1).sum()), "Standardise strings, then impute"),
        ("Consistency", f"{alternate_dates.sum()} day-first dates, {city_variants.sum()} noncanonical city strings, "
         f"and {currency_text.sum()} formatted basket values",
         int((alternate_dates | city_variants | currency_text).sum()), "Standardise strings and correct types"),
        ("Timeliness", "Timestamps outside the January to April 2026 window", 0, "Validate parsed timestamps"),
    ]
    skew_table = pd.DataFrame.from_dict(skew, orient="index", columns=["Before", "After log1p"])
    observed = tests["contingency"]
    expected = pd.DataFrame(tests["expected"], index=observed.index, columns=observed.columns)
    report = [
        "# Part A - Data audit", "", "## Cleaning log", "",
        pd.DataFrame(audit, columns=["Step", "Rows", "Missing cells"]).to_markdown(index=False),
        "", "## Split and imputation", "",
        f"Stratification by cancellation with seed 42 split {len(cleaned):,} clean orders into "
        f"{len(train):,} training and {len(test):,} held-out orders.",
        f"Training-only quartiles were {fences['q1']:.2f} and {fences['q3']:.2f} INR. "
        f"The fences [{fences['low']:.2f}, {fences['high']:.2f}] flagged "
        f"{train.is_value_outlier.sum()} training and {test.is_value_outlier.sum()} test orders, all retained.",
        f"Training medians and weather mode ({impute_info['weather_mode']}) filled missing values in both splits.",
        "", "## Pandas and NumPy checks", "",
        f"Maximum absolute differences were {pct_diff:.3g} for the city percentages and "
        f"{matrix_diff:.3g} for the city-weather means. Both joins matched all training orders.",
        "", grouped.to_markdown(index=False), "", city_pct.to_markdown(index=False),
        "", "## Exploratory analysis", "", skew_table.to_markdown(floatfmt=".6f"),
        "", corr.to_frame("Signed Pearson correlation with delivery time").to_markdown(floatfmt=".6f"),
        "", pd.DataFrame(quality, columns=["Dimension", "Finding", "Affected orders", "Step"]).to_markdown(index=False),
        "", "## Hypothesis tests", "",
        *format_hypotheses(tests),
        "", "### Observed payment and cancellation frequencies", "", observed.to_markdown(),
        "", "### Expected frequencies under independence", "", expected.to_markdown(floatfmt=".3f"),
        "", "### Mean delivery time", "",
        f"The normal-approximation 95% confidence interval is [{tests['ci'][0]:.6f}, {tests['ci'][1]:.6f}] minutes "
        "using the sample mean plus or minus 1.96 times its standard error.",
        "Across repeated samples, approximately 95% of intervals built this way would cover the population mean.",
        "For the weather comparison, a Type I error means reporting a difference when none exists. "
        "A Type II error means missing a real difference.", "",
    ]
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text("\n".join(report), encoding="utf-8")
    print(f"cleaned rows: {len(cleaned)}")
    print(f"outlier flags: train={int(train.is_value_outlier.sum())}, test={int(test.is_value_outlier.sum())}")
    print(f"numpy/pandas max differences: percentage={pct_diff:.12g}, matrix={matrix_diff:.12g}")
    print(f"train/test missing after imputation: {int(train_imp.isna().sum().sum())}/{int(test_imp.isna().sum().sum())}")


if __name__ == "__main__":
    main()

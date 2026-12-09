"""Part A cleaning, validation, splitting, and training-only audit helpers."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

MISSING_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def _missing_count(df):
    return int(df[MISSING_COLUMNS].isna().sum().sum())


def clean_orders(df, audit_rows=None):
    """Apply the four required cleaning steps in the specified order."""
    audit_rows = [] if audit_rows is None else audit_rows
    audit_rows.append(("raw", len(df), _missing_count(df)))
    df = df.drop_duplicates(keep="first").copy()
    audit_rows.append(("cleaning step 1: remove exact duplicates", len(df), _missing_count(df)))
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].astype("string").str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace("NA", pd.NA)
    audit_rows.append(("cleaning step 2: standardise strings", len(df), _missing_count(df)))
    df["order_value_inr"] = (df["order_value_inr"].astype("string").str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip().astype(float))
    year_first = df["order_ts"].astype("string").str.match(r"^\d{4}-")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed.loc[year_first] = pd.to_datetime(df.loc[year_first, "order_ts"], format="%Y-%m-%d %H:%M")
    parsed.loc[~year_first] = pd.to_datetime(df.loc[~year_first, "order_ts"], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    audit_rows.append(("cleaning step 3: correct types", len(df), _missing_count(df)))
    df = df[(df["items"] != 0) & (df["distance_km"].isna() | (df["distance_km"] >= 0))].copy()
    audit_rows.append(("cleaning step 4: remove impossible values", len(df), _missing_count(df)))
    return df


def validate_cleaned(df):
    assert not df.duplicated().any()
    assert set(df["city"].dropna().unique()) == EXPECTED_CITIES
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert df["order_ts"].between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30 23:59")).all()
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])


def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    train["is_value_outlier"] = ((train["order_value_inr"] < low) | (train["order_value_inr"] > high)).astype(int)
    test["is_value_outlier"] = ((test["order_value_inr"] < low) | (test["order_value_inr"] > high)).astype(int)
    return train, test, {"q1": q1, "q3": q3, "low": low, "high": high}


def impute_train_test(train, test):
    train, test = train.copy(), test.copy()
    numeric = train.select_dtypes(include=[np.number]).columns
    medians = train[numeric].median()
    for col in numeric:
        train[col] = train[col].fillna(medians[col])
        test[col] = test[col].fillna(medians[col])
    weather_mode = train["weather"].mode(dropna=True).iloc[0]
    train["weather"] = train["weather"].fillna(weather_mode)
    test["weather"] = test["weather"].fillna(weather_mode)
    assert train.isna().sum().sum() == 0
    assert test.isna().sum().sum() == 0
    return train, test, {"numeric_medians": medians.to_dict(), "weather_mode": weather_mode}


def merged_training_table(train_imputed):
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv").drop(columns=["city"])
    merged = train_imputed.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
    assert not (merged["_merge_restaurant"] == "left_only").any()
    assert not (merged["_merge_customer"] == "left_only").any()
    return merged


def hypothesis_tests(df):
    clear = df.loc[df.weather == "clear", "delivery_time_min"].sample(500, random_state=42)
    rain = df.loc[df.weather == "rain", "delivery_time_min"].sample(500, random_state=42)
    shapiro_clear = stats.shapiro(clear)
    shapiro_rain = stats.shapiro(rain)
    normal = shapiro_clear.pvalue >= 0.05 and shapiro_rain.pvalue >= 0.05
    comparison = stats.ttest_ind(clear, rain, equal_var=False) if normal else stats.mannwhitneyu(clear, rain, alternative="two-sided")
    city_groups = [g["delivery_time_min"].to_numpy() for _, g in df.groupby("city", observed=True)]
    city_test = stats.f_oneway(*city_groups) if normal else stats.kruskal(*city_groups)
    contingency = pd.crosstab(df["payment_mode"], df["cancelled"])
    chi = stats.chi2_contingency(contingency)
    mean = df["delivery_time_min"].mean()
    ci = (mean - 1.96 * df["delivery_time_min"].std(ddof=1) / np.sqrt(len(df)), mean + 1.96 * df["delivery_time_min"].std(ddof=1) / np.sqrt(len(df)))
    return {"shapiro_clear": shapiro_clear, "shapiro_rain": shapiro_rain, "comparison": comparison, "normal": normal, "city_test": city_test, "contingency": contingency, "expected": chi[3], "chi_square": chi, "ci": ci}

"""Shared order-time features and preprocessing for the predictive models."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used", "restaurant_frequency", "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "peak_hour", "distance_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


def build_features(df, freq_counts):
    """Create features using only fields available at the order-time decision."""
    df = df.copy()
    restaurants = pd.read_csv(ROOT / "data" / "restaurants.csv")
    df = df.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one", sort=False)
    hour = pd.to_datetime(df["order_ts"]).dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["peak_hour"] = hour.between(19, 21).astype(int)
    df["restaurant_frequency"] = df["restaurant_id"].map(freq_counts).fillna(0)
    df["distance_rain"] = df["distance_km"] * df["weather"].isin(["rain", "heavy_rain"]).astype(int)
    df["distance_band"] = pd.cut(df["distance_km"], [-np.inf, 3, 6, np.inf], labels=["short", "medium", "long"]).astype(object)
    return df[NUMERIC + CATEGORICAL]


def make_pipeline(model, freq_counts, linear=False):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore"))])
    prep = ColumnTransformer([("numeric", numeric, NUMERIC), ("categorical", categorical, CATEGORICAL)])
    return Pipeline([("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})), ("preprocess", prep), ("model", model)])

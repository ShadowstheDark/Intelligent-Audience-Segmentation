"""Feature preparation: type coercion, missing-value fill, range checks, and feature selection.

Fill values are learned once on the training data (`fit_fill_values`) and stored in the model
bundle, so scoring later reuses the exact same medians/modes instead of recomputing them.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

import pandas as pd

FEATURE_SET_VERSION = "reduced_14_v2"

FEATURE_COLS: List[str] = [
    "purchase_frequency",
    "price_sensitivity",
    "promotion_response_rate",
    "basket_size_avg",
    "brand_loyalty_score",
    "premium_preference_score",
    "referral_count",
    "engagement_score",
    "total_purchases",
    "total_spend",
    "total_time_spent_minutes",
    "cart_abandonment_rate",
    "review_participation_rate",
    "days_since_purchase",
]

TIMESTAMP_COLS: List[str] = [
    "registration_timestamp",
    "last_purchase_timestamp",
    "create_timestamp",
    "update_timestamp",
]

MEDIAN_FILL_COLS: List[str] = [
    "browse_depth",
    "email_engagement_rate",
    "price_sensitivity",
    "promotion_response_rate",
    "brand_loyalty_score",
    "premium_preference_score",
    "cart_abandonment_rate",
    "review_participation_rate",
    "predicted_clv_12m",
]

MODE_FILL_COLS: List[str] = ["income_level", "primary_interests"]

RATE_COLS: List[str] = [
    "email_engagement_rate",
    "price_sensitivity",
    "promotion_response_rate",
    "churn_probability",
    "cart_abandonment_rate",
    "review_participation_rate",
]

NON_NEGATIVE_COLS: List[str] = [
    "customer_lifetime_value",
    "total_spend",
    "total_purchases",
    "total_time_spent_minutes",
    "purchase_frequency",
    "days_since_purchase",
]


class DataQualityError(ValueError):
    """Raised when customer data violates a range or consistency rule."""


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in TIMESTAMP_COLS:
        if col in out.columns:
            out[col] = pd.to_datetime(out[col])
    return out


def fit_fill_values(df: pd.DataFrame) -> Dict[str, object]:
    """Learn medians (numeric) and modes (categorical) from training data."""
    values: Dict[str, object] = {}
    for col in MEDIAN_FILL_COLS:
        if col in df.columns:
            values[col] = float(df[col].median())
    for col in MODE_FILL_COLS:
        if col in df.columns:
            values[col] = df[col].mode().iloc[0]
    return values


def apply_fill_values(df: pd.DataFrame, fill_values: Mapping[str, object]) -> pd.DataFrame:
    out = df.copy()
    for col, value in fill_values.items():
        if col in out.columns:
            out[col] = out[col].fillna(value)
    return out


def validate_ranges(df: pd.DataFrame) -> None:
    """Raise DataQualityError listing every rule the frame breaks."""
    problems: List[str] = []

    if "age" in df.columns:
        n = int(((df["age"] < 0) | (df["age"] > 120)).sum())
        if n:
            problems.append(f"age outside 0-120: {n} rows")

    for col in NON_NEGATIVE_COLS:
        if col in df.columns:
            n = int((df[col] < 0).sum())
            if n:
                problems.append(f"{col} negative: {n} rows")

    for col in RATE_COLS:
        if col in df.columns:
            n = int(((df[col] < 0) | (df[col] > 1)).sum())
            if n:
                problems.append(f"{col} outside 0-1: {n} rows")

    if {"total_spend", "total_purchases"} <= set(df.columns):
        n = int(((df["total_spend"] == 0) & (df["total_purchases"] > 0)).sum())
        if n:
            problems.append(f"total_spend is 0 but total_purchases > 0: {n} rows")

    if "subject_id" in df.columns and df["subject_id"].duplicated().any():
        problems.append("duplicate subject_id values")

    if problems:
        raise DataQualityError("; ".join(problems))


def clean(
    df: pd.DataFrame, fill_values: Optional[Mapping[str, object]] = None
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Parse, fill, and validate. Pass `fill_values` from a saved bundle when scoring."""
    out = parse_timestamps(df)
    learned = dict(fill_values) if fill_values is not None else fit_fill_values(out)
    out = apply_fill_values(out, learned)
    validate_ranges(out)
    return out, learned


def build_matrix(df: pd.DataFrame, feature_cols: Optional[List[str]] = None) -> pd.DataFrame:
    """Select the clustering columns; fails loudly if any are missing or still null."""
    cols = feature_cols or FEATURE_COLS
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing feature columns: {missing}")
    X = df[cols].astype(float)
    if X.isna().any().any():
        nulls = X.columns[X.isna().any()].tolist()
        raise DataQualityError(f"Null values remain in feature columns: {nulls}")
    return X

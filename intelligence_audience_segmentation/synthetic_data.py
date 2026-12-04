"""
Synthetic customer dataset generator and PostgreSQL bulk loader for IA-US-01.

Generates realistic customer_features rows (default 25,000, configurable 10,000–100,000)
across 6 hidden Pega CDH-aligned personas with realistic correlations, valid bounds,
and controlled missingness (~1.5%–2% NULLs on nullable columns).

Strictly populates ONLY `app_data.customer_features` (leaving `segment_predictions`
and `model_versions` untouched for the segmentation job).
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from intelligence_audience_segmentation.config import (
    DatabaseConfig,
    SyntheticDataConfig,
    db_connection_scope,
    get_config,
)
from intelligence_audience_segmentation.db_setup import (
    CUSTOMER_FEATURES_COLUMNS,
    validate_schema_name,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PersonaSpec:
    """Parameters defining a hidden customer persona."""

    name: str
    weight: float
    income_probs: Tuple[float, float, float, float]  # Low, Medium, High, Very High
    age_mean: float
    age_std: float
    reg_days_min: int
    reg_days_max: int
    days_since_purchase_mean: float
    days_since_purchase_std: float
    purchase_freq_mean: float
    purchase_freq_std: float
    basket_size_mean: float
    basket_size_std: float
    browse_depth_mean: float
    browse_depth_std: float
    email_eng_mean: float
    email_eng_std: float
    price_sens_mean: float
    price_sens_std: float
    promo_resp_mean: float
    promo_resp_std: float
    loyalty_mean: float
    loyalty_std: float
    premium_pref_mean: float
    premium_pref_std: float
    referral_lambda: float
    churn_base: float
    cart_abandon_mean: float
    cart_abandon_std: float
    review_rate_mean: float
    review_rate_std: float
    clv_growth_factor: float


# 6 CDH-style underlying customer personas
PERSONA_SPECS: Tuple[PersonaSpec, ...] = (
    PersonaSpec(
        name="VIP Customers",
        weight=0.08,
        income_probs=(0.02, 0.13, 0.45, 0.40),
        age_mean=44.0,
        age_std=9.0,
        reg_days_min=365,
        reg_days_max=1800,
        days_since_purchase_mean=7.0,
        days_since_purchase_std=5.0,
        purchase_freq_mean=4.8,
        purchase_freq_std=0.9,
        basket_size_mean=240.0,
        basket_size_std=45.0,
        browse_depth_mean=14.0,
        browse_depth_std=3.0,
        email_eng_mean=0.78,
        email_eng_std=0.09,
        price_sens_mean=0.18,
        price_sens_std=0.08,
        promo_resp_mean=0.35,
        promo_resp_std=0.10,
        loyalty_mean=88.0,
        loyalty_std=6.0,
        premium_pref_mean=86.0,
        premium_pref_std=7.0,
        referral_lambda=4.5,
        churn_base=0.05,
        cart_abandon_mean=0.14,
        cart_abandon_std=0.06,
        review_rate_mean=0.62,
        review_rate_std=0.12,
        clv_growth_factor=1.35,
    ),
    PersonaSpec(
        name="Premium Customers",
        weight=0.22,
        income_probs=(0.05, 0.35, 0.45, 0.15),
        age_mean=39.0,
        age_std=10.0,
        reg_days_min=240,
        reg_days_max=1400,
        days_since_purchase_mean=18.0,
        days_since_purchase_std=9.0,
        purchase_freq_mean=2.8,
        purchase_freq_std=0.6,
        basket_size_mean=135.0,
        basket_size_std=28.0,
        browse_depth_mean=10.5,
        browse_depth_std=2.5,
        email_eng_mean=0.60,
        email_eng_std=0.11,
        price_sens_mean=0.36,
        price_sens_std=0.10,
        promo_resp_mean=0.45,
        promo_resp_std=0.12,
        loyalty_mean=72.0,
        loyalty_std=8.0,
        premium_pref_mean=68.0,
        premium_pref_std=9.0,
        referral_lambda=2.2,
        churn_base=0.14,
        cart_abandon_mean=0.26,
        cart_abandon_std=0.08,
        review_rate_mean=0.42,
        review_rate_std=0.12,
        clv_growth_factor=1.18,
    ),
    PersonaSpec(
        name="Growth Potential",
        weight=0.20,
        income_probs=(0.15, 0.50, 0.28, 0.07),
        age_mean=30.0,
        age_std=7.0,
        reg_days_min=30,
        reg_days_max=365,
        days_since_purchase_mean=22.0,
        days_since_purchase_std=12.0,
        purchase_freq_mean=1.9,
        purchase_freq_std=0.5,
        basket_size_mean=85.0,
        basket_size_std=20.0,
        browse_depth_mean=12.5,
        browse_depth_std=3.0,
        email_eng_mean=0.68,
        email_eng_std=0.12,
        price_sens_mean=0.48,
        price_sens_std=0.12,
        promo_resp_mean=0.58,
        promo_resp_std=0.12,
        loyalty_mean=58.0,
        loyalty_std=10.0,
        premium_pref_mean=54.0,
        premium_pref_std=11.0,
        referral_lambda=1.4,
        churn_base=0.22,
        cart_abandon_mean=0.35,
        cart_abandon_std=0.10,
        review_rate_mean=0.34,
        review_rate_std=0.11,
        clv_growth_factor=1.65,
    ),
    PersonaSpec(
        name="Deal Hunters",
        weight=0.20,
        income_probs=(0.35, 0.45, 0.16, 0.04),
        age_mean=35.0,
        age_std=11.0,
        reg_days_min=180,
        reg_days_max=1200,
        days_since_purchase_mean=35.0,
        days_since_purchase_std=16.0,
        purchase_freq_mean=2.1,
        purchase_freq_std=0.6,
        basket_size_mean=52.0,
        basket_size_std=15.0,
        browse_depth_mean=9.0,
        browse_depth_std=2.5,
        email_eng_mean=0.52,
        email_eng_std=0.14,
        price_sens_mean=0.84,
        price_sens_std=0.07,
        promo_resp_mean=0.82,
        promo_resp_std=0.08,
        loyalty_mean=38.0,
        loyalty_std=9.0,
        premium_pref_mean=24.0,
        premium_pref_std=8.0,
        referral_lambda=0.8,
        churn_base=0.36,
        cart_abandon_mean=0.64,
        cart_abandon_std=0.10,
        review_rate_mean=0.22,
        review_rate_std=0.09,
        clv_growth_factor=0.95,
    ),
    PersonaSpec(
        name="At-Risk High Value",
        weight=0.12,
        income_probs=(0.05, 0.25, 0.45, 0.25),
        age_mean=46.0,
        age_std=10.0,
        reg_days_min=500,
        reg_days_max=1800,
        days_since_purchase_mean=115.0,
        days_since_purchase_std=28.0,
        purchase_freq_mean=2.4,
        purchase_freq_std=0.6,
        basket_size_mean=195.0,
        basket_size_std=40.0,
        browse_depth_mean=4.5,
        browse_depth_std=1.8,
        email_eng_mean=0.24,
        email_eng_std=0.09,
        price_sens_mean=0.42,
        price_sens_std=0.11,
        promo_resp_mean=0.38,
        promo_resp_std=0.11,
        loyalty_mean=52.0,
        loyalty_std=10.0,
        premium_pref_mean=72.0,
        premium_pref_std=10.0,
        referral_lambda=1.5,
        churn_base=0.72,
        cart_abandon_mean=0.58,
        cart_abandon_std=0.11,
        review_rate_mean=0.28,
        review_rate_std=0.10,
        clv_growth_factor=0.55,
    ),
    PersonaSpec(
        name="Hibernating Customers",
        weight=0.18,
        income_probs=(0.30, 0.45, 0.20, 0.05),
        age_mean=42.0,
        age_std=12.0,
        reg_days_min=400,
        reg_days_max=1800,
        days_since_purchase_mean=260.0,
        days_since_purchase_std=55.0,
        purchase_freq_mean=0.35,
        purchase_freq_std=0.20,
        basket_size_mean=42.0,
        basket_size_std=14.0,
        browse_depth_mean=2.0,
        browse_depth_std=1.0,
        email_eng_mean=0.09,
        email_eng_std=0.06,
        price_sens_mean=0.65,
        price_sens_std=0.12,
        promo_resp_mean=0.22,
        promo_resp_std=0.10,
        loyalty_mean=18.0,
        loyalty_std=7.0,
        premium_pref_mean=20.0,
        premium_pref_std=8.0,
        referral_lambda=0.15,
        churn_base=0.86,
        cart_abandon_mean=0.78,
        cart_abandon_std=0.09,
        review_rate_mean=0.06,
        review_rate_std=0.05,
        clv_growth_factor=0.25,
    ),
)


def _widen(spec: PersonaSpec, scale: float) -> PersonaSpec:
    """Copy of `spec` with every *_std field multiplied by `scale`."""
    return replace(spec, **{f.name: getattr(spec, f.name) * scale for f in fields(spec) if f.name.endswith("_std")})


INCOME_LEVELS = ("Low", "Medium", "High", "Very High")
LOCATIONS = (
    "New York",
    "Los Angeles",
    "Chicago",
    "Houston",
    "Seattle",
    "Boston",
    "Austin",
    "San Francisco",
    "Miami",
    "Denver",
)
INTERESTS = (
    "Electronics",
    "Fashion & Apparel",
    "Home & Living",
    "Beauty & Wellness",
    "Sports & Outdoors",
    "Gourmet & Grocery",
    "Luxury Goods",
)
DEVICES = ("Mobile", "Desktop", "Tablet")
CHANNELS = ("Email", "Mobile App", "SMS", "Web Push", "Social Media")

# Columns eligible for controlled missing value injection (~1.5%–2% NULLs)
NULLABLE_FEATURE_COLUMNS: Tuple[str, ...] = (
    "income_level",
    "primary_interests",
    "browse_depth",
    "email_engagement_rate",
    "price_sensitivity",
    "promotion_response_rate",
    "brand_loyalty_score",
    "premium_preference_score",
    "cart_abandonment_rate",
    "review_participation_rate",
    "predicted_clv_12m",
)

RATE_COLUMNS: Tuple[str, ...] = (
    "email_engagement_rate",
    "price_sensitivity",
    "promotion_response_rate",
    "churn_probability",
    "cart_abandonment_rate",
    "review_participation_rate",
)

INTEGER_COLUMNS: Tuple[str, ...] = (
    "age",
    "referral_count",
    "days_since_purchase",
    "total_purchases",
    "total_sessions",
    "total_time_spent_minutes",
)


def generate_synthetic_customers(
    n_customers: int = 25000,
    random_seed: int = 42,
    missing_rate: float = 0.015,
    reference_time: Optional[datetime] = None,
    noise_scale: float = 1.0,
    specs: Optional[Tuple[PersonaSpec, ...]] = None,
) -> pd.DataFrame:
    """
    Generate a realistic synthetic `customer_features` DataFrame with 34 columns.

    Parameters
    ----------
    n_customers : int
        Total number of customers to generate (recommended 10,000 to 100,000).
    random_seed : int
        Seed for deterministic reproducibility.
    missing_rate : float
        Fraction of values to set to NaN/None in `NULLABLE_FEATURE_COLUMNS`.
    reference_time : datetime, optional
        Anchor timestamp for calculating registration and last purchase timestamps.
    noise_scale : float
        Multiplier on every persona standard deviation. 1.0 reproduces the default data;
        larger values make personas overlap more, so clusters are harder to separate.
    specs : tuple of PersonaSpec, optional
        Override persona definitions (e.g., for behavioural drift experiments). Defaults to PERSONA_SPECS.
    """
    if n_customers <= 0:
        raise ValueError("n_customers must be positive")
    if not (0.0 <= missing_rate < 0.25):
        raise ValueError("missing_rate must be in [0.0, 0.25)")
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    base_specs = specs if specs is not None else PERSONA_SPECS
    active_specs = base_specs if noise_scale == 1.0 else tuple(_widen(s, noise_scale) for s in base_specs)

    rng = np.random.default_rng(random_seed)
    now_ts = (reference_time or datetime(2026, 10, 1, 12, 0, 0)).replace(microsecond=0)

    weights = np.array([p.weight for p in active_specs], dtype=float)
    weights /= weights.sum()

    # Determine exact counts per persona so total equals n_customers
    persona_counts = rng.multinomial(n_customers, weights)

    frames: List[pd.DataFrame] = []
    offset = 0

    for spec, count in zip(active_specs, persona_counts):
        if count == 0:
            continue

        idx = np.arange(offset + 1, offset + count + 1)
        offset += count

        subject_ids = [f"CUST-{i:07d}" for i in idx]

        # Profile attributes
        ages = np.clip(
            np.round(rng.normal(spec.age_mean, spec.age_std, size=count)), 18, 85
        ).astype(int)
        incomes = rng.choice(INCOME_LEVELS, size=count, p=spec.income_probs)
        locations = rng.choice(LOCATIONS, size=count)
        interests = rng.choice(INTERESTS, size=count)
        devices = rng.choice(DEVICES, size=count, p=(0.58, 0.34, 0.08))
        channels = rng.choice(CHANNELS, size=count, p=(0.35, 0.30, 0.15, 0.12, 0.08))

        # Tenure & recency
        reg_days_ago = rng.integers(spec.reg_days_min, spec.reg_days_max + 1, size=count)
        raw_days_since = np.round(
            rng.normal(spec.days_since_purchase_mean, spec.days_since_purchase_std, size=count)
        ).astype(int)
        days_since_purchase = np.clip(raw_days_since, 1, np.maximum(reg_days_ago - 1, 1))

        registration_timestamps = [
            now_ts - timedelta(days=int(d), seconds=int(s))
            for d, s in zip(reg_days_ago, rng.integers(0, 86400, size=count))
        ]
        last_purchase_timestamps = [
            now_ts - timedelta(days=int(d), seconds=int(s))
            for d, s in zip(days_since_purchase, rng.integers(0, 86400, size=count))
        ]

        # Purchasing behaviour (correlated with tenure & persona)
        purchase_frequency = np.clip(
            rng.normal(spec.purchase_freq_mean, spec.purchase_freq_std, size=count),
            0.05,
            15.0,
        )
        active_months = np.maximum((reg_days_ago - days_since_purchase) / 30.0, 1.0)
        expected_purchases = np.maximum(
            purchase_frequency * np.minimum(active_months, 24.0) * 0.45, 1.0
        )
        total_purchases = np.clip(
            np.round(expected_purchases * rng.uniform(0.85, 1.15, size=count)),
            1,
            500,
        ).astype(int)

        basket_size_avg = np.clip(
            rng.normal(spec.basket_size_mean, spec.basket_size_std, size=count),
            12.0,
            1500.0,
        )

        # Total spend correlated with total_purchases * basket_size_avg
        spend_noise = rng.uniform(0.92, 1.08, size=count)
        total_spend = np.round(total_purchases * basket_size_avg * spend_noise, 2)

        # Attitude & Loyalty scores (0-100 scale for scores, 0-1 for rates)
        brand_loyalty_score = np.clip(
            rng.normal(spec.loyalty_mean, spec.loyalty_std, size=count), 1.0, 100.0
        )
        premium_preference_score = np.clip(
            rng.normal(spec.premium_pref_mean, spec.premium_pref_std, size=count),
            1.0,
            100.0,
        )
        price_sensitivity = np.clip(
            rng.normal(spec.price_sens_mean, spec.price_sens_std, size=count),
            0.01,
            0.99,
        )
        promotion_response_rate = np.clip(
            0.55 * rng.normal(spec.promo_resp_mean, spec.promo_resp_std, size=count)
            + 0.45 * price_sensitivity,
            0.01,
            0.99,
        )
        referral_count = rng.poisson(lam=spec.referral_lambda, size=count).astype(int)

        # Engagement metrics
        browse_depth = np.clip(
            rng.normal(spec.browse_depth_mean, spec.browse_depth_std, size=count),
            1.0,
            40.0,
        )
        email_engagement_rate = np.clip(
            rng.normal(spec.email_eng_mean, spec.email_eng_std, size=count),
            0.01,
            0.99,
        )
        total_sessions = np.clip(
            np.round(total_purchases * rng.uniform(2.2, 4.5, size=count) + browse_depth * 1.5),
            1,
            3000,
        ).astype(int)
        total_time_spent_minutes = np.clip(
            np.round(total_sessions * browse_depth * rng.uniform(1.1, 1.9, size=count)),
            5,
            100000,
        ).astype(int)

        engagement_score = np.clip(
            0.35 * (email_engagement_rate * 100.0)
            + 0.35 * np.minimum(browse_depth * 5.0, 100.0)
            + 0.30 * brand_loyalty_score,
            1.0,
            100.0,
        )

        # Risk and friction metrics (correlated with inactivity & price sensitivity)
        cart_abandonment_rate = np.clip(
            rng.normal(spec.cart_abandon_mean, spec.cart_abandon_std, size=count),
            0.02,
            0.98,
        )
        recency_penalty = np.clip(days_since_purchase / 365.0, 0.0, 1.0)
        churn_probability = np.clip(
            0.55 * spec.churn_base
            + 0.30 * recency_penalty
            + 0.15 * cart_abandonment_rate
            + rng.normal(0.0, 0.04, size=count),
            0.01,
            0.99,
        )
        review_participation_rate = np.clip(
            rng.normal(spec.review_rate_mean, spec.review_rate_std, size=count),
            0.0,
            0.98,
        )

        # Value metrics: CLV correlated with total_spend, loyalty, and (1 - churn_probability)
        retention_multiplier = 1.0 + (1.0 - churn_probability) * (brand_loyalty_score / 100.0)
        customer_lifetime_value = np.round(
            total_spend * retention_multiplier * rng.uniform(0.95, 1.15, size=count),
            2,
        )
        predicted_clv_12m = np.round(
            customer_lifetime_value
            * spec.clv_growth_factor
            * (1.0 - 0.5 * churn_probability)
            * rng.uniform(0.90, 1.10, size=count),
            2,
        )

        df_persona = pd.DataFrame(
            {
                "subject_id": subject_ids,
                "customer_lifetime_value": np.round(customer_lifetime_value, 2),
                "customer_segment": spec.name,
                "registration_timestamp": registration_timestamps,
                "age": ages,
                "income_level": incomes,
                "location": locations,
                "primary_interests": interests,
                "purchase_frequency": np.round(purchase_frequency, 2),
                "browse_depth": np.round(browse_depth, 2),
                "email_engagement_rate": np.round(email_engagement_rate, 4),
                "price_sensitivity": np.round(price_sensitivity, 4),
                "promotion_response_rate": np.round(promotion_response_rate, 4),
                "basket_size_avg": np.round(basket_size_avg, 2),
                "brand_loyalty_score": np.round(brand_loyalty_score, 2),
                "premium_preference_score": np.round(premium_preference_score, 2),
                "referral_count": referral_count,
                "engagement_score": np.round(engagement_score, 2),
                "last_purchase_timestamp": last_purchase_timestamps,
                "days_since_purchase": days_since_purchase,
                "total_purchases": total_purchases,
                "total_spend": np.round(total_spend, 2),
                "churn_probability": np.round(churn_probability, 4),
                "total_sessions": total_sessions,
                "total_time_spent_minutes": total_time_spent_minutes,
                "device_preference": devices,
                "preferred_channel": channels,
                "cart_abandonment_rate": np.round(cart_abandonment_rate, 4),
                "review_participation_rate": np.round(review_participation_rate, 4),
                "predicted_clv_12m": np.round(predicted_clv_12m, 2),
                "create_user": "synthetic_generator",
                "update_user": "synthetic_generator",
                "create_timestamp": now_ts,
                "update_timestamp": now_ts,
            }
        )
        frames.append(df_persona)

    df = pd.concat(frames, ignore_index=True)

    # Shuffle rows deterministically so personas are interleaved and re-assign sequential CUST IDs
    perm = rng.permutation(len(df))
    df = df.iloc[perm].reset_index(drop=True)
    df["subject_id"] = [f"CUST-{i:07d}" for i in range(1, len(df) + 1)]

    # Inject controlled missing values (~missing_rate) into NULLABLE_FEATURE_COLUMNS
    if missing_rate > 0.0:
        for col in NULLABLE_FEATURE_COLUMNS:
            mask = rng.random(len(df)) < missing_rate
            # Guarantee at least 1 missing value when n_customers is large enough
            if not mask.any() and len(df) >= 100:
                mask[rng.integers(0, len(df))] = True
            df.loc[mask, col] = None

    # Ensure exact 34-column ordering matching CUSTOMER_FEATURES_COLUMNS
    ordered_cols = [col_name for col_name, _ in CUSTOMER_FEATURES_COLUMNS]
    return df[ordered_cols]


def _dataframe_to_db_tuples(df: pd.DataFrame) -> List[Tuple[Any, ...]]:
    """Convert DataFrame rows into Python tuples with None for NaN/NaT values."""
    clean_df = df.astype(object).where(pd.notnull(df), None)
    rows: List[Tuple[Any, ...]] = []
    for row in clean_df.itertuples(index=False, name=None):
        converted = tuple(
            val.item() if isinstance(val, np.generic) else val for val in row
        )
        rows.append(converted)
    return rows


def _execute_batch_insert(
    cur: Any,
    insert_sql: str,
    records: List[Tuple[Any, ...]],
    batch_size: int = 2000,
) -> None:
    """Execute bulk insert using psycopg2.extras.execute_values when available, or executemany fallback."""
    try:
        from psycopg2.extras import execute_values

        execute_values(cur, insert_sql, records, page_size=batch_size)
    except ImportError:
        if not records:
            return
        placeholders = "(" + ", ".join(["%s"] * len(records[0])) + ")"
        sql = insert_sql.replace("VALUES %s", f"VALUES {placeholders}")
        for i in range(0, len(records), batch_size):
            cur.executemany(sql, records[i : i + batch_size])


def load_customers_to_postgres(
    df: pd.DataFrame,
    db_config: Optional[DatabaseConfig] = None,
    truncate_first: bool = True,
    batch_size: int = 2000,
    conn=None,
) -> int:
    """
    Bulk-load synthetic customer rows into `app_data.customer_features` ONLY.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with the 34 `customer_features` columns.
    db_config : DatabaseConfig, optional
        PostgreSQL connection settings.
    truncate_first : bool
        If True, truncates `customer_features` before loading so re-runs are idempotent.
    batch_size : int
        Page size for `psycopg2.extras.execute_values`.
    conn : psycopg2 connection, optional
        Optional existing database connection.

    Returns
    -------
    int
        Number of rows inserted into `customer_features`.
    """
    cfg = db_config or get_config().db
    safe_schema = validate_schema_name(cfg.schema)
    expected_cols = [c for c, _ in CUSTOMER_FEATURES_COLUMNS]

    if list(df.columns) != expected_cols:
        missing = set(expected_cols) - set(df.columns)
        extra = set(df.columns) - set(expected_cols)
        if missing or extra:
            raise ValueError(
                f"DataFrame columns do not match customer_features schema. "
                f"Missing: {missing}, Extra: {extra}"
            )
        df = df[expected_cols]

    records = _dataframe_to_db_tuples(df)
    cols_sql = ", ".join(expected_cols)
    insert_sql = (
        f"INSERT INTO {safe_schema}.customer_features ({cols_sql}) VALUES %s"
    )

    def _execute(active_conn) -> None:
        with active_conn.cursor() as cur:
            if truncate_first:
                cur.execute(f"TRUNCATE TABLE {safe_schema}.customer_features;")
            _execute_batch_insert(cur, insert_sql, records, batch_size=batch_size)

    if conn is not None:
        _execute(conn)
        conn.commit()
    else:
        with db_connection_scope(cfg) as managed_conn:
            _execute(managed_conn)

    logger.info(
        "Loaded %d synthetic customer rows into %s.customer_features",
        len(records),
        safe_schema,
    )
    return len(records)


def get_persona_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize generated persona counts and average CLV / churn metrics."""
    summary: Dict[str, Any] = {
        "total_rows": int(len(df)),
        "personas": {},
    }
    if "customer_segment" in df.columns:
        grouped = df.groupby("customer_segment", dropna=False)
        for name, group in grouped:
            summary["personas"][str(name)] = {
                "count": int(len(group)),
                "share": round(float(len(group)) / max(len(df), 1), 4),
                "avg_clv": round(float(group["customer_lifetime_value"].mean()), 2),
                "avg_spend": round(float(group["total_spend"].mean()), 2),
                "avg_churn_probability": round(
                    float(group["churn_probability"].mean()), 4
                ),
            }
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app_cfg = get_config()

    parser = argparse.ArgumentParser(
        description="Generate synthetic customer_features data and load into PostgreSQL."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=app_cfg.synthetic.customer_count,
        help="Number of synthetic customers to generate (default: 25000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=app_cfg.synthetic.random_seed,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--missing-rate",
        type=float,
        default=app_cfg.synthetic.missing_rate,
        help="Controlled missing value rate for nullable columns (default: 0.015).",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Optional path to export generated synthetic data as CSV.",
    )
    parser.add_argument(
        "--skip-db-load",
        action="store_true",
        help="Generate data in memory (and optional CSV) without loading into PostgreSQL.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=1.0,
        help="Multiplier on persona standard deviations (default 1.0; higher = more overlap).",
    )
    args = parser.parse_args()

    df = generate_synthetic_customers(
        n_customers=args.count,
        random_seed=args.seed,
        missing_rate=args.missing_rate,
        noise_scale=args.noise_scale,
    )
    summary = get_persona_summary(df)
    logger.info("Generated %d synthetic customers across %d personas", len(df), len(summary["personas"]))
    for p_name, metrics in summary["personas"].items():
        logger.info("  %-24s count=%6d (%.1f%%) avg_clv=$%.2f avg_churn=%.3f",
                    p_name, metrics["count"], metrics["share"] * 100,
                    metrics["avg_clv"], metrics["avg_churn_probability"])

    if args.output_csv:
        df.to_csv(args.output_csv, index=False)
        logger.info("Saved synthetic data CSV to %s", args.output_csv)

    if not args.skip_db_load:
        load_customers_to_postgres(df, db_config=app_cfg.db)


if __name__ == "__main__":
    main()

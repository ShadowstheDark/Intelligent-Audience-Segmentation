from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from src.features import (
    FEATURE_COLS,
    MEDIAN_FILL_COLS,
    DataQualityError,
    build_matrix,
    clean,
    fit_fill_values,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return generate_synthetic_customers(n_customers=600, random_seed=7, missing_rate=0.05)


def test_feature_cols_are_the_reduced_14() -> None:
    assert len(FEATURE_COLS) == 14
    assert len(set(FEATURE_COLS)) == 14
    for dropped in ("customer_lifetime_value", "total_sessions", "email_engagement_rate", "browse_depth"):
        assert dropped not in FEATURE_COLS


def test_clean_fills_every_nullable_column(raw_df: pd.DataFrame) -> None:
    assert raw_df[MEDIAN_FILL_COLS].isna().any().any()
    cleaned, fill_values = clean(raw_df)
    assert cleaned[MEDIAN_FILL_COLS + ["income_level", "primary_interests"]].isna().sum().sum() == 0
    assert set(MEDIAN_FILL_COLS) <= set(fill_values)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["registration_timestamp"])


def test_clean_reuses_saved_fill_values_instead_of_refitting(raw_df: pd.DataFrame) -> None:
    _, train_fill = clean(raw_df)
    new_batch = raw_df.head(20).copy()
    new_batch["price_sensitivity"] = np.nan

    scored, used = clean(new_batch, fill_values=train_fill)

    assert used == train_fill
    assert (scored["price_sensitivity"] == train_fill["price_sensitivity"]).all()


def test_fit_fill_values_does_not_mutate_input(raw_df: pd.DataFrame) -> None:
    before = raw_df.isna().sum().sum()
    fit_fill_values(raw_df)
    clean(raw_df)
    assert raw_df.isna().sum().sum() == before


@pytest.mark.parametrize(
    "column, bad_value",
    [("churn_probability", 1.4), ("age", 150), ("total_spend", -1.0)],
)
def test_validate_ranges_rejects_bad_rows(raw_df: pd.DataFrame, column: str, bad_value: float) -> None:
    bad = raw_df.copy()
    bad.loc[bad.index[0], column] = bad_value
    with pytest.raises(DataQualityError, match=column):
        clean(bad)


def test_build_matrix_selects_feature_columns_in_order(raw_df: pd.DataFrame) -> None:
    cleaned, _ = clean(raw_df)
    X = build_matrix(cleaned)
    assert list(X.columns) == FEATURE_COLS
    assert X.shape == (len(raw_df), 14)


def test_build_matrix_fails_on_remaining_nulls(raw_df: pd.DataFrame) -> None:
    with pytest.raises(DataQualityError):
        build_matrix(raw_df)

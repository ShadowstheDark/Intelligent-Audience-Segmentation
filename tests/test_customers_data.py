from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd
import pytest

from intelligence_audience_segmentation.db_setup import CUSTOMERS_COLUMNS, get_ddl_statements
from intelligence_audience_segmentation.synthetic_customers import (
    CONSENT_BASE_RATES,
    generate_customers,
    load_customers_table,
)
from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from intelligence_audience_segmentation.config import DatabaseConfig


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return generate_synthetic_customers(n_customers=5000, random_seed=3)


@pytest.fixture(scope="module")
def customers(features) -> pd.DataFrame:
    return generate_customers(features, random_seed=3)


def test_customers_table_has_27_columns_and_ddl() -> None:
    assert len(CUSTOMERS_COLUMNS) == 27
    assert any("CREATE TABLE IF NOT EXISTS app_data.customers" in s for s in get_ddl_statements())


def test_one_row_per_feature_customer(features, customers) -> None:
    assert list(customers.columns) == [c for c, _ in CUSTOMERS_COLUMNS]
    assert customers["subject_id"].is_unique
    assert set(customers["subject_id"]) == set(features["subject_id"])


@pytest.mark.parametrize("col", ["consent_marketing", "consent_email", "consent_sms", "consent_gdpr"])
def test_key_consent_flags_are_mixed_60_to_80_percent(customers, col) -> None:
    assert 0.60 <= customers[col].mean() <= 0.80


def test_consent_leans_on_engagement(features, customers) -> None:
    merged = customers.merge(features[["subject_id", "email_engagement_rate"]], on="subject_id")
    opted = merged.loc[merged["consent_marketing"], "email_engagement_rate"].mean()
    not_opted = merged.loc[~merged["consent_marketing"], "email_engagement_rate"].mean()
    assert opted > not_opted


def test_comparable_attributes_are_well_filled(customers) -> None:
    assert customers[["customer_status", "person_gender"] + list(CONSENT_BASE_RATES)].notna().all().all()
    assert set(customers["customer_status"]) <= {"Active", "Inactive", "Suspended"}


def test_loader_refuses_orphan_subject_ids(customers) -> None:
    conn = MagicMock()
    cur = conn.cursor.return_value.__enter__.return_value
    cur.fetchall.return_value = [(s,) for s in customers["subject_id"].iloc[1:]]
    with pytest.raises(ValueError, match="no customer_features match"):
        load_customers_table(customers, DatabaseConfig(schema="app_data"), conn=conn)
    conn.commit.assert_not_called()

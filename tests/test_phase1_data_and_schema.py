"""
Unit and database mock tests for Phase 1 of User Story 1 (IA-US-01):
- Configuration & optional Redis fallback
- PostgreSQL DDL schema setup (`app_data`, 34 / 45 / 16 column definitions)
- Persona-driven synthetic customer generation (realism rules, correlations, missingness)
- Bulk PostgreSQL loader and data validation suite
"""
from __future__ import annotations

from typing import Any, List, Tuple
from unittest.mock import MagicMock

import pandas as pd
import pytest

from intelligence_audience_segmentation.config import (
    DatabaseConfig,
    RedisConfig,
    SyntheticDataConfig,
    get_config,
    get_redis_client,
)
from intelligence_audience_segmentation.db_setup import (
    CUSTOMER_FEATURES_COLUMNS,
    MODEL_VERSIONS_COLUMNS,
    SEGMENT_PREDICTIONS_COLUMNS,
    SOURCE_TO_PREDICTION_COLUMN_RENAME,
    get_ddl_statements,
    get_table_column_names,
    initialize_database,
    validate_schema_name,
)
from intelligence_audience_segmentation.synthetic_data import (
    NULLABLE_FEATURE_COLUMNS,
    PERSONA_SPECS,
    RATE_COLUMNS,
    generate_synthetic_customers,
    get_persona_summary,
    load_customers_to_postgres,
)
from intelligence_audience_segmentation.validate_data import (
    validate_customer_dataframe,
    validate_postgres_tables,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Redis Fallback Tests
# ---------------------------------------------------------------------------


def test_config_defaults_and_redis_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DB_SCHEMA", "app_data")
    monkeypatch.setenv("REDIS_ENABLED", "false")
    cfg = get_config()
    assert isinstance(cfg.db, DatabaseConfig)
    assert isinstance(cfg.redis, RedisConfig)
    assert isinstance(cfg.synthetic, SyntheticDataConfig)
    assert cfg.db.schema == "app_data"
    assert cfg.redis.enabled is False
    assert get_redis_client(cfg.redis) is None


def test_redis_graceful_fallback_when_unreachable() -> None:
    redis_cfg = RedisConfig(
        enabled=True,
        host="127.0.0.1",
        port=59999,  # unreachable port
        db=0,
        password=None,
        ttl_seconds=60,
    )
    assert get_redis_client(redis_cfg) is None


# ---------------------------------------------------------------------------
# 2. Database Schema & Column Specification Tests (34 / 45 / 16 columns)
# ---------------------------------------------------------------------------


def test_exact_column_counts_per_specification() -> None:
    assert len(CUSTOMER_FEATURES_COLUMNS) == 34
    assert len(SEGMENT_PREDICTIONS_COLUMNS) == 45
    assert len(MODEL_VERSIONS_COLUMNS) == 16


def test_renamed_columns_in_segment_predictions() -> None:
    source_cols = set(get_table_column_names("customer_features"))
    pred_cols = set(get_table_column_names("segment_predictions"))

    assert len( SOURCE_TO_PREDICTION_COLUMN_RENAME ) == 5
    for src_col, dst_col in SOURCE_TO_PREDICTION_COLUMN_RENAME.items():
        assert src_col in source_cols
        assert dst_col in pred_cols
        assert src_col not in pred_cols

    # Audit columns on customer_features (4 cols) are not copied; remaining 30 customer cols are present
    audit_cols = {"create_user", "update_user", "create_timestamp", "update_timestamp"}
    non_audit_source = source_cols - audit_cols
    assert len(non_audit_source) == 30

    for col in non_audit_source:
        mapped = SOURCE_TO_PREDICTION_COLUMN_RENAME.get(col, col)
        assert mapped in pred_cols


def test_ddl_generation_and_schema_validation() -> None:
    with pytest.raises(ValueError):
        validate_schema_name("app_data; DROP SCHEMA public;")

    stmts = get_ddl_statements(schema="app_data", drop_existing=True)
    joined = "\n".join(stmts)
    assert "CREATE SCHEMA IF NOT EXISTS app_data;" in joined
    assert "CREATE TABLE IF NOT EXISTS app_data.customer_features" in joined
    assert "CREATE TABLE IF NOT EXISTS app_data.segment_predictions" in joined
    assert "CREATE TABLE IF NOT EXISTS app_data.model_versions" in joined


def test_initialize_database_executes_ddl_on_connection() -> None:
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    db_cfg = DatabaseConfig(schema="app_data")
    initialize_database(db_config=db_cfg, drop_existing=False, conn=mock_conn)

    executed_sql = [call.args[0] for call in mock_cursor.execute.call_args_list]
    assert any("CREATE SCHEMA IF NOT EXISTS app_data" in s for s in executed_sql)
    assert any("app_data.customer_features" in s for s in executed_sql)
    assert any("app_data.segment_predictions" in s for s in executed_sql)
    assert any("app_data.model_versions" in s for s in executed_sql)
    mock_conn.commit.assert_called_once()


# ---------------------------------------------------------------------------
# 3. Synthetic Customer Data Generation & Validation Tests
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sample_synthetic_df() -> pd.DataFrame:
    """Generate a 10,000-row dataset once for fast, thorough validation tests."""
    return generate_synthetic_customers(
        n_customers=10000,
        random_seed=42,
        missing_rate=0.015,
    )


def test_synthetic_data_shape_and_columns(sample_synthetic_df: pd.DataFrame) -> None:
    expected_cols = [c for c, _ in CUSTOMER_FEATURES_COLUMNS]
    assert len(sample_synthetic_df) == 10000
    assert list(sample_synthetic_df.columns) == expected_cols
    assert sample_synthetic_df["subject_id"].isna().sum() == 0
    assert sample_synthetic_df["subject_id"].nunique() == 10000


def test_synthetic_data_passes_all_validation_rules(
    sample_synthetic_df: pd.DataFrame,
) -> None:
    report = validate_customer_dataframe(
        sample_synthetic_df,
        min_rows=10000,
        max_rows=100000,
        expect_missing_values=True,
    )
    assert report.passed is True, f"Validation failed with errors: {report.errors}"
    assert report.row_count == 10000
    assert report.column_count == 34

    # Verify positive correlations
    corrs = report.metrics["correlations"]
    assert corrs["spend_vs_clv"] > 0.65
    assert corrs["days_since_purchase_vs_churn"] > 0.45
    assert corrs["price_sensitivity_vs_promo_response"] > 0.35

    # Verify all 6 personas exist and VIPs have higher average CLV than Hibernating
    summary = get_persona_summary(sample_synthetic_df)
    assert len(summary["personas"]) == len(PERSONA_SPECS)
    assert (
        summary["personas"]["VIP Customers"]["avg_clv"]
        > summary["personas"]["Hibernating Customers"]["avg_clv"] * 5
    )
    assert (
        summary["personas"]["Hibernating Customers"]["avg_churn_probability"]
        > summary["personas"]["VIP Customers"]["avg_churn_probability"]
    )


def test_validation_catches_invalid_data(sample_synthetic_df: pd.DataFrame) -> None:
    bad_df = sample_synthetic_df.copy()
    bad_df.loc[0, "churn_probability"] = 1.45  # invalid > 1 rate
    bad_df.loc[1, "total_purchases"] = -5  # invalid negative count

    report = validate_customer_dataframe(
        bad_df, min_rows=10000, max_rows=100000, expect_missing_values=True
    )
    assert report.passed is False
    assert any("churn_probability" in err for err in report.errors)
    assert any("total_purchases" in err for err in report.errors)


# ---------------------------------------------------------------------------
# 4. Bulk Loader & PostgreSQL Table Validation Tests (Mocked DB)
# ---------------------------------------------------------------------------


def test_load_customers_to_postgres_only_touches_customer_features(
    sample_synthetic_df: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    small_df = sample_synthetic_df.head(50).copy()
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    captured_calls: List[Tuple[str, int]] = []

    def fake_execute_batch_insert(
        cur: Any, sql: str, argslist: List[Any], batch_size: int = 2000
    ) -> None:
        captured_calls.append((sql, len(argslist)))

    import intelligence_audience_segmentation.synthetic_data as synth_mod

    monkeypatch.setattr(synth_mod, "_execute_batch_insert", fake_execute_batch_insert)

    inserted = load_customers_to_postgres(
        small_df,
        db_config=DatabaseConfig(schema="app_data"),
        truncate_first=True,
        conn=mock_conn,
    )
    assert inserted == 50
    assert len(captured_calls) == 1
    sql_used, count_used = captured_calls[0]
    assert "INSERT INTO app_data.customer_features" in sql_used
    assert "segment_predictions" not in sql_used
    assert "model_versions" not in sql_used
    assert count_used == 50
    mock_conn.commit.assert_called_once()


def test_validate_postgres_tables_checks_schema_and_empty_results(
    sample_synthetic_df: pd.DataFrame,
) -> None:
    mock_conn = MagicMock()
    mock_cursor = MagicMock()
    mock_conn.cursor.return_value.__enter__.return_value = mock_cursor

    cf_cols = [(c,) for c, _ in CUSTOMER_FEATURES_COLUMNS]
    sp_cols = [(c,) for c, _ in SEGMENT_PREDICTIONS_COLUMNS]
    mv_cols = [(c,) for c, _ in MODEL_VERSIONS_COLUMNS]

    # Sequence of fetchall / fetchone responses for validate_postgres_tables:
    # 1-3: information_schema.columns for customer_features, segment_predictions, model_versions
    # 4-5: SELECT COUNT(*) for segment_predictions, model_versions
    # 6: SELECT * FROM app_data.customer_features
    mock_cursor.fetchall.side_effect = [
        cf_cols,
        sp_cols,
        mv_cols,
        [tuple(r) for r in sample_synthetic_df.to_numpy()],
    ]
    mock_cursor.fetchone.side_effect = [(0,), (0,)]
    mock_cursor.description = [(c,) for c, _ in CUSTOMER_FEATURES_COLUMNS]

    report = validate_postgres_tables(
        db_config=DatabaseConfig(schema="app_data"),
        min_rows=10000,
        max_rows=100000,
        expect_result_tables_empty=True,
        conn=mock_conn,
    )
    assert report.passed is True, f"Errors: {report.errors}"
    assert report.metrics["database"]["customer_features_column_count"] == 34
    assert report.metrics["database"]["segment_predictions_column_count"] == 45
    assert report.metrics["database"]["model_versions_column_count"] == 16
    assert report.metrics["database"]["segment_predictions_row_count"] == 0
    assert report.metrics["database"]["model_versions_row_count"] == 0

"""
Database schema and DDL setup for Intelligence Audience Segmentation (IA-US-01).

Creates the dedicated PostgreSQL schema (default: app_data) and the three required empty tables:
1. customer_features (34 columns) — source table populated with synthetic customer data
2. segment_predictions (45 columns) — result table populated by the segmentation job
3. model_versions (16 columns) — result table populated by the segmentation job
4. customers (27 columns) — IA-US-02 consent/profile table, loaded by synthetic_customers.py
"""
from __future__ import annotations

import argparse
import logging
import re
from typing import Dict, List, Optional, Tuple

from intelligence_audience_segmentation.config import (
    DatabaseConfig,
    db_connection_scope,
    get_config,
)

logger = logging.getLogger(__name__)

# Valid SQL identifier check to prevent injection on dynamic schema names
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# 34 columns for customer_features (in exact specification order)
CUSTOMER_FEATURES_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("subject_id", "TEXT PRIMARY KEY"),
    ("customer_lifetime_value", "NUMERIC(12, 2)"),
    ("customer_segment", "TEXT"),
    ("registration_timestamp", "TIMESTAMP"),
    ("age", "INTEGER"),
    ("income_level", "TEXT"),
    ("location", "TEXT"),
    ("primary_interests", "TEXT"),
    ("purchase_frequency", "NUMERIC(8, 2)"),
    ("browse_depth", "NUMERIC(8, 2)"),
    ("email_engagement_rate", "NUMERIC(5, 4)"),
    ("price_sensitivity", "NUMERIC(5, 4)"),
    ("promotion_response_rate", "NUMERIC(5, 4)"),
    ("basket_size_avg", "NUMERIC(10, 2)"),
    ("brand_loyalty_score", "NUMERIC(6, 2)"),
    ("premium_preference_score", "NUMERIC(6, 2)"),
    ("referral_count", "INTEGER"),
    ("engagement_score", "NUMERIC(6, 2)"),
    ("last_purchase_timestamp", "TIMESTAMP"),
    ("days_since_purchase", "INTEGER"),
    ("total_purchases", "INTEGER"),
    ("total_spend", "NUMERIC(12, 2)"),
    ("churn_probability", "NUMERIC(5, 4)"),
    ("total_sessions", "INTEGER"),
    ("total_time_spent_minutes", "INTEGER"),
    ("device_preference", "TEXT"),
    ("preferred_channel", "TEXT"),
    ("cart_abandonment_rate", "NUMERIC(5, 4)"),
    ("review_participation_rate", "NUMERIC(5, 4)"),
    ("predicted_clv_12m", "NUMERIC(12, 2)"),
    ("create_user", "TEXT"),
    ("update_user", "TEXT"),
    ("create_timestamp", "TIMESTAMP"),
    ("update_timestamp", "TIMESTAMP"),
)

# Column mapping from customer_features -> segment_predictions (5 renamed columns per Section 6)
SOURCE_TO_PREDICTION_COLUMN_RENAME: Dict[str, str] = {
    "registration_timestamp": "register_timestamp",
    "days_since_purchase": "days_since_last_purchase",
    "total_sessions": "total_browsing_sessions",
    "preferred_channel": "channel_preference",
    "customer_segment": "actual_segment",
}

# 45 columns for segment_predictions (15 job-added columns + 30 copied/renamed customer attributes)
SEGMENT_PREDICTIONS_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("segment_prediction_id", "TEXT PRIMARY KEY"),
    ("subject_id", "TEXT NOT NULL"),
    ("cluster_id", "INTEGER"),
    ("segment_id", "TEXT"),
    ("segment_name", "TEXT"),
    ("batch_id", "TEXT"),
    ("batch_timestamp", "TIMESTAMP"),
    ("segment_assign_timestamp", "TIMESTAMP"),
    ("model_version", "TEXT"),
    ("prediction_timestamp", "TIMESTAMP"),
    ("confidence_score", "NUMERIC(5, 4)"),
    ("predicted_clv", "NUMERIC(12, 2)"),
    ("segment_stability", "NUMERIC(5, 4)"),
    ("metadata", "JSONB"),
    ("features_as_of_timestamp", "TIMESTAMP"),
    ("feature_set_version", "TEXT"),
    ("customer_lifetime_value", "NUMERIC(12, 2)"),
    ("actual_segment", "TEXT"),
    ("register_timestamp", "TIMESTAMP"),
    ("age", "INTEGER"),
    ("income_level", "TEXT"),
    ("location", "TEXT"),
    ("primary_interests", "TEXT"),
    ("purchase_frequency", "NUMERIC(8, 2)"),
    ("browse_depth", "NUMERIC(8, 2)"),
    ("email_engagement_rate", "NUMERIC(5, 4)"),
    ("price_sensitivity", "NUMERIC(5, 4)"),
    ("promotion_response_rate", "NUMERIC(5, 4)"),
    ("basket_size_avg", "NUMERIC(10, 2)"),
    ("brand_loyalty_score", "NUMERIC(6, 2)"),
    ("premium_preference_score", "NUMERIC(6, 2)"),
    ("referral_count", "INTEGER"),
    ("engagement_score", "NUMERIC(6, 2)"),
    ("last_purchase_timestamp", "TIMESTAMP"),
    ("days_since_last_purchase", "INTEGER"),
    ("total_purchases", "INTEGER"),
    ("total_spend", "NUMERIC(12, 2)"),
    ("churn_probability", "NUMERIC(5, 4)"),
    ("total_browsing_sessions", "INTEGER"),
    ("total_time_spent_minutes", "INTEGER"),
    ("device_preference", "TEXT"),
    ("channel_preference", "TEXT"),
    ("cart_abandonment_rate", "NUMERIC(5, 4)"),
    ("review_participation_rate", "NUMERIC(5, 4)"),
    ("predicted_clv_12m", "NUMERIC(12, 2)"),
)

# 16 columns for model_versions
MODEL_VERSIONS_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("model_version_id", "TEXT PRIMARY KEY"),
    ("model_path", "TEXT"),
    ("model_type", "TEXT"),
    ("cluster_size", "INTEGER"),
    ("training_sample_size", "INTEGER"),
    ("training_feature_size", "INTEGER"),
    ("training_data_hash", "TEXT"),
    ("feature_names", "JSONB"),
    ("metrics_payload", "JSONB"),
    ("config_hash", "TEXT"),
    ("training_timestamp", "TIMESTAMP"),
    ("model_version_description", "TEXT"),
    ("model_tags", "JSONB"),
    ("performance_notes", "TEXT"),
    ("register_timestamp", "TIMESTAMP"),
    ("create_timestamp", "TIMESTAMP"),
)

# 27 columns for customers (IA-US-02): identity, status, gender, consent flags. Linked by subject_id.
CUSTOMERS_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("subject_id", "TEXT PRIMARY KEY"),
    ("customer_status", "TEXT"),
    ("person_gender", "TEXT"),
    ("consent_marketing", "BOOLEAN"),
    ("consent_email", "BOOLEAN"),
    ("consent_sms", "BOOLEAN"),
    ("consent_gdpr", "BOOLEAN"),
    ("consent_letter", "BOOLEAN"),
    ("consent_mms", "BOOLEAN"),
    ("consent_landline", "BOOLEAN"),
    ("consent_mobile", "BOOLEAN"),
    ("customer_type", "TEXT"),
    ("person_full_name", "TEXT"),
    ("person_first_name", "TEXT"),
    ("person_last_name", "TEXT"),
    ("person_title", "TEXT"),
    ("person_middle_name", "TEXT"),
    ("person_birth_date", "TIMESTAMP"),
    ("person_nationality", "TEXT"),
    ("person_ni_number", "TEXT"),
    ("person_is_employee", "BOOLEAN"),
    ("telephone_number", "TEXT"),
    ("mobile_number", "TEXT"),
    ("email_address", "TEXT"),
    ("contact_address_id", "TEXT"),
    ("organisation_name", "TEXT"),
    ("organisation_vat_number", "TEXT"),
)


def validate_schema_name(schema: str) -> str:
    """Validate that schema is a safe SQL identifier."""
    if not _IDENTIFIER_RE.match(schema):
        raise ValueError(f"Invalid SQL schema identifier: {schema!r}")
    return schema


def _build_create_table_sql(
    schema: str,
    table_name: str,
    columns: Tuple[Tuple[str, str], ...],
) -> str:
    safe_schema = validate_schema_name(schema)
    col_defs = ",\n    ".join(f"{col_name} {col_type}" for col_name, col_type in columns)
    return f"CREATE TABLE IF NOT EXISTS {safe_schema}.{table_name} (\n    {col_defs}\n);"


def get_ddl_statements(schema: str = "app_data", drop_existing: bool = False) -> List[str]:
    """Generate the ordered list of DDL statements to create the schema and three empty tables."""
    safe_schema = validate_schema_name(schema)
    statements: List[str] = [f"CREATE SCHEMA IF NOT EXISTS {safe_schema};"]

    if drop_existing:
        statements.extend(
            [
                f"DROP TABLE IF EXISTS {safe_schema}.customers CASCADE;",
                f"DROP TABLE IF EXISTS {safe_schema}.segment_predictions CASCADE;",
                f"DROP TABLE IF EXISTS {safe_schema}.model_versions CASCADE;",
                f"DROP TABLE IF EXISTS {safe_schema}.customer_features CASCADE;",
            ]
        )

    statements.append(
        _build_create_table_sql(safe_schema, "customer_features", CUSTOMER_FEATURES_COLUMNS)
    )
    statements.append(
        _build_create_table_sql(safe_schema, "segment_predictions", SEGMENT_PREDICTIONS_COLUMNS)
    )
    statements.append(
        _build_create_table_sql(safe_schema, "model_versions", MODEL_VERSIONS_COLUMNS)
    )
    statements.append(_build_create_table_sql(safe_schema, "customers", CUSTOMERS_COLUMNS))

    # Helpful indexes for batch and subject lookups
    statements.extend(
        [
            f"CREATE INDEX IF NOT EXISTS idx_{safe_schema}_seg_pred_batch_id "
            f"ON {safe_schema}.segment_predictions (batch_id);",
            f"CREATE INDEX IF NOT EXISTS idx_{safe_schema}_seg_pred_subject_id "
            f"ON {safe_schema}.segment_predictions (subject_id);",
            f"CREATE INDEX IF NOT EXISTS idx_{safe_schema}_seg_pred_model_subject "
            f"ON {safe_schema}.segment_predictions (model_version, subject_id);",
            f"CREATE INDEX IF NOT EXISTS idx_{safe_schema}_seg_pred_batch_ts "
            f"ON {safe_schema}.segment_predictions (batch_timestamp DESC NULLS LAST, batch_id DESC);",
            f"CREATE INDEX IF NOT EXISTS idx_{safe_schema}_model_ver_training_ts "
            f"ON {safe_schema}.model_versions (training_timestamp DESC);",
        ]
    )
    return statements


def initialize_database(
    db_config: Optional[DatabaseConfig] = None,
    drop_existing: bool = False,
    conn=None,
) -> None:
    """
    Create the schema and the three empty tables in PostgreSQL.

    If `conn` is provided, uses that connection directly without closing it;
    otherwise opens a managed connection from `db_config`.
    """
    cfg = db_config or get_config().db
    statements = get_ddl_statements(schema=cfg.schema, drop_existing=drop_existing)

    if conn is not None:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
        conn.commit()
    else:
        with db_connection_scope(cfg) as managed_conn:
            with managed_conn.cursor() as cur:
                for stmt in statements:
                    cur.execute(stmt)

    logger.info(
        "Initialized schema '%s' with tables: customer_features (%d cols), "
        "segment_predictions (%d cols), model_versions (%d cols)",
        cfg.schema,
        len(CUSTOMER_FEATURES_COLUMNS),
        len(SEGMENT_PREDICTIONS_COLUMNS),
        len(MODEL_VERSIONS_COLUMNS),
    )


def get_table_column_names(table_name: str) -> List[str]:
    """Return expected column names for one of the three schema tables."""
    mapping = {
        "customer_features": CUSTOMER_FEATURES_COLUMNS,
        "segment_predictions": SEGMENT_PREDICTIONS_COLUMNS,
        "model_versions": MODEL_VERSIONS_COLUMNS,
        "customers": CUSTOMERS_COLUMNS,
    }
    if table_name not in mapping:
        raise KeyError(f"Unknown table name: {table_name!r}")
    return [col_name for col_name, _ in mapping[table_name]]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Create schema and empty tables for IA-US-01 Audience Segmentation."
    )
    parser.add_argument(
        "--schema",
        type=str,
        default=None,
        help="Override target PostgreSQL schema name (default from DB_SCHEMA or app_data).",
    )
    parser.add_argument(
        "--drop-existing",
        action="store_true",
        help="Drop existing tables before recreating them empty.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print DDL statements without connecting to PostgreSQL.",
    )
    args = parser.parse_args()

    cfg = get_config().db
    if args.schema:
        cfg = DatabaseConfig(
            host=cfg.host,
            port=cfg.port,
            dbname=cfg.dbname,
            user=cfg.user,
            password=cfg.password,
            schema=args.schema,
        )

    if args.dry_run:
        for stmt in get_ddl_statements(schema=cfg.schema, drop_existing=args.drop_existing):
            print(stmt)
            print()
        return

    initialize_database(db_config=cfg, drop_existing=args.drop_existing)


if __name__ == "__main__":
    main()

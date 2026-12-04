"""Database access for the segmentation pipeline.

Credentials come from .env via `DatabaseConfig`; nothing here is hardcoded.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, Engine

from intelligence_audience_segmentation.config import DatabaseConfig
from intelligence_audience_segmentation.db_setup import (
    CUSTOMER_FEATURES_COLUMNS,
    validate_schema_name,
)

CUSTOMER_FEATURE_COLUMN_NAMES = [name for name, _ in CUSTOMER_FEATURES_COLUMNS]


def get_engine(cfg: Optional[DatabaseConfig] = None) -> Engine:
    """Build a pooled SQLAlchemy engine from .env settings."""
    cfg = cfg or DatabaseConfig()
    url = URL.create(
        "postgresql+psycopg2",
        username=cfg.user,
        password=cfg.password,
        host=cfg.host,
        port=cfg.port,
        database=cfg.dbname,
    )
    return create_engine(url, pool_pre_ping=True)


def get_schema(cfg: Optional[DatabaseConfig] = None) -> str:
    return validate_schema_name((cfg or DatabaseConfig()).schema)


def load_customer_features(engine: Engine, schema: Optional[str] = None) -> pd.DataFrame:
    """Read every customer row from `<schema>.customer_features`, ordered by subject_id."""
    schema = validate_schema_name(schema or get_schema())
    cols = ", ".join(CUSTOMER_FEATURE_COLUMN_NAMES)
    query = text(f"SELECT {cols} FROM {schema}.customer_features ORDER BY subject_id")
    return pd.read_sql(query, engine)


def live_model_version_sql(schema: str) -> str:
    """Scalar subquery: the single active live model_version_id.

    Excludes 'candidate' and 'retired' models. If a row is explicitly tagged 'live' in
    `model_tags->>'status'`, it wins; otherwise (legacy rows before status tags existed) the
    single newest non-candidate/non-retired model is treated as live.
    """
    schema = validate_schema_name(schema)
    return f"""(
        SELECT mv.model_version_id
        FROM {schema}.model_versions mv
        WHERE COALESCE(mv.model_tags->>'status', '') NOT IN ('candidate', 'retired')
        ORDER BY (CASE WHEN mv.model_tags->>'status' = 'live' THEN 0 ELSE 1 END),
                 mv.training_timestamp DESC NULLS LAST,
                 mv.model_version_id DESC
        LIMIT 1
    )"""


def fetch_latest_model_version(engine: Engine, schema: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return the active live model_versions row, or None if no live model exists."""
    schema = validate_schema_name(schema or get_schema())
    query = text(
        f"""
        SELECT model_version_id, model_path, training_data_hash, config_hash, training_timestamp
        FROM {schema}.model_versions
        WHERE model_version_id = {live_model_version_sql(schema)}
        """
    )
    with engine.connect() as conn:
        row = conn.execute(query).mappings().first()
    return dict(row) if row else None


def current_model_version_sql(schema: str) -> str:
    """Scalar subquery: the active live model that has predictions.

    "Current segments" are every prediction row of this model version: its training/promotion
    batch plus any scoring batches. Candidate and retired models are never selected.
    """
    schema = validate_schema_name(schema)
    return f"""(
        SELECT mv.model_version_id
        FROM {schema}.model_versions mv
        WHERE COALESCE(mv.model_tags->>'status', '') NOT IN ('candidate', 'retired')
          AND EXISTS (
              SELECT 1 FROM {schema}.segment_predictions sp
              WHERE sp.model_version = mv.model_version_id
          )
        ORDER BY (CASE WHEN mv.model_tags->>'status' = 'live' THEN 0 ELSE 1 END),
                 mv.training_timestamp DESC NULLS LAST,
                 mv.model_version_id DESC
        LIMIT 1
    )"""


def fetch_latest_assignments(engine: Engine, schema: Optional[str] = None) -> pd.DataFrame:
    """subject_id -> segment_name under the current model version (empty frame if none)."""
    schema = validate_schema_name(schema or get_schema())
    query = text(
        f"""
        SELECT subject_id, segment_name
        FROM {schema}.segment_predictions
        WHERE model_version = {current_model_version_sql(schema)}
        """
    )
    return pd.read_sql(query, engine)


def fetch_model_status(
    engine: Engine, model_version: str, schema: Optional[str] = None
) -> Optional[str]:
    """Return the raw `model_tags->>'status'` for `model_version`, or None if untagged/missing."""
    if not hasattr(engine, "connect"):
        return None
    schema = validate_schema_name(schema or get_schema())
    query = text(
        f"""
        SELECT model_tags->>'status'
        FROM {schema}.model_versions
        WHERE model_version_id = :mv
        LIMIT 1
        """
    )
    with engine.connect() as conn:
        return conn.execute(query, {"mv": model_version}).scalar_one_or_none()


def load_unscored_customers(engine: Engine, model_version: str, schema: Optional[str] = None) -> pd.DataFrame:
    """customer_features rows that have no segment_predictions row for `model_version`."""
    schema = validate_schema_name(schema or get_schema())
    cols = ", ".join(f"cf.{c}" for c in CUSTOMER_FEATURE_COLUMN_NAMES)
    query = text(
        f"""
        SELECT {cols}
        FROM {schema}.customer_features cf
        WHERE NOT EXISTS (
            SELECT 1 FROM {schema}.segment_predictions sp
            WHERE sp.subject_id = cf.subject_id AND sp.model_version = :model_version
        )
        ORDER BY cf.subject_id
        """
    )
    return pd.read_sql(query, engine, params={"model_version": model_version})

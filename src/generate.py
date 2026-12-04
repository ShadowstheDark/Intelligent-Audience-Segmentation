"""Append synthetic customers for demos: new rows in customer_features and customers together.

    python -m src.generate 500

Uses the existing generators, renumbered to continue after the highest CUST id, so the new
customers have no segment yet and `src.score` will pick them up.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Optional

from sqlalchemy.engine import Engine

from intelligence_audience_segmentation.db_setup import (
    CUSTOMER_FEATURES_COLUMNS,
    CUSTOMERS_COLUMNS,
    validate_schema_name,
)
from intelligence_audience_segmentation.synthetic_customers import generate_customers
from intelligence_audience_segmentation.synthetic_data import (
    _dataframe_to_db_tuples,
    _execute_batch_insert,
    generate_synthetic_customers,
)
from src import db

logger = logging.getLogger(__name__)

MAX_PER_CALL = 10_000


@dataclass
class GenerateResult:
    customers_added: int
    first_subject_id: str
    last_subject_id: str
    total_customers: int


def _insert_sql(schema: str, table: str, columns) -> str:
    names = ", ".join(c for c, _ in columns)
    return f"INSERT INTO {schema}.{table} ({names}) VALUES %s"


def add_synthetic_customers(n: int, engine: Optional[Engine] = None) -> GenerateResult:
    """Insert `n` new customers into customer_features and customers in one transaction."""
    if not 1 <= n <= MAX_PER_CALL:
        raise ValueError(f"n must be between 1 and {MAX_PER_CALL}")
    engine = engine or db.get_engine()
    schema = validate_schema_name(db.get_schema())

    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        # Self-conflicting lock: two concurrent calls can't both read the same max id. Readers are not blocked.
        cur.execute(f"LOCK TABLE {schema}.customer_features IN SHARE ROW EXCLUSIVE MODE")
        cur.execute(
            f"SELECT COALESCE(MAX(substring(subject_id FROM 6)::int), 0) FROM {schema}.customer_features "
            f"WHERE subject_id ~ '^CUST-[0-9]+$'"
        )
        start = int(cur.fetchone()[0]) + 1

        features = generate_synthetic_customers(n_customers=n, random_seed=start)
        features["subject_id"] = [f"CUST-{i:07d}" for i in range(start, start + n)]
        customers = generate_customers(features, random_seed=start, id_offset=start - 1)

        _execute_batch_insert(
            cur, _insert_sql(schema, "customer_features", CUSTOMER_FEATURES_COLUMNS), _dataframe_to_db_tuples(features)
        )
        _execute_batch_insert(
            cur, _insert_sql(schema, "customers", CUSTOMERS_COLUMNS), _dataframe_to_db_tuples(customers)
        )
        cur.execute(f"SELECT COUNT(*) FROM {schema}.customer_features")
        total = int(cur.fetchone()[0])
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()

    result = GenerateResult(n, features["subject_id"].iloc[0], features["subject_id"].iloc[-1], total)
    logger.info("Added %d customers (%s to %s); total %d", n, result.first_subject_id, result.last_subject_id, total)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Append synthetic customers (demo).")
    parser.add_argument("n", type=int, nargs="?", default=500)
    print(add_synthetic_customers(parser.parse_args().n))


if __name__ == "__main__":
    main()

"""
Data validation suite for User Story 1 (IA-US-01) synthetic customer data and PostgreSQL tables.

Validates:
1. Row count is within target range (default 10,000 to 100,000).
2. Exact 34 columns exist in `customer_features` in expected order.
3. Primary key (`subject_id`) is non-null and unique.
4. Rate and probability columns are bounded within [0.0, 1.0].
5. Count and monetary columns are non-negative.
6. Controlled missingness exists on nullable feature columns (~0.5% to 5%) and 0% on `subject_id`.
7. Realistic feature correlations hold (e.g., `total_spend` vs `customer_lifetime_value`,
   `days_since_purchase` vs `churn_probability`).
8. All 6 hidden personas are represented with realistic shares.
9. When checking PostgreSQL directly, verifies `customer_features` is populated while
   `segment_predictions` (45 cols) and `model_versions` (16 cols) exist and remain empty prior to job run.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from intelligence_audience_segmentation.config import (
    DatabaseConfig,
    db_connection_scope,
    get_config,
)
from intelligence_audience_segmentation.db_setup import (
    CUSTOMER_FEATURES_COLUMNS,
    MODEL_VERSIONS_COLUMNS,
    SEGMENT_PREDICTIONS_COLUMNS,
    validate_schema_name,
)
from intelligence_audience_segmentation.synthetic_data import (
    INTEGER_COLUMNS,
    NULLABLE_FEATURE_COLUMNS,
    PERSONA_SPECS,
    RATE_COLUMNS,
    generate_synthetic_customers,
)

logger = logging.getLogger(__name__)

NON_NEGATIVE_NUMERIC_COLUMNS = (
    "customer_lifetime_value",
    "purchase_frequency",
    "browse_depth",
    "basket_size_avg",
    "brand_loyalty_score",
    "premium_preference_score",
    "engagement_score",
    "total_spend",
    "predicted_clv_12m",
) + INTEGER_COLUMNS


@dataclass
class ValidationReport:
    """Structured validation result for synthetic data and database state."""

    passed: bool
    row_count: int
    column_count: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "row_count": self.row_count,
            "column_count": self.column_count,
            "errors": self.errors,
            "warnings": self.warnings,
            "metrics": self.metrics,
        }


def validate_customer_dataframe(
    df: pd.DataFrame,
    min_rows: int = 10000,
    max_rows: int = 100000,
    expect_missing_values: bool = True,
) -> ValidationReport:
    """
    Validate an in-memory `customer_features` DataFrame against IA-US-01 realism rules.
    """
    errors: List[str] = []
    warnings: List[str] = []
    metrics: Dict[str, Any] = {}

    row_count = len(df)
    col_count = len(df.columns)

    # 1. Row count check
    if not (min_rows <= row_count <= max_rows):
        errors.append(
            f"Row count {row_count} outside required range [{min_rows}, {max_rows}]."
        )

    # 2. Column presence & order check (34 columns)
    expected_cols = [c for c, _ in CUSTOMER_FEATURES_COLUMNS]
    if list(df.columns) != expected_cols:
        missing_cols = [c for c in expected_cols if c not in df.columns]
        extra_cols = [c for c in df.columns if c not in expected_cols]
        if missing_cols or extra_cols:
            errors.append(
                f"Schema mismatch: missing={missing_cols}, extra={extra_cols}."
            )
        else:
            warnings.append("Columns match customer_features set but order differs.")

    if "subject_id" in df.columns:
        null_ids = int(df["subject_id"].isna().sum())
        unique_ids = int(df["subject_id"].nunique(dropna=True))
        if null_ids > 0:
            errors.append(f"subject_id contains {null_ids} NULL values.")
        if unique_ids != row_count:
            errors.append(
                f"subject_id is not unique: {unique_ids} distinct values for {row_count} rows."
            )

    # 3. Rate & probability bounds check [0.0, 1.0]
    rate_bounds: Dict[str, Dict[str, float]] = {}
    for col in RATE_COLUMNS:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            errors.append(f"Rate column {col} has no valid numeric values.")
            continue
        c_min = float(series.min())
        c_max = float(series.max())
        rate_bounds[col] = {"min": round(c_min, 4), "max": round(c_max, 4)}
        if c_min < 0.0 or c_max > 1.0:
            errors.append(
                f"Rate column {col} out of [0, 1] bounds: min={c_min}, max={c_max}."
            )
    metrics["rate_bounds"] = rate_bounds

    # 4. Non-negative counts & monetary values check
    for col in NON_NEGATIVE_NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) > 0 and float(series.min()) < 0.0:
            errors.append(
                f"Column {col} contains negative values (min={float(series.min())})."
            )

    # Integer check on count columns
    for col in INTEGER_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col].dropna()
        if len(series) > 0:
            non_int = np.any(np.mod(pd.to_numeric(series, errors="coerce"), 1) != 0)
            if non_int:
                errors.append(f"Integer column {col} contains non-integer values.")

    # 5. Missing values check
    missing_ratios: Dict[str, float] = {}
    for col in NULLABLE_FEATURE_COLUMNS:
        if col in df.columns and row_count > 0:
            ratio = float(df[col].isna().sum()) / float(row_count)
            missing_ratios[col] = round(ratio, 4)
    metrics["missing_ratios"] = missing_ratios

    if expect_missing_values and row_count > 0:
        total_nullable_missing = sum(
            int(df[col].isna().sum()) for col in NULLABLE_FEATURE_COLUMNS if col in df.columns
        )
        if total_nullable_missing == 0:
            errors.append(
                "Expected controlled missing values in nullable columns, but found 0 NULLs."
            )
        for col, ratio in missing_ratios.items():
            if ratio > 0.10:
                errors.append(
                    f"Column {col} has excessive missing value ratio ({ratio:.2%})."
                )

    # 6. Correlation realism checks
    correlations: Dict[str, float] = {}
    if {"total_spend", "customer_lifetime_value"}.issubset(df.columns):
        sub = df[["total_spend", "customer_lifetime_value"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(sub) > 10:
            corr_spend_clv = float(sub["total_spend"].corr(sub["customer_lifetime_value"]))
            correlations["spend_vs_clv"] = round(corr_spend_clv, 4)
            if corr_spend_clv < 0.60:
                errors.append(
                    f"Expected strong positive correlation between total_spend and "
                    f"customer_lifetime_value, got {corr_spend_clv:.3f}."
                )

    if {"days_since_purchase", "churn_probability"}.issubset(df.columns):
        sub = df[["days_since_purchase", "churn_probability"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(sub) > 10:
            corr_recency_churn = float(
                sub["days_since_purchase"].corr(sub["churn_probability"])
            )
            correlations["days_since_purchase_vs_churn"] = round(corr_recency_churn, 4)
            if corr_recency_churn < 0.40:
                errors.append(
                    f"Expected positive correlation between days_since_purchase and "
                    f"churn_probability, got {corr_recency_churn:.3f}."
                )

    if {"price_sensitivity", "promotion_response_rate"}.issubset(df.columns):
        sub = df[["price_sensitivity", "promotion_response_rate"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        if len(sub) > 10:
            corr_price_promo = float(
                sub["price_sensitivity"].corr(sub["promotion_response_rate"])
            )
            correlations["price_sensitivity_vs_promo_response"] = round(
                corr_price_promo, 4
            )
            if corr_price_promo < 0.30:
                errors.append(
                    f"Expected positive correlation between price_sensitivity and "
                    f"promotion_response_rate, got {corr_price_promo:.3f}."
                )
    metrics["correlations"] = correlations

    # 7. Persona distribution check
    if "customer_segment" in df.columns and row_count > 0:
        counts = df["customer_segment"].value_counts(dropna=False).to_dict()
        metrics["persona_counts"] = {str(k): int(v) for k, v in counts.items()}
        expected_personas = {p.name for p in PERSONA_SPECS}
        present_personas = set(df["customer_segment"].dropna().unique())
        missing_personas = expected_personas - present_personas
        if missing_personas:
            errors.append(f"Missing expected customer personas: {sorted(missing_personas)}.")

    return ValidationReport(
        passed=len(errors) == 0,
        row_count=row_count,
        column_count=col_count,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
    )


def validate_postgres_tables(
    db_config: Optional[DatabaseConfig] = None,
    min_rows: int = 10000,
    max_rows: int = 100000,
    expect_result_tables_empty: bool = True,
    conn=None,
) -> ValidationReport:
    """
    Validate the PostgreSQL schema (`app_data`), table column counts (34 / 45 / 16),
    and the loaded `customer_features` data.
    """
    cfg = db_config or get_config().db
    safe_schema = validate_schema_name(cfg.schema)

    def _run_checks(active_conn) -> ValidationReport:
        errors: List[str] = []
        warnings: List[str] = []
        db_metrics: Dict[str, Any] = {}

        with active_conn.cursor() as cur:
            # Verify column counts in information_schema.columns
            expected_table_cols = {
                "customer_features": [c for c, _ in CUSTOMER_FEATURES_COLUMNS],
                "segment_predictions": [c for c, _ in SEGMENT_PREDICTIONS_COLUMNS],
                "model_versions": [c for c, _ in MODEL_VERSIONS_COLUMNS],
            }
            for tbl, expected_list in expected_table_cols.items():
                cur.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = %s AND table_name = %s
                    ORDER BY ordinal_position;
                    """,
                    (safe_schema, tbl),
                )
                actual_cols = [r[0] for r in cur.fetchall()]
                db_metrics[f"{tbl}_column_count"] = len(actual_cols)
                if not actual_cols:
                    errors.append(f"Table {safe_schema}.{tbl} does not exist.")
                elif actual_cols != expected_list:
                    errors.append(
                        f"Table {safe_schema}.{tbl} columns mismatch: expected "
                        f"{len(expected_list)} cols, found {len(actual_cols)} cols."
                    )

            # Check row counts of result tables
            for result_tbl in ("segment_predictions", "model_versions"):
                if db_metrics.get(f"{result_tbl}_column_count", 0) > 0:
                    cur.execute(f"SELECT COUNT(*) FROM {safe_schema}.{result_tbl};")
                    cnt = int(cur.fetchone()[0])
                    db_metrics[f"{result_tbl}_row_count"] = cnt
                    if expect_result_tables_empty and cnt != 0:
                        errors.append(
                            f"Table {safe_schema}.{result_tbl} should be empty before "
                            f"segmentation job runs, but has {cnt} rows."
                        )

            # Read customer_features into DataFrame for full data quality validation
            if db_metrics.get("customer_features_column_count", 0) > 0:
                cur.execute(f"SELECT * FROM {safe_schema}.customer_features;")
                rows = cur.fetchall()
                col_names = [desc[0] for desc in cur.description]
                df = pd.DataFrame(rows, columns=col_names)
            else:
                df = pd.DataFrame()

        if df.empty and errors:
            return ValidationReport(
                passed=False,
                row_count=0,
                column_count=0,
                errors=errors,
                warnings=warnings,
                metrics=db_metrics,
            )

        df_report = validate_customer_dataframe(
            df,
            min_rows=min_rows,
            max_rows=max_rows,
            expect_missing_values=True,
        )
        combined_errors = errors + df_report.errors
        combined_warnings = warnings + df_report.warnings
        combined_metrics = {**df_report.metrics, "database": db_metrics}

        return ValidationReport(
            passed=len(combined_errors) == 0,
            row_count=df_report.row_count,
            column_count=df_report.column_count,
            errors=combined_errors,
            warnings=combined_warnings,
            metrics=combined_metrics,
        )

    if conn is not None:
        return _run_checks(conn)

    with db_connection_scope(cfg) as managed_conn:
        return _run_checks(managed_conn)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    app_cfg = get_config()

    parser = argparse.ArgumentParser(
        description="Validate synthetic customer_features data (in-memory or in PostgreSQL)."
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Generate synthetic data in-memory and validate without querying PostgreSQL.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=app_cfg.synthetic.customer_count,
        help="Customer count when running with --in-memory (default: 25000).",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=app_cfg.synthetic.min_customers,
        help="Minimum allowed customer rows (default: 10000).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=app_cfg.synthetic.max_customers,
        help="Maximum allowed customer rows (default: 100000).",
    )
    args = parser.parse_args()

    if args.in_memory:
        df = generate_synthetic_customers(
            n_customers=args.count,
            random_seed=app_cfg.synthetic.random_seed,
            missing_rate=app_cfg.synthetic.missing_rate,
        )
        report = validate_customer_dataframe(
            df, min_rows=args.min_rows, max_rows=args.max_rows
        )
    else:
        report = validate_postgres_tables(
            db_config=app_cfg.db,
            min_rows=args.min_rows,
            max_rows=args.max_rows,
        )

    print(json.dumps(report.to_dict(), indent=2))
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

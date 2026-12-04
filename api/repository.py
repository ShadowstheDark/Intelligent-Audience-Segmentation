"""All SQL used by the segments API. Routes depend on this class, so tests can swap in a fake."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.engine import Connection

from intelligence_audience_segmentation.db_setup import validate_schema_name
from src.db import current_model_version_sql, live_model_version_sql
from src.health import (
    LOW_CONFIDENCE_THRESHOLD,
    fetch_latest_batch_confidence,
    fetch_model_metadata,
)
from src.lifecycle import effective_status

CUSTOMER_COLUMNS = """
    subject_id, segment_id, segment_name, cluster_id, confidence_score,
    customer_lifetime_value, total_spend, days_since_last_purchase, churn_probability
"""

PROFILE_METRICS = {
    "age": "cf.age",
    "customer_lifetime_value": "cf.customer_lifetime_value",
    "total_spend": "cf.total_spend",
    "total_purchases": "cf.total_purchases",
    "basket_size_avg": "cf.basket_size_avg",
    "days_since_purchase": "cf.days_since_purchase",
    "total_sessions": "cf.total_sessions",
    "engagement_score": "cf.engagement_score",
    "email_engagement_rate": "cf.email_engagement_rate",
    "promotion_response_rate": "cf.promotion_response_rate",
    "cart_abandonment_rate": "cf.cart_abandonment_rate",
    "brand_loyalty_score": "cf.brand_loyalty_score",
    "churn_probability": "cf.churn_probability",
    "consent_marketing": "c.consent_marketing::int",
    "consent_email": "c.consent_email::int",
    "consent_sms": "c.consent_sms::int",
}
PROFILE_MIXES = {
    "device_preference": "cf.device_preference",
    "primary_interests": "cf.primary_interests",
    "location": "cf.location",
    "income_level": "cf.income_level",
    "preferred_channel": "cf.preferred_channel",
    "person_gender": "c.person_gender",
}


class SegmentRepository:
    def __init__(self, conn: Connection, schema: str) -> None:
        self.conn = conn
        self.s = validate_schema_name(schema)

    def ping(self) -> None:
        self.conn.execute(text("SELECT 1"))

    def current_view(self) -> Optional[Dict[str, Any]]:
        """Current model version and the batches under it (training batch + scoring batches)."""
        rows = self.conn.execute(
            text(
                f"""
                SELECT model_version, batch_id, MAX(batch_timestamp) AS batch_timestamp
                FROM {self.s}.segment_predictions
                WHERE model_version = {current_model_version_sql(self.s)}
                GROUP BY model_version, batch_id
                ORDER BY MAX(batch_timestamp) DESC NULLS LAST, batch_id DESC
                """
            )
        ).mappings().all()
        if not rows:
            return None
        return {
            "model_version": rows[0]["model_version"],
            "batch_id": rows[0]["batch_id"],
            "batch_timestamp": rows[0]["batch_timestamp"],
            "batch_ids": [r["batch_id"] for r in rows],
        }

    def segment_summary(self, model_version: str) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            text(
                f"""
                SELECT segment_id, segment_name,
                       COUNT(*)                                   AS customer_count,
                       ROUND(AVG(customer_lifetime_value)::numeric, 2) AS avg_clv,
                       ROUND(AVG(churn_probability)::numeric, 4)       AS avg_churn_probability
                FROM {self.s}.segment_predictions
                WHERE model_version = :model_version
                GROUP BY segment_id, segment_name
                ORDER BY customer_count DESC
                """
            ),
            {"model_version": model_version},
        ).mappings()
        return [dict(r) for r in rows]

    def _profile_from(self) -> str:
        return f"""
            FROM {self.s}.segment_predictions sp
            JOIN {self.s}.customer_features cf ON cf.subject_id = sp.subject_id
            LEFT JOIN {self.s}.customers c ON c.subject_id = sp.subject_id
            WHERE sp.model_version = :model_version
        """

    def segment_averages(self, model_version: str) -> List[Dict[str, Any]]:
        """One row per segment plus an overall row (segment_id NULL), via GROUPING SETS."""
        avgs = ",\n".join(f"AVG({expr})::float AS {name}" for name, expr in PROFILE_METRICS.items())
        rows = self.conn.execute(
            text(
                f"""
                SELECT sp.segment_id, sp.segment_name, COUNT(*) AS customer_count,
                       {avgs}
                {self._profile_from()}
                GROUP BY GROUPING SETS ((sp.segment_id, sp.segment_name), ())
                ORDER BY customer_count DESC
                """
            ),
            {"model_version": model_version},
        ).mappings()
        return [dict(r) for r in rows]

    def segment_mixes(self, model_version: str) -> List[Dict[str, Any]]:
        """Counts per (attribute, segment, value) for the categorical columns."""
        parts = [
            f"SELECT '{name}' AS attribute, sp.segment_name, COALESCE({expr}::text, 'Unknown') AS value, "
            f"COUNT(*) AS customer_count {self._profile_from()} GROUP BY sp.segment_name, 3"
            for name, expr in PROFILE_MIXES.items()
        ]
        rows = self.conn.execute(
            text(" UNION ALL ".join(parts) + " ORDER BY 1, 2, 4 DESC"), {"model_version": model_version}
        ).mappings()
        return [dict(r) for r in rows]

    def customers(
        self, model_version: str, segment_id: Optional[str], limit: int, offset: int
    ) -> Dict[str, Any]:
        where = "model_version = :model_version" + (" AND segment_id = :segment_id" if segment_id else "")
        params = {"model_version": model_version, "segment_id": segment_id, "limit": limit, "offset": offset}
        total = self.conn.execute(
            text(f"SELECT COUNT(*) FROM {self.s}.segment_predictions WHERE {where}"), params
        ).scalar_one()
        rows = self.conn.execute(
            text(
                f"""
                SELECT {CUSTOMER_COLUMNS}
                FROM {self.s}.segment_predictions
                WHERE {where}
                ORDER BY subject_id
                LIMIT :limit OFFSET :offset
                """
            ),
            params,
        ).mappings()
        return {"total": int(total), "rows": [dict(r) for r in rows]}

    def segment_exists(self, model_version: str, segment_id: str) -> bool:
        return bool(
            self.conn.execute(
                text(
                    f"""
                    SELECT EXISTS (
                        SELECT 1 FROM {self.s}.segment_predictions
                        WHERE model_version = :model_version AND segment_id = :segment_id
                    )
                    """
                ),
                {"model_version": model_version, "segment_id": segment_id},
            ).scalar_one()
        )

    def export_segment_rows(
        self,
        model_version: str,
        segment_id: str,
        *,
        min_confidence: float = 0.0,
        consented_only: bool = True,
    ) -> List[Dict[str, Any]]:
        """IDs + segment + confidence + scored_at for CSV export (no PII)."""
        consent_join = (
            f"JOIN {self.s}.customers c ON c.subject_id = sp.subject_id "
            f"AND c.consent_marketing = true AND c.customer_status = 'Active'"
            if consented_only
            else ""
        )
        rows = self.conn.execute(
            text(
                f"""
                SELECT sp.subject_id,
                       sp.segment_id,
                       sp.segment_name,
                       sp.confidence_score::float AS confidence,
                       sp.prediction_timestamp AS scored_at
                FROM {self.s}.segment_predictions sp
                {consent_join}
                WHERE sp.model_version = :model_version
                  AND sp.segment_id = :segment_id
                  AND COALESCE(sp.confidence_score, 0.0) >= :min_confidence
                ORDER BY sp.confidence_score DESC NULLS LAST, sp.subject_id ASC
                """
            ),
            {
                "model_version": model_version,
                "segment_id": segment_id,
                "min_confidence": min_confidence,
            },
        ).mappings()
        return [dict(r) for r in rows]

    def customer_segment(self, subject_id: str, model_version: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            text(
                f"""
                SELECT {CUSTOMER_COLUMNS}, batch_id, model_version, prediction_timestamp
                FROM {self.s}.segment_predictions
                WHERE model_version = :model_version AND subject_id = :subject_id
                ORDER BY prediction_timestamp DESC
                LIMIT 1
                """
            ),
            {"model_version": model_version, "subject_id": subject_id},
        ).mappings().first()
        return dict(row) if row else None

    def latest_model(self) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            text(
                f"""
                SELECT model_version_id, model_type, cluster_size, training_sample_size,
                       feature_names, metrics_payload, training_timestamp, training_data_hash
                FROM {self.s}.model_versions
                WHERE model_version_id = {live_model_version_sql(self.s)}
                """
            )
        ).mappings().first()
        return dict(row) if row else None

    def _live_model_id(self) -> Optional[str]:
        return self.conn.execute(text(f"SELECT {live_model_version_sql(self.s)}")).scalar_one_or_none()

    def model_versions(self, limit: int) -> List[Dict[str, Any]]:
        live_id = self._live_model_id()
        rows = self.conn.execute(
            text(
                f"""
                SELECT model_version_id, model_type, cluster_size, training_sample_size,
                       training_timestamp, model_tags, metrics_payload
                FROM {self.s}.model_versions
                ORDER BY training_timestamp DESC NULLS LAST, model_version_id DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        ).mappings().all()
        out = []
        for r in rows:
            raw_status = (r["model_tags"] or {}).get("status")
            out.append({
                "model_version_id": r["model_version_id"],
                "model_type": r["model_type"],
                "cluster_size": r["cluster_size"],
                "training_sample_size": r["training_sample_size"],
                "training_timestamp": r["training_timestamp"],
                "status": effective_status(raw_status, r["model_version_id"], live_id),
                "metrics_payload": r["metrics_payload"],
            })
        return out

    def model_detail(self, model_version: str) -> Optional[Dict[str, Any]]:
        live_id = self._live_model_id()
        row = self.conn.execute(
            text(
                f"""
                SELECT model_version_id, model_type, cluster_size, training_sample_size,
                       training_timestamp, model_tags, metrics_payload
                FROM {self.s}.model_versions
                WHERE model_version_id = :mv
                LIMIT 1
                """
            ),
            {"mv": model_version},
        ).mappings().first()
        if not row:
            return None
        raw_status = (row["model_tags"] or {}).get("status")
        return {
            "model_version_id": row["model_version_id"],
            "model_type": row["model_type"],
            "cluster_size": row["cluster_size"],
            "training_sample_size": row["training_sample_size"],
            "training_timestamp": row["training_timestamp"],
            "status": effective_status(raw_status, row["model_version_id"], live_id),
            "metrics_payload": row["metrics_payload"],
        }

    def live_model_detail(self) -> Optional[Dict[str, Any]]:
        live_id = self._live_model_id()
        return self.model_detail(live_id) if live_id else None

    def model_metadata(self, model_version: Optional[str] = None) -> Optional[Dict[str, Any]]:
        return fetch_model_metadata(self.conn, self.s, model_version)

    def batch_confidence_stats(
        self,
        model_version: str,
        batch_prefix: str,
        cutoff: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> Optional[Dict[str, Any]]:
        return fetch_latest_batch_confidence(self.conn, self.s, model_version, batch_prefix, cutoff)

    def batches(self, limit: int) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            text(
                f"""
                SELECT batch_id, MAX(batch_timestamp) AS batch_timestamp,
                       MAX(model_version) AS model_version, COUNT(*) AS customer_count
                FROM {self.s}.segment_predictions
                GROUP BY batch_id
                ORDER BY MAX(batch_timestamp) DESC NULLS LAST
                LIMIT :limit
                """
            ),
            {"limit": limit},
        ).mappings()
        return [dict(r) for r in rows]

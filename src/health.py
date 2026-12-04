"""Confidence-based model health check.

Compares the latest scoring batch's confidence distribution against the model's training baseline
to flag when data may have drifted enough to warrant retraining.

Thresholds are judgement calls tuned against the Nov 2026 synthetic noise stress test (D16) and
should be recalibrated once real production drift data is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy import text
from sqlalchemy.engine import Connection, Engine

from intelligence_audience_segmentation.db_setup import validate_schema_name
from src import db

# --- Health thresholds --------------------------------------------------------------------------------
LOW_CONFIDENCE_THRESHOLD: float = 0.2
LOW_CONF_SHARE_MULTIPLIER: float = 2.0
LOW_CONF_SHARE_FLOOR: float = 0.05  # prevents hair-trigger warnings if training low-conf share is 0%
AVG_CONF_MAX_DROP: float = 0.10
MIN_SCORED_FOR_HEALTH: int = 30
_EPS: float = 1e-9

TRAINING_BATCH_PREFIX: str = "batch_"
SCORING_BATCH_PREFIX: str = "score_"


class ModelHealthNotFoundError(LookupError):
    """The requested model version (or any trained model) does not exist."""


@dataclass
class ModelHealth:
    model_version: str
    baseline_low_conf_share: Optional[float]
    current_low_conf_share: Optional[float]
    baseline_avg_conf: Optional[float]
    current_avg_conf: Optional[float]
    n_scored: int
    last_scored_at: Optional[datetime]
    status: str  # "healthy" | "warning" | "unknown"
    message: str


def _round_opt(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)


def evaluate_model_health(
    *,
    model_version: str,
    baseline_low_conf_share: Optional[float],
    current_low_conf_share: Optional[float],
    baseline_avg_conf: Optional[float],
    current_avg_conf: Optional[float],
    n_scored: int,
    last_scored_at: Optional[datetime] = None,
) -> ModelHealth:
    """Pure status evaluation from baseline and latest-scoring confidence stats (no DB)."""
    base_low = _round_opt(baseline_low_conf_share)
    curr_low = _round_opt(current_low_conf_share)
    base_avg = _round_opt(baseline_avg_conf)
    curr_avg = _round_opt(current_avg_conf)

    if n_scored <= 0 or current_low_conf_share is None or current_avg_conf is None:
        return ModelHealth(
            model_version=model_version,
            baseline_low_conf_share=base_low,
            current_low_conf_share=None,
            baseline_avg_conf=base_avg,
            current_avg_conf=None,
            n_scored=0,
            last_scored_at=None,
            status="unknown",
            message=(
                "No new customers have been scored with this model yet; "
                "health will appear after the first scoring run."
            ),
        )

    if n_scored < MIN_SCORED_FOR_HEALTH:
        return ModelHealth(
            model_version=model_version,
            baseline_low_conf_share=base_low,
            current_low_conf_share=curr_low,
            baseline_avg_conf=base_avg,
            current_avg_conf=curr_avg,
            n_scored=int(n_scored),
            last_scored_at=last_scored_at,
            status="unknown",
            message=(
                f"Only {n_scored} customers in the latest scoring batch; "
                f"need at least {MIN_SCORED_FOR_HEALTH} for a reliable health check."
            ),
        )

    if baseline_low_conf_share is None or baseline_avg_conf is None:
        return ModelHealth(
            model_version=model_version,
            baseline_low_conf_share=base_low,
            current_low_conf_share=curr_low,
            baseline_avg_conf=base_avg,
            current_avg_conf=curr_avg,
            n_scored=int(n_scored),
            last_scored_at=last_scored_at,
            status="unknown",
            message="Training baseline confidence metrics are unavailable for this model.",
        )

    share_limit = max(LOW_CONF_SHARE_MULTIPLIER * baseline_low_conf_share, LOW_CONF_SHARE_FLOOR)
    share_bad = current_low_conf_share > share_limit + _EPS
    avg_drop = baseline_avg_conf - current_avg_conf
    avg_bad = avg_drop > AVG_CONF_MAX_DROP + _EPS

    if not share_bad and not avg_bad:
        return ModelHealth(
            model_version=model_version,
            baseline_low_conf_share=base_low,
            current_low_conf_share=curr_low,
            baseline_avg_conf=base_avg,
            current_avg_conf=curr_avg,
            n_scored=int(n_scored),
            last_scored_at=last_scored_at,
            status="healthy",
            message=(
                f"Confidence on the latest {n_scored:,} scored customers matches training "
                f"(low-confidence share {current_low_conf_share:.1%} vs. {baseline_low_conf_share:.1%} baseline; "
                f"average confidence {current_avg_conf:.2f} vs. {baseline_avg_conf:.2f})."
            ),
        )

    reasons = []
    if share_bad:
        reasons.append(
            f"low-confidence share rose to {current_low_conf_share:.1%} "
            f"(baseline {baseline_low_conf_share:.1%}, limit {share_limit:.1%})"
        )
    if avg_bad:
        reasons.append(
            f"average confidence dropped by {avg_drop:.2f} to {current_avg_conf:.2f} "
            f"(baseline {baseline_avg_conf:.2f}, max drop {AVG_CONF_MAX_DROP:.2f})"
        )
    detail = " and ".join(reasons)
    return ModelHealth(
        model_version=model_version,
        baseline_low_conf_share=base_low,
        current_low_conf_share=curr_low,
        baseline_avg_conf=base_avg,
        current_avg_conf=curr_avg,
        n_scored=int(n_scored),
        last_scored_at=last_scored_at,
        status="warning",
        message=f"Scoring confidence has degraded on the latest {n_scored:,} customers: {detail}. Consider retraining.",
    )


def build_model_health(
    model_row: Dict[str, Any],
    scoring_stats: Optional[Dict[str, Any]],
    training_fallback: Optional[Dict[str, Any]] = None,
) -> ModelHealth:
    """Resolve baseline from model metadata (with read-only training-batch fallback) and evaluate."""
    payload = model_row.get("metrics_payload") or {}
    base_low = payload.get("low_confidence_share")
    base_avg = payload.get("mean_confidence")

    if training_fallback:
        if base_low is None:
            base_low = training_fallback.get("low_conf_share")
        if base_avg is None:
            base_avg = training_fallback.get("avg_conf")

    return evaluate_model_health(
        model_version=model_row["model_version_id"],
        baseline_low_conf_share=base_low,
        current_low_conf_share=scoring_stats.get("low_conf_share") if scoring_stats else None,
        baseline_avg_conf=base_avg,
        current_avg_conf=scoring_stats.get("avg_conf") if scoring_stats else None,
        n_scored=int(scoring_stats.get("n_scored", 0)) if scoring_stats else 0,
        last_scored_at=scoring_stats.get("last_scored_at") if scoring_stats else None,
    )


# --- Read-only SQL helpers (shared with api/repository.py) -------------------------------------------


def fetch_model_metadata(
    conn: Connection, schema: str, model_version: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Fetch `model_version_id` and `metrics_payload` for a given version, or the active live model."""
    s = validate_schema_name(schema)
    if model_version is not None:
        row = conn.execute(
            text(
                f"""
                SELECT model_version_id, metrics_payload
                FROM {s}.model_versions
                WHERE model_version_id = :model_version
                LIMIT 1
                """
            ),
            {"model_version": model_version},
        ).mappings().first()
    else:
        row = conn.execute(
            text(
                f"""
                SELECT model_version_id, metrics_payload
                FROM {s}.model_versions
                WHERE model_version_id = {db.live_model_version_sql(s)}
                """
            )
        ).mappings().first()
    return dict(row) if row else None


def fetch_latest_batch_confidence(
    conn: Connection,
    schema: str,
    model_version: str,
    batch_prefix: str,
    cutoff: float = LOW_CONFIDENCE_THRESHOLD,
) -> Optional[Dict[str, Any]]:
    """Aggregate confidence metrics for the newest batch matching `batch_prefix` under `model_version`."""
    s = validate_schema_name(schema)
    row = conn.execute(
        text(
            f"""
            SELECT batch_id,
                   COUNT(*) AS n_scored,
                   MAX(batch_timestamp) AS last_scored_at,
                   AVG(CASE WHEN confidence_score < :cutoff THEN 1.0 ELSE 0.0 END)::float AS low_conf_share,
                   AVG(confidence_score)::float AS avg_conf
            FROM {s}.segment_predictions
            WHERE model_version = :model_version
              AND LEFT(batch_id, LENGTH(:batch_prefix)) = :batch_prefix
              AND confidence_score IS NOT NULL
            GROUP BY batch_id
            ORDER BY MAX(batch_timestamp) DESC NULLS LAST, batch_id DESC
            LIMIT 1
            """
        ),
        {"model_version": model_version, "batch_prefix": batch_prefix, "cutoff": cutoff},
    ).mappings().first()
    return dict(row) if row else None


def get_model_health(
    model_version: Optional[str] = None,
    *,
    engine: Optional[Engine] = None,
    schema: Optional[str] = None,
) -> ModelHealth:
    """Compute confidence-based model health directly from PostgreSQL (read-only).

    If `model_version` is omitted, checks the newest trained model. Raises
    `ModelHealthNotFoundError` if no matching model exists.
    """
    eng = engine or db.get_engine()
    s = validate_schema_name(schema or db.get_schema())

    with eng.connect() as conn:
        model_row = fetch_model_metadata(conn, s, model_version)
        if not model_row:
            if model_version is not None:
                raise ModelHealthNotFoundError(f"Model version {model_version!r} not found")
            raise ModelHealthNotFoundError("No trained model found; run `python -m src.train`")

        mv = model_row["model_version_id"]
        payload = model_row.get("metrics_payload") or {}
        training_fallback = None
        if payload.get("low_confidence_share") is None or payload.get("mean_confidence") is None:
            training_fallback = fetch_latest_batch_confidence(conn, s, mv, TRAINING_BATCH_PREFIX)

        scoring_stats = fetch_latest_batch_confidence(conn, s, mv, SCORING_BATCH_PREFIX)

    return build_model_health(model_row, scoring_stats, training_fallback)

"""Unit tests for confidence-based model health rules (no DB required)."""
from __future__ import annotations

from datetime import datetime

from src.health import (
    AVG_CONF_MAX_DROP,
    LOW_CONF_SHARE_FLOOR,
    LOW_CONF_SHARE_MULTIPLIER,
    MIN_SCORED_FOR_HEALTH,
    build_model_health,
    evaluate_model_health,
)

SCORED_AT = datetime(2026, 12, 3, 10, 56, 53)


def test_healthy_within_thresholds() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.08,
        baseline_avg_conf=0.52,
        current_avg_conf=0.49,
        n_scored=500,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "healthy"
    assert res.model_version == "kmeans_k6_test"
    assert res.n_scored == 500
    assert res.last_scored_at == SCORED_AT
    assert "matches training" in res.message


def test_healthy_at_exact_boundaries_including_float_precision() -> None:
    # 0.52 - 0.42 is 0.10000000000000009 in IEEE 754 float; must not falsely trip > 0.10.
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.06 * LOW_CONF_SHARE_MULTIPLIER,
        baseline_avg_conf=0.52,
        current_avg_conf=0.52 - AVG_CONF_MAX_DROP,
        n_scored=100,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "healthy"


def test_warning_when_low_conf_share_exceeds_double_baseline() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.15,
        baseline_avg_conf=0.52,
        current_avg_conf=0.48,
        n_scored=500,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "warning"
    assert "low-confidence share" in res.message
    assert "retraining" in res.message.lower()


def test_warning_when_avg_conf_drops_more_than_threshold() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.09,
        baseline_avg_conf=0.52,
        current_avg_conf=0.40,
        n_scored=500,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "warning"
    assert "average confidence dropped" in res.message
    assert "low-confidence share" not in res.message


def test_warning_mentions_both_reasons_when_both_trip() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.25,
        baseline_avg_conf=0.52,
        current_avg_conf=0.35,
        n_scored=500,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "warning"
    assert "low-confidence share" in res.message
    assert "average confidence dropped" in res.message


def test_zero_baseline_uses_floor_not_zero() -> None:
    ok = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.0,
        current_low_conf_share=LOW_CONF_SHARE_FLOOR - 0.01,
        baseline_avg_conf=0.70,
        current_avg_conf=0.68,
        n_scored=200,
        last_scored_at=SCORED_AT,
    )
    assert ok.status == "healthy"

    bad = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.0,
        current_low_conf_share=LOW_CONF_SHARE_FLOOR + 0.01,
        baseline_avg_conf=0.70,
        current_avg_conf=0.68,
        n_scored=200,
        last_scored_at=SCORED_AT,
    )
    assert bad.status == "warning"


def test_unknown_when_no_scoring_results_yet() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=None,
        baseline_avg_conf=0.52,
        current_avg_conf=None,
        n_scored=0,
        last_scored_at=None,
    )
    assert res.status == "unknown"
    assert res.n_scored == 0
    assert res.current_low_conf_share is None
    assert res.baseline_low_conf_share == 0.06


def test_unknown_when_too_few_scored_customers() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=0.06,
        current_low_conf_share=0.40,
        baseline_avg_conf=0.52,
        current_avg_conf=0.30,
        n_scored=MIN_SCORED_FOR_HEALTH - 1,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "unknown"
    assert str(MIN_SCORED_FOR_HEALTH) in res.message


def test_unknown_when_baseline_missing() -> None:
    res = evaluate_model_health(
        model_version="kmeans_k6_test",
        baseline_low_conf_share=None,
        current_low_conf_share=0.08,
        baseline_avg_conf=0.52,
        current_avg_conf=0.50,
        n_scored=100,
        last_scored_at=SCORED_AT,
    )
    assert res.status == "unknown"


def test_build_model_health_uses_metadata_and_falls_back_for_missing_fields() -> None:
    # Existing model row missing low_confidence_share in metrics_payload -> falls back to training batch.
    model_row = {
        "model_version_id": "kmeans_k6_old",
        "metrics_payload": {"mean_confidence": 0.53},
    }
    training_fallback = {"low_conf_share": 0.057, "avg_conf": 0.529}
    scoring_stats = {
        "n_scored": 400,
        "last_scored_at": SCORED_AT,
        "low_conf_share": 0.061,
        "avg_conf": 0.525,
    }
    res = build_model_health(model_row, scoring_stats, training_fallback)
    assert res.status == "healthy"
    assert res.baseline_low_conf_share == 0.057
    assert res.baseline_avg_conf == 0.53  # kept from metrics_payload rather than overwritten
    assert res.current_low_conf_share == 0.061

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import pandas as pd
import pytest

from intelligence_audience_segmentation.db_setup import get_table_column_names
from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from src import train as train_mod
from src.features import clean
from src.model import FALLBACK_NAME, NAMING_RULES, name_segments, segment_id_for, select_k
from src.train import (
    TrainConfig,
    compute_config_hash,
    compute_data_hash,
    segment_stability,
    should_retrain,
    train,
)

FAST_CFG = TrainConfig(k_min=5, k_max=7, n_init=3)
KNOWN_NAMES = {r.name for r in NAMING_RULES} | {FALLBACK_NAME}


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return generate_synthetic_customers(n_customers=3000, random_seed=11, missing_rate=0.015)


@pytest.fixture(scope="module")
def result(raw_df: pd.DataFrame):
    return train(raw_df, FAST_CFG, now=datetime(2026, 11, 26, 12, 0, 0))


# --- AC1: every customer gets exactly one segment --------------------------------------------


def test_every_customer_gets_exactly_one_segment(raw_df, result) -> None:
    preds = result.predictions
    assert len(preds) == len(raw_df)
    assert preds["subject_id"].is_unique
    assert set(preds["subject_id"]) == set(raw_df["subject_id"])
    assert preds["segment_name"].notna().all()
    assert preds["batch_id"].nunique() == 1


def test_prediction_frame_matches_45_column_schema(result) -> None:
    assert list(result.predictions.columns) == get_table_column_names("segment_predictions")


# --- AC4: business-readable names ---------------------------------------------------------------


def test_segments_have_business_names_not_numbers(result) -> None:
    names = set(result.predictions["segment_name"])
    assert all(not n.isdigit() for n in names)
    assert {n.rstrip(" 0123456789") for n in names} <= KNOWN_NAMES


def test_name_segments_ignores_cluster_id_order() -> None:
    vip = {"days_since_purchase": 0.1, "total_spend": 4.0, "brand_loyalty_score": 1.5,
           "price_sensitivity": 0.4, "promotion_response_rate": 0.5, "engagement_score": 1.6}
    dormant = {**vip, "days_since_purchase": 3.0, "total_spend": 0.05}
    a = name_segments(pd.DataFrame([vip, dormant], index=[0, 1]))
    b = name_segments(pd.DataFrame([dormant, vip], index=[0, 1]))
    assert a == {0: "VIP / champions", 1: "At-risk / dormant"}
    assert b == {0: "At-risk / dormant", 1: "VIP / champions"}


def test_duplicate_names_get_suffix_and_unknown_profiles_fall_back() -> None:
    flat = {"days_since_purchase": 1.0, "total_spend": 1.0, "brand_loyalty_score": 1.0,
            "price_sensitivity": 1.0, "promotion_response_rate": 1.0, "engagement_score": 1.0}
    names = name_segments(pd.DataFrame([flat, flat], index=[3, 7]))
    assert names == {3: FALLBACK_NAME, 7: f"{FALLBACK_NAME} 2"}


def test_segment_id_is_a_stable_slug() -> None:
    assert segment_id_for("VIP / champions") == "vip_champions"
    assert segment_id_for("At-risk / dormant") == "at_risk_dormant"


# --- Automatic k ------------------------------------------------------------------------------------


def test_select_k_stays_in_range_and_reports_every_k(raw_df) -> None:
    cleaned, _ = clean(raw_df)
    from sklearn.preprocessing import StandardScaler
    from src.features import build_matrix

    X = StandardScaler().fit_transform(build_matrix(cleaned))
    k, metrics = select_k(X, range(5, 8), n_init=3)
    assert 5 <= k <= 7
    assert list(metrics["k"]) == [5, 6, 7]
    assert k == int(metrics.loc[metrics["silhouette"].idxmax(), "k"]) or (
        metrics["silhouette"].max() - metrics.set_index("k").loc[k, "silhouette"] <= 0.005
    )


# --- Confidence, stability, saved bundle --------------------------------------------------------


def test_confidence_scores_are_valid_probabilities(result) -> None:
    from src.health import LOW_CONFIDENCE_THRESHOLD

    conf = result.predictions["confidence_score"].astype(float)
    assert conf.between(0, 1).all()
    assert result.predictions["predicted_clv"].notna().all()
    assert "low_confidence_share" in result.metrics
    assert result.metrics["low_confidence_share"] == round(float((conf < LOW_CONFIDENCE_THRESHOLD).mean()), 4)


def test_segment_stability_is_none_for_first_batch_and_measured_after(result) -> None:
    assert result.predictions["segment_stability"].isna().all()
    current = result.predictions[["subject_id", "segment_name"]]
    assert set(segment_stability(current, current).values()) == {1.0}


def test_saved_bundle_reloads_and_reproduces_predictions(raw_df, result, tmp_path: Path) -> None:
    path = tmp_path / "bundle.joblib"
    joblib.dump(result.bundle, path)
    bundle = joblib.load(path)

    sample = raw_df.head(50)
    cleaned, _ = clean(sample, fill_values=bundle["fill_values"])
    X = bundle["scaler"].transform(cleaned[bundle["feature_cols"]])
    reloaded = [bundle["segment_names"][int(c)] for c in bundle["model"].predict(X)]

    expected = result.predictions.set_index("subject_id").loc[sample["subject_id"], "segment_name"]
    assert reloaded == list(expected)


# --- AC2 / AC3: change detection ------------------------------------------------------------------


def test_data_hash_ignores_row_order_but_detects_changes(raw_df) -> None:
    h = compute_data_hash(raw_df)
    assert compute_data_hash(raw_df.sample(frac=1, random_state=0)) == h
    changed = raw_df.copy()
    changed.loc[changed.index[0], "total_spend"] += 1
    assert compute_data_hash(changed) != h


def test_config_hash_changes_with_config() -> None:
    assert compute_config_hash(TrainConfig()) == compute_config_hash(TrainConfig())
    assert compute_config_hash(TrainConfig()) != compute_config_hash(TrainConfig(k_max=8))


def test_should_retrain_rules() -> None:
    latest = {"training_data_hash": "d", "config_hash": "c"}
    assert should_retrain(None, "d", "c")
    assert not should_retrain(latest, "d", "c")
    assert should_retrain(latest, "d2", "c")
    assert should_retrain(latest, "d", "c2")


def _patch_db(monkeypatch, raw_df, latest):
    monkeypatch.setattr(train_mod.db, "get_schema", lambda: "app_data")
    monkeypatch.setattr(train_mod.db, "load_customer_features", lambda e, s: raw_df)
    monkeypatch.setattr(train_mod.db, "fetch_latest_model_version", lambda e, s: latest)
    monkeypatch.setattr(train_mod.db, "fetch_latest_assignments", lambda e, s: pd.DataFrame())
    writes = []
    monkeypatch.setattr(train_mod, "write_results", lambda *a, **k: writes.append(a))
    return writes


def test_run_skips_when_data_and_config_unchanged(monkeypatch, raw_df, tmp_path) -> None:
    latest = {
        "model_version_id": "kmeans_old",
        "training_data_hash": compute_data_hash(raw_df),
        "config_hash": compute_config_hash(FAST_CFG),
    }
    writes = _patch_db(monkeypatch, raw_df, latest)
    assert train_mod.run(engine=MagicMock(), cfg=FAST_CFG, models_dir=tmp_path) is None
    assert writes == []
    assert list(tmp_path.iterdir()) == []


def test_run_retrains_when_data_changed(monkeypatch, raw_df, tmp_path) -> None:
    latest = {"model_version_id": "kmeans_old", "training_data_hash": "stale",
              "config_hash": compute_config_hash(FAST_CFG)}
    writes = _patch_db(monkeypatch, raw_df, latest)
    out = train_mod.run(engine=MagicMock(), cfg=FAST_CFG, models_dir=tmp_path)
    assert out is not None
    assert len(writes) == 1
    assert len(list(tmp_path.glob("*.joblib"))) == 1


# --- Persistence ------------------------------------------------------------------------------------


def test_write_results_inserts_model_and_batch_in_one_transaction(monkeypatch, result) -> None:
    raw_conn = MagicMock()
    engine = MagicMock()
    engine.raw_connection.return_value = raw_conn
    captured = {}

    def fake_execute_values(cur, sql, records, page_size):
        captured["sql"], captured["n"] = sql, len(records)

    monkeypatch.setattr("psycopg2.extras.execute_values", fake_execute_values)
    train_mod.write_results(engine, "app_data", result, "models/x.joblib", "dh", "ch", 3000)

    model_sql = raw_conn.cursor.return_value.execute.call_args.args[0]
    assert "INSERT INTO app_data.model_versions" in model_sql
    assert "INSERT INTO app_data.segment_predictions" in captured["sql"]
    assert captured["n"] == 3000
    raw_conn.commit.assert_called_once()
    raw_conn.rollback.assert_not_called()

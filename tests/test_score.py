from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db_engine
from intelligence_audience_segmentation.db_setup import get_table_column_names
from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from src import score as score_mod
from src.score import ModelNotFoundError, ScoreResult, load_bundle, score_customers
from src.train import TrainConfig, train

FAST_CFG = TrainConfig(k_min=5, k_max=7, n_init=3)


# --- Unknown versions -------------------------------------------------------------------------------


@pytest.mark.parametrize("version", ["kmeans_does_not_exist", "../../etc/passwd", "a b", ""])
def test_unknown_or_invalid_version_raises_before_touching_db(version, tmp_path) -> None:
    with pytest.raises(ModelNotFoundError):
        score_customers(version, engine=object(), models_dir=tmp_path)


@pytest.fixture
def api_client():
    app.dependency_overrides[get_db_engine] = lambda: object()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_unknown_version_gives_404(api_client) -> None:
    resp = api_client.post("/segments/score", json={"model_version": "kmeans_does_not_exist"})
    assert resp.status_code == 404
    assert "kmeans_does_not_exist" in resp.json()["detail"]


def test_api_route_only_delegates_to_score_customers(api_client, monkeypatch) -> None:
    calls = []

    def fake(model_version, engine):
        calls.append(model_version)
        return ScoreResult(model_version, "score_x", 3, {"Deal hunters": 2, "VIP / champions": 1})

    monkeypatch.setattr("api.main.score_customers", fake)
    body = api_client.post("/segments/score", json={"model_version": "kmeans_k6_x"}).json()
    assert calls == ["kmeans_k6_x"]
    assert body == {"model_version": "kmeans_k6_x", "batch_id": "score_x", "customers_scored": 3,
                    "segment_counts": {"Deal hunters": 2, "VIP / champions": 1}}


# --- Scoring logic against an in-memory fake database ---------------------------------------------------


class FakeDB:
    """customer_features + segment_predictions held in memory."""

    def __init__(self, features: pd.DataFrame) -> None:
        self.features = features
        self.predictions: List[pd.DataFrame] = []
        self.writes = 0

    def scored(self, model_version: str) -> set:
        rows = [p.loc[p["model_version"] == model_version, "subject_id"] for p in self.predictions]
        return set(pd.concat(rows)) if rows else set()

    def load_unscored(self, engine, model_version, schema):
        done = self.scored(model_version)
        return self.features[~self.features["subject_id"].isin(done)].reset_index(drop=True)

    def write(self, engine, schema, preds):
        self.writes += 1
        self.predictions.append(preds)


@pytest.fixture
def trained(tmp_path: Path) -> Dict:
    all_customers = generate_synthetic_customers(n_customers=2300, random_seed=21, missing_rate=0.03)
    original = all_customers.iloc[:2000]
    result = train(original, FAST_CFG, now=datetime(2026, 12, 1, 10, 0, 0))
    version = result.bundle["model_version_id"]
    joblib.dump(result.bundle, tmp_path / f"{version}.joblib")

    fake = FakeDB(all_customers)
    fake.predictions.append(result.predictions)
    return {"version": version, "dir": tmp_path, "fake": fake, "bundle": result.bundle}


@pytest.fixture
def patched(monkeypatch, trained):
    fake = trained["fake"]
    monkeypatch.setattr(score_mod.db, "get_schema", lambda: "app_data")
    monkeypatch.setattr(score_mod.db, "load_unscored_customers", fake.load_unscored)
    monkeypatch.setattr(score_mod, "write_predictions", fake.write)
    return trained


def test_normal_run_scores_only_new_customers(patched) -> None:
    fake = patched["fake"]
    out = score_customers(patched["version"], engine=object(), models_dir=patched["dir"],
                          now=datetime(2026, 12, 1, 12, 0, 0))

    assert out.customers_scored == 300
    assert out.batch_id == "score_20261201_120000"
    assert sum(out.segment_counts.values()) == 300
    assert set(out.segment_counts) <= set(patched["bundle"]["segment_names"].values())

    written = fake.predictions[-1]
    assert list(written.columns) == get_table_column_names("segment_predictions")
    assert set(written["subject_id"]) == set(fake.features["subject_id"].iloc[2000:])
    assert (written["model_version"] == patched["version"]).all()
    assert written["confidence_score"].between(0, 1).all()
    assert written["segment_stability"].isna().all()


def test_second_run_scores_zero_and_writes_nothing(patched) -> None:
    fake = patched["fake"]
    score_customers(patched["version"], engine=object(), models_dir=patched["dir"])
    writes_after_first = fake.writes

    again = score_customers(patched["version"], engine=object(), models_dir=patched["dir"])
    assert again.customers_scored == 0
    assert again.batch_id is None
    assert again.segment_counts == {}
    assert fake.writes == writes_after_first


def test_scoring_matches_what_the_model_predicts_directly(patched) -> None:
    from src.features import clean

    bundle = patched["bundle"]
    score_customers(patched["version"], engine=object(), models_dir=patched["dir"])
    written = patched["fake"].predictions[-1].set_index("subject_id")

    new = patched["fake"].features.iloc[2000:]
    cleaned, _ = clean(new, fill_values=bundle["fill_values"])
    expected = bundle["model"].predict(bundle["scaler"].transform(cleaned[bundle["feature_cols"]]))
    assert list(written.loc[new["subject_id"], "cluster_id"]) == list(expected)


def test_load_bundle_returns_saved_bundle(trained) -> None:
    bundle = load_bundle(trained["version"], trained["dir"])
    assert bundle["model_version_id"] == trained["version"]


# --- End to end against Postgres in a throwaway schema ---------------------------------------------------

TEST_SCHEMA = "ias_test_scoring"


@pytest.fixture
def pg_schema(monkeypatch):
    from sqlalchemy import text

    from intelligence_audience_segmentation.config import DatabaseConfig
    from intelligence_audience_segmentation.db_setup import initialize_database
    from src.db import get_engine

    eng = get_engine()
    try:
        with eng.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:
        pytest.skip(f"Postgres not available: {type(exc).__name__}")

    monkeypatch.setenv("DB_SCHEMA", TEST_SCHEMA)
    cfg = DatabaseConfig()
    initialize_database(cfg, drop_existing=True)
    created: List[Path] = []
    yield eng, cfg, created
    for path in created:
        path.unlink(missing_ok=True)
    with eng.begin() as conn:
        conn.execute(text(f"DROP SCHEMA IF EXISTS {TEST_SCHEMA} CASCADE"))


@pytest.mark.integration
def test_end_to_end_score_new_customers_via_api(pg_schema) -> None:
    from sqlalchemy import text

    from intelligence_audience_segmentation.synthetic_data import load_customers_to_postgres
    from src import train as train_mod

    eng, cfg, created = pg_schema
    customers = generate_synthetic_customers(n_customers=2000, random_seed=9)
    load_customers_to_postgres(customers, db_config=cfg, truncate_first=True)

    result = train_mod.run(engine=eng, cfg=FAST_CFG, force=True)
    version = result.bundle["model_version_id"]
    created.append(train_mod.DEFAULT_MODELS_DIR / f"{version}.joblib")

    client = TestClient(app)
    models = client.get("/models").json()
    assert models[0] == {**models[0], "model_version_id": version, "can_score": True}

    added = client.post("/customers/generate", json={"count": 300})
    assert added.status_code == 201
    assert added.json() == {"customers_added": 300, "first_subject_id": "CUST-0002001",
                            "last_subject_id": "CUST-0002300", "total_customers": 2300}
    with eng.connect() as conn:
        in_customers = conn.execute(text(f"SELECT COUNT(*) FROM {TEST_SCHEMA}.customers")).scalar_one()
        dup_emails = conn.execute(text(
            f"SELECT COUNT(*) - COUNT(DISTINCT email_address) FROM {TEST_SCHEMA}.customers")).scalar_one()
    assert in_customers == 300 and dup_emails == 0

    first = client.post("/segments/score", json={"model_version": version}).json()
    assert first["customers_scored"] == 300
    assert sum(first["segment_counts"].values()) == 300

    second = client.post("/segments/score", json={"model_version": version}).json()
    assert second == {"model_version": version, "batch_id": None, "customers_scored": 0, "segment_counts": {}}

    latest = client.get("/segments/latest").json()
    assert latest["model_version"] == version
    assert latest["total_customers"] == 2300
    assert latest["batch_ids"] == [first["batch_id"], result.bundle["batch_id"]]

    new_id = "CUST-0002100"
    assert client.get(f"/customers/{new_id}/segment").json()["batch_id"] == first["batch_id"]

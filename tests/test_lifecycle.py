"""Tests for candidate model training, comparison, and promotion (no real training, no DB writes)."""
from __future__ import annotations

import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db_engine, get_repository
from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from src import lifecycle as lc
from src.lifecycle import (
    InvalidPromotionError,
    ModelSnapshot,
    PromoteResult,
    TrainingAlreadyRunningError,
    TrainingJobManager,
    compare_models,
    effective_status,
    promote_candidate,
)
from src.score import ModelNotFoundError
from src.train import TrainResult


def _wait_until(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("Timed out waiting for background job")


def _fake_train_result(version: str = "kmeans_k6_cand") -> TrainResult:
    return TrainResult(
        bundle={"model_version_id": version, "batch_id": "batch_cand"},
        predictions=pd.DataFrame(),
        metrics={
            "k": 6,
            "silhouette": 0.42,
            "davies_bouldin": 0.98,
            "mean_confidence": 0.55,
            "low_confidence_share": 0.045,
            "segment_sizes": {"VIP / champions": 2000, "Deal hunters": 4000},
        },
        k_search=pd.DataFrame(),
    )


# --- Effective status resolution (including legacy untagged rows) --------------------------------------


def test_effective_status_handles_explicit_and_legacy_rows() -> None:
    assert effective_status("candidate", "m3", "m2") == "candidate"
    assert effective_status("retired", "m1", "m2") == "retired"
    assert effective_status("live", "m2", "m2") == "live"
    # Legacy rows with NULL status: only the newest live_version_id counts as live; older ones are retired.
    assert effective_status(None, "m2", "m2") == "live"
    assert effective_status(None, "m1", "m2") == "retired"


# --- Background training job manager -------------------------------------------------------------------


def test_job_manager_lifecycle_concurrency_and_failure_releases_lock() -> None:
    mgr = TrainingJobManager()
    gate = threading.Event()

    def slow_train() -> TrainResult:
        gate.wait(timeout=3.0)
        return _fake_train_result("kmeans_k6_cand1")

    job = mgr.start(slow_train)
    assert job.status == "running"
    assert mgr.is_running()

    # Second concurrent job is rejected immediately
    with pytest.raises(TrainingAlreadyRunningError):
        mgr.start(slow_train)

    gate.set()
    _wait_until(lambda: mgr.get(job.job_id).status == "done")
    done = mgr.get(job.job_id)
    assert done.model_version == "kmeans_k6_cand1"
    assert done.metrics["silhouette"] == 0.42
    assert done.finished_at is not None
    assert not mgr.is_running()

    # Failing job transitions to failed AND releases the lock so the next job can start
    def failing_train() -> TrainResult:
        raise RuntimeError("disk full")

    failed_job = mgr.start(failing_train)
    _wait_until(lambda: mgr.get(failed_job.job_id).status == "failed")
    failed = mgr.get(failed_job.job_id)
    assert "RuntimeError: disk full" in failed.error
    assert not mgr.is_running()

    next_job = mgr.start(lambda: _fake_train_result("kmeans_k6_cand2"))
    _wait_until(lambda: mgr.get(next_job.job_id).status == "done")
    assert mgr.get(next_job.job_id).model_version == "kmeans_k6_cand2"


# --- Comparison & recommendation rules -----------------------------------------------------------------


def _snap(version: str, status: str, sil: Optional[float], low: Optional[float]) -> ModelSnapshot:
    return ModelSnapshot(
        model_version=version,
        status=status,
        training_timestamp=datetime(2026, 12, 3),
        training_sample_size=25000,
        k=6,
        silhouette=sil,
        davies_bouldin=1.0,
        mean_confidence=0.53,
        low_confidence_share=low,
        segment_sizes={"VIP / champions": 2000},
    )


def test_compare_models_reports_factual_differences_without_verdict() -> None:
    live = _snap("live_v1", "live", 0.40, 0.06)

    # Higher silhouette, lower low-confidence share
    diff = compare_models(live, _snap("cand_a", "candidate", 0.42, 0.05))
    assert any("Silhouette: higher" in n for n in diff.metric_notes)
    assert any("Low-confidence share: lower" in n for n in diff.metric_notes)
    assert any("Segments (k): unchanged (6)" in n for n in diff.metric_notes)
    assert "recommended" not in diff.summary.lower()

    # Equal values -> reported as unchanged
    eq = compare_models(live, _snap("cand_eq", "candidate", 0.40, 0.06))
    assert any("Silhouette: unchanged" in n for n in eq.metric_notes)
    assert any("Low-confidence share: unchanged" in n for n in eq.metric_notes)

    # Lower silhouette, higher low-confidence share, and changed k / segment names
    cand_diff = ModelSnapshot(
        model_version="cand_b",
        status="candidate",
        training_timestamp=datetime(2026, 12, 3),
        training_sample_size=26000,
        k=7,
        silhouette=0.38,
        davies_bouldin=1.12,
        mean_confidence=0.49,
        low_confidence_share=0.09,
        segment_sizes={"VIP / champions": 1800, "Mainstream": 2200},
    )
    changed = compare_models(live, cand_diff)
    assert any("Segments (k): changed from 6 to 7" in n for n in changed.metric_notes)
    assert any("Silhouette: lower" in n for n in changed.metric_notes)
    assert any("Davies–Bouldin: higher" in n for n in changed.metric_notes)
    assert any("Low-confidence share: higher" in n for n in changed.metric_notes)
    assert any("Segment names changed" in n for n in changed.metric_notes)
    assert "recommended" not in changed.summary.lower()

    # No live model yet -> neutral message, empty notes
    first = compare_models(None, _snap("cand_first", "candidate", 0.35, 0.10))
    assert first.live is None
    assert first.metric_notes == []
    assert "No live model exists yet" in first.summary


# --- Atomic promotion unit tests (mocked DB + bundle) --------------------------------------------------


class _FakeModel:
    def __init__(self, k: int = 2) -> None:
        self.cluster_centers_ = np.array([[0.0] * 14, [5.0] * 14])
        self._k = k

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=int)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.tile([0.5, 2.0], (len(X), 1))


class _FakeScaler:
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros((len(X), X.shape[1]), dtype=float)


def _write_fake_bundle(models_dir: Path, version: str) -> None:
    from src.features import FEATURE_COLS, FEATURE_SET_VERSION

    bundle = {
        "model_version_id": version,
        "scaler": _FakeScaler(),
        "model": _FakeModel(),
        "feature_cols": list(FEATURE_COLS),
        "fill_values": {"numeric": {}, "categorical": {}},
        "segment_names": {0: "VIP / champions", 1: "Deal hunters"},
        "config": {"feature_set_version": FEATURE_SET_VERSION},
    }
    joblib.dump(bundle, models_dir / f"{version}.joblib")


def test_promote_candidate_writes_batch_predictions_and_retires_old_live(monkeypatch, tmp_path) -> None:
    _write_fake_bundle(tmp_path, "kmeans_cand")
    customers = generate_synthetic_customers(n_customers=40, random_seed=7, missing_rate=0.0)

    live_row = {
        "model_version_id": "kmeans_live",
        "cluster_size": 6,
        "training_sample_size": 25000,
        "metrics_payload": {"silhouette": 0.40, "low_confidence_share": 0.06, "mean_confidence": 0.52},
        "training_timestamp": datetime(2026, 11, 26),
        "model_tags": {"status": "live"},
    }
    cand_row = {
        "model_version_id": "kmeans_cand",
        "cluster_size": 6,
        "training_sample_size": 26100,
        "metrics_payload": {"silhouette": 0.42, "low_confidence_share": 0.05, "mean_confidence": 0.54},
        "training_timestamp": datetime(2026, 12, 3),
        "model_tags": {"status": "candidate"},
    }

    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: cand_row if mv == "kmeans_cand" else None)
    monkeypatch.setattr(lc, "_fetch_live_row", lambda conn, s: live_row)
    monkeypatch.setattr(lc.db, "load_customer_features", lambda eng, s: customers)
    monkeypatch.setattr(lc.db, "fetch_latest_assignments", lambda eng, s: pd.DataFrame())

    executed_sql: List[str] = []
    inserted_preds: List[pd.DataFrame] = []

    raw_conn = MagicMock()
    cur = raw_conn.cursor.return_value
    cur.fetchone.return_value = ({"status": "candidate"},)
    cur.execute.side_effect = lambda sql, params=None: executed_sql.append(sql)

    eng = MagicMock()
    eng.raw_connection.return_value = raw_conn
    monkeypatch.setattr(lc, "insert_predictions", lambda c, s, preds: inserted_preds.append(preds))

    out = promote_candidate(
        "kmeans_cand",
        engine=eng,
        schema="app_data",
        models_dir=tmp_path,
        now=datetime(2026, 12, 3, 15, 0, 0),
    )

    assert out.model_version == "kmeans_cand"
    assert out.previous_live_version == "kmeans_live"
    assert out.status == "live"
    assert out.batch_id == "batch_20261203_150000"  # batch_ prefix, NOT score_
    assert out.customers_assigned == 40
    assert "Silhouette: higher" in out.comparison_summary
    assert "recommended" not in out.comparison_summary.lower()

    assert any("FOR UPDATE" in q for q in executed_sql)
    assert any('"retired"' in q for q in executed_sql)
    assert any("'live'" in q for q in executed_sql)
    assert len(inserted_preds) == 1
    assert (inserted_preds[0]["batch_id"] == "batch_20261203_150000").all()
    assert (inserted_preds[0]["model_version"] == "kmeans_cand").all()
    raw_conn.commit.assert_called_once()
    raw_conn.rollback.assert_not_called()


def test_promote_rejects_non_candidate_unknown_and_missing_bundle(monkeypatch, tmp_path) -> None:
    eng = MagicMock()

    # Unknown -> ModelNotFoundError (404)
    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: None)
    with pytest.raises(ModelNotFoundError):
        promote_candidate("nope", engine=eng, schema="app_data", models_dir=tmp_path)

    # Already live -> InvalidPromotionError (400)
    live_row = {"model_version_id": "kmeans_live", "model_tags": {"status": "live"}, "metrics_payload": {}}
    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: live_row)
    monkeypatch.setattr(lc, "_fetch_live_row", lambda conn, s: live_row)
    with pytest.raises(InvalidPromotionError, match="candidate"):
        promote_candidate("kmeans_live", engine=eng, schema="app_data", models_dir=tmp_path)

    # Retired -> InvalidPromotionError (400)
    ret_row = {"model_version_id": "kmeans_old", "model_tags": {"status": "retired"}, "metrics_payload": {}}
    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: ret_row)
    with pytest.raises(InvalidPromotionError, match="candidate"):
        promote_candidate("kmeans_old", engine=eng, schema="app_data", models_dir=tmp_path)

    # Candidate with missing .joblib file -> InvalidPromotionError (400) before touching DB writes
    cand_row = {"model_version_id": "kmeans_missing_file", "model_tags": {"status": "candidate"}, "metrics_payload": {}}
    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: cand_row)
    with pytest.raises(InvalidPromotionError, match="missing"):
        promote_candidate("kmeans_missing_file", engine=eng, schema="app_data", models_dir=tmp_path)


def test_promote_rolls_back_on_insert_error(monkeypatch, tmp_path) -> None:
    _write_fake_bundle(tmp_path, "kmeans_cand")
    customers = generate_synthetic_customers(n_customers=20, random_seed=9, missing_rate=0.0)
    cand_row = {
        "model_version_id": "kmeans_cand",
        "model_tags": {"status": "candidate"},
        "metrics_payload": {"silhouette": 0.42, "low_confidence_share": 0.05},
    }
    monkeypatch.setattr(lc, "_fetch_model_row", lambda conn, s, mv: cand_row)
    monkeypatch.setattr(lc, "_fetch_live_row", lambda conn, s: None)
    monkeypatch.setattr(lc.db, "load_customer_features", lambda eng, s: customers)
    monkeypatch.setattr(lc.db, "fetch_latest_assignments", lambda eng, s: pd.DataFrame())

    raw_conn = MagicMock()
    raw_conn.cursor.return_value.fetchone.return_value = ({"status": "candidate"},)
    eng = MagicMock()
    eng.raw_connection.return_value = raw_conn
    monkeypatch.setattr(lc, "insert_predictions", MagicMock(side_effect=RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        promote_candidate("kmeans_cand", engine=eng, schema="app_data", models_dir=tmp_path)

    raw_conn.rollback.assert_called_once()
    raw_conn.commit.assert_not_called()


# --- API TestClient tests (train, poll, 409, compare, promote, candidate isolation) --------------------


class _LifecycleRepo:
    """In-memory repository simulating live, candidate, and retired models + health/scoring handoff."""

    def __init__(self) -> None:
        self.models: Dict[str, Dict[str, Any]] = {
            "kmeans_live": {
                "model_version_id": "kmeans_live",
                "model_type": "KMeans",
                "cluster_size": 6,
                "training_sample_size": 25000,
                "training_timestamp": datetime(2026, 11, 26),
                "status": "live",
                "metrics_payload": {
                    "k": 6,
                    "silhouette": 0.401,
                    "davies_bouldin": 1.031,
                    "mean_confidence": 0.529,
                    "low_confidence_share": 0.057,
                    "segment_sizes": {"VIP / champions": 1800, "Deal hunters": 5000},
                },
            },
            "kmeans_cand": {
                "model_version_id": "kmeans_cand",
                "model_type": "KMeans",
                "cluster_size": 6,
                "training_sample_size": 26100,
                "training_timestamp": datetime(2026, 12, 3),
                "status": "candidate",
                "metrics_payload": {
                    "k": 6,
                    "silhouette": 0.415,
                    "davies_bouldin": 0.99,
                    "mean_confidence": 0.545,
                    "low_confidence_share": 0.048,
                    "segment_sizes": {"VIP / champions": 1900, "Deal hunters": 5100},
                },
            },
        }
        self.scoring_by_model: Dict[str, Optional[Dict[str, Any]]] = {
            "kmeans_live": {
                "n_scored": 500,
                "last_scored_at": datetime(2026, 12, 3, 10, 0, 0),
                "low_conf_share": 0.06,
                "avg_conf": 0.52,
            },
            "kmeans_cand": None,
        }

    def _live(self) -> Optional[Dict[str, Any]]:
        return next((m for m in self.models.values() if m["status"] == "live"), None)

    def promote_in_memory(self, version: str) -> None:
        for m in self.models.values():
            if m["status"] == "live":
                m["status"] = "retired"
        self.models[version]["status"] = "live"

    def latest_model(self):
        live = self._live()
        return {**live, "feature_names": ["total_spend"], "training_data_hash": "h"} if live else None

    def model_versions(self, limit):
        return sorted(self.models.values(), key=lambda m: m["training_timestamp"], reverse=True)[:limit]

    def model_detail(self, mv):
        return self.models.get(mv)

    def live_model_detail(self):
        return self._live()

    def model_metadata(self, model_version=None):
        row = self.models.get(model_version) if model_version else self._live()
        return {"model_version_id": row["model_version_id"], "metrics_payload": row["metrics_payload"]} if row else None

    def batch_confidence_stats(self, model_version, batch_prefix, cutoff=0.2):
        if batch_prefix.startswith("score"):
            return self.scoring_by_model.get(model_version)
        return None


@pytest.fixture
def lifecycle_client(monkeypatch):
    lc.default_job_manager.reset()
    repo = _LifecycleRepo()
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[get_db_engine] = lambda: object()
    monkeypatch.setattr("api.main.has_bundle", lambda v: True)
    yield TestClient(app), repo
    app.dependency_overrides.clear()
    lc.default_job_manager.reset()


def test_api_train_job_starts_polls_returns_409_and_does_not_replace_live(lifecycle_client, monkeypatch) -> None:
    client, repo = lifecycle_client
    gate = threading.Event()

    def fake_train_candidate(engine=None, models_dir=None):
        gate.wait(timeout=3.0)
        return _fake_train_result("kmeans_cand")

    monkeypatch.setattr("src.lifecycle.train_candidate", fake_train_candidate)

    # Start training via /models/train
    start = client.post("/models/train")
    assert start.status_code == 202
    job_id = start.json()["job_id"]
    assert start.json()["status"] == "running"

    # Concurrent start (via alias too) -> 409 Conflict
    assert client.post("/model/train").status_code == 409

    # Candidate never replaces live model while running or after completion
    gate.set()
    _wait_until(lambda: client.get(f"/models/train/{job_id}").json()["status"] == "done")
    status_body = client.get(f"/model/train/{job_id}").json()
    assert status_body["model_version"] == "kmeans_cand"
    assert status_body["metrics"]["silhouette"] == 0.42

    # Live endpoints still serve kmeans_live, NOT kmeans_cand
    assert client.get("/models/latest").json()["model_version_id"] == "kmeans_live"
    assert client.get("/models/health").json()["model_version"] == "kmeans_live"
    models_list = {m["model_version_id"]: m for m in client.get("/models").json()}
    assert models_list["kmeans_cand"]["status"] == "candidate"
    assert models_list["kmeans_cand"]["can_score"] is False
    assert models_list["kmeans_live"]["status"] == "live"
    assert models_list["kmeans_live"]["can_score"] is True

    # Unknown job_id -> 404
    assert client.get("/models/train/does_not_exist").status_code == 404


def test_api_compare_promote_and_post_promotion_health_and_scoring(lifecycle_client, monkeypatch) -> None:
    client, repo = lifecycle_client

    # Compare returns live vs candidate factual summary and metric notes
    comp = client.get("/models/compare", params={"candidate": "kmeans_cand"}).json()
    assert comp["live"]["model_version"] == "kmeans_live"
    assert comp["candidate"]["model_version"] == "kmeans_cand"
    assert any("Silhouette: higher" in n for n in comp["metric_notes"])
    assert any("Low-confidence share: lower" in n for n in comp["metric_notes"])
    assert "recommended" not in comp
    assert client.get("/models/compare", params={"candidate": "missing"}).status_code == 404

    # Promote via route delegates to promote_candidate and updates live/retired
    def fake_promote(model_version, engine=None):
        if model_version not in repo.models:
            raise ModelNotFoundError(f"{model_version} not found")
        if repo.models[model_version]["status"] != "candidate":
            raise InvalidPromotionError(f"{model_version} is not a candidate")
        prev = repo._live()["model_version_id"]
        repo.promote_in_memory(model_version)
        return PromoteResult(
            model_version=model_version,
            previous_live_version=prev,
            status="live",
            batch_id="batch_20261203_160000",
            customers_assigned=26100,
            comparison_summary="Silhouette: higher (0.415 vs. 0.401, +0.014).",
            promoted_at=datetime(2026, 12, 3, 16, 0, 0),
        )

    monkeypatch.setattr("api.main.promote_candidate", fake_promote)

    # Non-candidate (already live) -> 400; unknown -> 404
    assert client.post("/models/promote/kmeans_live").status_code == 400
    assert client.post("/models/promote/does_not_exist").status_code == 404

    # Valid promote (using singular alias /model/promote/ too)
    promo = client.post("/model/promote/kmeans_cand")
    assert promo.status_code == 200
    body = promo.json()
    assert body["model_version"] == "kmeans_cand"
    assert body["previous_live_version"] == "kmeans_live"
    assert body["customers_assigned"] == 26100
    assert "Silhouette: higher" in body["comparison_summary"]

    # Previous live is now retired; new live is kmeans_cand and scoreable
    models_list = {m["model_version_id"]: m for m in client.get("/models").json()}
    assert models_list["kmeans_live"]["status"] == "retired"
    assert models_list["kmeans_cand"]["status"] == "live"
    assert models_list["kmeans_cand"]["can_score"] is True

    # Health check immediately picks up the newly promoted live model (unknown until scored)
    health = client.get("/models/health").json()
    assert health["model_version"] == "kmeans_cand"
    assert health["status"] == "unknown"
    assert health["n_scored"] == 0


def test_api_segments_score_rejects_candidate_with_400(lifecycle_client, monkeypatch) -> None:
    from src.score import CandidateScoringError

    client, _ = lifecycle_client

    def fake_score(model_version, engine=None):
        raise CandidateScoringError(f"{model_version} is a candidate")

    monkeypatch.setattr("api.main.score_customers", fake_score)
    resp = client.post("/segments/score", json={"model_version": "kmeans_cand"})
    assert resp.status_code == 400
    assert "candidate" in resp.json()["detail"].lower()

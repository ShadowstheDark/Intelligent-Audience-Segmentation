from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db_engine, get_repository

BATCH = {"batch_id": "batch_new", "batch_timestamp": datetime(2026, 11, 26), "model_version": "kmeans_k6_new"}
VIEW = {**BATCH, "batch_ids": ["batch_new"]}
CUSTOMERS = [
    {"subject_id": "CUST-1", "segment_id": "vip_champions", "segment_name": "VIP / champions", "cluster_id": 1,
     "confidence_score": 0.8, "customer_lifetime_value": 20000.0, "total_spend": 18000.0,
     "days_since_last_purchase": 3, "churn_probability": 0.05},
    {"subject_id": "CUST-2", "segment_id": "deal_hunters", "segment_name": "Deal hunters", "cluster_id": 0,
     "confidence_score": 0.4, "customer_lifetime_value": 900.0, "total_spend": 700.0,
     "days_since_last_purchase": 20, "churn_probability": 0.3},
]


class FakeRepo:
    def __init__(
        self,
        view: Optional[Dict[str, Any]] = VIEW,
        *,
        model_meta: Optional[Dict[str, Any]] = None,
        training_conf: Optional[Dict[str, Any]] = None,
        scoring_conf: Optional[Dict[str, Any]] = None,
        no_model: bool = False,
    ) -> None:
        self.view = view
        self.requested_versions: List[str] = []
        self.no_model = no_model
        self.model_meta = model_meta if model_meta is not None else {
            "model_version_id": "kmeans_k6_new",
            "metrics_payload": {"mean_confidence": 0.53, "low_confidence_share": 0.06},
        }
        self.training_conf = training_conf
        self.scoring_conf = scoring_conf if scoring_conf is not None else {
            "batch_id": "score_20261203_100000",
            "n_scored": 500,
            "last_scored_at": datetime(2026, 12, 3, 10, 0, 0),
            "low_conf_share": 0.07,
            "avg_conf": 0.51,
        }

    def current_view(self):
        return self.view

    def segment_summary(self, model_version):
        self.requested_versions.append(model_version)
        return [
            {"segment_id": "deal_hunters", "segment_name": "Deal hunters", "customer_count": 3,
             "avg_clv": 1200.0, "avg_churn_probability": 0.32},
            {"segment_id": "vip_champions", "segment_name": "VIP / champions", "customer_count": 1,
             "avg_clv": 23000.0, "avg_churn_probability": 0.06},
        ]

    def customers(self, model_version, segment_id, limit, offset):
        rows = [c for c in CUSTOMERS if segment_id in (None, c["segment_id"])]
        return {"total": len(rows), "rows": rows[offset: offset + limit]}

    def segment_exists(self, model_version, segment_id):
        return any(c["segment_id"] == segment_id for c in CUSTOMERS)

    def export_segment_rows(self, model_version, segment_id, *, min_confidence=0.0, consented_only=True):
        self.requested_versions.append(f"export:{model_version}:{segment_id}:consented={consented_only}")
        rows = [
            {
                "subject_id": c["subject_id"],
                "segment_id": c["segment_id"],
                "segment_name": c["segment_name"],
                "confidence": c["confidence_score"],
                "scored_at": datetime(2026, 11, 26, 12, 30, 0),
                "consented": c["subject_id"] == "CUST-1",
            }
            for c in CUSTOMERS
            if c["segment_id"] == segment_id and c["confidence_score"] >= min_confidence
        ]
        if consented_only:
            rows = [r for r in rows if r["consented"]]
        return sorted(rows, key=lambda r: (-r["confidence"], r["subject_id"]))

    def customer_segment(self, subject_id, model_version):
        row = next((c for c in CUSTOMERS if c["subject_id"] == subject_id), None)
        return {**row, "batch_id": "batch_new", "model_version": model_version,
                "prediction_timestamp": datetime(2026, 11, 26)} if row else None

    def latest_model(self):
        return {"model_version_id": "kmeans_k6_new", "model_type": "KMeans", "cluster_size": 6,
                "training_sample_size": 25000, "feature_names": ["age"], "metrics_payload": {"k": 6},
                "training_timestamp": datetime(2026, 11, 26), "training_data_hash": "abc"}

    def batches(self, limit):
        return [{**BATCH, "customer_count": 25000}][:limit]

    def segment_averages(self, model_version):
        self.requested_versions.append(model_version)
        return [
            {"segment_id": None, "segment_name": None, "customer_count": 3, "total_spend": 1000.0, "age": 40.0},
            {"segment_id": "vip_champions", "segment_name": "VIP / champions", "customer_count": 1,
             "total_spend": 2500.0, "age": 45.0},
            {"segment_id": "deal_hunters", "segment_name": "Deal hunters", "customer_count": 2,
             "total_spend": 250.0, "age": 37.5},
        ]

    def segment_mixes(self, model_version):
        return [{"attribute": "device_preference", "segment_name": "Deal hunters", "value": "Mobile",
                 "customer_count": 2}]

    def model_versions(self, limit):
        return [
            {"model_version_id": v, "model_type": "KMeans", "cluster_size": 6,
             "training_sample_size": 25000, "training_timestamp": datetime(2026, 11, d)}
            for v, d in [("kmeans_k6_new", 26), ("notebook_old", 20)]
        ][:limit]

    def model_metadata(self, model_version=None):
        if self.no_model:
            return None
        if model_version is not None and model_version != self.model_meta["model_version_id"]:
            return None
        return self.model_meta

    def batch_confidence_stats(self, model_version, batch_prefix, cutoff=0.2):
        self.requested_versions.append(f"{model_version}:{batch_prefix}")
        if batch_prefix.startswith("batch"):
            return self.training_conf
        return self.scoring_conf


@pytest.fixture
def client_with():
    def _make(repo: FakeRepo) -> TestClient:
        app.dependency_overrides[get_repository] = lambda: repo
        return TestClient(app)

    yield _make
    app.dependency_overrides.clear()


def test_segments_latest_returns_ac5_shape(client_with) -> None:
    repo = FakeRepo()
    body = client_with(repo).get("/segments/latest").json()

    assert body["batch_id"] == "batch_new"
    assert body["model_version"] == "kmeans_k6_new"
    assert repo.requested_versions == ["kmeans_k6_new"]
    assert body["total_customers"] == 4
    vip = next(s for s in body["segments"] if s["segment_id"] == "vip_champions")
    assert vip == {"segment_id": "vip_champions", "segment_name": "VIP / champions", "customer_count": 1,
                   "share": 0.25, "avg_clv": 23000.0, "avg_churn_probability": 0.06}


@pytest.mark.parametrize(
    "path", ["/segments/latest", "/segments/latest/customers", "/customers/CUST-1/segment"]
)
def test_no_batch_returns_404(client_with, path: str) -> None:
    resp = client_with(FakeRepo(view=None)).get(path)
    assert resp.status_code == 404
    assert "src.train" in resp.json()["detail"]


def test_customers_filter_and_pagination(client_with) -> None:
    client = client_with(FakeRepo())
    vip = client.get("/segments/latest/customers", params={"segment_id": "vip_champions"}).json()
    assert vip["total"] == 1 and vip["rows"][0]["subject_id"] == "CUST-1"

    page = client.get("/segments/latest/customers", params={"limit": 1, "offset": 1}).json()
    assert page["total"] == 2 and [r["subject_id"] for r in page["rows"]] == ["CUST-2"]

    assert client.get("/segments/latest/customers", params={"segment_id": "nope"}).status_code == 404
    assert client.get("/segments/latest/customers", params={"limit": 5000}).status_code == 422


def test_customer_segment_found_and_missing(client_with) -> None:
    client = client_with(FakeRepo())
    body = client.get("/customers/CUST-2/segment").json()
    assert body["segment_name"] == "Deal hunters" and body["batch_id"] == "batch_new"
    assert client.get("/customers/CUST-999/segment").status_code == 404


def test_models_latest_and_batches(client_with) -> None:
    client = client_with(FakeRepo())
    assert client.get("/models/latest").json()["model_version_id"] == "kmeans_k6_new"
    assert client.get("/batches").json()[0]["customer_count"] == 25000


def test_root_redirects_to_docs(client_with) -> None:
    resp = client_with(FakeRepo()).get("/", follow_redirects=False)
    assert resp.status_code == 307 and resp.headers["location"] == "/docs"


def test_profile_splits_overall_row_from_segments(client_with) -> None:
    repo = FakeRepo()
    body = client_with(repo).get("/segments/latest/profile").json()
    assert body["model_version"] == "kmeans_k6_new" and repo.requested_versions == ["kmeans_k6_new"]
    assert body["overall"] == {"segment_id": None, "segment_name": "All customers", "customer_count": 3,
                               "averages": {"total_spend": 1000.0, "age": 40.0}}
    assert [s["segment_id"] for s in body["segments"]] == ["vip_champions", "deal_hunters"]
    assert body["mixes"][0]["value"] == "Mobile"


def test_profile_404_without_predictions(client_with) -> None:
    assert client_with(FakeRepo(view=None)).get("/segments/latest/profile").status_code == 404


def test_models_lists_versions_and_marks_scoreable(client_with, monkeypatch) -> None:
    monkeypatch.setattr("api.main.has_bundle", lambda v: v == "kmeans_k6_new")
    body = client_with(FakeRepo()).get("/models").json()
    assert [(m["model_version_id"], m["can_score"]) for m in body] == [("kmeans_k6_new", True), ("notebook_old", False)]


def test_generate_customers_route_delegates_and_validates(monkeypatch) -> None:
    from src.generate import GenerateResult

    calls = []

    def fake(n, engine):
        calls.append(n)
        return GenerateResult(n, "CUST-0000011", f"CUST-{10 + n:07d}", 10 + n)

    monkeypatch.setattr("api.main.add_synthetic_customers", fake)
    app.dependency_overrides[get_db_engine] = lambda: object()
    try:
        client = TestClient(app)
        resp = client.post("/customers/generate", json={"count": 5})
        assert resp.status_code == 201
        assert resp.json() == {"customers_added": 5, "first_subject_id": "CUST-0000011",
                               "last_subject_id": "CUST-0000015", "total_customers": 15}
        assert client.post("/customers/generate", json={"count": 0}).status_code == 422
        assert client.post("/customers/generate", json={"count": 10_001}).status_code == 422
        assert calls == [5]
    finally:
        app.dependency_overrides.clear()


def test_health_reports_503_when_database_down() -> None:
    broken = MagicMock()
    broken.connect.side_effect = ConnectionError("refused")
    app.dependency_overrides[get_db_engine] = lambda: broken
    try:
        resp = TestClient(app).get("/health")
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 503
    assert "ConnectionError" in resp.json()["detail"]


def test_models_health_healthy_warning_unknown_and_404(client_with) -> None:
    # Healthy (also verifies /model/health alias returns identical payload)
    client = client_with(FakeRepo())
    resp = client.get("/models/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "kmeans_k6_new"
    assert body["status"] == "healthy"
    assert body["n_scored"] == 500
    assert body["baseline_low_conf_share"] == 0.06
    assert body["current_low_conf_share"] == 0.07
    assert client.get("/model/health").json() == body

    # Warning when low-confidence share > 2x baseline (and uses training fallback when metadata lacks share)
    warn_repo = FakeRepo(
        model_meta={"model_version_id": "kmeans_k6_legacy", "metrics_payload": {"mean_confidence": 0.53}},
        training_conf={"low_conf_share": 0.055, "avg_conf": 0.53},
        scoring_conf={"n_scored": 400, "last_scored_at": datetime(2026, 12, 3), "low_conf_share": 0.22, "avg_conf": 0.38},
    )
    warn = client_with(warn_repo).get("/models/health", params={"model_version": "kmeans_k6_legacy"}).json()
    assert warn["status"] == "warning"
    assert warn["baseline_low_conf_share"] == 0.055
    assert warn["current_low_conf_share"] == 0.22

    # Unknown when no scoring batches exist yet
    empty_repo = FakeRepo(scoring_conf={})
    empty_repo.scoring_conf = None
    unk = client_with(empty_repo).get("/models/health").json()
    assert unk["status"] == "unknown"
    assert unk["n_scored"] == 0
    assert unk["current_low_conf_share"] is None

    # 404 when explicit model_version does not exist or no models exist at all
    assert client_with(FakeRepo()).get("/models/health", params={"model_version": "does_not_exist"}).status_code == 404
    assert client_with(FakeRepo(no_model=True)).get("/models/health").status_code == 404


def test_segment_export_csv_filters_headers_and_errors(client_with) -> None:
    import csv
    import io

    repo = FakeRepo()
    client = client_with(repo)

    # Default consented_only=True returns only consented vip_champions row with expected headers
    resp = client.get("/segments/vip_champions/export")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/csv")
    assert resp.headers["cache-control"] == "no-store"
    cd = resp.headers["content-disposition"]
    assert "attachment;" in cd and "vip_champions_kmeans_k6_new_" in cd and "/" not in cd and cd.endswith('.csv"')

    parsed = list(csv.reader(io.StringIO(resp.text)))
    assert parsed[0] == ["subject_id", "segment_id", "segment_name", "confidence", "scored_at"]
    assert len(parsed) == 2
    assert parsed[1] == ["CUST-1", "vip_champions", "VIP / champions", "0.8000", "2026-11-26T12:30:00"]

    # consented_only=True excludes unconsented CUST-2 (header-only 200, NOT 404); consented_only=False includes it
    empty_consented = client.get("/segments/deal_hunters/export")
    assert empty_consented.status_code == 200
    assert list(csv.reader(io.StringIO(empty_consented.text))) == [
        ["subject_id", "segment_id", "segment_name", "confidence", "scored_at"]
    ]
    all_deals = client.get("/segments/deal_hunters/export", params={"consented_only": "false"})
    assert all_deals.status_code == 200
    assert len(list(csv.reader(io.StringIO(all_deals.text)))) == 2

    # Valid segment + high min_confidence returns 200 header-only CSV (not 404)
    filtered_out = client.get("/segments/vip_champions/export", params={"min_confidence": 0.95})
    assert filtered_out.status_code == 200
    assert list(csv.reader(io.StringIO(filtered_out.text))) == [
        ["subject_id", "segment_id", "segment_name", "confidence", "scored_at"]
    ]

    # Invalid min_confidence -> 422; unknown segment -> 404; no predictions -> 404
    assert client.get("/segments/vip_champions/export", params={"min_confidence": -0.1}).status_code == 422
    assert client.get("/segments/vip_champions/export", params={"min_confidence": 1.5}).status_code == 422
    assert client.get("/segments/no_such_segment/export").status_code == 404
    assert client_with(FakeRepo(view=None)).get("/segments/vip_champions/export").status_code == 404

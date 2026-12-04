"""IA-US-02 tests. Unit tests need no database; the `integration` tests run against Postgres
and are skipped automatically when it is unreachable or the customers table is empty."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app, get_db_engine
from src import lookalike as lk
from src.lookalike import (
    LookalikeResult,
    RuleFormatError,
    UnsafeQueryError,
    parse_rules,
    split_audience,
    split_audience_with_scores,
)

BASE = "SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\nWHERE "
QUERY = BASE + (
    "c.consent_marketing = true -- hard\n"
    "  AND c.customer_status = 'Active' -- hard\n"
    "  AND f.total_spend > 15000 -- soft"
)


# --- Rule parsing (AC7) ------------------------------------------------------------------------------


def test_parse_splits_hard_and_soft_rules() -> None:
    rules = parse_rules(QUERY)
    assert rules.hard == ["c.consent_marketing = true", "c.customer_status = 'Active'"]
    assert rules.soft == ["f.total_spend > 15000"]


def test_unlabelled_condition_is_treated_as_hard() -> None:
    rules = parse_rules(BASE + "c.consent_gdpr = true\n  AND f.age > 30 -- soft")
    assert rules.hard == ["c.consent_gdpr = true"]
    assert rules.soft == ["f.age > 30"]


def test_parenthesised_or_is_one_rule_but_bare_or_is_rejected() -> None:
    rules = parse_rules(BASE + "(f.location = 'Chicago' OR f.location = 'Houston') -- soft")
    assert rules.soft == ["(f.location = 'Chicago' OR f.location = 'Houston')"]
    with pytest.raises(RuleFormatError, match="parentheses"):
        parse_rules(BASE + "f.location = 'Chicago' OR f.age > 60 -- soft")


def test_keywords_inside_string_literals_are_allowed() -> None:
    rules = parse_rules(BASE + "f.primary_interests = 'Home & Living; delete me' -- soft")
    assert rules.soft == ["f.primary_interests = 'Home & Living; delete me'"]


def test_query_without_where_has_no_rules() -> None:
    rules = parse_rules("SELECT c.subject_id FROM customers c")
    assert rules.hard == [] and rules.soft == []


# --- Unsafe queries (AC4) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "DELETE FROM customers",
        "UPDATE customers SET consent_marketing = false",
        "DROP TABLE customers",
        BASE + "c.consent_marketing = true; DELETE FROM customers",
        BASE + "c.subject_id IN (SELECT subject_id FROM segment_predictions)",
        "SELECT * FROM model_versions",
        "SELECT c.subject_id FROM customers c JOIN pg_catalog.pg_user u ON true",
        BASE + "pg_sleep(10) IS NOT NULL",
        BASE + "c.consent_marketing = true -- hard; drop table customers",
        BASE + "c.consent_marketing = true /* sneaky */",
        "WITH x AS (DELETE FROM customers RETURNING *) SELECT * FROM x",
        "",
    ],
)
def test_unsafe_queries_are_rejected(query: str) -> None:
    with pytest.raises(UnsafeQueryError):
        parse_rules(query)


def test_column_names_containing_keywords_are_not_false_positives() -> None:
    rules = parse_rules(BASE + "f.update_timestamp > '2026-01-01' -- hard")
    assert rules.hard == ["f.update_timestamp > '2026-01-01'"]


# --- Similarity behaviour (AC2, AC3, AC5) -------------------------------------------------------------


@pytest.fixture(scope="module")
def pool() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame(
        {
            "subject_id": [f"S{i}" for i in range(n)],
            "person_gender": rng.choice(["Female", "Male", "Other"], n),
            "location": rng.choice(["Chicago", "Houston", "Boston"], n),
            "primary_interests": rng.choice(["Electronics", "Fashion"], n),
            "device_preference": rng.choice(["Mobile", "Desktop"], n),
            "age": rng.normal(40, 10, n),
            "total_sessions": rng.gamma(2, 30, n),
            "total_time_spent_minutes": rng.gamma(2, 200, n),
            "browse_depth": rng.normal(5, 2, n),
            "engagement_score": rng.uniform(0, 100, n),
            "days_since_purchase": rng.gamma(2, 30, n),
        }
    )
    df["is_seed"] = (df["engagement_score"] > 85) & (df["total_sessions"] > 70)
    return df


def test_expanded_audience_is_never_smaller_than_seed(pool) -> None:
    seed, look, _ = split_audience(pool, 0.75)
    assert len(seed) + len(look) >= len(seed) > 0
    assert set(seed).isdisjoint(look)


def test_split_audience_with_scores_is_sorted_descending_and_aligned(pool) -> None:
    seed, look, scores, _ = split_audience_with_scores(pool, 0.6)
    assert len(seed) > 0 and len(look) == len(scores) > 0
    assert scores == sorted(scores, reverse=True)
    assert all(s >= 0.6 for s in scores)


def test_higher_threshold_never_adds_lookalikes(pool) -> None:
    counts = [len(split_audience(pool, t)[1]) for t in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99)]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > counts[-1]


def test_lookalikes_resemble_the_seed(pool) -> None:
    seed, look, _ = split_audience(pool, 0.6)
    by_id = pool.set_index("subject_id")
    everyone = by_id["engagement_score"].mean()
    assert by_id.loc[look, "engagement_score"].mean() > everyone
    assert by_id.loc[look, "total_sessions"].mean() > by_id["total_sessions"].mean()


def test_empty_seed_returns_zero_with_explanation(pool) -> None:
    empty = pool.assign(is_seed=False)
    seed, look, message = split_audience(empty, 0.75)
    assert seed == [] and look == []
    assert "no seed" in message.lower()


def test_tiny_seed_gets_reliability_warning(pool) -> None:
    tiny = pool.assign(is_seed=False)
    tiny.loc[tiny.index[:5], "is_seed"] = True
    _, _, message = split_audience(tiny, 0.75)
    assert "unreliable" in message


def test_scoped_sql_joins_segment_predictions() -> None:
    sql = lk.build_profile_sql("app_data", parse_rules(QUERY), scoped=True)
    assert "segment_predictions sp" in sql and ":segment_id" in sql
    assert "WHERE (c.consent_marketing = true) AND (c.customer_status = 'Active')" in sql


def test_casts_in_rules_are_not_treated_as_bind_params() -> None:
    sql = lk.build_profile_sql("app_data", parse_rules(BASE + "f.age::int > 30 -- hard"), scoped=False)
    assert r"f.age\:\:int > 30" in sql


# --- API layer --------------------------------------------------------------------------------------


@pytest.fixture
def api_client(monkeypatch):
    calls = {}

    def fake_run(engine, schema, query, threshold, batch_id, segment_id):
        calls.update(query=query, threshold=threshold, batch_id=batch_id, segment_id=segment_id)
        rules = parse_rules(query)
        return LookalikeResult(["A", "B"], ["C"], rules.hard, rules.soft, threshold, None, 12.0, [0.88])

    monkeypatch.setattr("api.main.run_lookalike", fake_run)
    app.dependency_overrides[get_db_engine] = lambda: object()
    yield TestClient(app), calls
    app.dependency_overrides.clear()


def test_api_returns_both_counts_and_optional_ids(api_client) -> None:
    client, calls = api_client
    body = client.post("/lookalike/segments", json={"query": QUERY}).json()
    assert (body["seed_count"], body["lookalike_count"], body["seed_plus_lookalike_count"]) == (2, 1, 3)
    assert body["seed_subject_ids"] is None and body["lookalike_scores"] is None
    assert calls["threshold"] == 0.75

    with_ids = client.post("/lookalike/segments", json={"query": QUERY, "include_subject_ids": True}).json()
    assert with_ids["seed_subject_ids"] == ["A", "B"]
    assert with_ids["lookalike_subject_ids"] == ["C"]
    assert with_ids["lookalike_scores"] == [0.88]


def test_api_rejects_unsafe_query_with_400(api_client) -> None:
    client, _ = api_client
    resp = client.post("/lookalike/segments", json={"query": "DELETE FROM customers"})
    assert resp.status_code == 400
    assert "Unsafe query rejected" in resp.json()["detail"]


def test_api_validates_threshold_range(api_client) -> None:
    client, _ = api_client
    assert client.post("/lookalike/segments", json={"query": QUERY, "similarity_threshold": 1.5}).status_code == 422


# --- Integration against Postgres (AC1, AC3, AC4, AC6) -------------------------------------------------


@pytest.fixture(scope="module")
def engine():
    from sqlalchemy import text

    from src.db import get_engine

    eng = get_engine()
    try:
        with eng.connect() as conn:
            n = conn.execute(text("SELECT COUNT(*) FROM app_data.customers")).scalar()
    except Exception as exc:
        pytest.skip(f"Postgres not available: {type(exc).__name__}")
    if not n:
        pytest.skip("app_data.customers is empty; run synthetic_customers first")
    return eng


@pytest.mark.integration
def test_every_returned_customer_satisfies_all_hard_rules(engine) -> None:
    from sqlalchemy import bindparam, text

    result = lk.run_lookalike(engine, "app_data", QUERY, threshold=0.6)
    ids = result.seed_ids + result.lookalike_ids
    assert ids
    stmt = text(
        "SELECT COUNT(*) FROM app_data.customers "
        "WHERE subject_id IN :ids AND NOT (consent_marketing AND customer_status = 'Active')"
    ).bindparams(bindparam("ids", expanding=True))
    with engine.connect() as conn:
        assert conn.execute(stmt, {"ids": ids}).scalar() == 0


@pytest.mark.integration
def test_threshold_monotonic_on_real_data(engine) -> None:
    counts = [lk.run_lookalike(engine, "app_data", QUERY, threshold=t).lookalike_count for t in (0.5, 0.75, 0.9)]
    assert counts == sorted(counts, reverse=True)


@pytest.mark.integration
def test_segment_scope_only_returns_that_segment(engine) -> None:
    from sqlalchemy import bindparam, text

    result = lk.run_lookalike(engine, "app_data", QUERY, threshold=0.5, segment_id="vip_champions")
    ids = result.seed_ids + result.lookalike_ids
    assert ids
    from src.db import current_model_version_sql

    stmt = text(
        "SELECT DISTINCT segment_id FROM app_data.segment_predictions WHERE subject_id IN :ids "
        f"AND model_version = {current_model_version_sql('app_data')}"
    ).bindparams(bindparam("ids", expanding=True))
    with engine.connect() as conn:
        assert [r[0] for r in conn.execute(stmt, {"ids": ids})] == ["vip_champions"]


@pytest.mark.integration
def test_read_only_transaction_blocks_writes_even_if_validator_is_bypassed(engine) -> None:
    write = "DELETE FROM app_data.customers WHERE subject_id = 'does-not-exist' RETURNING subject_id"
    with pytest.raises(RuleFormatError, match="read-only transaction"):
        lk.read_only_frame(engine, write, {})


@pytest.mark.integration
def test_bad_column_in_rule_is_a_clear_error_not_a_crash(engine) -> None:
    with pytest.raises(RuleFormatError, match="no_such_column"):
        lk.run_lookalike(engine, "app_data", BASE + "f.no_such_column > 1 -- soft")

"""Lookalike audience engine (IA-US-02).

Rule format: one condition per line in the WHERE clause, each ending in `-- hard` or `-- soft`.
Unlabelled conditions are hard. Columns are referenced through the aliases `c` (customers) and
`f` (customer_features):

    SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)
    WHERE c.consent_marketing = true      -- hard
      AND c.customer_status = 'Active'    -- hard
      AND f.total_spend > 10000           -- soft

Seed = hard AND soft. Eligible pool = hard only. Lookalikes = pool minus seed whose cosine
similarity to the seed centroid is >= threshold. Every returned customer therefore satisfies
all hard rules by construction (AC1).

The user's conditions are SQL, so safety is layered: a keyword/structure validator rejects
anything that is not a single plain SELECT over the two tables (AC4), and the query then runs
in a READ ONLY transaction with a statement timeout, so even a missed case cannot write.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import DBAPIError

from intelligence_audience_segmentation.db_setup import validate_schema_name
from src.db import current_model_version_sql

NUMERIC_PROFILE = [
    "age",
    "total_sessions",
    "total_time_spent_minutes",
    "browse_depth",
    "engagement_score",
    "days_since_purchase",
]
CATEGORICAL_PROFILE = ["person_gender", "location", "primary_interests", "device_preference"]
ALLOWED_TABLES = {"customers", "customer_features"}
STATEMENT_TIMEOUT = "10s"

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|create|grant|revoke|copy|merge|call|do|"
    r"execute|vacuum|analyze|comment|set|reset|lock|listen|notify|into|union|intersect|except|"
    r"returning|pg_sleep|pg_read_file|pg_read_binary_file|lo_import|dblink)\b",
    re.IGNORECASE,
)
_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
_LABEL = re.compile(r"--\s*(hard|soft)\s*$", re.IGNORECASE)
_TABLE_REF = re.compile(r"\b(?:from|join)\s+(?:\w+\.)?(\w+)", re.IGNORECASE)


class UnsafeQueryError(ValueError):
    """The query could change data or reach outside the allowed tables."""


class RuleFormatError(ValueError):
    """The query is safe but cannot be split into labelled rules."""


@dataclass
class ParsedRules:
    hard: List[str] = field(default_factory=list)
    soft: List[str] = field(default_factory=list)


@dataclass
class LookalikeResult:
    seed_ids: List[str]
    lookalike_ids: List[str]
    hard_rules: List[str]
    soft_rules: List[str]
    threshold: float
    message: Optional[str] = None
    elapsed_ms: float = 0.0
    lookalike_scores: List[float] = field(default_factory=list)

    @property
    def seed_count(self) -> int:
        return len(self.seed_ids)

    @property
    def lookalike_count(self) -> int:
        return len(self.lookalike_ids)

    @property
    def seed_plus_lookalike_count(self) -> int:
        return self.seed_count + self.lookalike_count


def _has_top_level_or(condition: str) -> bool:
    depth = 0
    for token in re.findall(r"\(|\)|\bor\b|[^()\s]+", condition, flags=re.IGNORECASE):
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif token.lower() == "or" and depth == 0:
            return True
    return False


def validate_query(query: str) -> str:
    """Return the query without a trailing semicolon, or raise UnsafeQueryError."""
    q = query.strip().rstrip(";").strip()
    if not q:
        raise UnsafeQueryError("Query is empty")
    scan = _STRING_LITERAL.sub("''", q)

    if ";" in scan:
        raise UnsafeQueryError("Only a single statement is allowed")
    if "/*" in scan:
        raise UnsafeQueryError("Block comments are not allowed")
    for comment in re.findall(r"--(.*)$", scan, flags=re.MULTILINE):
        if comment.strip().lower() not in {"hard", "soft"}:
            raise UnsafeQueryError("The only comments allowed are '-- hard' and '-- soft' rule labels")
    code = re.sub(r"--.*$", "", scan, flags=re.MULTILINE)

    if not re.match(r"^\s*select\b", code, re.IGNORECASE):
        raise UnsafeQueryError("Query must be a SELECT")
    match = _FORBIDDEN.search(code)
    if match:
        raise UnsafeQueryError(f"Keyword {match.group(1).upper()!r} is not allowed")
    if len(re.findall(r"\bselect\b", code, re.IGNORECASE)) != 1:
        raise UnsafeQueryError("Subqueries are not allowed")
    tables = {t.lower() for t in _TABLE_REF.findall(code)}
    if not tables or not tables <= ALLOWED_TABLES:
        raise UnsafeQueryError(f"Only these tables may be queried: {sorted(ALLOWED_TABLES)}")
    if re.search(r"\b(group\s+by|order\s+by|having|limit|offset)\b", code, re.IGNORECASE):
        raise RuleFormatError("GROUP BY / ORDER BY / HAVING / LIMIT are not part of a rule query")
    return q


def parse_rules(query: str) -> ParsedRules:
    """Validate the query and split its WHERE clause into hard and soft conditions."""
    q = validate_query(query)
    where = re.search(r"\bwhere\b", _STRING_LITERAL.sub(lambda m: "x" * len(m.group()), q), re.IGNORECASE)
    rules = ParsedRules()
    if not where:
        return rules

    for line in q[where.end():].splitlines():
        label_match = _LABEL.search(line)
        condition = _LABEL.sub("", line).strip()
        condition = re.sub(r"^and\b", "", condition, flags=re.IGNORECASE).strip()
        if not condition:
            continue
        if condition.count("(") != condition.count(")"):
            raise RuleFormatError(f"Unbalanced parentheses; put each rule on one line: {condition!r}")
        if _has_top_level_or(condition):
            raise RuleFormatError(f"Wrap OR conditions in parentheses so they form one rule: {condition!r}")
        label = label_match.group(1).lower() if label_match else "hard"
        (rules.soft if label == "soft" else rules.hard).append(condition)
    return rules


def _escape_binds(condition: str) -> str:
    return condition.replace(":", r"\:")


def build_profile_sql(schema: str, rules: ParsedRules, scoped: bool, by_batch: bool = True) -> str:
    """`scoped` limits to one segment: of `:batch_id` if `by_batch`, else of the current model version."""
    schema = validate_schema_name(schema)
    hard = " AND ".join(f"({_escape_binds(r)})" for r in rules.hard) or "TRUE"
    soft = " AND ".join(f"({_escape_binds(r)})" for r in rules.soft) or "TRUE"
    run_filter = "sp.batch_id = :batch_id" if by_batch else f"sp.model_version = {current_model_version_sql(schema)}"
    scope = (
        f"JOIN {schema}.segment_predictions sp ON sp.subject_id = c.subject_id "
        f"AND {run_filter} AND sp.segment_id = :segment_id"
        if scoped
        else ""
    )
    num = ", ".join(f"f.{c}" for c in NUMERIC_PROFILE)
    return f"""
        SELECT c.subject_id, c.person_gender, f.location, f.primary_interests, f.device_preference,
               {num}, COALESCE({soft}, FALSE) AS is_seed
        FROM {schema}.customers c
        JOIN {schema}.customer_features f ON f.subject_id = c.subject_id
        {scope}
        WHERE {hard}
    """


def profile_matrix(profiles: pd.DataFrame) -> np.ndarray:
    """Scaled comparable profile. Each categorical attribute gets the same total weight as one
    numeric column (its one-hot block is divided by sqrt(number of levels))."""
    num = profiles[NUMERIC_PROFILE].astype(float)
    num = num.fillna(num.median()).fillna(0.0)
    blocks = [StandardScaler().fit_transform(num)]
    for col in CATEGORICAL_PROFILE:
        dummies = pd.get_dummies(profiles[col].fillna("Unknown"), dtype=float)
        blocks.append(StandardScaler().fit_transform(dummies) / np.sqrt(dummies.shape[1]))
    return np.hstack(blocks)


def cosine_to_centroid(X: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    centroid = X[seed_mask].mean(axis=0)
    denom = np.linalg.norm(X, axis=1) * np.linalg.norm(centroid)
    with np.errstate(invalid="ignore", divide="ignore"):
        sims = np.where(denom > 0, X @ centroid / denom, 0.0)
    return sims


def split_audience_with_scores(
    profiles: pd.DataFrame, threshold: float
) -> tuple[list[str], list[str], list[float], Optional[str]]:
    """Return (seed_ids, lookalike_ids, lookalike_scores, message), sorted by best match first."""
    seed_mask = profiles["is_seed"].astype(bool).to_numpy()
    seed_ids = profiles.loc[seed_mask, "subject_id"].tolist()
    if not seed_ids:
        return [], [], [], "No customers match the hard and soft rules, so there is no seed to expand."
    if seed_mask.all():
        return seed_ids, [], [], "Every eligible customer is already in the seed; nothing left to expand into."

    sims = cosine_to_centroid(profile_matrix(profiles), seed_mask)
    keep = (~seed_mask) & (sims >= threshold)
    kept = pd.DataFrame(
        {"subject_id": profiles.loc[keep, "subject_id"].to_numpy(), "score": sims[keep]}
    ).sort_values(["score", "subject_id"], ascending=[False, True])
    lookalike_ids = kept["subject_id"].tolist()
    lookalike_scores = [round(float(s), 4) for s in kept["score"].to_numpy()]

    message = None
    if len(seed_ids) < 30:
        message = f"Seed has only {len(seed_ids)} customers; similarity scores may be unreliable."
    return seed_ids, lookalike_ids, lookalike_scores, message


def split_audience(profiles: pd.DataFrame, threshold: float) -> tuple[list[str], list[str], Optional[str]]:
    """Return (seed_ids, lookalike_ids, message) from the eligible-pool frame with an is_seed column."""
    seed_ids, lookalike_ids, _, message = split_audience_with_scores(profiles, threshold)
    return seed_ids, lookalike_ids, message


def read_only_frame(engine: Engine, sql: str, params: dict) -> pd.DataFrame:
    """Run one query in a READ ONLY transaction with a timeout; always rolls back."""
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TRANSACTION READ ONLY")
        conn.exec_driver_sql(f"SET LOCAL statement_timeout = '{STATEMENT_TIMEOUT}'")
        try:
            return pd.read_sql(text(sql), conn, params=params)
        except (DBAPIError, pd.errors.DatabaseError) as exc:
            cause = getattr(exc, "orig", None) or exc.__cause__ or exc
            detail = str(getattr(cause, "orig", cause)).splitlines()[0]
            raise RuleFormatError(f"Rule could not be evaluated: {detail}") from exc
        finally:
            conn.rollback()


def run_lookalike(
    engine: Engine,
    schema: str,
    query: str,
    threshold: float = 0.75,
    batch_id: Optional[str] = None,
    segment_id: Optional[str] = None,
) -> LookalikeResult:
    start = time.perf_counter()
    if not 0.0 <= threshold <= 1.0:
        raise RuleFormatError("similarity_threshold must be between 0 and 1")
    if batch_id and not segment_id:
        raise RuleFormatError("segment_id is required when batch_id is given")
    schema = validate_schema_name(schema)
    rules = parse_rules(query)

    sql = build_profile_sql(schema, rules, scoped=bool(segment_id), by_batch=bool(batch_id))
    params: dict = {}
    if segment_id:
        params["segment_id"] = segment_id
    if batch_id:
        params["batch_id"] = batch_id
    profiles = read_only_frame(engine, sql, params)

    seed_ids, lookalike_ids, lookalike_scores, message = split_audience_with_scores(profiles, threshold)
    return LookalikeResult(
        seed_ids=seed_ids,
        lookalike_ids=lookalike_ids,
        hard_rules=rules.hard,
        soft_rules=rules.soft,
        threshold=threshold,
        message=message,
        elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        lookalike_scores=lookalike_scores,
    )

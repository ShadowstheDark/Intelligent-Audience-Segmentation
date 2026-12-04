"""Segmentation batch job.

    python -m src.train            # retrain only if data or config changed
    python -m src.train --force    # retrain regardless

Reads app_data.customer_features, fits StandardScaler + K-Means, saves a joblib bundle, and
writes one model_versions row plus one segment_predictions row per customer (new batch_id).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy.engine import Engine

from intelligence_audience_segmentation.db_setup import (
    SEGMENT_PREDICTIONS_COLUMNS,
    SOURCE_TO_PREDICTION_COLUMN_RENAME,
)
from src import db
from src.features import FEATURE_COLS, FEATURE_SET_VERSION, build_matrix, clean
from src.health import LOW_CONFIDENCE_THRESHOLD
from src.model import (
    NAMING_RULES,
    cluster_profile_ratios,
    confidence_scores,
    fit_kmeans,
    name_segments,
    rule_columns,
    score_clustering,
    segment_id_for,
    select_k,
)

logger = logging.getLogger(__name__)

PREDICTION_COLUMN_NAMES = [name for name, _ in SEGMENT_PREDICTIONS_COLUMNS]
DEFAULT_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class TrainConfig:
    feature_cols: Tuple[str, ...] = tuple(FEATURE_COLS)
    feature_set_version: str = FEATURE_SET_VERSION
    algorithm: str = "KMeans"
    k_min: int = 5
    k_max: int = 10
    random_state: int = 42
    n_init: int = 10
    naming_rules: Tuple[Any, ...] = field(default_factory=lambda: NAMING_RULES)

    @property
    def k_range(self) -> range:
        return range(self.k_min, self.k_max + 1)


@dataclass
class TrainResult:
    bundle: Dict[str, Any]
    predictions: pd.DataFrame
    metrics: Dict[str, Any]
    k_search: pd.DataFrame


def compute_data_hash(df: pd.DataFrame) -> str:
    """Fingerprint of the raw customer data, independent of row and column order."""
    ordered = df.sort_values("subject_id").reset_index(drop=True)
    ordered = ordered[sorted(ordered.columns)]
    row_hashes = pd.util.hash_pandas_object(ordered, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


def compute_config_hash(cfg: TrainConfig) -> str:
    payload = json.dumps(asdict(cfg), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def should_retrain(latest: Optional[Dict[str, Any]], data_hash: str, config_hash: str) -> bool:
    if not latest:
        return True
    return latest.get("training_data_hash") != data_hash or latest.get("config_hash") != config_hash


def segment_stability(
    current: pd.DataFrame, previous: Optional[pd.DataFrame]
) -> Dict[str, Optional[float]]:
    """Per segment: share of its customers who had the same segment_name in the previous batch."""
    if previous is None or previous.empty:
        return {name: None for name in current["segment_name"].unique()}
    merged = current[["subject_id", "segment_name"]].merge(
        previous[["subject_id", "segment_name"]], on="subject_id", how="left", suffixes=("", "_prev")
    )
    merged["same"] = merged["segment_name"] == merged["segment_name_prev"]
    return merged.groupby("segment_name")["same"].mean().round(4).to_dict()


def build_predictions(
    cleaned: pd.DataFrame,
    labels: np.ndarray,
    segment_names: Dict[int, str],
    conf: np.ndarray,
    dist: np.ndarray,
    runner_up: np.ndarray,
    *,
    model_version_id: str,
    batch_id: str,
    feature_set_version: str,
    now: datetime,
    previous_assignments: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Optional[float]]]:
    """Turn cleaned customers + model output into segment_predictions rows (45 columns, in order)."""
    preds = cleaned.copy()
    preds["cluster_id"] = np.asarray(labels).astype(int)
    preds["segment_name"] = preds["cluster_id"].map(segment_names)
    preds["segment_id"] = preds["segment_name"].map(segment_id_for)
    stability = segment_stability(preds, previous_assignments)

    preds["segment_prediction_id"] = [str(uuid.uuid4()) for _ in range(len(preds))]
    preds["batch_id"] = batch_id
    preds["batch_timestamp"] = now
    preds["segment_assign_timestamp"] = now
    preds["model_version"] = model_version_id
    preds["prediction_timestamp"] = now
    preds["confidence_score"] = np.round(conf, 4)
    preds["predicted_clv"] = preds["predicted_clv_12m"]
    preds["segment_stability"] = preds["segment_name"].map(stability)
    preds["metadata"] = [
        {"distance_to_centroid": round(float(d), 4), "runner_up_cluster_id": int(r)}
        for d, r in zip(dist, runner_up)
    ]
    preds["features_as_of_timestamp"] = preds["update_timestamp"].fillna(now)
    preds["feature_set_version"] = feature_set_version
    preds = preds.rename(columns=SOURCE_TO_PREDICTION_COLUMN_RENAME)[PREDICTION_COLUMN_NAMES]
    return preds, stability


def train(
    raw: pd.DataFrame,
    cfg: TrainConfig,
    previous_assignments: Optional[pd.DataFrame] = None,
    now: Optional[datetime] = None,
) -> TrainResult:
    """Pure training step: no database or filesystem access."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    stamp = now.strftime("%Y%m%d_%H%M%S")

    cleaned, fill_values = clean(raw)
    X_raw = build_matrix(cleaned, list(cfg.feature_cols))
    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    k, k_search = select_k(X, cfg.k_range, random_state=cfg.random_state, n_init=cfg.n_init)
    model = fit_kmeans(X, k, random_state=cfg.random_state, n_init=cfg.n_init)
    labels = model.labels_

    naming_cols = sorted(set(cfg.feature_cols) | set(rule_columns(cfg.naming_rules)))
    ratios = cluster_profile_ratios(cleaned, labels, naming_cols)
    segment_names = name_segments(ratios, cfg.naming_rules)
    conf, dist, runner_up = confidence_scores(model, X)

    model_version_id = f"kmeans_k{k}_{stamp}"
    batch_id = f"batch_{stamp}"

    preds, stability = build_predictions(
        cleaned,
        labels,
        segment_names,
        conf,
        dist,
        runner_up,
        model_version_id=model_version_id,
        batch_id=batch_id,
        feature_set_version=cfg.feature_set_version,
        now=now,
        previous_assignments=previous_assignments,
    )

    sizes = pd.Series(labels).value_counts()
    metrics = {
        "k": k,
        "inertia": float(model.inertia_),
        **score_clustering(X, labels, cfg.random_state),
        "segment_sizes": {segment_names[int(c)]: int(n) for c, n in sizes.items()},
        "min_segment_share": round(float(sizes.min() / len(labels)), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "low_confidence_share": round(float((conf < LOW_CONFIDENCE_THRESHOLD).mean()), 4),
        "segment_stability": stability,
    }

    bundle = {
        "model_version_id": model_version_id,
        "batch_id": batch_id,
        "trained_at": now,
        "scaler": scaler,
        "model": model,
        "feature_cols": list(cfg.feature_cols),
        "fill_values": fill_values,
        "segment_names": segment_names,
        "segment_ids": {c: segment_id_for(n) for c, n in segment_names.items()},
        "config": asdict(cfg),
    }
    return TrainResult(bundle=bundle, predictions=preds, metrics=metrics, k_search=k_search)


def _to_db_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _prediction_records(preds: pd.DataFrame) -> List[Tuple[Any, ...]]:
    from psycopg2.extras import Json

    meta_idx = PREDICTION_COLUMN_NAMES.index("metadata")
    records = []
    for row in preds.astype(object).itertuples(index=False, name=None):
        values = [_to_db_value(v) for v in row]
        values[meta_idx] = Json(values[meta_idx])
        records.append(tuple(values))
    return records


def insert_predictions(cur: Any, schema: str, preds: pd.DataFrame) -> None:
    """Bulk-insert prediction rows on an open cursor; the caller owns the transaction."""
    from psycopg2.extras import execute_values

    pred_cols = ", ".join(PREDICTION_COLUMN_NAMES)
    execute_values(
        cur,
        f"INSERT INTO {schema}.segment_predictions ({pred_cols}) VALUES %s",
        _prediction_records(preds),
        page_size=1000,
    )


def write_predictions(engine: Engine, schema: str, preds: pd.DataFrame) -> None:
    """Insert a prediction batch on its own (used by scoring, which adds no model row)."""
    raw = engine.raw_connection()
    try:
        insert_predictions(raw.cursor(), schema, preds)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def _model_version_row(
    result: TrainResult,
    model_path: str,
    data_hash: str,
    config_hash: str,
    training_sample_size: int,
    status: str = "live",
) -> Tuple[Any, ...]:
    from psycopg2.extras import Json

    b = result.bundle
    return (
        b["model_version_id"],
        model_path,
        "KMeans",
        result.metrics["k"],
        training_sample_size,
        len(b["feature_cols"]),
        data_hash,
        Json(b["feature_cols"]),
        Json(result.metrics),
        config_hash,
        b["trained_at"],
        f"K-Means k={result.metrics['k']} on {b['config']['feature_set_version']}; rule-based names",
        Json({"segment_names": {str(k): v for k, v in b["segment_names"].items()}, "status": status}),
        None,
        b["trained_at"],
        b["trained_at"],
    )


_INSERT_MODEL_SQL = """
    INSERT INTO {schema}.model_versions (
        model_version_id, model_path, model_type, cluster_size,
        training_sample_size, training_feature_size, training_data_hash,
        feature_names, metrics_payload, config_hash, training_timestamp,
        model_version_description, model_tags, performance_notes,
        register_timestamp, create_timestamp
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
"""


def write_results(
    engine: Engine,
    schema: str,
    result: TrainResult,
    model_path: str,
    data_hash: str,
    config_hash: str,
    training_sample_size: int,
) -> None:
    """Insert the model_versions row (status='live') and the prediction batch in one transaction."""
    model_row = _model_version_row(
        result, model_path, data_hash, config_hash, training_sample_size, status="live"
    )
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_INSERT_MODEL_SQL.format(schema=schema), model_row)
        insert_predictions(cur, schema, result.predictions)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def write_candidate(
    engine: Engine,
    schema: str,
    result: TrainResult,
    model_path: str,
    data_hash: str,
    config_hash: str,
    training_sample_size: int,
) -> None:
    """Insert only the model_versions row with status='candidate' (no segment_predictions)."""
    model_row = _model_version_row(
        result, model_path, data_hash, config_hash, training_sample_size, status="candidate"
    )
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute(_INSERT_MODEL_SQL.format(schema=schema), model_row)
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def train_candidate(
    engine: Optional[Engine] = None,
    cfg: Optional[TrainConfig] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> TrainResult:
    """Train a candidate model on current customer_features without affecting the live model."""
    engine = engine or db.get_engine()
    cfg = cfg or TrainConfig()
    schema = db.get_schema()

    raw = db.load_customer_features(engine, schema)
    if raw.empty:
        raise RuntimeError(f"{schema}.customer_features is empty; load data before training")

    data_hash = compute_data_hash(raw)
    config_hash = compute_config_hash(cfg)
    previous = db.fetch_latest_assignments(engine, schema)
    result = train(raw, cfg, previous_assignments=previous)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_file = models_dir / f"{result.bundle['model_version_id']}.joblib"
    joblib.dump(result.bundle, model_file)
    model_path = f"models/{model_file.name}"

    write_candidate(engine, schema, result, model_path, data_hash, config_hash, len(raw))
    logger.info(
        "Wrote candidate model %s (%d customers, k=%d, silhouette=%.3f); live model unchanged",
        result.bundle["model_version_id"],
        len(raw),
        result.metrics["k"],
        result.metrics["silhouette"],
    )
    return result


def run(
    engine: Optional[Engine] = None,
    cfg: Optional[TrainConfig] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    force: bool = False,
) -> Optional[TrainResult]:
    """Full job. Returns None when retraining was skipped because nothing changed."""
    engine = engine or db.get_engine()
    cfg = cfg or TrainConfig()
    schema = db.get_schema()

    raw = db.load_customer_features(engine, schema)
    if raw.empty:
        raise RuntimeError(f"{schema}.customer_features is empty; load data before training")

    data_hash = compute_data_hash(raw)
    config_hash = compute_config_hash(cfg)
    latest = db.fetch_latest_model_version(engine, schema)

    if not force and not should_retrain(latest, data_hash, config_hash):
        logger.info(
            "Data and config unchanged since %s; skipping retraining", latest["model_version_id"]
        )
        return None

    previous = db.fetch_latest_assignments(engine, schema)
    result = train(raw, cfg, previous_assignments=previous)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_file = models_dir / f"{result.bundle['model_version_id']}.joblib"
    joblib.dump(result.bundle, model_file)
    model_path = f"models/{model_file.name}"

    write_results(engine, schema, result, model_path, data_hash, config_hash, len(raw))
    logger.info(
        "Wrote model %s and batch %s (%d customers, k=%d, silhouette=%.3f)",
        result.bundle["model_version_id"],
        result.bundle["batch_id"],
        len(result.predictions),
        result.metrics["k"],
        result.metrics["silhouette"],
    )
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train the IA-US-01 segmentation model.")
    parser.add_argument("--force", action="store_true", help="Retrain even if data and config are unchanged.")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()
    run(models_dir=args.models_dir, force=args.force)


if __name__ == "__main__":
    main()

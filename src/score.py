"""Score customers that a saved model has not seen yet, without retraining.

    python -m src.score kmeans_k6_20261126_125333

Finds customer_features rows with no segment_predictions row for that model version, runs them
through the bundle exactly as training did (saved fill values, scaler, centroids, names), and
writes them as a new batch under the same model_version.
"""
from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from sqlalchemy.engine import Engine

from src import db
from src.features import build_matrix, clean
from src.model import confidence_scores
from src.train import DEFAULT_MODELS_DIR, build_predictions, write_predictions

logger = logging.getLogger(__name__)

_VERSION_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


class ModelNotFoundError(LookupError):
    """No saved bundle exists for the requested model version."""


class CandidateScoringError(ValueError):
    """Scoring live customers with an unpromoted candidate model is not allowed."""


@dataclass
class ScoreResult:
    model_version: str
    batch_id: Optional[str]
    customers_scored: int
    segment_counts: Dict[str, int] = field(default_factory=dict)


def bundle_path(model_version: str, models_dir: Path = DEFAULT_MODELS_DIR) -> Path:
    if not _VERSION_RE.match(model_version):
        raise ModelNotFoundError(f"Invalid model version {model_version!r}")
    return models_dir / f"{model_version}.joblib"


def has_bundle(model_version: str, models_dir: Path = DEFAULT_MODELS_DIR) -> bool:
    try:
        return bundle_path(model_version, models_dir).is_file()
    except ModelNotFoundError:
        return False


def load_bundle(model_version: str, models_dir: Path = DEFAULT_MODELS_DIR) -> Dict[str, Any]:
    path = bundle_path(model_version, models_dir)
    if not path.is_file():
        raise ModelNotFoundError(f"No saved model for version {model_version!r} (looked for {path.name})")
    return joblib.load(path)


def score_customers(
    model_version: str,
    engine: Optional[Engine] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    now: Optional[datetime] = None,
) -> ScoreResult:
    """Score every customer without a prediction for `model_version`; write them as one batch."""
    bundle = load_bundle(model_version, models_dir)
    engine = engine or db.get_engine()
    schema = db.get_schema()

    if db.fetch_model_status(engine, model_version, schema) == "candidate":
        raise CandidateScoringError(
            f"Model {model_version!r} is still a candidate; promote it to live before scoring customers."
        )

    raw = db.load_unscored_customers(engine, model_version, schema)
    if raw.empty:
        logger.info("No unscored customers for %s; nothing written", model_version)
        return ScoreResult(model_version=model_version, batch_id=None, customers_scored=0)

    cleaned, _ = clean(raw, fill_values=bundle["fill_values"])
    X = bundle["scaler"].transform(build_matrix(cleaned, bundle["feature_cols"]))
    model = bundle["model"]
    labels = model.predict(X)
    conf, dist, runner_up = confidence_scores(model, X)

    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    batch_id = f"score_{now.strftime('%Y%m%d_%H%M%S')}"
    preds, _ = build_predictions(
        cleaned,
        labels,
        bundle["segment_names"],
        conf,
        dist,
        runner_up,
        model_version_id=model_version,
        batch_id=batch_id,
        feature_set_version=bundle["config"]["feature_set_version"],
        now=now,
    )
    write_predictions(engine, schema, preds)

    counts = preds["segment_name"].value_counts().to_dict()
    logger.info("Scored %d customers with %s as %s: %s", len(preds), model_version, batch_id, counts)
    return ScoreResult(
        model_version=model_version,
        batch_id=batch_id,
        customers_scored=len(preds),
        segment_counts={str(k): int(v) for k, v in counts.items()},
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Score unscored customers with a saved model.")
    parser.add_argument("model_version", help="e.g. kmeans_k6_20261126_125333")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()
    result = score_customers(args.model_version, models_dir=args.models_dir)
    print(result)


if __name__ == "__main__":
    main()

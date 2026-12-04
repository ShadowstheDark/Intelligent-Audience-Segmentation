"""Model lifecycle management: candidate training jobs, live-vs-candidate comparison, and promotion.

Status lives inside `model_versions.model_tags->>'status'` ('live' | 'candidate' | 'retired') so
the 16-column table schema stays unchanged. Legacy rows with no status tag are resolved as 'live'
only for the single newest non-candidate/non-retired row, and 'retired' for older rows.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from sqlalchemy import text
from sqlalchemy.engine import Engine

from intelligence_audience_segmentation.db_setup import validate_schema_name
from src import db
from src.features import build_matrix, clean
from src.health import TRAINING_BATCH_PREFIX, fetch_latest_batch_confidence
from src.model import confidence_scores
from src.score import ModelNotFoundError, load_bundle
from src.train import (
    DEFAULT_MODELS_DIR,
    TrainResult,
    build_predictions,
    insert_predictions,
    train_candidate,
)

logger = logging.getLogger(__name__)

_EPS = 1e-9
_PROMOTE_LOCK = threading.Lock()


class TrainingAlreadyRunningError(RuntimeError):
    """A candidate training job is already running (maps to HTTP 409)."""


class InvalidPromotionError(ValueError):
    """The model cannot be promoted (not a candidate, or bundle missing on disk; maps to HTTP 400)."""


class PromotionConflictError(RuntimeError):
    """Another promotion or training operation is currently in progress (maps to HTTP 409)."""


def effective_status(raw_status: Optional[str], model_version_id: str, live_version_id: Optional[str]) -> str:
    """Resolve explicit status tag, falling back cleanly for legacy untagged rows."""
    if raw_status in {"live", "candidate", "retired"}:
        return raw_status
    return "live" if model_version_id == live_version_id else "retired"


# --- Background training job manager -------------------------------------------------------------------


@dataclass
class TrainingJob:
    job_id: str
    status: str  # "running" | "done" | "failed"
    started_at: datetime
    finished_at: Optional[datetime] = None
    model_version: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class TrainingJobManager:
    """In-process single-concurrency manager for background candidate training jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: Dict[str, TrainingJob] = {}
        self._active_job_id: Optional[str] = None

    def is_running(self) -> bool:
        with self._lock:
            return self._active_job_id is not None

    def get(self, job_id: str) -> Optional[TrainingJob]:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else TrainingJob(**job.__dict__)

    def start(self, train_fn: Callable[[], TrainResult]) -> TrainingJob:
        with self._lock:
            if self._active_job_id is not None:
                raise TrainingAlreadyRunningError(
                    f"Training job {self._active_job_id!r} is already running"
                )
            job_id = f"train_{uuid.uuid4().hex[:12]}"
            job = TrainingJob(
                job_id=job_id,
                status="running",
                started_at=datetime.now(timezone.utc).replace(tzinfo=None),
            )
            self._jobs[job_id] = job
            self._active_job_id = job_id

        def _worker() -> None:
            try:
                result = train_fn()
                with self._lock:
                    j = self._jobs[job_id]
                    j.status = "done"
                    j.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
                    j.model_version = result.bundle["model_version_id"]
                    j.metrics = result.metrics
            except Exception as exc:
                logger.exception("Candidate training job %s failed", job_id)
                with self._lock:
                    j = self._jobs[job_id]
                    j.status = "failed"
                    j.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
                    j.error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lock:
                    if self._active_job_id == job_id:
                        self._active_job_id = None

        thread = threading.Thread(target=_worker, name=f"train-{job_id}", daemon=True)
        thread.start()
        return TrainingJob(**job.__dict__)

    def reset(self) -> None:
        """Clear in-memory job history (for tests)."""
        with self._lock:
            self._jobs.clear()
            self._active_job_id = None


default_job_manager = TrainingJobManager()


# --- Live vs. candidate comparison & recommendation ----------------------------------------------------


@dataclass
class ModelSnapshot:
    model_version: str
    status: str
    training_timestamp: Optional[datetime]
    training_sample_size: Optional[int]
    k: Optional[int]
    silhouette: Optional[float]
    davies_bouldin: Optional[float]
    mean_confidence: Optional[float]
    low_confidence_share: Optional[float]
    segment_sizes: Dict[str, int]


@dataclass
class ModelComparison:
    live: Optional[ModelSnapshot]
    candidate: ModelSnapshot
    summary: str
    metric_notes: list[str]


def snapshot_from_row(
    row: Dict[str, Any],
    *,
    status: str,
    low_conf_fallback: Optional[float] = None,
    avg_conf_fallback: Optional[float] = None,
) -> ModelSnapshot:
    payload = row.get("metrics_payload") or {}
    low_conf = payload.get("low_confidence_share")
    if low_conf is None:
        low_conf = low_conf_fallback
    avg_conf = payload.get("mean_confidence")
    if avg_conf is None:
        avg_conf = avg_conf_fallback

    def _opt_float(val: Any) -> Optional[float]:
        return None if val is None else round(float(val), 4)

    sizes_raw = payload.get("segment_sizes") or {}
    return ModelSnapshot(
        model_version=row["model_version_id"],
        status=status,
        training_timestamp=row.get("training_timestamp"),
        training_sample_size=row.get("training_sample_size"),
        k=payload.get("k") if payload.get("k") is not None else row.get("cluster_size"),
        silhouette=_opt_float(payload.get("silhouette")),
        davies_bouldin=_opt_float(payload.get("davies_bouldin")),
        mean_confidence=_opt_float(avg_conf),
        low_confidence_share=_opt_float(low_conf),
        segment_sizes={str(k): int(v) for k, v in sizes_raw.items()},
    )


def _direction(diff: float) -> str:
    if diff > _EPS:
        return "higher"
    if diff < -_EPS:
        return "lower"
    return "unchanged"


def compare_models(live: Optional[ModelSnapshot], candidate: ModelSnapshot) -> ModelComparison:
    """Factual metric comparison between `live` and `candidate` without an automated verdict.

    Unsupervised metrics (silhouette, Davies-Bouldin, confidence) describe cluster separation and
    assignment certainty, not ground-truth accuracy, so this reports only what moved and leaves
    the promotion decision to the reviewer.
    """
    if live is None:
        return ModelComparison(
            live=None,
            candidate=candidate,
            summary="No live model exists yet; showing candidate metrics on their own.",
            metric_notes=[],
        )

    notes: list[str] = []
    if live.k is not None and candidate.k is not None:
        if candidate.k == live.k:
            notes.append(f"Segments (k): unchanged ({candidate.k})")
        else:
            notes.append(f"Segments (k): changed from {live.k} to {candidate.k}")

    if live.silhouette is not None and candidate.silhouette is not None:
        diff = candidate.silhouette - live.silhouette
        notes.append(
            f"Silhouette: {_direction(diff)} ({candidate.silhouette:.3f} vs. {live.silhouette:.3f}, {diff:+.3f})"
        )

    if live.davies_bouldin is not None and candidate.davies_bouldin is not None:
        diff = candidate.davies_bouldin - live.davies_bouldin
        notes.append(
            f"Davies–Bouldin: {_direction(diff)} ({candidate.davies_bouldin:.3f} vs. {live.davies_bouldin:.3f}, {diff:+.3f})"
        )

    if live.mean_confidence is not None and candidate.mean_confidence is not None:
        diff = candidate.mean_confidence - live.mean_confidence
        notes.append(
            f"Average confidence: {_direction(diff)} ({candidate.mean_confidence:.2f} vs. {live.mean_confidence:.2f}, {diff:+.2f})"
        )

    if live.low_confidence_share is not None and candidate.low_confidence_share is not None:
        diff = candidate.low_confidence_share - live.low_confidence_share
        notes.append(
            f"Low-confidence share: {_direction(diff)} ({candidate.low_confidence_share:.1%} vs. "
            f"{live.low_confidence_share:.1%}, {diff * 100:+.1f} pp)"
        )

    live_names = set(live.segment_sizes)
    cand_names = set(candidate.segment_sizes)
    if live_names and cand_names and live_names != cand_names:
        added = sorted(cand_names - live_names)
        removed = sorted(live_names - cand_names)
        parts = []
        if added:
            parts.append(f"added {', '.join(added)}")
        if removed:
            parts.append(f"removed {', '.join(removed)}")
        notes.append(f"Segment names changed: {'; '.join(parts)}")

    summary = "; ".join(notes) + "." if notes else "Comparable metrics are unavailable for one of the models."
    return ModelComparison(
        live=live,
        candidate=candidate,
        summary=summary,
        metric_notes=notes,
    )


# --- Atomic promotion ----------------------------------------------------------------------------------


@dataclass
class PromoteResult:
    model_version: str
    previous_live_version: Optional[str]
    status: str
    batch_id: str
    customers_assigned: int
    comparison_summary: str
    promoted_at: datetime


def _fetch_model_row(conn: Any, schema: str, model_version: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        text(
            f"""
            SELECT model_version_id, cluster_size, training_sample_size,
                   metrics_payload, training_timestamp, model_tags
            FROM {schema}.model_versions
            WHERE model_version_id = :mv
            LIMIT 1
            """
        ),
        {"mv": model_version},
    ).mappings().first()
    return dict(row) if row else None


def _fetch_live_row(conn: Any, schema: str) -> Optional[Dict[str, Any]]:
    row = conn.execute(
        text(
            f"""
            SELECT model_version_id, cluster_size, training_sample_size,
                   metrics_payload, training_timestamp, model_tags
            FROM {schema}.model_versions
            WHERE model_version_id = {db.live_model_version_sql(schema)}
            """
        )
    ).mappings().first()
    return dict(row) if row else None


def promote_candidate(
    model_version: str,
    *,
    engine: Optional[Engine] = None,
    schema: Optional[str] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    now: Optional[datetime] = None,
) -> PromoteResult:
    """Promote a candidate model to live and retire the previous live model in one transaction.

    1. Verifies the model exists (404) and is a candidate (400).
    2. Loads and validates its saved .joblib bundle before touching the DB (400 if missing).
    3. Scores all current customer_features into a `batch_...` prediction frame (NOT `score_...`,
       so `/models/health` starts fresh as 'unknown' until new customers are scored later).
    4. Atomically retires prior live models, marks the candidate 'live', and inserts the predictions.
    """
    if not _PROMOTE_LOCK.acquire(blocking=False):
        raise PromotionConflictError("Another model promotion is currently in progress")

    try:
        eng = engine or db.get_engine()
        s = validate_schema_name(schema or db.get_schema())

        with eng.connect() as conn:
            cand_row = _fetch_model_row(conn, s, model_version)
            if not cand_row:
                raise ModelNotFoundError(f"Model version {model_version!r} not found")

            live_row = _fetch_live_row(conn, s)
            live_id = live_row["model_version_id"] if live_row else None
            cand_raw_status = (cand_row.get("model_tags") or {}).get("status")
            cand_status = effective_status(cand_raw_status, model_version, live_id)
            if cand_status != "candidate":
                raise InvalidPromotionError(
                    f"Model {model_version!r} has status {cand_status!r}; only 'candidate' models can be promoted"
                )

            live_snap = None
            if live_row is not None:
                live_payload = live_row.get("metrics_payload") or {}
                live_fb = None
                if (
                    live_payload.get("low_confidence_share") is None
                    or live_payload.get("mean_confidence") is None
                ):
                    live_fb = fetch_latest_batch_confidence(conn, s, live_id, TRAINING_BATCH_PREFIX)
                live_snap = snapshot_from_row(
                    live_row,
                    status="live",
                    low_conf_fallback=live_fb.get("low_conf_share") if live_fb else None,
                    avg_conf_fallback=live_fb.get("avg_conf") if live_fb else None,
                )

            cand_snap = snapshot_from_row(cand_row, status="candidate")
            comparison = compare_models(live_snap, cand_snap)

        try:
            bundle = load_bundle(model_version, models_dir=models_dir)
        except ModelNotFoundError as exc:
            raise InvalidPromotionError(
                f"Cannot promote {model_version!r}: saved model file is missing ({exc})"
            ) from exc

        raw_customers = db.load_customer_features(eng, s)
        if raw_customers.empty:
            raise InvalidPromotionError(f"Cannot promote {model_version!r}: {s}.customer_features is empty")

        previous_assignments = db.fetch_latest_assignments(eng, s)
        cleaned, _ = clean(raw_customers, fill_values=bundle["fill_values"])
        X = bundle["scaler"].transform(build_matrix(cleaned, bundle["feature_cols"]))
        model = bundle["model"]
        labels = model.predict(X)
        conf, dist, runner_up = confidence_scores(model, X)

        promoted_at = now or datetime.now(timezone.utc).replace(tzinfo=None)
        batch_id = f"batch_{promoted_at.strftime('%Y%m%d_%H%M%S')}"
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
            now=promoted_at,
            previous_assignments=previous_assignments,
        )

        raw_conn = eng.raw_connection()
        try:
            cur = raw_conn.cursor()
            cur.execute(
                f"SELECT model_tags FROM {s}.model_versions WHERE model_version_id = %s FOR UPDATE",
                (model_version,),
            )
            locked = cur.fetchone()
            locked_status = ((locked[0] or {}) if locked else {}).get("status")
            if locked_status != "candidate":
                raise InvalidPromotionError(
                    f"Model {model_version!r} is no longer a candidate (status={locked_status!r})"
                )

            cur.execute(
                f"""
                UPDATE {s}.model_versions
                SET model_tags = jsonb_set(
                    COALESCE(model_tags, '{{}}'::jsonb), '{{status}}', '"retired"'::jsonb, true
                )
                WHERE model_version_id <> %s
                  AND COALESCE(model_tags->>'status', 'live') <> 'candidate'
                  AND COALESCE(model_tags->>'status', '') <> 'retired'
                """,
                (model_version,),
            )
            cur.execute(
                f"""
                UPDATE {s}.model_versions
                SET model_tags = COALESCE(model_tags, '{{}}'::jsonb)
                    || jsonb_build_object('status', 'live', 'promoted_at', CAST(%s AS text))
                WHERE model_version_id = %s
                """,
                (promoted_at.isoformat(timespec="seconds"), model_version),
            )
            insert_predictions(cur, s, preds)
            raw_conn.commit()
        except Exception:
            raw_conn.rollback()
            raise
        finally:
            raw_conn.close()

        logger.info(
            "Promoted %s to live (retired %s); assigned %d customers in %s",
            model_version,
            live_id,
            len(preds),
            batch_id,
        )
        return PromoteResult(
            model_version=model_version,
            previous_live_version=live_id,
            status="live",
            batch_id=batch_id,
            customers_assigned=len(preds),
            comparison_summary=comparison.summary,
            promoted_at=promoted_at,
        )
    finally:
        _PROMOTE_LOCK.release()


def start_candidate_training_job(
    *,
    engine: Optional[Engine] = None,
    models_dir: Path = DEFAULT_MODELS_DIR,
    manager: TrainingJobManager = default_job_manager,
    train_fn: Optional[Callable[[], TrainResult]] = None,
) -> TrainingJob:
    """Start a single background candidate training job (raises 409-mapped error if busy)."""
    fn = train_fn or (lambda: train_candidate(engine=engine, models_dir=models_dir))
    return manager.start(fn)

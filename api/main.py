"""FastAPI app for IA-US-01 segments and IA-US-02 lookalike audiences.

    uvicorn api.main:app --reload
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict
from datetime import date, datetime
from functools import lru_cache
from typing import Generator, Iterator, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse, StreamingResponse
from sqlalchemy.engine import Engine

from api.repository import SegmentRepository
from api.schemas import (
    BatchInfo,
    CustomerPage,
    CustomerSegment,
    GenerateRequest,
    GenerateResponse,
    Health,
    LatestSegments,
    LookalikeRequest,
    LookalikeResponse,
    ModelCompareResponse,
    ModelHealthResponse,
    ModelSnapshotResponse,
    ModelSummary,
    ModelVersion,
    PromoteResponse,
    ScoreRequest,
    ScoreResponse,
    SegmentProfile,
    SegmentProfiles,
    SegmentSummary,
    TrainJobStartResponse,
    TrainJobStatusResponse,
)
from src.db import get_engine, get_schema
from src.generate import add_synthetic_customers
from src.health import (
    SCORING_BATCH_PREFIX,
    TRAINING_BATCH_PREFIX,
    build_model_health,
)
from src.lifecycle import (
    InvalidPromotionError,
    PromotionConflictError,
    TrainingAlreadyRunningError,
    compare_models,
    default_job_manager,
    promote_candidate,
    snapshot_from_row,
    start_candidate_training_job,
)
from src.lookalike import RuleFormatError, UnsafeQueryError, run_lookalike
from src.score import CandidateScoringError, ModelNotFoundError, has_bundle, score_customers

app = FastAPI(title="Intelligence Audience API", version="1.1.0")


@lru_cache(maxsize=1)
def engine() -> Engine:
    return get_engine()


def get_db_engine() -> Engine:
    return engine()


def get_repository(eng: Engine = Depends(get_db_engine)) -> Generator[SegmentRepository, None, None]:
    with eng.connect() as conn:
        yield SegmentRepository(conn, get_schema())


def _require_current_view(repo: SegmentRepository) -> dict:
    view = repo.current_view()
    if not view:
        raise HTTPException(status_code=404, detail="No segment predictions found; run `python -m src.train`")
    return view


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=Health)
def health(eng: Engine = Depends(get_db_engine)) -> Health:
    try:
        with eng.connect() as conn:
            SegmentRepository(conn, get_schema()).ping()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {type(exc).__name__}")
    return Health(status="ok", database="ok")


@app.get("/segments/latest", response_model=LatestSegments)
def segments_latest(repo: SegmentRepository = Depends(get_repository)) -> LatestSegments:
    """Current model version (training batch + scoring batches): per segment name, count,
    average CLV and churn (AC5)."""
    view = _require_current_view(repo)
    summary = repo.segment_summary(view["model_version"])
    total = sum(r["customer_count"] for r in summary)
    return LatestSegments(
        **view,
        total_customers=total,
        segments=[
            SegmentSummary(**r, share=round(r["customer_count"] / total, 4) if total else 0.0)
            for r in summary
        ],
    )


@app.get("/segments/latest/profile", response_model=SegmentProfiles)
def segments_profile(repo: SegmentRepository = Depends(get_repository)) -> SegmentProfiles:
    """Who is in each segment: behaviour averages, consent shares, and category mixes."""
    mv = _require_current_view(repo)["model_version"]

    def profile(row: dict) -> SegmentProfile:
        meta = {"segment_id", "segment_name", "customer_count"}
        return SegmentProfile(
            segment_id=row["segment_id"],
            segment_name=row["segment_name"] or "All customers",
            customer_count=row["customer_count"],
            averages={k: v for k, v in row.items() if k not in meta},
        )

    rows = repo.segment_averages(mv)
    return SegmentProfiles(
        model_version=mv,
        overall=profile(next(r for r in rows if r["segment_id"] is None)),
        segments=[profile(r) for r in rows if r["segment_id"] is not None],
        mixes=repo.segment_mixes(mv),
    )


@app.get("/segments/latest/customers", response_model=CustomerPage)
def segment_customers(
    segment_id: Optional[str] = Query(None, description="e.g. vip_champions"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    repo: SegmentRepository = Depends(get_repository),
) -> CustomerPage:
    view = _require_current_view(repo)
    mv = view["model_version"]
    page = repo.customers(mv, segment_id, limit, offset)
    if segment_id and page["total"] == 0:
        raise HTTPException(status_code=404, detail=f"Segment {segment_id!r} not found for model {mv}")
    return CustomerPage(model_version=mv, segment_id=segment_id, limit=limit, offset=offset, **page)


def _safe_filename_part(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value).strip("_") or "export"


@app.get("/segments/{segment_id}/export")
def segment_export(
    segment_id: str,
    min_confidence: float = Query(0.0, ge=0.0, le=1.0, description="Minimum confidence score (0 to 1)"),
    consented_only: bool = Query(
        True,
        description="When true (default), only export Active customers with marketing consent",
    ),
    repo: SegmentRepository = Depends(get_repository),
) -> StreamingResponse:
    """Download customers in `segment_id` for the current model version as CSV (IDs only, no PII)."""
    mv = _require_current_view(repo)["model_version"]
    if not repo.segment_exists(mv, segment_id):
        raise HTTPException(status_code=404, detail=f"Segment {segment_id!r} not found for model {mv}")

    rows = repo.export_segment_rows(
        mv, segment_id, min_confidence=min_confidence, consented_only=consented_only
    )

    def generate_csv() -> Iterator[str]:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["subject_id", "segment_id", "segment_name", "confidence", "scored_at"])
        yield buf.getvalue()
        for row in rows:
            buf.seek(0)
            buf.truncate(0)
            scored_at = row.get("scored_at")
            if isinstance(scored_at, datetime):
                scored_at_str = scored_at.isoformat(timespec="seconds")
            else:
                scored_at_str = "" if scored_at is None else str(scored_at)
            conf = row.get("confidence")
            writer.writerow([
                row["subject_id"],
                row["segment_id"],
                row["segment_name"],
                "" if conf is None else f"{float(conf):.4f}",
                scored_at_str,
            ])
            yield buf.getvalue()

    filename = f"{_safe_filename_part(segment_id)}_{_safe_filename_part(mv)}_{date.today().isoformat()}.csv"
    return StreamingResponse(
        generate_csv(),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/customers/{subject_id}/segment", response_model=CustomerSegment)
def customer_segment(subject_id: str, repo: SegmentRepository = Depends(get_repository)) -> CustomerSegment:
    view = _require_current_view(repo)
    row = repo.customer_segment(subject_id, view["model_version"])
    if not row:
        raise HTTPException(status_code=404, detail=f"Customer {subject_id!r} has no current segment")
    return CustomerSegment(**row)


@app.get("/models/latest", response_model=ModelVersion)
def models_latest(repo: SegmentRepository = Depends(get_repository)) -> ModelVersion:
    row = repo.latest_model()
    if not row:
        raise HTTPException(status_code=404, detail="No trained model found")
    return ModelVersion(**row)


@app.get("/models", response_model=List[ModelSummary])
def models(
    limit: int = Query(50, ge=1, le=500), repo: SegmentRepository = Depends(get_repository)
) -> List[ModelSummary]:
    """Trained model versions, newest first; `can_score` requires a saved bundle and non-candidate status."""
    return [
        ModelSummary(
            **r,
            can_score=has_bundle(r["model_version_id"]) and r.get("status", "live") != "candidate",
        )
        for r in repo.model_versions(limit)
    ]


def _start_train(eng: Engine) -> TrainJobStartResponse:
    try:
        job = start_candidate_training_job(engine=eng, manager=default_job_manager)
    except TrainingAlreadyRunningError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return TrainJobStartResponse(job_id=job.job_id, status=job.status, started_at=job.started_at)


def _get_train_status(job_id: str) -> TrainJobStatusResponse:
    job = default_job_manager.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Training job {job_id!r} not found")
    return TrainJobStatusResponse(**asdict(job))


@app.post("/models/train", response_model=TrainJobStartResponse, status_code=202)
def models_train(eng: Engine = Depends(get_db_engine)) -> TrainJobStartResponse:
    """Start candidate model training in the background. Never replaces the live model."""
    return _start_train(eng)


@app.post("/model/train", response_model=TrainJobStartResponse, status_code=202, include_in_schema=False)
def model_train_alias(eng: Engine = Depends(get_db_engine)) -> TrainJobStartResponse:
    return _start_train(eng)


@app.get("/models/train/{job_id}", response_model=TrainJobStatusResponse)
def models_train_status(job_id: str) -> TrainJobStatusResponse:
    """Poll status ('running', 'done', 'failed') and metrics for a background candidate training job."""
    return _get_train_status(job_id)


@app.get("/model/train/{job_id}", response_model=TrainJobStatusResponse, include_in_schema=False)
def model_train_status_alias(job_id: str) -> TrainJobStatusResponse:
    return _get_train_status(job_id)


@app.get("/models/compare", response_model=ModelCompareResponse)
def models_compare(
    candidate: str = Query(..., description="Candidate model_version_id to compare against live"),
    repo: SegmentRepository = Depends(get_repository),
) -> ModelCompareResponse:
    """Side-by-side factual metrics comparison of the live model vs. a candidate."""
    cand_row = repo.model_detail(candidate)
    if not cand_row:
        raise HTTPException(status_code=404, detail=f"Model version {candidate!r} not found")

    live_row = repo.live_model_detail()
    live_snap = None
    if live_row is not None:
        live_payload = live_row.get("metrics_payload") or {}
        live_fb = None
        if (
            live_payload.get("low_confidence_share") is None
            or live_payload.get("mean_confidence") is None
        ):
            live_fb = repo.batch_confidence_stats(live_row["model_version_id"], TRAINING_BATCH_PREFIX)
        live_snap = snapshot_from_row(
            live_row,
            status="live",
            low_conf_fallback=live_fb.get("low_conf_share") if live_fb else None,
            avg_conf_fallback=live_fb.get("avg_conf") if live_fb else None,
        )

    cand_snap = snapshot_from_row(cand_row, status=cand_row["status"])
    comp = compare_models(live_snap, cand_snap)
    return ModelCompareResponse(
        live=ModelSnapshotResponse(**asdict(comp.live)) if comp.live else None,
        candidate=ModelSnapshotResponse(**asdict(comp.candidate)),
        summary=comp.summary,
        metric_notes=comp.metric_notes,
    )


def _promote(model_version: str, eng: Engine) -> PromoteResponse:
    if default_job_manager.is_running():
        raise HTTPException(
            status_code=409,
            detail="A candidate training job is currently running; wait for it to finish before promoting.",
        )
    try:
        result = promote_candidate(model_version, engine=eng)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except InvalidPromotionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except PromotionConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return PromoteResponse(**asdict(result))


@app.post("/models/promote/{model_version}", response_model=PromoteResponse)
def models_promote(model_version: str, eng: Engine = Depends(get_db_engine)) -> PromoteResponse:
    """Promote a candidate model to live, retire the previous live model, and assign all customers."""
    return _promote(model_version, eng)


@app.post("/model/promote/{model_version}", response_model=PromoteResponse, include_in_schema=False)
def model_promote_alias(model_version: str, eng: Engine = Depends(get_db_engine)) -> PromoteResponse:
    return _promote(model_version, eng)


def _compute_model_health(
    model_version: Optional[str], repo: SegmentRepository
) -> ModelHealthResponse:
    model_row = repo.model_metadata(model_version)
    if not model_row:
        detail = (
            f"Model version {model_version!r} not found"
            if model_version is not None
            else "No trained model found; run `python -m src.train`"
        )
        raise HTTPException(status_code=404, detail=detail)

    mv = model_row["model_version_id"]
    payload = model_row.get("metrics_payload") or {}
    training_fallback = None
    if payload.get("low_confidence_share") is None or payload.get("mean_confidence") is None:
        training_fallback = repo.batch_confidence_stats(mv, TRAINING_BATCH_PREFIX)

    scoring_stats = repo.batch_confidence_stats(mv, SCORING_BATCH_PREFIX)
    return ModelHealthResponse(**asdict(build_model_health(model_row, scoring_stats, training_fallback)))


@app.get("/models/health", response_model=ModelHealthResponse)
def models_health(
    model_version: Optional[str] = Query(None, description="Model version to check; defaults to latest trained model"),
    repo: SegmentRepository = Depends(get_repository),
) -> ModelHealthResponse:
    """Confidence-based drift check comparing the latest scoring batch against training baseline."""
    return _compute_model_health(model_version, repo)


@app.get("/model/health", response_model=ModelHealthResponse, include_in_schema=False)
def model_health_alias(
    model_version: Optional[str] = Query(None),
    repo: SegmentRepository = Depends(get_repository),
) -> ModelHealthResponse:
    return _compute_model_health(model_version, repo)


@app.post("/customers/generate", response_model=GenerateResponse, status_code=201, tags=["demo"])
def customers_generate(req: GenerateRequest, eng: Engine = Depends(get_db_engine)) -> GenerateResponse:
    """Demo only: append synthetic customers (features + customer record) with no segment yet."""
    return GenerateResponse(**asdict(add_synthetic_customers(req.count, engine=eng)))


@app.get("/batches", response_model=List[BatchInfo])
def batches(
    limit: int = Query(20, ge=1, le=200), repo: SegmentRepository = Depends(get_repository)
) -> List[BatchInfo]:
    return [BatchInfo(**r) for r in repo.batches(limit)]


@app.post("/segments/score", response_model=ScoreResponse)
def segments_score(req: ScoreRequest, eng: Engine = Depends(get_db_engine)) -> ScoreResponse:
    """Score customers that have no prediction for this model version. Synchronous."""
    try:
        result = score_customers(req.model_version, engine=eng)
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except CandidateScoringError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return ScoreResponse(**asdict(result))


@app.post("/lookalike/segments", response_model=LookalikeResponse)
def lookalike_segments(req: LookalikeRequest, eng: Engine = Depends(get_db_engine)) -> LookalikeResponse:
    """Seed (hard + soft rules) and seed + lookalike counts. Read-only; nothing is stored."""
    try:
        result = run_lookalike(
            eng,
            get_schema(),
            req.query,
            threshold=req.similarity_threshold,
            batch_id=req.batch_id,
            segment_id=req.segment_id,
        )
    except UnsafeQueryError as exc:
        raise HTTPException(status_code=400, detail=f"Unsafe query rejected: {exc}")
    except RuleFormatError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return LookalikeResponse(
        seed_count=result.seed_count,
        lookalike_count=result.lookalike_count,
        seed_plus_lookalike_count=result.seed_plus_lookalike_count,
        similarity_threshold=result.threshold,
        hard_rules=result.hard_rules,
        soft_rules=result.soft_rules,
        message=result.message,
        elapsed_ms=result.elapsed_ms,
        seed_subject_ids=result.seed_ids if req.include_subject_ids else None,
        lookalike_subject_ids=result.lookalike_ids if req.include_subject_ids else None,
        lookalike_scores=result.lookalike_scores if req.include_subject_ids else None,
    )

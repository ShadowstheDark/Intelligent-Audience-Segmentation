"""Response and request models. These also drive the OpenAPI docs at /docs."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: str
    database: str


class SegmentSummary(BaseModel):
    segment_id: str
    segment_name: str
    customer_count: int
    share: float = Field(description="Fraction of the batch in this segment")
    avg_clv: Optional[float] = None
    avg_churn_probability: Optional[float] = None


class LatestSegments(BaseModel):
    model_version: str
    batch_id: str = Field(description="Newest batch under this model version")
    batch_ids: List[str] = Field(description="Training batch plus any scoring batches, newest first")
    batch_timestamp: Optional[datetime] = None
    total_customers: int
    segments: List[SegmentSummary]


class SegmentProfile(BaseModel):
    segment_id: Optional[str] = Field(None, description="None for the overall row")
    segment_name: str
    customer_count: int
    averages: Dict[str, Optional[float]] = Field(
        description="Average of each behaviour; consent_* are opt-in shares (0-1)"
    )


class MixRow(BaseModel):
    attribute: str = Field(examples=["device_preference"])
    segment_name: str
    value: str
    customer_count: int


class SegmentProfiles(BaseModel):
    model_version: str
    overall: SegmentProfile
    segments: List[SegmentProfile]
    mixes: List[MixRow]


class CustomerRow(BaseModel):
    subject_id: str
    segment_id: Optional[str] = None
    segment_name: Optional[str] = None
    cluster_id: Optional[int] = None
    confidence_score: Optional[float] = None
    customer_lifetime_value: Optional[float] = None
    total_spend: Optional[float] = None
    days_since_last_purchase: Optional[int] = None
    churn_probability: Optional[float] = None


class CustomerPage(BaseModel):
    model_version: str
    segment_id: Optional[str] = None
    total: int
    limit: int
    offset: int
    rows: List[CustomerRow]


class CustomerSegment(CustomerRow):
    batch_id: str
    model_version: Optional[str] = None
    prediction_timestamp: Optional[datetime] = None


class ModelVersion(BaseModel):
    model_version_id: str
    model_type: Optional[str] = None
    cluster_size: Optional[int] = None
    training_sample_size: Optional[int] = None
    feature_names: Optional[List[str]] = None
    metrics_payload: Optional[Dict[str, Any]] = None
    training_timestamp: Optional[datetime] = None
    training_data_hash: Optional[str] = None


class ModelSummary(BaseModel):
    model_version_id: str
    model_type: Optional[str] = None
    cluster_size: Optional[int] = None
    training_sample_size: Optional[int] = None
    training_timestamp: Optional[datetime] = None
    status: str = Field("live", description="'live', 'candidate', or 'retired'")
    can_score: bool = Field(description="True if the saved model file exists and status is not 'candidate'")
    metrics_payload: Optional[Dict[str, Any]] = None


class TrainJobStartResponse(BaseModel):
    job_id: str
    status: str = Field(description="'running', 'done', or 'failed'")
    started_at: datetime


class TrainJobStatusResponse(BaseModel):
    job_id: str
    status: str = Field(description="'running', 'done', or 'failed'")
    started_at: datetime
    finished_at: Optional[datetime] = None
    model_version: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class ModelSnapshotResponse(BaseModel):
    model_version: str
    status: str
    training_timestamp: Optional[datetime] = None
    training_sample_size: Optional[int] = None
    k: Optional[int] = None
    silhouette: Optional[float] = None
    davies_bouldin: Optional[float] = None
    mean_confidence: Optional[float] = None
    low_confidence_share: Optional[float] = None
    segment_sizes: Dict[str, int] = Field(default_factory=dict)


class ModelCompareResponse(BaseModel):
    live: Optional[ModelSnapshotResponse] = None
    candidate: ModelSnapshotResponse
    summary: str
    metric_notes: List[str] = Field(default_factory=list)


class PromoteResponse(BaseModel):
    model_version: str
    previous_live_version: Optional[str] = None
    status: str
    batch_id: str
    customers_assigned: int
    comparison_summary: str
    promoted_at: datetime


class ModelHealthResponse(BaseModel):
    model_version: str
    baseline_low_conf_share: Optional[float] = None
    current_low_conf_share: Optional[float] = None
    baseline_avg_conf: Optional[float] = None
    current_avg_conf: Optional[float] = None
    n_scored: int
    last_scored_at: Optional[datetime] = None
    status: str = Field(description="'healthy', 'warning', or 'unknown'")
    message: str


class GenerateRequest(BaseModel):
    count: int = Field(500, ge=1, le=10_000)


class GenerateResponse(BaseModel):
    customers_added: int
    first_subject_id: str
    last_subject_id: str
    total_customers: int


class BatchInfo(BaseModel):
    batch_id: str
    batch_timestamp: Optional[datetime] = None
    model_version: Optional[str] = None
    customer_count: int


class ScoreRequest(BaseModel):
    model_version: str = Field(examples=["kmeans_k6_20261126_125333"])


class ScoreResponse(BaseModel):
    model_version: str
    batch_id: Optional[str] = Field(None, description="None when there was nothing to score")
    customers_scored: int
    segment_counts: Dict[str, int]


class LookalikeRequest(BaseModel):
    query: str = Field(
        description=(
            "SELECT over customers c JOIN customer_features f, with each WHERE condition "
            "labelled -- hard or -- soft (unlabelled = hard)."
        ),
        examples=[
            "SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\n"
            "WHERE c.consent_marketing = true -- hard\n"
            "  AND f.total_spend > 10000 -- soft"
        ],
    )
    similarity_threshold: float = Field(0.75, ge=0.0, le=1.0)
    batch_id: Optional[str] = None
    segment_id: Optional[str] = None
    include_subject_ids: bool = False


class LookalikeResponse(BaseModel):
    seed_count: int
    lookalike_count: int
    seed_plus_lookalike_count: int
    similarity_threshold: float
    hard_rules: List[str]
    soft_rules: List[str]
    message: Optional[str] = None
    elapsed_ms: float
    seed_subject_ids: Optional[List[str]] = None
    lookalike_subject_ids: Optional[List[str]] = None
    lookalike_scores: Optional[List[float]] = None

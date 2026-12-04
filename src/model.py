"""Clustering, choice of k, confidence, and rule-based segment naming.

K-Means cluster ids are arbitrary and change between retrains, so names are never keyed on
cluster id. Each cluster is named from its profile: the cluster mean of every feature divided
by the population mean (1.0 = average, 2.0 = twice the average).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

SILHOUETTE_SAMPLE_SIZE = 10_000
SILHOUETTE_TIE_TOLERANCE = 0.005


@dataclass(frozen=True)
class NamingRule:
    name: str
    min_ratio: Tuple[Tuple[str, float], ...] = ()
    max_ratio: Tuple[Tuple[str, float], ...] = ()

    def matches(self, ratios: pd.Series) -> bool:
        return all(ratios[c] >= v for c, v in self.min_ratio) and all(
            ratios[c] <= v for c, v in self.max_ratio
        )


# Evaluated top to bottom; the first rule a cluster satisfies wins.
NAMING_RULES: Tuple[NamingRule, ...] = (
    NamingRule("At-risk / dormant", min_ratio=(("days_since_purchase", 2.0),)),
    NamingRule(
        "VIP / champions",
        min_ratio=(("total_spend", 2.5),),
        max_ratio=(("days_since_purchase", 0.5),),
    ),
    NamingRule(
        "High-value cooling",
        min_ratio=(("total_spend", 1.2), ("days_since_purchase", 1.2)),
    ),
    NamingRule(
        "Loyal regulars",
        min_ratio=(("total_spend", 1.1), ("brand_loyalty_score", 1.2)),
    ),
    NamingRule(
        "Deal hunters",
        min_ratio=(("price_sensitivity", 1.3), ("promotion_response_rate", 1.3)),
    ),
    NamingRule(
        "Engaged browsers",
        min_ratio=(("engagement_score", 1.1),),
        max_ratio=(("total_spend", 0.8),),
    ),
)

FALLBACK_NAME = "Mainstream"


def fit_kmeans(X: np.ndarray, k: int, random_state: int = 42, n_init: int = 10) -> KMeans:
    return KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(X)


def score_clustering(X: np.ndarray, labels: np.ndarray, random_state: int = 42) -> Dict[str, float]:
    sample = min(SILHOUETTE_SAMPLE_SIZE, len(X))
    return {
        "silhouette": float(silhouette_score(X, labels, sample_size=sample, random_state=random_state)),
        "davies_bouldin": float(davies_bouldin_score(X, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X, labels)),
    }


def select_k(
    X: np.ndarray, k_range: Iterable[int], random_state: int = 42, n_init: int = 10
) -> Tuple[int, pd.DataFrame]:
    """Pick k by highest silhouette; within SILHOUETTE_TIE_TOLERANCE, lower Davies-Bouldin wins.

    Uses only unsupervised metrics. Any known labels must stay out of this decision.
    """
    rows = []
    for k in k_range:
        km = fit_kmeans(X, k, random_state=random_state, n_init=n_init)
        rows.append({"k": k, "inertia": float(km.inertia_), **score_clustering(X, km.labels_, random_state)})
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        raise ValueError("k_range is empty")

    best_sil = metrics["silhouette"].max()
    contenders = metrics[metrics["silhouette"] >= best_sil - SILHOUETTE_TIE_TOLERANCE]
    best_k = int(contenders.sort_values("davies_bouldin").iloc[0]["k"])
    return best_k, metrics


def confidence_scores(model: KMeans, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (confidence, distance_to_own_centroid, runner_up_cluster).

    confidence = 1 - d_nearest / d_second_nearest: 0 means on the border between two clusters,
    values near 1 mean much closer to its own centroid than to any other.
    """
    dists = model.transform(X)
    order = np.argsort(dists, axis=1)
    rows = np.arange(len(X))
    d1 = dists[rows, order[:, 0]]
    d2 = dists[rows, order[:, 1]]
    conf = np.where(d2 > 0, 1.0 - d1 / d2, 1.0)
    return np.clip(conf, 0.0, 1.0), d1, order[:, 1]


def cluster_profile_ratios(df: pd.DataFrame, labels: np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """Rows = cluster_id, columns = feature; value = cluster mean / population mean."""
    data = df[list(columns)].astype(float)
    means = data.groupby(labels).mean()
    return means / data.mean()


def name_segments(profile_ratios: pd.DataFrame, rules: Sequence[NamingRule] = NAMING_RULES) -> Dict[int, str]:
    """Map each cluster_id to a business name. Duplicate names get a numeric suffix."""
    names: Dict[int, str] = {}
    used: Dict[str, int] = {}
    for cluster_id, ratios in profile_ratios.iterrows():
        name = next((r.name for r in rules if r.matches(ratios)), FALLBACK_NAME)
        used[name] = used.get(name, 0) + 1
        names[int(cluster_id)] = name if used[name] == 1 else f"{name} {used[name]}"
    return names


def segment_id_for(name: str) -> str:
    """Stable slug used as segment_id, e.g. 'VIP / champions' -> 'vip_champions'."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def rule_columns(rules: Sequence[NamingRule] = NAMING_RULES) -> List[str]:
    cols = {c for r in rules for c, _ in r.min_ratio + r.max_ratio}
    return sorted(cols)

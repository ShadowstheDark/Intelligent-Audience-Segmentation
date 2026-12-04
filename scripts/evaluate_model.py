"""Stress-test a saved segmentation model on larger, noisier synthetic data.

For each noise level, fresh customers are generated in memory (nothing is written to the
database) and scored two ways:
  frozen - the saved bundle as-is (its fill values, scaler, centroids, names)
  refit  - a new scaler + K-Means trained on that data with the same TrainConfig

    python -m scripts.evaluate_model --customers 100000 --noise 1 1.5 2 3
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from intelligence_audience_segmentation.synthetic_data import generate_synthetic_customers
from src import db
from src.features import build_matrix, clean
from src.health import LOW_CONFIDENCE_THRESHOLD
from src.model import (
    cluster_profile_ratios,
    confidence_scores,
    fit_kmeans,
    name_segments,
    rule_columns,
    score_clustering,
    select_k,
)
from src.train import TrainConfig

ROOT = Path(__file__).resolve().parent.parent
LOW_CONFIDENCE = LOW_CONFIDENCE_THRESHOLD


def latest_bundle_path() -> Path:
    latest = db.fetch_latest_model_version(db.get_engine())
    if not latest:
        raise SystemExit("No model in model_versions; run `python -m src.train` first")
    return ROOT / latest["model_path"]


def persona_purity(personas: pd.Series, segments: pd.Series) -> float:
    """Average over personas of the share that landed in that persona's most common segment."""
    table = pd.crosstab(personas, segments)
    return float((table.max(axis=1) / table.sum(axis=1)).mean())


def evaluate(bundle: dict, df_raw: pd.DataFrame, cfg: TrainConfig) -> dict:
    cleaned, _ = clean(df_raw, fill_values=bundle["fill_values"])
    X_raw = build_matrix(cleaned, bundle["feature_cols"])
    personas = cleaned["customer_segment"]

    X = bundle["scaler"].transform(X_raw)
    labels = bundle["model"].predict(X)
    names = pd.Series(labels).map(bundle["segment_names"])
    conf, dist, _ = confidence_scores(bundle["model"], X)
    shares = names.value_counts(normalize=True)
    frozen = {
        **score_clustering(X, labels),
        "ari_vs_persona": adjusted_rand_score(personas, labels),
        "persona_purity": persona_purity(personas, names),
        "mean_confidence": float(conf.mean()),
        "low_conf_share": float((conf < LOW_CONFIDENCE).mean()),
        "mean_dist": float(dist.mean()),
        "min_seg_share": float(shares.min()),
        "shares": shares.round(3).to_dict(),
    }

    X_refit = StandardScaler().fit_transform(X_raw)
    k, _ = select_k(X_refit, cfg.k_range, random_state=cfg.random_state, n_init=cfg.n_init)
    model = fit_kmeans(X_refit, k, random_state=cfg.random_state, n_init=cfg.n_init)
    ratios = cluster_profile_ratios(cleaned, model.labels_, sorted(set(cfg.feature_cols) | set(rule_columns())))
    refit_names = name_segments(ratios)
    rconf, _, _ = confidence_scores(model, X_refit)
    refit = {
        "k": k,
        **score_clustering(X_refit, model.labels_),
        "ari_vs_persona": adjusted_rand_score(personas, model.labels_),
        "mean_confidence": float(rconf.mean()),
        "agreement_with_frozen": float((pd.Series(model.labels_).map(refit_names) == names).mean()),
        "names": sorted(refit_names.values()),
    }
    return {"frozen": frozen, "refit": refit}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=None, help="Bundle path (default: latest in DB)")
    parser.add_argument("--customers", type=int, default=100_000)
    parser.add_argument("--noise", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    parser.add_argument("--missing-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026, help="Different from 42 so customers are unseen")
    args = parser.parse_args()

    path = args.model or latest_bundle_path()
    bundle = joblib.load(path)
    cfg = TrainConfig()
    print(f"Model: {path.name}  features={len(bundle['feature_cols'])}  "
          f"segments={sorted(bundle['segment_names'].values())}")
    print(f"Data: {args.customers:,} new customers per scenario, missing rate {args.missing_rate:.1%}\n")

    rows, details = [], {}
    for noise in args.noise:
        t = time.perf_counter()
        df = generate_synthetic_customers(args.customers, args.seed, args.missing_rate, noise_scale=noise)
        res = evaluate(bundle, df, cfg)
        f, r = res["frozen"], res["refit"]
        details[noise] = res
        rows.append({
            "noise": noise,
            "F_sil": f["silhouette"], "R_sil": r["silhouette"],
            "F_DB": f["davies_bouldin"], "R_DB": r["davies_bouldin"],
            "F_ARI": f["ari_vs_persona"], "R_ARI": r["ari_vs_persona"],
            "F_purity": f["persona_purity"],
            "F_conf": f["mean_confidence"], "F_lowconf": f["low_conf_share"],
            "F_dist": f["mean_dist"], "F_minseg": f["min_seg_share"],
            "R_k": r["k"], "agree": r["agreement_with_frozen"],
            "secs": time.perf_counter() - t,
        })

    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nF_ = frozen saved model, R_ = refit on this data. agree = share of customers both give the same name.")
    for noise, res in details.items():
        print(f"\nnoise {noise}: frozen segment shares {res['frozen']['shares']}")
        print(f"          refit names {res['refit']['names']}")


if __name__ == "__main__":
    main()

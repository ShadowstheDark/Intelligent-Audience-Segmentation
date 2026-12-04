"""Stress-test a saved segmentation model under behavioural and population drift.

Generates drifted customer populations in memory (nothing is written to PostgreSQL) and
compares:
  frozen - the saved production bundle as-is (saved fill values, scaler, centroids, names)
  refit  - a fresh scaler + select_k + K-Means + naming rules trained on the drifted data

Also evaluates whether the D16 confidence health check (`src/health.py`) flags each scenario.

    python -m scripts.evaluate_drift --customers 50000
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from intelligence_audience_segmentation.synthetic_data import (
    PERSONA_SPECS,
    PersonaSpec,
    generate_synthetic_customers,
)
from src import db
from src.features import build_matrix, clean
from src.health import (
    LOW_CONFIDENCE_THRESHOLD,
    TRAINING_BATCH_PREFIX,
    evaluate_model_health,
    fetch_latest_batch_confidence,
)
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


def _clip(v: float, lo: float, hi: float) -> float:
    return float(min(max(v, lo), hi))


# --- Drift scenario builders ---------------------------------------------------------------------------


def _specs_baseline() -> Tuple[PersonaSpec, ...]:
    return PERSONA_SPECS


def _specs_inflation(factor: float) -> Tuple[PersonaSpec, ...]:
    """Uniform price/spend inflation: everyone's basket size (and thus total_spend) scales up."""
    return tuple(
        replace(s, basket_size_mean=s.basket_size_mean * factor, basket_size_std=s.basket_size_std * factor)
        for s in PERSONA_SPECS
    )


def _specs_recession() -> Tuple[PersonaSpec, ...]:
    """Macro downturn: lower frequency, longer gaps, higher price sensitivity & cart abandonment, lower loyalty."""
    return tuple(
        replace(
            s,
            purchase_freq_mean=max(0.10, s.purchase_freq_mean * 0.65),
            days_since_purchase_mean=min(340.0, s.days_since_purchase_mean * 1.6),
            basket_size_mean=s.basket_size_mean * 0.80,
            price_sens_mean=_clip(s.price_sens_mean + 0.16, 0.05, 0.96),
            promo_resp_mean=_clip(s.promo_resp_mean + 0.14, 0.05, 0.96),
            cart_abandon_mean=_clip(s.cart_abandon_mean + 0.14, 0.05, 0.95),
            loyalty_mean=_clip(s.loyalty_mean - 12.0, 5.0, 98.0),
            premium_pref_mean=_clip(s.premium_pref_mean - 10.0, 5.0, 98.0),
        )
        for s in PERSONA_SPECS
    )


def _specs_vip_erosion() -> Tuple[PersonaSpec, ...]:
    """Targeted drift: only VIP Champions and Premium Customers lose engagement/spend; others unchanged."""
    out = []
    for s in PERSONA_SPECS:
        if s.name in {"VIP Customers", "Premium Customers"}:
            out.append(
                replace(
                    s,
                    basket_size_mean=s.basket_size_mean * 0.65,
                    purchase_freq_mean=s.purchase_freq_mean * 0.65,
                    days_since_purchase_mean=s.days_since_purchase_mean + 35.0,
                    price_sens_mean=_clip(s.price_sens_mean + 0.22, 0.05, 0.95),
                    loyalty_mean=_clip(s.loyalty_mean - 20.0, 10.0, 98.0),
                    premium_pref_mean=_clip(s.premium_pref_mean - 18.0, 10.0, 98.0),
                    cart_abandon_mean=_clip(s.cart_abandon_mean + 0.18, 0.05, 0.95),
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _specs_mix_shift() -> Tuple[PersonaSpec, ...]:
    """Prior/population shift only: persona behaviors unchanged, but Deal Hunters + Hibernating surge."""
    new_weights = {
        "VIP Customers": 0.04,
        "Premium Customers": 0.08,
        "Growth Potential": 0.10,
        "Deal Hunters": 0.42,
        "At-Risk High Value": 0.08,
        "Hibernating Customers": 0.28,
    }
    return tuple(replace(s, weight=new_weights[s.name]) for s in PERSONA_SPECS)


def _specs_combined_18m() -> Tuple[PersonaSpec, ...]:
    """Severe 18-month combined drift: +50% inflation + cooling engagement + price sensitivity + mix shift."""
    new_weights = {
        "VIP Customers": 0.05,
        "Premium Customers": 0.14,
        "Growth Potential": 0.16,
        "Deal Hunters": 0.32,
        "At-Risk High Value": 0.11,
        "Hibernating Customers": 0.22,
    }
    return tuple(
        replace(
            s,
            weight=new_weights[s.name],
            basket_size_mean=s.basket_size_mean * 1.50,
            purchase_freq_mean=max(0.10, s.purchase_freq_mean * 0.75),
            days_since_purchase_mean=min(340.0, s.days_since_purchase_mean * 1.45),
            price_sens_mean=_clip(s.price_sens_mean + 0.15, 0.05, 0.96),
            cart_abandon_mean=_clip(s.cart_abandon_mean + 0.12, 0.05, 0.95),
            loyalty_mean=_clip(s.loyalty_mean - 10.0, 5.0, 98.0),
        )
        for s in PERSONA_SPECS
    )


SCENARIOS: List[Tuple[str, str, Callable[[], Tuple[PersonaSpec, ...]]]] = [
    ("baseline", "Control (no drift; unseen customers, 5% missing)", _specs_baseline),
    ("inflation_mild", "Mild inflation (+35% basket size across all personas)", lambda: _specs_inflation(1.35)),
    ("inflation_severe", "Severe inflation (+75% basket size across all personas)", lambda: _specs_inflation(1.75)),
    ("recession", "Macro downturn (lower freq, longer recency, +price sens, +abandon)", _specs_recession),
    ("vip_erosion", "Targeted VIP & Premium erosion (top 2 personas decay; 4 unchanged)", _specs_vip_erosion),
    ("mix_shift", "Population mix shift (same behaviors; Deal Hunters 42%, Hibernating 28%)", _specs_mix_shift),
    ("combined_18m", "Severe combined 18-month drift (inflation + cooling + mix shift)", _specs_combined_18m),
]


def latest_live_bundle_and_baseline() -> Tuple[Path, str, float, float]:
    eng = db.get_engine()
    latest = db.fetch_latest_model_version(eng)
    if not latest:
        raise SystemExit("No live model in model_versions; run `python -m src.train` first")
    mv = latest["model_version_id"]
    with eng.connect() as conn:
        tb = fetch_latest_batch_confidence(conn, db.get_schema(), mv, TRAINING_BATCH_PREFIX)
    base_low = tb["low_conf_share"] if tb else 0.0569
    base_avg = tb["avg_conf"] if tb else 0.5287
    return ROOT / latest["model_path"], mv, float(base_low), float(base_avg)


def persona_purity(personas: pd.Series, segments: pd.Series) -> float:
    table = pd.crosstab(personas, segments)
    return float((table.max(axis=1) / table.sum(axis=1)).mean())


def evaluate_scenario(
    bundle: dict,
    df_raw: pd.DataFrame,
    cfg: TrainConfig,
    *,
    mv: str,
    base_low: float,
    base_avg: float,
) -> Dict[str, object]:
    cleaned, _ = clean(df_raw, fill_values=bundle["fill_values"])
    X_raw = build_matrix(cleaned, bundle["feature_cols"])
    personas = cleaned["customer_segment"]

    # Frozen production model
    X_frozen = bundle["scaler"].transform(X_raw)
    f_labels = bundle["model"].predict(X_frozen)
    f_names = pd.Series(f_labels).map(bundle["segment_names"])
    f_conf, f_dist, _ = confidence_scores(bundle["model"], X_frozen)
    f_shares = f_names.value_counts(normalize=True)
    f_low = float((f_conf < LOW_CONFIDENCE_THRESHOLD).mean())
    f_avg = float(f_conf.mean())

    health = evaluate_model_health(
        model_version=mv,
        baseline_low_conf_share=base_low,
        current_low_conf_share=f_low,
        baseline_avg_conf=base_avg,
        current_avg_conf=f_avg,
        n_scored=len(df_raw),
    )

    frozen = {
        **score_clustering(X_frozen, f_labels),
        "ari": float(adjusted_rand_score(personas, f_labels)),
        "purity": persona_purity(personas, f_names),
        "mean_conf": f_avg,
        "low_conf": f_low,
        "mean_dist": float(f_dist.mean()),
        "min_share": float(f_shares.min()),
        "shares": f_shares.round(3).to_dict(),
        "health_status": health.status,
        "health_message": health.message,
    }

    # Refit on drifted data
    X_refit = StandardScaler().fit_transform(X_raw)
    k, _ = select_k(X_refit, cfg.k_range, random_state=cfg.random_state, n_init=cfg.n_init)
    rmodel = fit_kmeans(X_refit, k, random_state=cfg.random_state, n_init=cfg.n_init)
    ratios = cluster_profile_ratios(cleaned, rmodel.labels_, sorted(set(cfg.feature_cols) | set(rule_columns())))
    r_map = name_segments(ratios)
    r_names = pd.Series(rmodel.labels_).map(r_map)
    r_conf, _, _ = confidence_scores(rmodel, X_refit)
    r_shares = r_names.value_counts(normalize=True)

    refit = {
        "k": int(k),
        **score_clustering(X_refit, rmodel.labels_),
        "ari": float(adjusted_rand_score(personas, rmodel.labels_)),
        "purity": persona_purity(personas, r_names),
        "mean_conf": float(r_conf.mean()),
        "low_conf": float((r_conf < LOW_CONFIDENCE_THRESHOLD).mean()),
        "agree_with_frozen": float((r_names == f_names).mean()),
        "names": sorted(r_map.values()),
        "shares": r_shares.round(3).to_dict(),
    }
    return {"frozen": frozen, "refit": refit}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=50_000)
    parser.add_argument("--missing-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    path, mv, base_low, base_avg = latest_live_bundle_and_baseline()
    bundle = joblib.load(path)
    cfg = TrainConfig()

    print(f"Model: {mv}  features={len(bundle['feature_cols'])}  "
          f"training_baseline=(low_conf={base_low:.4f}, avg_conf={base_avg:.4f})")
    print(f"Data: {args.customers:,} unseen customers per scenario, missing_rate={args.missing_rate:.1%}, seed={args.seed}\n")

    rows = []
    details: Dict[str, dict] = {}
    for key, desc, spec_fn in SCENARIOS:
        t0 = time.perf_counter()
        df = generate_synthetic_customers(
            n_customers=args.customers,
            random_seed=args.seed,
            missing_rate=args.missing_rate,
            specs=spec_fn(),
        )
        res = evaluate_scenario(bundle, df, cfg, mv=mv, base_low=base_low, base_avg=base_avg)
        elapsed = round(time.perf_counter() - t0, 2)
        f, r = res["frozen"], res["refit"]
        details[key] = {"description": desc, "elapsed_s": elapsed, **res}
        rows.append({
            "scenario": key,
            "F_sil": f["silhouette"], "R_sil": r["silhouette"],
            "F_DB": f["davies_bouldin"], "R_DB": r["davies_bouldin"],
            "F_ARI": f["ari"], "R_ARI": r["ari"],
            "F_pur": f["purity"], "R_pur": r["purity"],
            "F_conf": f["mean_conf"], "F_lowc": f["low_conf"],
            "F_dist": f["mean_dist"],
            "R_k": r["k"], "agree": r["agree_with_frozen"],
            "D16": f["health_status"],
            "secs": elapsed,
        })

    pd.set_option("display.width", 260)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    for key, d in details.items():
        print(f"\n[{key}] {d['description']}")
        print(f"  frozen shares: {d['frozen']['shares']}")
        print(f"  refit  shares: {d['refit']['shares']}  (k={d['refit']['k']}, names={d['refit']['names']})")
        print(f"  D16 health:    {d['frozen']['health_status']} -> {d['frozen']['health_message']}")

    if args.json_out:
        args.json_out.write_text(json.dumps({"model_version": mv, "baseline": {"low_conf": base_low, "avg_conf": base_avg}, "scenarios": details}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

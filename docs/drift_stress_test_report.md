# Behavioural & Population Drift Stress Test — Report

**Project:** Intelligent Audience Segmentation (IA-US-01)  
**Date conducted:** 3 December 2026  
**Live model under test:** `kmeans_k6_20261126_125333`  
**Feature set:** `reduced_14_v2` (14 clustering features; `age` removed)  
**Training baseline:** 25,000 synthetic customers (`seed = 42`, missing rate `1.5%`, `low_confidence_share = 5.69%`, `mean_confidence = 0.5287`)  
**Segments (6):** VIP / champions, High-value cooling, Loyal regulars, Engaged browsers, Deal hunters, At-risk / dormant  
**Companion report:** `docs/noise_stress_test_report.md` (26 Nov 2026 — variance/overlap stress test)

---

## 1. Executive summary

In the earlier noise stress test (`docs/noise_stress_test_report.md`), we widened each persona's spread while leaving persona averages fixed. That test showed retraining did not help against pure overlap noise, and flagged **behavioural drift (mean shifts)** as the next experiment to run.

Here we tested **six distinct drift scenarios** plus a control baseline (100,000 unseen customers per scenario, 5% missing values, generated in memory with zero database writes), comparing:
- **Frozen:** your saved production model (`kmeans_k6_20261126_125333`) exactly as deployed.
- **Refit:** a brand-new `StandardScaler` + `select_k (5..10)` + `KMeans` + `NAMING_RULES` trained on each drifted population.
- **D16 Health Check (`src/health.py`):** whether the confidence-based alarm (`low_conf > 2× baseline` or `avg_conf drop > 0.10`) catches the drift without needing ground-truth labels.

| Question | Answer |
|---|---|
| Does **mild inflation (+35% basket)** break the frozen model? | **No.** 12 of 14 features are non-dollar behavioural signals, so frozen stays at 98.4% agreement with refit (`ARI 0.961`). |
| When does **inflation** start shifting segments? | At **+75% basket**, VIP/High-value shares creep up (`7.4% → 8.9%`), distance jumps `1.65 → 2.22`, **D16 flags `warning`**, and a refit cleanly restores all 6 segments. |
| How does frozen handle a **macro downturn (recession)** or **targeted VIP erosion**? | Frozen ARI drops sharply (`0.94 → 0.635` in recession; `0.714` in VIP erosion) as high-tier customers slide downward. **D16 flags `warning` in both**, even when only 2 of 6 personas drift. |
| What happens under **population mix shift** (same behaviors, more Deal Hunters)? | **Frozen wins decisively.** Frozen gets `ARI 0.989` with all 6 names intact. Refit's `NAMING_RULES` **breaks** because population-average ratios shift, renaming 42% Deal Hunters to `"Engaged browsers 2"`. |
| Does **blind auto-retraining** work under severe combined drift? | **No.** Under 18-month combined drift, refit drops `k` to 5 and collapses 61% of customers into `"Mainstream"` / `"Mainstream 2"` (`R_ARI 0.863 < F_ARI 0.907`). |
| Did the **D16 health check** catch the right scenarios? | **Yes — 7/7.** Stayed `healthy` on baseline, mild inflation, and pure mix shift (where retraining isn't needed or hurts), and triggered `warning` on severe inflation, recession, VIP erosion, and 18-month combined drift. |

**Bottom line:** Unlike pure noise, **real behavioural drift genuinely degrades a frozen model — and D16 catches it.** At the same time, **retraining is not automatically safe**: under mix shift or combined drift, ratio-based `NAMING_RULES` and `select_k` can rename or merge segments in ways that hurt marketing. This directly validates the **train-candidate → review factual diffs → human promote** workflow (D18/D19).

---

## 2. How drift differs from the earlier noise test

| Dimension | Noise stress test (26 Nov) | Drift stress test (3 Dec) |
|---|---|---|
| What changed in `PERSONA_SPECS` | Multiplied `*_std` (1×–3×); means & weights fixed | Shifted `*_mean` values and/or persona `weight`s; `*_std` fixed (except proportional basket std under inflation) |
| Real-world analogy | Messier customer behavior, noisier tracking | Inflation, economic downturn, VIP churn wave, discount-heavy acquisition campaign |
| Internal consistency | Preserved (`total_spend = purchases × basket × noise`, `engagement_score`, etc.) | Preserved at generator source via `specs=` override on `generate_synthetic_customers()` |
| Database touched? | No (in-memory only) | No (in-memory only) |

---

## 3. Scenarios tested

All 7 scenarios generated **100,000 unseen customers** (`seed = 2026`, `missing_rate = 5.0%` vs. `1.5%` in training):

| Scenario | Type of drift | Exact generator changes |
|---|---|---|
| **`baseline`** | Control (no drift) | Unchanged `PERSONA_SPECS` |
| **`inflation_mild`** | Uniform covariate shift | All personas: `basket_size_mean` & `basket_size_std` × `1.35` (propagates to `total_spend` & CLV) |
| **`inflation_severe`** | Uniform covariate shift | All personas: `basket_size_mean` & `basket_size_std` × `1.75` |
| **`recession`** | Macro behavioural drift | All personas: `purchase_freq × 0.65`, `days_since_purchase × 1.60`, `basket_size × 0.80`, `price_sens +0.16`, `promo_resp +0.14`, `cart_abandon +0.14`, `loyalty -12`, `premium_pref -10` |
| **`vip_erosion`** | Targeted / asymmetric drift | Only **VIP Customers** & **Premium Customers**: `basket_size × 0.65`, `purchase_freq × 0.65`, `days_since_purchase +35`, `price_sens +0.22`, `loyalty -20`, `premium_pref -18`, `cart_abandon +0.18`; other 4 personas untouched |
| **`mix_shift`** | Prior / population shift | Persona behaviors 100% unchanged; weights shift to Deal Hunters `42%`, Hibernating `28%`, Growth `10%`, Premium `8%`, At-Risk `8%`, VIP `4%` |
| **`combined_18m`** | Multi-factor 18-month drift | `+50%` basket inflation + `purchase_freq × 0.75` + `days_since_purchase × 1.45` + `price_sens +0.15` + `cart_abandon +0.12` + `loyalty -10` + shifted weights (`Deal Hunters 32%`, `Hibernating 22%`, `VIP 5%`) |

---

## 4. Full results (100,000 customers per scenario)

### 4.1 Metrics comparison — Frozen (`F_`) vs. Refit (`R_`)

| Scenario | Silhouette (F / R) | Davies–Bouldin (F / R) | ARI vs. personas (F / R) | Purity (F / R) | Frozen avg conf | Frozen low-conf (<0.2) | Frozen mean dist | Refit k | Name agreement | D16 health |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`baseline`** | 0.385 / 0.384 | 1.059 / 1.062 | 0.940 / 0.942 | 0.975 / 0.976 | 0.516 | 6.3% | 1.651 | 6 | 99.8% | `healthy` |
| **`inflation_mild`** | 0.385 / 0.384 | 1.044 / 1.062 | 0.961 / 0.942 | 0.986 / 0.976 | 0.495 | 6.8% | 1.819 | 6 | 98.4% | `healthy` |
| **`inflation_severe`** | 0.376 / 0.384 | 1.054 / 1.062 | 0.938 / 0.942 | 0.978 / 0.976 | 0.435 | 13.2% | 2.218 | 6 | 96.2% | **`warning`** |
| **`recession`** | 0.336 / 0.363 | 1.204 / 1.084 | 0.635 / 0.719 | 0.852 / 0.976 | 0.375 | 24.4% | 2.146 | 5 | 84.3% | **`warning`** |
| **`vip_erosion`** | 0.370 / 0.391 | 1.230 / 1.005 | 0.714 / 0.720 | 0.940 / 0.977 | 0.475 | 12.7% | 1.733 | 5 | 90.2% | **`warning`** |
| **`mix_shift`** | 0.453 / 0.439 | 1.056 / 1.072 | 0.989 / 0.989 | 0.975 / 0.970 | 0.575 | 3.3% | 1.534 | 6 | 49.8% | `healthy` |
| **`combined_18m`** | 0.413 / 0.407 | 1.064 / 1.050 | 0.907 / 0.863 | 0.916 / 0.982 | 0.458 | 13.6% | 2.088 | 5 | 37.4% | **`warning`** |

*Training baseline for D16: `low_confidence_share = 5.69%` (warning limit `11.38%`), `mean_confidence = 0.5287` (max drop `0.10`, floor `0.4287`).*

### 4.2 Segment share shifts and naming stability

| Scenario | Frozen segment shares | Refit segment shares & names |
|---|---|---|
| **`baseline`** | Engaged browsers 21.6%, Loyal regulars 20.9%, Deal hunters 20.1%, At-risk 17.9%, High-value cooling 12.0%, VIP 7.4% | Identical 6 names (`k = 6`); shares within 0.1 pp |
| **`inflation_mild`** | Loyal 21.2%, Engaged 20.7%, Deal hunters 20.1%, At-risk 17.9%, High-value cooling 12.3%, VIP 8.0% | Identical 6 names (`k = 6`); baseline shares restored |
| **`inflation_severe`** | Loyal 20.1%, Deal hunters 20.0%, Engaged 20.0%, At-risk 17.9%, High-value cooling 13.1%, **VIP 8.9%** | Identical 6 names (`k = 6`); **VIP restored to 7.5%** |
| **`recession`** | **Engaged browsers 32.6%**, Deal hunters 24.7%, At-risk 18.7%, High-value cooling 10.8%, **Loyal 10.8%**, **VIP 2.5%** | `k = 5` (drops `Loyal regulars`): Engaged browsers 40.3%, Deal hunters 20.7%, At-risk 17.9%, High-value cooling 12.1%, VIP 9.0% |
| **`vip_erosion`** | **Engaged browsers 38.7%**, Deal hunters 20.5%, At-risk 17.9%, High-value cooling 12.2%, **Loyal 9.4%**, **VIP 1.4%** | `k = 5` (drops `Loyal regulars`): Engaged browsers 41.9%, Deal hunters 20.2%, At-risk 17.9%, High-value cooling 12.1%, VIP 7.9% |
| **`mix_shift`** | **Deal hunters 41.8%, At-risk 28.0%, Engaged 10.6%, High-value cooling 8.1%, Loyal 7.7%, VIP 3.7%** *(all 6 exact names!)* | `k = 6`, **broken names:** **`Engaged browsers 2` (41.8%)**, At-risk 28.0%, Engaged browsers 10.7%, **`Loyal regulars 2` (8.1%)**, Loyal regulars 7.6%, VIP 3.7% |
| **`combined_18m`** | Deal hunters 32.7%, At-risk 21.9%, Engaged 18.3%, High-value cooling 13.1%, Loyal 9.7%, VIP 4.4% | `k = 5`, **broken names:** **`Mainstream 2` (32.4%)**, **`Mainstream` (29.0%)**, At-risk 21.8%, High-value cooling 11.2%, VIP 5.6% |

---

## 5. Deep-dive interpretation (what each scenario teaches)

### 5.1 Uniform inflation (`inflation_mild` vs. `inflation_severe`) — retraining wins cleanly
- **Why mild inflation (+35%) barely moved the needle:** Only 2 of the 14 clustering features (`basket_size_avg` and `total_spend`) are denominated in dollars. The other 12 features (purchase frequency, recency, brand loyalty, price sensitivity, cart abandonment, etc.) did not shift, anchoring 98.4% of customers in their original segments.
- **When severe inflation (+75%) bites:** Dollar-scaled features push higher-spending `Premium` and `At-Risk` customers toward the `VIP` and `High-value cooling` centroids (`VIP` swells `7.4% → 8.9%`, `mean_dist` rises `1.65 → 2.22`, `low_conf` more than doubles to `13.2%`).
- **Verdict:** **Retraining is clearly helpful here.** A fresh `StandardScaler` re-centers dollar features to the new price level, restoring exact `k = 6` names and shares (`R_ARI = 0.942`, `VIP = 7.5%`).

### 5.2 Macro recession & targeted VIP erosion — frozen vs. refit is a *business definition* choice
- In **`recession`**, frozen ARI drops to `0.635` and `VIP / champions` shrinks from `7.4%` to `2.5%` (while `Engaged browsers` and `Deal hunters` absorb downgraded shoppers). D16 fires a strong **`warning`** on **both** rules (`low_conf = 24.4%`, `avg_conf = 0.375`, `-0.15` drop).
- In **`vip_erosion`**, even though **4 of 6 personas (70% of customers) never moved**, decaying VIP/Premium customers drifted into border regions between VIP, Loyal, and Engaged (`VIP` fell `7.4% → 1.4%`), and **D16 still caught it** (`low_conf = 12.7% > 11.4%`).
- In both cases, refit merges two middle personas (`k = 6 → 5`, dropping `Loyal regulars`) and recovers higher purity (`0.976–0.977`).
- **Crucial business nuance:**
  - If marketing defines "VIP" by an **absolute standard** (spends above $X, buys frequently), the **frozen** model is honestly reporting *"you lost two-thirds of your VIPs during the downturn."*
  - If marketing defines "VIP" as **the relative top tier of today's customer base**, then **retraining** recalibrates to the new normal — at the cost of collapsing from 6 segments to 5.

### 5.3 Population mix shift (`mix_shift`) — frozen beats refit dramatically!
- When persona behaviors stay identical and only **proportions** change (e.g., a discount acquisition campaign brings in far more Deal Hunters), the frozen model's centroids remain in the exact right spots: **`F_ARI = 0.989`**, **`low_conf = 3.3%`** (even lower than baseline, because Deal Hunters and Hibernating are tight, well-separated clusters), and **all 6 segment names stay exact**.
- By contrast, the **refit model broke `NAMING_RULES`** and dropped name agreement to **49.8%**:
  - `src/model.py::cluster_profile_ratios()` names each cluster using ratios against the **population mean** (e.g., `price_sensitivity >= 1.35× overall`).
  - When Deal Hunters grew from 20% to 42% of the population, the *overall population mean* of `price_sensitivity` and `promotion_response_rate` rose sharply.
  - That pulled the Deal Hunters cluster's ratio below `1.35×`, so the 42% Deal Hunters cluster failed its own rule and was mislabeled **`"Engaged browsers 2"`**!
- **Lesson:** Do **not** retrain on pure population mix shift — and if you ever retrain after a big acquisition shift, `NAMING_RULES` needs either **rank-based / absolute checks** or human review before promotion.

### 5.4 Severe 18-month combined drift (`combined_18m`) — why auto-promotion is dangerous
- D16 correctly flags **`warning`** (`low_conf = 13.6%`), prompting you to train a candidate.
- However, the refit model chose `k = 5`, produced **lower ARI** (`0.863` vs. frozen `0.907`), and misnamed **61.4% of the customer base** as **`"Mainstream"`** (`29.0%`) and **`"Mainstream 2"`** (`32.4%`) — wiping out `Deal hunters`, `Loyal regulars`, and `Engaged browsers`!
- Notice also that **silhouette barely moved** (`F_sil 0.413` vs `R_sil 0.407`, both *higher* than baseline `0.385` because the mix shifted toward tighter clusters). Once again, **silhouette alone would never have warned you**, while **confidence (D16) + segment-name/size inspection (D19)** caught both the drift and the broken refit.

---

## 6. Scorecard for our production safeguards (D16, D18, D19)

| Safeguard we built | How it performed under drift |
|---|---|
| **D16 (`GET /models/health`)** | **Strong.** 0 false alarms (`baseline`, `inflation_mild`, `mix_shift` all `healthy`), 4/4 true alarms (`inflation_severe`, `recession`, `vip_erosion`, `combined_18m` all `warning`). Even caught targeted 2-persona erosion. |
| **D18 (Candidate never auto-replaces live)** | **Essential.** Saved us from auto-deploying broken `Mainstream` / `Engaged browsers 2` refits under `mix_shift` and `combined_18m`. |
| **D19 (Factual metric diffs, no "Recommended" badge)** | **Validated.** In `mix_shift` and `combined_18m`, internal scores looked fine or mixed while segment names/counts broke completely. Surfacing segment sizes and name changes (`Segment names changed: added Mainstream...`) in `/models/compare` gives the reviewer the exact signal needed. |

---

## 7. Weaknesses uncovered & concrete improvements to consider

1. **Population-relative `NAMING_RULES` break under mix shift (`src/model.py`).** Because `cluster_profile_ratios` divides by the whole-population mean, growing one segment shrinks its own ratio. Switching to **unweighted mean-of-cluster-means** (averaging the `k` centroids equally so a 42% cluster doesn't dominate the denominator) or adding absolute guardrails would make naming robust to mix shift.
2. **Per-segment confidence monitoring.** D16 caught `vip_erosion` globally (`12.7%` vs `11.4%` limit), but only just — if a smaller single segment (say only VIP at 7% of users) drifted, global `low_conf` might stay below 11.4%. Adding per-segment `low_conf_share` to `/models/health` (or a drift breakdown) would catch single-segment erosion much earlier.
3. **Feature-level drift (PSI / mean shift) alongside confidence.** Confidence tells you *that* customers no longer fit centroids cleanly, not *which* feature moved (e.g., inflation on `basket_size_avg` vs. engagement drop on `days_since_purchase`). Pairing D16 with per-feature PSI/z-score shifts makes root-cause diagnosis immediate.

---

## 8. Limitations of this test

1. **Single random seed (`2026`) per scenario** — differences around ±0.01 are within sampling variation; multi-seed runs would tighten error bars.
2. **Synthetic personas** — real customer drift can involve new channels, new product categories, sudden outlier spikes, or broken ETL pipelines (all zeros / stale timestamps), which were not simulated here.
3. **ARI uses the synthetic persona key** — useful for offline grading, unavailable in production.

---

## 9. Code artifacts & how to reproduce

| Artifact | Purpose |
|---|---|
| `intelligence_audience_segmentation/synthetic_data.py` | Added optional `specs=` override on `generate_synthetic_customers()` (default `None` uses `PERSONA_SPECS`; zero change to default output) |
| `scripts/evaluate_drift.py` | Reusable 7-scenario drift harness comparing frozen vs. refit and checking D16 health status (in-memory only, zero DB writes) |

### Reproduce

```powershell
cd "Intelligent Audience Segmentation"
.\.venv\Scripts\python.exe -m scripts.evaluate_drift --customers 100000
```

Optional flags: `--customers 50000`, `--missing-rate 0.05`, `--seed 2026`, `--json-out drift_results.json`.

---

*End of report.*

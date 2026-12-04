# Noise & Scale Stress Test — Report

**Project:** Intelligent Audience Segmentation (IA-US-01)  
**Date conducted:** 26 November 2026  
**Model under test:** `kmeans_k6_20261126_125333`  
**Feature set:** `reduced_14_v2` (14 clustering features; `age` removed)  
**Training corpus:** 25,000 synthetic customers in `app_data.customer_features` (generator seed `42`, missing rate 1.5%)  
**Segments (6):** VIP / champions, High-value cooling, Loyal regulars, Engaged browsers, Deal hunters, At-risk / dormant  

---

## 1. Executive summary

We stress-tested the **saved** segmentation model (frozen joblib bundle: fill values, scaler, K-Means centroids, segment names) against **new**, **larger**, **noisier** synthetic data **without** writing anything to PostgreSQL.

| Question | Answer |
|---|---|
| Does the model generalise to 4×–10× more customers? | **Yes.** At baseline noise (1×), frozen and refit metrics are effectively identical; 250k vs 100k customers changed nothing material. |
| Does performance collapse under more overlap between personas? | **Metrics fall**, but that reflects **harder-to-separate data**, not a stale model. |
| Would **retraining** on noisy data fix it? | **Mostly no.** Refit gains at most ~0.03 silhouette; at 3× noise the refit has **worse** match to true personas (ARI) than the frozen model. |
| Should we retrain the current bundle for this scenario? | **No** — keep the existing model; monitor **confidence** and **distance to centroid** instead. |

**Recommendation (unchanged):** Do not retrain solely because of overlap-style noise or scale. Consider follow-up tests for **mean shift** (real behavioural drift), which this experiment did **not** cover.

---

## 2. Why this test was run

After you removed `age`, bumped the feature set version, and retrained, we needed evidence on whether the **existing** bundle still behaves well when:

1. **Volume** grows (many more customers than the 25k training set).
2. **Data quality** worsens (more missing values).
3. **Personas overlap** more (customers look less like a single “type”).

The goal was to decide: **retrain**, **change the algorithm**, or **ship as-is**.

---

## 3. What “noise” means in this project

**Noise** does **not** mean adding random jitter to every column after generation.

It means **widening each hidden persona’s bell curves** while **keeping persona means fixed**:

- Each of six personas (`VIP`, `Deal hunter`, …) has many `*_mean` and `*_std` fields in `PERSONA_SPECS`.
- For noise multiplier `noise_scale`, every field whose name ends in `_std` is multiplied by that scale (`_widen()` in `synthetic_data.py`).
- Customers are still drawn with `rng.normal(mean, std)` and clipped to valid ranges.

**Example:** VIP price sensitivity might be `0.18 ± 0.08` at 1× and `0.18 ± 0.24` at 3×. More VIPs land in territory that overlaps deal hunters, so **any** clustering method struggles—not just this model.

**Why at the source (not post-hoc jitter)?**

- Preserves valid ranges and internal consistency (`total_spend` still follows purchases × basket size, etc.).
- Keeps `customer_segment` as a fair **answer key** for evaluation (ARI, persona purity).

**What was *not* scaled:** some independent random draws (e.g. referral Poisson, small spend multipliers), so overlap grows slightly less than the naive multiplier suggests.

---

## 4. Experimental design

### 4.1 Data generation (per scenario)

| Parameter | Training DB | Stress test |
|---|---|---|
| Customer count | 25,000 | **100,000** (main); **250,000** (scale check) |
| Random seed | 42 | **2026** (all customers unseen by training) |
| Missing rate | 1.5% | **5.0%** |
| `noise_scale` | 1.0 (implicit) | **1.0, 1.5, 2.0, 3.0** |

Data was generated **in memory** only. The live `customer_features` table was **not** modified (avoids breaking hashes, lookalike `customers` join, and your trained batch).

### 4.2 Two scoring modes (per scenario)

| Mode | What it simulates |
|---|---|
| **Frozen** | Production: load bundle → `clean()` with **saved** fill values → **saved** scaler → **predict** with saved K-Means → map to **saved** segment names. |
| **Refit** | Retrain: `clean()` → **new** `StandardScaler` on this data → `select_k` (5–10) → new K-Means → **new** names from `NAMING_RULES`. |

Implementation: `scripts/evaluate_model.py`.

### 4.3 Metrics reported

| Metric | Role |
|---|---|
| **Silhouette** (F / R) | Cluster separation quality (higher better). |
| **Davies–Bouldin** (F / R) | Within-cluster scatter vs between-centre distance (lower better). |
| **ARI vs persona** (F / R) | Agreement with generator’s hidden `customer_segment` label (needs answer key). |
| **Persona purity** (F) | Per persona: share in its modal segment, averaged. |
| **Mean confidence** (F) | From distance ratio to 1st vs 2nd nearest centroid. |
| **Low-confidence share** (F) | Share with confidence &lt; 0.2 (`LOW_CONFIDENCE` in script). |
| **Mean distance to centroid** (F) | Average assignment distance. |
| **Min segment share** (F) | Smallest segment as fraction of population (collapse check). |
| **Agreement with frozen** (R) | Share of customers receiving the **same segment name** as frozen. |
| **Refit k** (R) | Chosen k after `select_k` on noisy data. |

Prefix **F_** = frozen, **R_** = refit.

---

## 5. Results

### 5.1 Primary table — 100,000 customers, missing rate 5%

| Noise | Silhouette (frozen / refit) | ARI vs personas (frozen / refit) | Mean confidence (frozen) | Low-conf customers (frozen) | Same name as refit |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **1×** | 0.385 / 0.384 | 0.940 / 0.942 | 0.52 | 6% | 99.8% |
| **1.5×** | 0.277 / 0.281 | 0.861 / 0.829 | 0.40 | 16% | 97.6% |
| **2×** | 0.208 / 0.220 | 0.748 / 0.687 | 0.32 | 29% | 92.2% |
| **3×** | 0.134 / 0.161 | 0.538 / 0.483 | 0.22 | 51% | 71.4% |

### 5.2 Scale check — 250,000 customers

Same procedure at **1×** and **2×** only. Metrics matched the 100k run **to the third decimal** (e.g. silhouette ~0.386 at 1×, ~0.210 at 2×).

**Conclusion:** Observed effects are driven by **noise and overlap**, not dataset size in this range.

### 5.3 Additional frozen-path signals (100k, qualitative from run)

| Noise | Davies–Bouldin (frozen, approx.) | Mean dist to centroid (frozen, approx.) |
|:---:|:---:|:---:|
| 1× | ~1.06 | ~1.65 |
| 1.5× | rises | ~2.19 |
| 2× | rises | ~2.70 |
| 3× | ~2.08 | ~3.58 |

**Segment size stability:** VIP share stayed ~7–8%; at-risk / dormant ~18% across noise levels—no single-segment collapse.

**Naming at 3× refit:** One cluster failed “High-value cooling” thresholds and fell back to **“Mainstream”**—rules were tuned on cleaner training data.

---

## 6. Interpretation

### 6.1 Generalisation at scale and baseline noise

At **1×** noise with a **new seed** and **5%** missing:

- Frozen silhouette ≈ refit silhouette.
- **99.8%** agreement on segment **names** with a full refit.
- ARI ≈ 0.94 vs hidden personas.

The bundle is **not** memorising the 25k training rows; it transfers structure to fresh data.

### 6.2 Noise degrades everyone; frozen often beats refit on truth

As `noise_scale` increases:

- Silhouette falls (0.385 → 0.134 frozen).
- ARI falls because overlapping personas are **genuinely** ambiguous—no algorithm recovers the generator label perfectly.
- Refit can **win slightly on silhouette** (e.g. 0.161 vs 0.134 at 3×) by finding **compact** but **less truthful** partitions—K-Means optimises within-cluster variance, not persona labels.
- Refit **loses on ARI** at high noise (0.483 vs 0.538 at 3×) because re-scaling on noisy data **shrinks** between-persona gaps in feature space and changes feature weights vs the frozen scaler learned on clean data.

**Practical lesson:** In production you usually **won’t** have persona labels. Silhouette alone could suggest “retrain helped” while segments became **less** aligned with real behaviour. Prefer **confidence**, **low-confidence rate**, and **distance to centroid** as drift alarms—they rose monotonically (6% → 51% low-confidence) without needing an answer key.

### 6.3 Missing data path

5% missing exercised **frozen medians/modes** from the bundle (train/serve consistency from D7 in `decision_log.md`). No separate failure mode was observed at 1×; combined with higher noise, fill + clip still behaved predictably.

---

## 7. Limitations of this test

1. **Single seed per scenario** — differences of ~0.01 may be run-to-run noise; multi-seed runs would give confidence intervals.
2. **Overlap-only noise** — persona **means** did not drift (no simulation of “everyone spends less this year”).
3. **No outlier injection** — real CRM feeds often have bad rows and extremes.
4. **Synthetic answer key** — ARI and persona purity are for **offline** evaluation only.
5. **In-memory only** — did not measure API latency or DB write paths under load.
6. **Refit uses same algorithm family** — did not test switching to GMM, hierarchical, etc.

**Recommended next experiment:** Shift persona **means** (behavioural drift) and measure when frozen ARI/confidence crosses an operational threshold—that is the scenario where retraining is expected to win.

---

## 8. Code artifacts

| Artifact | Purpose |
|---|---|
| `intelligence_audience_segmentation/synthetic_data.py` | `noise_scale` on `generate_synthetic_customers()`; `_widen()`; CLI `--noise-scale` (default `1.0` reproduces original DB statistics). |
| `scripts/evaluate_model.py` | Full stress harness: frozen vs refit, metric table, segment share dump. |

### Reproduce

```powershell
cd "Intelligent Audience Segmentation"
.\.venv\Scripts\python.exe -m scripts.evaluate_model --customers 100000 --noise 1 1.5 2 3
.\.venv\Scripts\python.exe -m scripts.evaluate_model --customers 250000 --noise 1 2
```

Optional: `--model path\to\bundle.joblib`, `--missing-rate 0.05`, `--seed 2026`.

---

## 9. Decisions and follow-ups (from original review)

| Item | Suggestion | Status |
|---|---|---|
| Retrain for noise/scale | **Do not** — data separability is the bottleneck | Accepted |
| Monitor low-confidence share | Add to batch `metrics_payload` / ops dashboards | Open |
| Soften `NAMING_RULES` thresholds | Reduce “Mainstream” fallback on noisy refits | Open |
| Mean-shift drift test | New experiment, not overlap-only | Open |

---

## 10. Glossary

- **Frozen model:** Saved `models/kmeans_k6_20261126_125333.joblib` used without refitting.
- **Refit:** Fresh scaler + K-Means + naming on each stress scenario.
- **Persona:** Generator’s hidden label in `customer_segment` (six types); not shown to K-Means at train time.
- **Noise scale:** Multiplier on persona `*_std` fields; 1× = training-like spread.

---

## 11. References

- Session walkthrough: chat transcript 26 Nov 2026 (noise test request and technical explanation).
- Training bundle: `models/kmeans_k6_20261126_125333.joblib`, metadata in `app_data.model_versions`.
- Feature list: `src/features.py` (`FEATURE_COLS`, `FEATURE_SET_VERSION = "reduced_14_v2"`).

---

*End of report.*
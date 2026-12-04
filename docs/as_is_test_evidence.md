# As-Is Test Matrix – evidence (26 Nov 2026)

Rows from the "As-Is Test Matrix" tab of `Aaryaman_Final_Project_Plan12102026.xlsx` that this build can now answer.
Copy the Result and Observed columns into the workbook. Environment: local PostgreSQL, 25,000 synthetic customers.

| Ref | Requirement | Observed result | Result | Evidence |
|---|---|---|---|---|
| TC2.1 | 5–10 segments, min size 5,000 | k chosen automatically from 5–10 → 6. Sizes 5281 / 5268 / 5054 / 4509 / 3062 / 1826. Min-size 5,000 is not reachable with 25k customers and ≥5 segments unless all are exactly equal; needs the 5,000 figure re-scoped to a share (e.g. ≥5%), which every segment meets (smallest 7.3%) | Partial | `src/model.py::select_k`; `model_versions.metrics_payload` for `kmeans_k6_20261126_075158` |
| TC2.2 | Clear defining characteristics | Each segment named by explicit thresholds on cluster-mean / population-mean ratios | Pass | D8; `NAMING_RULES`; `test_name_segments_ignores_cluster_id_order` |
| TC2.3 | Stable across data subsets | Trained on two disjoint random halves: both chose k=6, same six names, 99.92% of all 25k customers got the same segment name from both models | Pass | Experiment 26 Nov (decision log D8/D9 context); `segment_stability` column per batch |
| TC2.4 | New customers classified | Saved bundle (scaler, model, fill values, names) reloads and reproduces assignments | Pass | `test_saved_bundle_reloads_and_reproduces_predictions` |
| TC2.5 | Segment insights report | Not built | Not tested | – |
| AC2.1 | ≥ 5 segments | 6 | Pass | as TC2.1 |
| AC2.2 | Interpretable characteristics | as TC2.2 | Pass | D8 |
| AC2.3 | ≤ 10 min for up to 5M customers | 25k: full job (load, k search 5–10, fit, write 25k rows) ≈ 20 s. Not tested at 5M; k search with silhouette is the bottleneck | Partial | `python -m src.train` log |
| AC1.3 | Similarity threshold configurable 50–95% | `similarity_threshold` 0–1 on `POST /lookalike/segments` | Pass | `test_api_validates_threshold_range` |
| AC1.2 | Lookalike within 5 minutes | ~100 ms p95 for 25k customers | Pass | `scripts/measure_latency.py` |
| AC1.4 | Statistically similar to seed | Lookalikes sit between seed and population on spend, sessions, recency (D14). No formal test chosen yet | Partial | D14 |
| NFR3 | API < 200 ms | p95: `/segments/latest` 16 ms, `/customers/{id}/segment` 6 ms, `/lookalike/segments` 106 ms, `/batches` 145 ms | Pass | D12 |

"""Measure API latency against the real database (NFR3 target: p95 < 200 ms).

    python -m scripts.measure_latency --n 100
"""
from __future__ import annotations

import argparse
import statistics
import time

from fastapi.testclient import TestClient

from api.main import app

TARGET_MS = 200.0


def measure(client: TestClient, method: str, path: str, n: int, **kwargs) -> dict:
    client.request(method, path, **kwargs)
    timings = []
    for _ in range(n):
        start = time.perf_counter()
        resp = client.request(method, path, **kwargs)
        timings.append((time.perf_counter() - start) * 1000)
        resp.raise_for_status()
    timings.sort()
    return {
        "p50": statistics.median(timings),
        "p95": timings[max(0, int(round(0.95 * n)) - 1)],
        "max": timings[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100)
    args = parser.parse_args()

    client = TestClient(app)
    first_subject = client.get("/segments/latest/customers", params={"limit": 1}).json()["rows"][0]["subject_id"]
    lookalike = {
        "query": (
            "SELECT c.subject_id FROM customers c JOIN customer_features f USING (subject_id)\n"
            "WHERE c.consent_marketing = true -- hard\n"
            "  AND f.total_spend > 15000 -- soft"
        )
    }
    cases = [
        ("GET", "/health", {}),
        ("GET", "/segments/latest", {}),
        ("GET", "/segments/latest/customers", {"params": {"segment_id": "vip_champions", "limit": 100}}),
        ("GET", f"/customers/{first_subject}/segment", {}),
        ("GET", "/models/latest", {}),
        ("GET", "/batches", {}),
    ]
    if any(r.path == "/lookalike/segments" for r in app.routes):
        cases.append(("POST", "/lookalike/segments", {"json": lookalike}))

    print(f"{'endpoint':55s} {'p50':>8s} {'p95':>8s} {'max':>8s}  target")
    for method, path, kwargs in cases:
        n = max(10, args.n // 10) if method == "POST" else args.n
        r = measure(client, method, path, n, **kwargs)
        ok = "OK" if r["p95"] < TARGET_MS else "MISS"
        print(f"{method + ' ' + path:55s} {r['p50']:8.1f} {r['p95']:8.1f} {r['max']:8.1f}  {ok}")


if __name__ == "__main__":
    main()

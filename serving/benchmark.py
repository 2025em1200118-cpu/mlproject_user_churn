"""Empirical latency / throughput profiling.

Usage
  # 1) Against a live server (realistic: includes HTTP + JSON + network stack)
  uvicorn serving.app:app --port 8000 &
  python -m serving.benchmark --url http://127.0.0.1:8000 --n 1000

  # 2) In-process (no server needed; excludes the network hop)
  python -m serving.benchmark --n 1000

Measures
  * /predict single-record latency p50 / p95 / p99 / mean / max over N requests
  * /predict/batch latency for payloads of 10 / 100 / 1000 records
  * Offline batch-scoring throughput (records / second) at 1k / 10k / 100k rows
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config  # noqa: E402

os.environ.setdefault("PREDICTION_LOG", "off")  # don't pollute the drift log


def _records() -> list[dict]:
    df = pd.read_csv(config.PROCESSED_DIR / "unseen_customers.csv")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict("records")


def _client(url: str | None):
    if url:
        import httpx
        return httpx.Client(base_url=url, timeout=10.0), "live HTTP server (" + url + ")"
    from fastapi.testclient import TestClient

    from serving.app import app
    client = TestClient(app)
    client.__enter__()  # run lifespan (loads model)
    return client, "in-process TestClient"


def pct(a) -> dict:
    a = np.asarray(a)
    return {"p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "mean": round(float(a.mean()), 3),
            "max": round(float(a.max()), 3)}


def bench_single(client, records, n: int, warmup: int = 50) -> tuple[dict, list]:
    for i in range(warmup):
        client.post("/predict", json=records[i % len(records)])
    lat, errors = [], 0
    t0 = time.perf_counter()
    for i in range(n):
        s = time.perf_counter()
        r = client.post("/predict", json=records[i % len(records)])
        lat.append((time.perf_counter() - s) * 1000)
        errors += r.status_code != 200
    wall = time.perf_counter() - t0
    return {**pct(lat), "n": n, "errors": errors,
            "throughput_req_per_sec_sequential": round(n / wall, 1)}, lat


def bench_batch_endpoint(client, records, sizes=(10, 100, 1000), reps: int = 30) -> dict:
    out = {}
    for size in sizes:
        payload = {"records": [records[i % len(records)] for i in range(size)]}
        client.post("/predict/batch", json=payload)  # warmup
        lat = []
        for _ in range(reps):
            s = time.perf_counter()
            client.post("/predict/batch", json=payload)
            lat.append((time.perf_counter() - s) * 1000)
        res = pct(lat)
        res["records_per_sec"] = round(size / (res["p50"] / 1000), 1)
        out[str(size)] = res
    return out


def bench_offline(sizes=(1_000, 10_000, 100_000)) -> dict:
    from serving.predict_batch import run
    base = pd.read_csv(config.PROCESSED_DIR / "unseen_customers.csv")
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for size in sizes:
            df = base.sample(size, replace=True, random_state=0)
            df[config.ID_COL] = [f"C{i:07d}" for i in range(size)]
            src, dst = Path(tmp) / f"in_{size}.csv", Path(tmp) / f"out_{size}.csv"
            df.to_csv(src, index=False)
            s = run(src, dst)
            out[str(size)] = {k: s[k] for k in ["total_seconds", "scoring_seconds",
                                                "throughput_rows_per_sec_end_to_end",
                                                "throughput_rows_per_sec_scoring"]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default=None, help="Base URL of a running server")
    p.add_argument("--n", type=int, default=1000, help="Number of single requests")
    p.add_argument("--skip-offline", action="store_true")
    args = p.parse_args()

    records = _records()
    client, mode = _client(args.url)
    single, lat = bench_single(client, records, args.n)
    batch = bench_batch_endpoint(client, records)
    offline = None if args.skip_offline else bench_offline()

    result = {"mode": mode, "machine": {"python": platform.python_version(),
                                        "platform": platform.platform(),
                                        "cpu_count": os.cpu_count()},
              "single_predict_ms": single, "batch_endpoint_ms": batch,
              "offline_batch_cli": offline}
    config.REPORTS_DIR.mkdir(exist_ok=True)
    tag = "live" if args.url else "inprocess"
    (config.REPORTS_DIR / f"benchmark_{tag}.json").write_text(json.dumps(result, indent=2))

    fig_dir = config.REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.hist(lat, bins=60, color="#4C72B0")
    for k, c in [("p50", "green"), ("p95", "orange"), ("p99", "red")]:
        ax.axvline(single[k], color=c, ls="--", label=f"{k} = {single[k]:.2f} ms")
    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Requests")
    ax.set_title(f"/predict latency over {args.n} requests ({tag})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / f"latency_hist_{tag}.png", dpi=150)

    lines = [f"# Benchmark ({mode})", "",
             f"Machine: {result['machine']}", "",
             "## /predict (single record)", "",
             "| n | p50 ms | p95 ms | p99 ms | mean ms | max ms | errors | req/s (sequential) |",
             "|---|---|---|---|---|---|---|---|",
             f"| {single['n']} | {single['p50']} | {single['p95']} | {single['p99']} | "
             f"{single['mean']} | {single['max']} | {single['errors']} | "
             f"{single['throughput_req_per_sec_sequential']} |", "",
             "## /predict/batch", "",
             "| records / request | p50 ms | p95 ms | p99 ms | records/s |", "|---|---|---|---|---|"]
    for size, r in batch.items():
        lines.append(f"| {size} | {r['p50']} | {r['p95']} | {r['p99']} | {r['records_per_sec']} |")
    if offline:
        lines += ["", "## Offline batch CLI (predict_batch.py)", "",
                  "| rows | total s | scoring s | rows/s end-to-end | rows/s scoring only |",
                  "|---|---|---|---|---|"]
        for size, r in offline.items():
            lines.append(f"| {size} | {r['total_seconds']} | {r['scoring_seconds']} | "
                         f"{r['throughput_rows_per_sec_end_to_end']} | "
                         f"{r['throughput_rows_per_sec_scoring']} |")
    (config.REPORTS_DIR / f"benchmark_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

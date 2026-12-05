"""Batch scoring CLI.

Usage
  python -m serving.predict_batch \
      --input data/processed/unseen_customers.csv \
      --output reports/batch_predictions.csv

* Reads the file in chunks (constant memory for large files)
* Vectorised inference through the same ChurnPredictor as the API
* Validates required columns up front and fails fast with a clear message
* Writes customerID + probability + prediction + source + warnings
* Logs execution status and throughput (records / second)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from serving.inference import ChurnPredictor
from src import config

logger = logging.getLogger("predict_batch")


def run(input_path: Path, output_path: Path, chunk_size: int = 50_000) -> dict:
    t0 = time.perf_counter()
    predictor = ChurnPredictor()
    if not predictor.model_loaded:
        logger.warning("Model not loaded - batch will be scored by the fallback heuristic")

    header = pd.read_csv(input_path, nrows=0).columns
    missing_cols = [c for c in [config.ID_COL] + config.RAW_FEATURES if c not in header]
    if config.ID_COL in missing_cols:
        raise ValueError(f"Input must contain the record ID column '{config.ID_COL}'")
    if missing_cols:
        logger.warning("Columns missing from input (will be imputed): %s", missing_cols)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows, n_fallback, n_warned, first = 0, 0, 0, True
    score_seconds = 0.0
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size, dtype={config.ID_COL: str})):
        s = time.perf_counter()
        out = predictor.predict_frame(chunk)
        score_seconds += time.perf_counter() - s
        out["warnings"] = out["warnings"].map(lambda w: ";".join(w))
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        n_rows += len(out)
        n_fallback += int((out["source"] == "fallback").sum())
        n_warned += int((out["warnings"] != "").sum())
        logger.info("chunk %d: scored %d rows (total %d)", i, len(out), n_rows)

    total = time.perf_counter() - t0
    summary = {
        "input": str(input_path), "output": str(output_path), "rows": n_rows,
        "rows_fallback": n_fallback, "rows_with_warnings": n_warned,
        "total_seconds": round(total, 3), "scoring_seconds": round(score_seconds, 3),
        "throughput_rows_per_sec_end_to_end": round(n_rows / total, 1) if total else None,
        "throughput_rows_per_sec_scoring": round(n_rows / score_seconds, 1) if score_seconds else None,
    }
    logger.info("Batch complete: %s", summary)
    return summary


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Score a CSV of customers for churn risk")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chunk-size", type=int, default=50_000)
    args = p.parse_args(argv)
    if not args.input.exists():
        logger.error("Input file not found: %s", args.input)
        return 2
    try:
        run(args.input, args.output, args.chunk_size)
    except Exception as exc:  # noqa: BLE001
        logger.error("Batch scoring FAILED: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

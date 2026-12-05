"""Online inference service (FastAPI).

Run:   uvicorn serving.app:app --host 0.0.0.0 --port 8000
Docs:  http://localhost:8000/docs

Endpoints
  GET  /health          liveness + readiness (model loaded? fallback available?)
  POST /predict         score one customer
  POST /predict/batch   score up to 1000 customers in one vectorised call
  GET  /metrics         operational counters + latency percentiles (since start)

Environment variables
  FORCE_FALLBACK=1      simulate a model outage (heuristic fallback serves)
  PREDICTION_LOG=path   JSONL log of inputs/outputs for drift monitoring
                        (default logs/predictions.jsonl; "off" disables)
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import ChurnPredictor
from serving.schemas import (
    BatchRequest,
    BatchResponse,
    CustomerFeatures,
    HealthResponse,
    PredictionResponse,
)
from src import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("api")


# ---------------------------------------------------------------- ops metrics
class OpsMetrics:
    def __init__(self, window: int = 10_000):
        self.lock = threading.Lock()
        self.latencies = deque(maxlen=window)
        self.requests = 0
        self.errors_4xx = 0
        self.errors_5xx = 0
        self.fallback_predictions = 0
        self.model_predictions = 0

    def record(self, status: int, ms: float):
        with self.lock:
            self.requests += 1
            self.latencies.append(ms)
            if 400 <= status < 500:
                self.errors_4xx += 1
            elif status >= 500:
                self.errors_5xx += 1

    def snapshot(self) -> dict:
        with self.lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            return {
                "requests_total": self.requests,
                "errors_4xx": self.errors_4xx,
                "errors_5xx": self.errors_5xx,
                "error_rate_5xx": round(self.errors_5xx / max(self.requests, 1), 4),
                "predictions_model": self.model_predictions,
                "predictions_fallback": self.fallback_predictions,
                "fallback_rate": round(self.fallback_predictions /
                                       max(self.model_predictions + self.fallback_predictions, 1), 4),
                "latency_ms": {"p50": round(float(np.percentile(lat, 50)), 3),
                               "p95": round(float(np.percentile(lat, 95)), 3),
                               "p99": round(float(np.percentile(lat, 99)), 3)},
            }


STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = ChurnPredictor()
    STATE["metrics"] = OpsMetrics()
    STATE["started"] = time.time()
    log_path = os.getenv("PREDICTION_LOG", str(config.LOGS_DIR / "predictions.jsonl"))
    STATE["log_path"] = None if log_path.lower() == "off" else Path(log_path)
    if STATE["log_path"]:
        STATE["log_path"].parent.mkdir(parents=True, exist_ok=True)
    STATE["log_lock"] = threading.Lock()
    yield
    STATE.clear()


app = FastAPI(title="Churn Prediction Service", version=config.MODEL_VERSION, lifespan=lifespan)


# ------------------------------------------------------------------ middleware
@app.middleware("http")
async def timing_middleware(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        logger.exception("Unhandled error request_id=%s", request_id)
        response = JSONResponse(status_code=500, content={"detail": "internal error",
                                                          "request_id": request_id})
    ms = (time.perf_counter() - start) * 1000
    if request.url.path.startswith("/predict"):
        STATE["metrics"].record(response.status_code, ms)
    response.headers["x-request-id"] = request_id
    response.headers["x-latency-ms"] = f"{ms:.3f}"
    logger.info("%s %s -> %d in %.2fms id=%s", request.method, request.url.path,
                response.status_code, ms, request_id)
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(p) for p in e["loc"][1:]) or "body",
               "error": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "invalid payload", "errors": errors})


# ------------------------------------------------------------------- helpers
def _score(records: list[CustomerFeatures]) -> list[PredictionResponse]:
    predictor: ChurnPredictor = STATE["predictor"]
    df = pd.DataFrame([r.model_dump() for r in records])
    try:
        out = predictor.predict_frame(df)
    except Exception as exc:  # noqa: BLE001 - model AND fallback failed
        logger.exception("Scoring failed with no fallback")
        raise HTTPException(status_code=503, detail=f"scoring unavailable: {exc}") from exc

    m = STATE["metrics"]
    with m.lock:
        if out["source"].iloc[0] == "fallback":
            m.fallback_predictions += len(out)
        else:
            m.model_predictions += len(out)

    preds = [
        PredictionResponse(
            customerID=row[config.ID_COL],
            churn_probability=float(row["churn_probability"]),
            churn_prediction=int(row["churn_prediction"]),
            threshold=predictor.threshold,
            risk_band=row["risk_band"],
            model_version=predictor.model_version if row["source"] == "model" else "fallback-heuristic",
            source=row["source"],
            warnings=row["warnings"],
        )
        for row in out.to_dict("records")
    ]
    _log_predictions(records, preds)
    return preds


def _log_predictions(records, preds):
    path = STATE.get("log_path")
    if not path:
        return
    ts = time.time()
    lines = [json.dumps({"ts": ts, "features": r.model_dump(),
                         "churn_probability": p.churn_probability, "source": p.source})
             for r, p in zip(records, preds)]
    with STATE["log_lock"], open(path, "a") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------- endpoints
@app.get("/health", response_model=HealthResponse)
def health():
    p: ChurnPredictor = STATE["predictor"]
    degraded = not p.model_loaded or os.getenv("FORCE_FALLBACK") == "1"
    return HealthResponse(
        status="degraded" if degraded else "ok",
        model_loaded=p.model_loaded,
        model_name=p.bundle["model_name"] if p.bundle else None,
        model_version=p.bundle["model_version"] if p.bundle else None,
        fallback_available=p.fallback is not None,
        uptime_seconds=round(time.time() - STATE["started"], 1),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    start = time.perf_counter()
    preds = _score(req.records)
    return BatchResponse(predictions=preds, n_records=len(preds),
                         latency_ms=round((time.perf_counter() - start) * 1000, 3))


@app.get("/metrics")
def metrics():
    return STATE["metrics"].snapshot()

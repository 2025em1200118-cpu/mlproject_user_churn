"""Inference core shared by the REST API and the batch CLI.

Keeping one ``ChurnPredictor`` class means the online and batch paths cannot
diverge: same artifact, same threshold, same fallback logic.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.heuristics import HeuristicChurnModel

logger = logging.getLogger("inference")

FALLBACK_PATH = config.ARTIFACTS_DIR / "fallback_heuristic.json"


def risk_band(p: float, threshold: float) -> str:
    if p >= max(threshold, 0.6):
        return "high"
    if p >= threshold * 0.6:
        return "medium"
    return "low"


class ChurnPredictor:
    def __init__(self, model_path: Path = config.MODEL_PATH, fallback_path: Path = FALLBACK_PATH):
        self.bundle = None
        self.fallback = None
        self.load_error: str | None = None
        try:
            self.bundle = joblib.load(model_path)
            logger.info("Loaded model %s v%s", self.bundle["model_name"], self.bundle["model_version"])
        except Exception as exc:  # noqa: BLE001 - any load failure -> degraded mode
            self.load_error = repr(exc)
            logger.exception("Model failed to load; serving in fallback mode")
        try:
            self.fallback = HeuristicChurnModel.load(fallback_path)
        except Exception:  # noqa: BLE001
            logger.exception("Fallback heuristic failed to load")
        self._known = self._known_categories()
        self._bounds = self._train_bounds()

    # ------------------------------------------------------------ metadata
    @property
    def model_loaded(self) -> bool:
        return self.bundle is not None

    @property
    def threshold(self) -> float:
        return float(self.bundle["threshold"]) if self.bundle else 0.5

    @property
    def model_version(self) -> str:
        return self.bundle["model_version"] if self.bundle else "fallback"

    def _known_categories(self) -> dict:
        try:
            profile = json.loads(config.REFERENCE_PROFILE_PATH.read_text())
            return {c: set(v["categories"]) for c, v in profile["categorical"].items()}
        except Exception:  # noqa: BLE001
            return {}

    def _train_bounds(self) -> dict:
        try:
            num = self.bundle["pipeline"].named_steps["prep"].named_steps["columns"] \
                .named_transformers_["num"].named_steps["clip"]
            cols = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES
            return {c: (float(lo), float(hi))
                    for c, lo, hi in zip(cols, num.lower_, num.upper_)
                    if c in config.NUMERIC_FEATURES}
        except Exception:  # noqa: BLE001
            return {}

    # ------------------------------------------------------------ warnings
    def data_quality_warnings(self, df: pd.DataFrame) -> list[list[str]]:
        out = [[] for _ in range(len(df))]
        for col in config.RAW_FEATURES:
            missing = df[col].isna().values
            for i in np.flatnonzero(missing):
                out[i].append(f"missing:{col} (imputed)")
        for col, known in self._known.items():
            if col not in df or col in config.BINARY_NUMERIC_FEATURES:
                continue
            vals = df[col].astype(str)
            bad = df[col].notna().values & ~vals.isin(known).values
            for i in np.flatnonzero(bad):
                out[i].append(f"unseen_category:{col}={df[col].iloc[i]}")
        for col, (lo, hi) in self._bounds.items():
            v = pd.to_numeric(df[col], errors="coerce")
            for i in np.flatnonzero(((v < lo) | (v > hi)).fillna(False).values):
                out[i].append(f"out_of_range:{col}={v.iloc[i]} (clipped to [{lo:g}, {hi:g}])")
        missing_frac = df[config.RAW_FEATURES].isna().mean(axis=1).values
        for i in np.flatnonzero(missing_frac > 0.5):
            out[i].append(f"low_confidence:{missing_frac[i]:.0%} of features missing")
        return out

    # ------------------------------------------------------------- predict
    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring. Returns id, probability, prediction, source, warnings."""
        df = df.copy()
        for col in config.RAW_FEATURES:
            if col not in df:
                df[col] = np.nan
        for col in config.NUMERIC_FEATURES + config.BINARY_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        X = df[config.RAW_FEATURES]
        warnings = self.data_quality_warnings(X)

        source = "model"
        try:
            if os.getenv("FORCE_FALLBACK") == "1":
                raise RuntimeError("FORCE_FALLBACK=1 (simulated model outage)")
            if self.bundle is None:
                raise RuntimeError(f"model not loaded: {self.load_error}")
            proba = self.bundle["pipeline"].predict_proba(X)[:, 1]
            if not np.all(np.isfinite(proba)):
                raise ValueError("model produced non-finite scores")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model scoring failed (%s); using fallback heuristic", exc)
            if self.fallback is None:
                raise
            proba = self.fallback.predict_proba(X)
            source = "fallback"

        thr = self.threshold
        return pd.DataFrame({
            config.ID_COL: df[config.ID_COL].astype(str).values if config.ID_COL in df
            else np.arange(len(df)).astype(str),
            "churn_probability": np.round(proba, 6),
            "churn_prediction": (proba >= thr).astype(int),
            "risk_band": [risk_band(p, thr) for p in proba],
            "source": source,
            "warnings": warnings,
        })

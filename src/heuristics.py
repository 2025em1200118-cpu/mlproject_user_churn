"""Interpretable heuristic model, used twice:

1. As the Phase-2 *baseline* ("is the ML model worth it?").
2. As the Phase-4 *fallback* when model scoring fails in production.

It is a lookup table of training-set churn rates by (Contract, tenure bucket),
the two strongest single drivers of churn in this data. It is saved as plain
JSON so it can be loaded even if the joblib model artifact is corrupt or its
library versions are incompatible.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

TENURE_BINS = [-1, 6, 12, 24, 48, 10_000]
TENURE_LABELS = ["0-6", "7-12", "13-24", "25-48", "49+"]


def tenure_bucket(tenure) -> pd.Series:
    t = pd.to_numeric(pd.Series(tenure), errors="coerce")
    return pd.cut(t, bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)


class HeuristicChurnModel:
    def __init__(self, table: dict | None = None, prior: float | None = None):
        self.table = table or {}
        self.prior = prior

    # ------------------------------------------------------------------ fit
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "HeuristicChurnModel":
        key = X["Contract"].astype(str) + "|" + tenure_bucket(X["tenure"].values).values
        rates = pd.Series(y.values, index=key.values).groupby(level=0).mean()
        self.table = {k: round(float(v), 4) for k, v in rates.items()}
        self.prior = round(float(y.mean()), 4)
        return self

    # -------------------------------------------------------------- predict
    def predict_proba_one(self, contract, tenure) -> float:
        bucket = tenure_bucket([tenure]).iloc[0]
        return float(self.table.get(f"{contract}|{bucket}", self.prior))

    def predict_proba(self, X: pd.DataFrame):
        key = X["Contract"].astype(str) + "|" + tenure_bucket(X["tenure"].values).values
        return key.map(self.table).fillna(self.prior).astype(float).values

    # ------------------------------------------------------------ persist
    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"prior": self.prior, "table": self.table}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "HeuristicChurnModel":
        data = json.loads(Path(path).read_text())
        return cls(table=data["table"], prior=data["prior"])

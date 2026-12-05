"""Phase 4 - feature / prediction drift monitoring.

Reference profile
-----------------
Built from the TRAINING partition at training time and saved to
``artifacts/reference_profile.json``:
  * numeric features  -> decile bin edges + bin proportions (for PSI) and a
                          reservoir sample of raw values (for the KS test)
  * categorical       -> category frequencies (for PSI)
  * model score       -> decile proportions of predicted churn probability

Monitoring job (run daily / per batch)
--------------------------------------
    python -m src.monitoring.drift --current data/processed/test.csv
    python -m src.monitoring.drift --current logs/predictions.jsonl
    python -m src.monitoring.drift --simulate     # demo with injected drift

Alert policy (see docs/monitoring_plan.md)
------------------------------------------
  PSI < 0.10 -> OK, 0.10-0.25 -> WARN, > 0.25 -> ALERT
  KS p-value < 0.01 on a numeric feature -> ALERT
  >= 3 features in ALERT, or prediction-score PSI > 0.25 -> trigger retraining
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config

EPS = 1e-4


# ----------------------------------------------------------------- PSI core
def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two proportion vectors."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def _numeric_props(values: pd.Series, edges: list[float]) -> np.ndarray:
    v = pd.to_numeric(values, errors="coerce").dropna().values
    inner = np.asarray(edges[1:-1])
    idx = np.searchsorted(inner, v, side="right")
    counts = np.bincount(idx, minlength=len(edges) - 1)
    return counts / max(counts.sum(), 1)


def _categorical_props(values: pd.Series, categories: list[str]) -> np.ndarray:
    vc = values.astype(str).value_counts(normalize=True)
    props = [vc.get(c, 0.0) for c in categories]
    props.append(float(vc[~vc.index.isin(categories)].sum()))  # "unseen" bucket
    return np.asarray(props)


def _status(value: float) -> str:
    if value > config.PSI_ALERT:
        return "ALERT"
    if value > config.PSI_WARN:
        return "WARN"
    return "OK"


# --------------------------------------------------------- reference profile
def build_reference_profile(X_train: pd.DataFrame, train_scores: np.ndarray | None = None,
                            sample_size: int = 2000) -> dict:
    rng = np.random.default_rng(config.RANDOM_STATE)
    profile = {"numeric": {}, "categorical": {}, "n_rows": int(len(X_train))}
    for col in config.NUMERIC_FEATURES:
        v = pd.to_numeric(X_train[col], errors="coerce").dropna().values
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        sample = rng.choice(v, size=min(sample_size, len(v)), replace=False)
        profile["numeric"][col] = {
            "edges": [float(x) for x in edges],
            "props": _numeric_props(X_train[col], list(edges)).round(6).tolist(),
            "sample": sample.round(4).tolist(),
            "mean": float(v.mean()),
            "missing_rate": float(X_train[col].isna().mean()),
        }
    for col in config.CATEGORICAL_FEATURES + config.BINARY_NUMERIC_FEATURES:
        vc = X_train[col].astype(str).value_counts(normalize=True)
        profile["categorical"][col] = {"categories": vc.index.tolist(),
                                       "props": vc.round(6).tolist() + [0.0]}
    if train_scores is not None:
        edges = np.linspace(0, 1, 11)
        counts = np.histogram(train_scores, bins=edges)[0]
        profile["score"] = {"edges": edges.tolist(), "props": (counts / counts.sum()).tolist()}
    return profile


# --------------------------------------------------------------- drift report
def drift_report(profile: dict, current: pd.DataFrame, current_scores=None) -> dict:
    rows = []
    for col, ref in profile["numeric"].items():
        if col not in current:
            continue
        cur_vals = pd.to_numeric(current[col], errors="coerce")
        value = psi(ref["props"], _numeric_props(cur_vals, ref["edges"]))
        ks_p = float(ks_2samp(ref["sample"], cur_vals.dropna().values).pvalue) \
            if cur_vals.notna().sum() > 1 else None
        status = _status(value)
        if ks_p is not None and ks_p < config.KS_PVALUE_ALERT and status == "OK":
            status = "WARN"  # statistically different but small in magnitude
        rows.append({"feature": col, "type": "numeric", "psi": round(value, 4),
                     "ks_pvalue": None if ks_p is None else round(ks_p, 5),
                     "missing_rate": round(float(cur_vals.isna().mean()), 4),
                     "status": status})
    for col, ref in profile["categorical"].items():
        if col not in current:
            continue
        value = psi(ref["props"], _categorical_props(current[col], ref["categories"]))
        rows.append({"feature": col, "type": "categorical", "psi": round(value, 4),
                     "ks_pvalue": None,
                     "missing_rate": round(float(current[col].isna().mean()), 4),
                     "status": _status(value)})

    score_psi = None
    if current_scores is not None and "score" in profile:
        counts = np.histogram(np.asarray(current_scores), bins=profile["score"]["edges"])[0]
        score_psi = round(psi(profile["score"]["props"], counts / max(counts.sum(), 1)), 4)

    n_alert = sum(r["status"] == "ALERT" for r in rows)
    retrain = n_alert >= 3 or (score_psi is not None and score_psi > config.PSI_ALERT)
    return {
        "n_rows_current": int(len(current)),
        "features": sorted(rows, key=lambda r: -r["psi"]),
        "prediction_score_psi": score_psi,
        "n_features_alert": n_alert,
        "n_features_warn": sum(r["status"] == "WARN" for r in rows),
        "retraining_triggered": bool(retrain),
    }


def to_markdown(report: dict, title: str) -> str:
    lines = [f"# {title}", "",
             f"Rows analysed: **{report['n_rows_current']}**  ",
             f"Features in ALERT: **{report['n_features_alert']}**, WARN: "
             f"**{report['n_features_warn']}**  ",
             f"Prediction-score PSI: **{report['prediction_score_psi']}**  ",
             f"Retraining triggered: **{report['retraining_triggered']}**", "",
             "| Feature | Type | PSI | KS p-value | Missing rate | Status |",
             "|---|---|---|---|---|---|"]
    for r in report["features"]:
        lines.append(f"| {r['feature']} | {r['type']} | {r['psi']} | {r['ks_pvalue']} | "
                     f"{r['missing_rate']} | {r['status']} |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------- helpers
def load_current(path: Path) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Accept a CSV of raw features or the API's JSONL prediction log."""
    path = Path(path)
    if path.suffix == ".jsonl":
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        df = pd.DataFrame([r["features"] for r in recs])
        scores = np.array([r["churn_probability"] for r in recs])
        return df, scores
    df = pd.read_csv(path)
    if "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df, None


def simulate_drift(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Inject a realistic shift: a price rise + a marketing push of monthly plans."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["MonthlyCharges"] = d["MonthlyCharges"] * 1.25
    flip = rng.random(len(d)) < 0.35
    d.loc[flip, "Contract"] = "Month-to-month"
    new_cust = rng.random(len(d)) < 0.30  # acquisition campaign -> many new customers
    d.loc[new_cust, "tenure"] = rng.integers(0, 6, size=int(new_cust.sum()))
    d.loc[rng.random(len(d)) < 0.25, "PaymentMethod"] = "Crypto wallet"  # new category
    return d


def main():
    import joblib

    parser = argparse.ArgumentParser(description="Drift report vs training reference")
    parser.add_argument("--current", type=Path, default=config.PROCESSED_DIR / "test.csv")
    parser.add_argument("--simulate", action="store_true", help="Inject synthetic drift")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    profile = json.loads(config.REFERENCE_PROFILE_PATH.read_text())
    current, scores = load_current(args.current)
    if args.simulate:
        current = simulate_drift(current)
    if scores is None:
        bundle = joblib.load(config.MODEL_PATH)
        scores = bundle["pipeline"].predict_proba(current[config.RAW_FEATURES])[:, 1]

    report = drift_report(profile, current, scores)
    name = "drift_report_simulated" if args.simulate else "drift_report"
    out = args.out or config.REPORTS_DIR / f"{name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    title = "Drift report - simulated shift" if args.simulate else f"Drift report - {args.current.name}"
    out.write_text(to_markdown(report, title))
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(to_markdown(report, title))


if __name__ == "__main__":
    main()

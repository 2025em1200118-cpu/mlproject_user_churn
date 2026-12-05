"""Phase 2 - baselines, model training, threshold tuning and artifact export.

Run:  python -m src.train

Protocol (no information from validation/test reaches the fitted transforms):
  1. Split 70/15/15 stratified                      (src/data_pipeline.py)
  2. Fit every candidate pipeline on TRAIN only
  3. Select hyper-parameters by PR-AUC on VALIDATION
  4. Tune the decision threshold by expected cost on VALIDATION
  5. Report final numbers ONCE on the untouched TEST set
  6. Serialize pipeline + threshold + metadata to artifacts/
"""
from __future__ import annotations

import itertools
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src import config
from src.data_pipeline import clean, load_raw, split, xy
from src.evaluate import (
    compute_metrics,
    plot_confusion,
    plot_pr_curves,
    plot_threshold_cost,
    tune_threshold,
)
from src.features import build_preprocessor
from src.heuristics import HeuristicChurnModel
from src.monitoring.drift import build_reference_profile

logger = logging.getLogger("train")

LGBM_GRID = {
    "n_estimators": [200, 400],
    "learning_rate": [0.03, 0.05],
    "num_leaves": [7, 15],
    "min_child_samples": [20, 50],
}


def make_lgbm(**params) -> Pipeline:
    clf = LGBMClassifier(
        objective="binary",
        class_weight="balanced",  # weighted loss for the 26.5% minority class
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=config.RANDOM_STATE,
        n_jobs=1,  # deterministic + predictable single-request latency
        verbose=-1,
        **params,
    )
    return Pipeline([("prep", build_preprocessor(scale_numeric=False)), ("model", clf)])


def make_logreg() -> Pipeline:
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000)
    return Pipeline([("prep", build_preprocessor(scale_numeric=True)), ("model", clf)])


def main() -> dict:
    t0 = time.time()
    df = clean(load_raw())
    train, val, test = split(df)
    X_tr, y_tr = xy(train)
    X_va, y_va = xy(val)
    X_te, y_te = xy(test)
    logger.info("Rows train/val/test = %d/%d/%d; churn rate train=%.3f",
                len(X_tr), len(X_va), len(X_te), y_tr.mean())

    results, test_scores, val_scores = {}, {}, {}

    # ---------------- Baseline 1: dummy prior (predicts training churn rate)
    dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
    val_scores["Dummy (prior)"] = dummy.predict_proba(X_va)[:, 1]
    test_scores["Dummy (prior)"] = dummy.predict_proba(X_te)[:, 1]

    # ---------------- Baseline 2: heuristic lookup (Contract x tenure bucket)
    heuristic = HeuristicChurnModel().fit(X_tr, y_tr)
    val_scores["Heuristic (contract x tenure)"] = heuristic.predict_proba(X_va)
    test_scores["Heuristic (contract x tenure)"] = heuristic.predict_proba(X_te)

    # ---------------- Baseline 3: class-weighted logistic regression
    logreg = make_logreg().fit(X_tr, y_tr)
    val_scores["Logistic regression (balanced)"] = logreg.predict_proba(X_va)[:, 1]
    test_scores["Logistic regression (balanced)"] = logreg.predict_proba(X_te)[:, 1]

    # ---------------- Main model: LightGBM, grid search on validation PR-AUC
    search_log = []
    best_pr, best_params, best_model = -1.0, None, None
    keys = list(LGBM_GRID)
    for values in itertools.product(*LGBM_GRID.values()):
        params = dict(zip(keys, values))
        model = make_lgbm(**params).fit(X_tr, y_tr)
        pr = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])
        search_log.append({**params, "val_pr_auc": round(float(pr), 4)})
        if pr > best_pr:
            best_pr, best_params, best_model = pr, params, model
    logger.info("Best LightGBM params %s (val PR-AUC %.4f)", best_params, best_pr)
    val_scores["LightGBM (balanced)"] = best_model.predict_proba(X_va)[:, 1]
    test_scores["LightGBM (balanced)"] = best_model.predict_proba(X_te)[:, 1]

    # ---------------- Threshold tuning (validation) and test evaluation
    for name in test_scores:
        thr = 0.5 if name.startswith("Dummy") else tune_threshold(y_va, val_scores[name])
        results[name] = {
            "validation": compute_metrics(y_va, val_scores[name], thr),
            "test": compute_metrics(y_te, test_scores[name], thr),
        }

    # Pick the production model by validation PR-AUC among ML candidates
    candidates = ["Logistic regression (balanced)", "LightGBM (balanced)"]
    prod_name = max(candidates, key=lambda n: results[n]["validation"]["pr_auc"])
    prod_model = logreg if prod_name.startswith("Logistic") else best_model
    prod_threshold = results[prod_name]["validation"]["threshold"]
    logger.info("Production model: %s @ threshold %.3f", prod_name, prod_threshold)

    # ---------------- Serialize artifacts
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    feature_names = list(prod_model.named_steps["prep"].get_feature_names_out())
    bundle = {
        "pipeline": prod_model,
        "threshold": prod_threshold,
        "model_name": prod_name,
        "model_version": config.MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_features": config.RAW_FEATURES,
        "transformed_features": feature_names,
        "train_churn_rate": float(y_tr.mean()),
        "library_versions": {"python": platform.python_version(),
                             "sklearn": sklearn.__version__,
                             "lightgbm": lightgbm.__version__,
                             "pandas": pd.__version__, "numpy": np.__version__},
    }
    joblib.dump(bundle, config.MODEL_PATH, compress=3)
    heuristic.save(config.ARTIFACTS_DIR / "fallback_heuristic.json")

    train_scores = prod_model.predict_proba(X_tr)[:, 1]
    profile = build_reference_profile(X_tr, train_scores)
    config.REFERENCE_PROFILE_PATH.write_text(json.dumps(profile))

    # Feature importance (LightGBM gain) for the report
    importance = None
    if prod_name.startswith("LightGBM"):
        gains = prod_model.named_steps["model"].booster_.feature_importance("gain")
        importance = (pd.Series(gains, index=feature_names).sort_values(ascending=False)
                      .head(15).round(1).to_dict())

    metrics = {
        "production_model": prod_name,
        "production_threshold": prod_threshold,
        "best_lgbm_params": best_params,
        "split": {"train": len(X_tr), "val": len(X_va), "test": len(X_te),
                  "churn_rate": {"train": round(float(y_tr.mean()), 4),
                                 "val": round(float(y_va.mean()), 4),
                                 "test": round(float(y_te.mean()), 4)}},
        "cost_model": {"false_negative": config.COST_FALSE_NEGATIVE,
                       "false_positive": config.COST_FALSE_POSITIVE},
        "results": results,
        "lgbm_search": search_log,
        "top_feature_importance_gain": importance,
        "training_seconds": round(time.time() - t0, 1),
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    # ---------------- Figures + markdown table for the report
    fig_dir = config.REPORTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_pr_curves(y_te.values, {k: v for k, v in test_scores.items()
                                 if not k.startswith("Dummy")}, fig_dir / "pr_curves.png")
    plot_confusion(results[prod_name]["test"]["confusion_matrix"],
                   f"{prod_name}\nthreshold={prod_threshold:.2f} (test)",
                   fig_dir / "confusion_matrix.png")
    plot_threshold_cost(y_va.values, val_scores[prod_name], prod_threshold,
                        fig_dir / "threshold_cost.png")
    write_results_table(results, prod_name)

    logger.info("Done in %.1fs. Artifacts in %s", time.time() - t0, config.ARTIFACTS_DIR)
    return metrics


def write_results_table(results: dict, prod_name: str) -> None:
    rp = f"recall_at_precision_{config.TARGET_PRECISION:.2f}"
    lines = ["# Model comparison - held-out TEST set", "",
             "Thresholds tuned on validation to minimise expected cost (FN=5, FP=1); "
             "Dummy uses 0.5.", "",
             f"| Model | PR-AUC | ROC-AUC | Recall@P>={config.TARGET_PRECISION:.2f} | F1-macro | "
             "Recall (churn) | Precision (churn) | Cost/customer | Threshold |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        t = r["test"]
        star = " **(production)**" if name == prod_name else ""
        lines.append(f"| {name}{star} | {t['pr_auc']} | {t['roc_auc']} | {t[rp]} | "
                     f"{t['f1_macro']} | {t['recall_churn']} | {t['precision_churn']} | "
                     f"{t['expected_cost_per_customer']} | {t['threshold']} |")
    (config.REPORTS_DIR / "model_comparison.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    main()

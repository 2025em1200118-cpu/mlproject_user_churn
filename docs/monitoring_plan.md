# Operational monitoring & reliability plan

## 1. What is logged

| Layer | Signal | Where | Code |
|---|---|---|---|
| Request | latency per request, HTTP status, request ID | `x-latency-ms` / `x-request-id` headers + app log | `serving/app.py` middleware |
| Service | requests, 4xx, 5xx, 5xx rate, p50/p95/p99 latency, fallback rate | `GET /metrics` | `OpsMetrics` |
| Data | every scored input + its probability + source (model/fallback) | `logs/predictions.jsonl` | `_log_predictions` |
| Data quality | missing values, unseen categories, out-of-range values (clipped), low-confidence rows | `warnings` field of every response | `ChurnPredictor.data_quality_warnings` |

In production `/metrics` would be scraped by Prometheus (or pushed to CloudWatch / Datadog) and the JSONL log shipped to object storage for the drift job.

## 2. Feature & prediction drift (daily batch job)

`python -m src.monitoring.drift --current logs/predictions.jsonl`

| Metric | Applied to | Why |
|---|---|---|
| **PSI** (10 quantile bins from training data) | `tenure`, `MonthlyCharges`, `TotalCharges` | Magnitude of distribution shift, comparable across features |
| **PSI** on category frequencies (+ an "unseen" bucket) | all 16 categorical / binary features | Catches mix shifts and brand-new categories |
| **Kolmogorov–Smirnov test** vs a 2,000-row training sample | numeric features | Statistical significance of the shift |
| **PSI on predicted probability** (10 equal-width bins) | model output | Concept / population shift visible even without labels |
| Missing-value rate vs training | all features | Upstream pipeline breakages |

The reference distributions are frozen at training time in `artifacts/reference_profile.json`, so the monitor always compares against the data the deployed model actually learned from.

## 3. Alert & retraining thresholds

| Condition | Severity | Action |
|---|---|---|
| PSI 0.10 – 0.25 on any feature, or KS p < 0.01 with PSI < 0.10 | WARN | Slack notification; investigate upstream |
| PSI > 0.25 on any feature | ALERT | Page on-call data owner; check pipeline |
| ≥ 3 features in ALERT **or** prediction-score PSI > 0.25 | RETRAIN | Trigger the retraining pipeline (`make train`) on the latest 12 months of labelled data |
| Unseen-category rate > 5% of daily traffic in one feature | ALERT | Schema change upstream: update the encoder and retrain |
| Missing rate on a feature > 2× its training rate | ALERT | Upstream data bug |
| p99 latency > 100 ms for 5 min | ALERT | Scale out / investigate |
| 5xx error rate > 1% for 5 min | PAGE | Roll back to the previous model version |
| Fallback rate > 0 for 10 min | PAGE | Model artifact unhealthy |
| Label-based (monthly, once churn outcomes are known): test-like PR-AUC drops > 0.05 below `artifacts/metrics.json` | RETRAIN | Performance decay |

Retrained models are promoted only if their PR-AUC on a fresh hold-out is ≥ the current model's (champion / challenger), and the artifact keeps `model_version` + `trained_at` for rollback.

**Demo:** `python -m src.monitoring.drift --simulate` injects a 25% price rise, a push towards month-to-month contracts, a wave of new customers and a new payment method; the job flags 3 features in ALERT and triggers retraining (`reports/drift_report_simulated.md`). The unshifted test set produces no alerts (`reports/drift_report.md`).

## 4. Fallback & graceful degradation

| Failure | Behaviour |
|---|---|
| Model artifact missing / corrupt / incompatible at startup | Service still starts; `/health` = `degraded`; all predictions come from the JSON heuristic (`artifacts/fallback_heuristic.json`: training churn rate by Contract × tenure bucket, PR-AUC 0.51 vs 0.26 for no model) |
| Exception or non-finite score during scoring | That request is re-scored by the heuristic; response has `source: "fallback"` and `model_version: "fallback-heuristic"` so downstream consumers can tell |
| Model **and** heuristic fail | Clear `503 scoring unavailable` with the reason; never a silent wrong answer |
| Malformed payload | `422` with field-level messages; never reaches the model |
| Missing values / unseen categories / outliers | Scored (train-fitted imputer, `handle_unknown="ignore"`, train-range clipping) and flagged in `warnings`; > 50% missing adds `low_confidence` |

`FORCE_FALLBACK=1` simulates an outage to test this path end to end.

# Mini Production ML System — Customer Churn Prediction

End-to-end production-style ML system for **Option A: Customer Churn Prediction** (imbalanced binary classification), covering leak-free preprocessing, baselines, a class-weighted LightGBM model with cost-based threshold tuning, serialized artifacts, a **FastAPI** online service, a **batch scoring CLI**, latency/throughput profiling, robustness testing, drift monitoring and fallback logic.

- **Dataset:** [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) — 7,043 customers, 19 features, 26.5% churners
- **Serving paradigm:** daily/weekly **batch** scoring of the customer base (primary) plus an **online** `/predict` API for real-time scoring of a single customer (e.g. when an agent opens a CRM record)

---

## Quickstart

```bash
git clone <your-repo-url> && cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # Python >= 3.11

python -m src.data_pipeline        # fetch (if needed), clean, stratified 70/15/15 split
python -m src.train                # baselines + LightGBM, threshold tuning, export artifacts
python -m pytest -q                # 33 tests: schemas, leakage, inference, API, fallback, drift
```

`make all` runs train → test → batch → robustness → drift in one go.

### Online API

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
# Swagger UI: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health

curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
  "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
```

Response:

```json
{"customerID":"7590-VHVEG","churn_probability":0.873,"churn_prediction":1,"threshold":0.4,
 "risk_band":"high","model_version":"1.0.0","source":"model","warnings":[]}
```

Malformed payload (e.g. `"tenure": -5`) → `422 {"detail":"invalid payload","errors":[{"field":"tenure","error":"Input should be greater than or equal to 0"}]}`

Other endpoints: `POST /predict/batch` (up to 1000 records), `GET /metrics` (request count, error rates, fallback rate, p50/p95/p99 latency).

### Batch scoring

```bash
python -m serving.predict_batch \
    --input data/processed/unseen_customers.csv \
    --output reports/batch_predictions.csv
```

Output columns: `customerID, churn_probability, churn_prediction, risk_band, source, warnings`.

### Profiling, robustness, drift

```bash
uvicorn serving.app:app --port 8000 &                       # in another terminal
python -m serving.benchmark --url http://127.0.0.1:8000 --n 1000   # -> reports/benchmark_live.md
python -m serving.robustness_check                          # -> reports/robustness.md
python -m src.monitoring.drift                              # test set vs training reference
python -m src.monitoring.drift --simulate                   # injected drift -> retraining trigger
python -m src.monitoring.drift --current logs/predictions.jsonl    # drift on live API traffic
```

### Docker (optional)

```bash
docker build -t churn-api . && docker run -p 8000:8000 churn-api
```

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline training (src/)"]
        A[Raw CSV<br/>data/raw] --> B[data_pipeline.py<br/>clean + stratified split]
        B -->|train 70%| C[sklearn Pipeline<br/>FeatureEngineer → Impute → Clip → Scale/OneHot<br/>+ LightGBM class_weight=balanced]
        B -->|val 15%| D[Model selection PR-AUC<br/>+ cost-based threshold]
        B -->|test 15%| E[evaluate.py<br/>final metrics, once]
        C --> D --> E
    end
    subgraph Artifacts["artifacts/"]
        F[(churn_model.joblib<br/>pipeline + threshold + metadata)]
        G[(fallback_heuristic.json)]
        H[(reference_profile.json)]
    end
    D --> F
    C --> G
    C --> H
    subgraph Serving["Serving (serving/)"]
        I[FastAPI app.py<br/>/health /predict /predict/batch /metrics]
        J[predict_batch.py CLI]
        K[ChurnPredictor<br/>inference.py]
        I --> K
        J --> K
    end
    F --> K
    G -.fallback.-> K
    K --> L[(logs/predictions.jsonl)]
    L --> M[monitoring/drift.py<br/>PSI + KS + score PSI]
    H --> M
    M -->|ALERT ≥ 3 features| N[Retrain]
```

## Repository structure

```
mini-production-ml-system/
├── README.md
├── requirements.txt            # pinned dependencies
├── Dockerfile, Makefile
├── data/raw/                   # Telco CSV (auto-fetched by data_pipeline.py if absent)
├── artifacts/                  # churn_model.joblib, fallback_heuristic.json,
│                               # reference_profile.json, metrics.json
├── src/
│   ├── config.py               # schema, paths, cost model, drift thresholds
│   ├── data_pipeline.py        # ingestion, cleaning, leak-free stratified split
│   ├── features.py             # FeatureEngineer, OutlierClipper, ColumnTransformer
│   ├── heuristics.py           # interpretable baseline == production fallback
│   ├── train.py                # baselines, LightGBM grid search, threshold, export
│   ├── evaluate.py             # PR-AUC, Recall@P, F1-macro, cost, plots
│   └── monitoring/drift.py     # PSI / KS drift report + retraining trigger
├── serving/
│   ├── app.py                  # FastAPI service
│   ├── schemas.py              # Pydantic request/response schemas
│   ├── inference.py            # shared predictor (API + batch) with fallback
│   ├── predict_batch.py        # batch scoring CLI
│   ├── benchmark.py            # latency percentiles + throughput
│   └── robustness_check.py     # edge-case matrix
├── tests/                      # 33 pytest tests
├── docs/monitoring_plan.md     # monitoring, alerting, fallback blueprint
└── reports/                    # generated tables, figures, benchmark & drift reports
```

---

## Phase 1 — Formulation & leak-free splitting

| Item | Choice |
|---|---|
| Business objective | Identify customers likely to cancel so retention offers can be targeted before the next billing cycle |
| Target | `Churn` (Yes = 1), 26.5% positive |
| Features | 3 numeric (`tenure`, `MonthlyCharges`, `TotalCharges`), 1 binary (`SeniorCitizen`), 15 categorical (contract, services, billing); `customerID` kept as record ID only |
| Engineered | `avg_monthly_spend`, `charge_ratio` (recent price vs. historical average), `num_services` |
| Split | **Stratified** 70 / 15 / 15 (4,929 / 1,057 / 1,057), seed 42 — churn rate 26.5% in every partition. The dataset is a cross-sectional snapshot without event dates, so a time-cutoff split is not possible; stratification preserves the class ratio for this imbalanced target |

**Leakage safeguards**
1. `data_pipeline.py` only does row-local cleaning (type casting, target mapping) — no statistics are learned there.
2. Every learned transform (median/mode imputers, train-quantile outlier clipper, scaler, one-hot encoder) lives inside one sklearn `Pipeline`, fitted on **train only**, and only `transform`-ed on validation, test and inference data.
3. Hyper-parameters and the decision threshold are chosen on **validation**; the **test** set is scored once at the end.
4. The same serialized pipeline is used for serving, so there is no training/serving skew.
5. `tests/test_pipeline.py` asserts no ID overlap, stratification, determinism, and that preprocessing statistics equal training statistics (and differ from train+val).

## Phase 2 — Baselines, model & metrics

Held-out **test** set (thresholds tuned on validation to minimise expected cost, FN = 5 × FP):

| Model | PR-AUC | ROC-AUC | Recall @ Precision ≥ 0.60 | F1-macro | Recall (churn) | Precision (churn) | Cost / customer |
|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.265 | 0.500 | 0.000 | 0.424 | 0.000 | 0.000 | 1.325 |
| Heuristic (contract × tenure) | 0.514 | 0.791 | 0.450 | 0.639 | 0.882 | 0.424 | 0.474 |
| Logistic regression (balanced) | 0.640 | 0.849 | 0.632 | 0.674 | 0.904 | 0.456 | 0.413 |
| **LightGBM (balanced) — production** | **0.672** | **0.853** | **0.696** | **0.699** | 0.868 | 0.483 | 0.421 |

- **Imbalance handling:** class-weighted loss (`class_weight="balanced"`) plus decision-threshold tuning on validation (0.40 instead of 0.50). No oversampling.
- **Metric choice:** PR-AUC focuses on the minority class and is not inflated by easy negatives; Recall@Precision≥0.6 maps directly to a retention budget; expected cost encodes the business asymmetry (a lost customer costs far more than a retention offer). Accuracy is not used: predicting "no churn" for everyone already gets 73%.
- **Selection:** LightGBM wins on validation PR-AUC (0.642) and on test PR-AUC/Recall@P. Logistic regression is very close and slightly cheaper at its own threshold, which shows that much of the signal here is near-linear (Contract, tenure, fiber internet).
- **Top drivers (gain):** month-to-month contract, tenure, two-year contract, fiber-optic internet, TotalCharges, charge_ratio.
- **Artifacts:** `artifacts/churn_model.joblib` holds the full pipeline, threshold, model version, training timestamp, feature lists and library versions.

Figures: `reports/figures/pr_curves.png`, `confusion_matrix.png`, `threshold_cost.png`.

## Phase 3 — Inference

- **Online:** FastAPI with Pydantic validation (`extra="forbid"`, numeric bounds, `SeniorCitizen ∈ {0,1}`, non-empty strings, batch size 1–1000). Invalid payloads get a field-level `422`.
- **Batch:** `predict_batch.py` reads in chunks, checks that the ID column is present, scores in a vectorised way, logs progress and throughput, and writes predictions with record IDs. Exit codes: 0 = success, 1 = failure, 2 = input not found.
- Both paths share `ChurnPredictor`, so they use the same artifact, threshold and fallback.

## Phase 4 — Profiling, robustness, monitoring, fallback

**Latency** (live uvicorn server, 1 worker, 2-vCPU cloud VM, 1,000 sequential requests — `reports/benchmark_live.md`):

| Endpoint | p50 | p95 | p99 |
|---|---|---|---|
| `/predict` (1 record) | 14.7 ms | 18.2 ms | 23.1 ms |
| `/predict/batch` (100 records) | 17.7 ms | 20.9 ms | 21.9 ms |
| `/predict/batch` (1000 records) | 45.1 ms | 51.4 ms | 94.9 ms |

**Batch throughput** (`predict_batch.py`): about 81,000 rows/s end-to-end and about 110,000 rows/s of pure scoring at 100k rows. Per-request cost is dominated by fixed pandas/ColumnTransformer overhead (~8 ms), which batching spreads across many rows: 100 records cost about the same as 1.

**Robustness** (`reports/robustness.md`, 22 cases): missing values → imputed and flagged; unseen categories → zero one-hot vector and flagged; extreme outliers → clipped to the training range and flagged; >50% missing → `low_confidence`; wrong types, negative values, absurd magnitudes, unknown fields, empty bodies and non-JSON bodies → `422`; simulated model outage → heuristic fallback with `/health = degraded`.

**Monitoring & fallback:** see [`docs/monitoring_plan.md`](docs/monitoring_plan.md) for the PSI/KS drift metrics, system metrics, alert thresholds, the retraining trigger and the degradation ladder.

---
*BITS Pilani WILP — ML Model Engineering, Assignment 1.*

"""Central configuration: paths, column definitions, and business constants.

Everything that the training code, the serving layer and the monitoring job must
agree on lives here, so there is exactly one source of truth for the schema.
"""
from __future__ import annotations

from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
LOGS_DIR = ROOT / "logs"

MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
REFERENCE_PROFILE_PATH = ARTIFACTS_DIR / "reference_profile.json"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# ----------------------------------------------------------------------------
# Schema
# ----------------------------------------------------------------------------
ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_NUMERIC_FEATURES = ["SeniorCitizen"]  # already 0/1 in the source data
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
# Engineered inside the sklearn pipeline (so it is identical at inference time)
ENGINEERED_FEATURES = ["avg_monthly_spend", "charge_ratio", "num_services"]

RAW_FEATURES = NUMERIC_FEATURES + BINARY_NUMERIC_FEATURES + CATEGORICAL_FEATURES

SERVICE_COLS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # fraction of the *full* dataset

# ----------------------------------------------------------------------------
# Business cost model (used to tune the decision threshold)
# A missed churner (FN) loses ~ several months of revenue; a false alarm (FP)
# costs one retention offer. Ratio 5:1 is a common, conservative assumption.
# ----------------------------------------------------------------------------
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0
TARGET_PRECISION = 0.60  # for the Recall@Precision metric

# ----------------------------------------------------------------------------
# Drift monitoring thresholds (PSI rule of thumb)
# ----------------------------------------------------------------------------
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_PVALUE_ALERT = 0.01

MODEL_VERSION = "1.0.0"

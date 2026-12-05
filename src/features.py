"""Phase 2 - the preprocessing pipeline.

All learned transforms live inside ONE sklearn Pipeline that is fitted on the
training partition only and serialized together with the model. The serving
layer therefore cannot drift from training-time preprocessing ("training /
serving skew"), and validation, test and inference data are only ever
``transform``-ed, never ``fit``-ed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-local feature engineering.

    * avg_monthly_spend = TotalCharges / tenure (spend history per month)
    * charge_ratio      = MonthlyCharges / avg_monthly_spend (recent price rise > 1)
    * num_services      = count of add-on services the customer has
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        tenure = pd.to_numeric(X["tenure"], errors="coerce")
        total = pd.to_numeric(X["TotalCharges"], errors="coerce")
        monthly = pd.to_numeric(X["MonthlyCharges"], errors="coerce")
        safe_tenure = tenure.where(tenure > 0)
        X["avg_monthly_spend"] = total / safe_tenure
        X["charge_ratio"] = monthly / X["avg_monthly_spend"].where(X["avg_monthly_spend"] > 0)
        X["num_services"] = (X[config.SERVICE_COLS] == "Yes").sum(axis=1).astype(float)
        X = X.replace([np.inf, -np.inf], np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else config.RAW_FEATURES
        return np.array(base + config.ENGINEERED_FEATURES)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric columns to the [q_low, q_high] range seen in TRAINING data.

    Bounds are learned in ``fit`` (train only) so extreme inference-time values
    (e.g. MonthlyCharges = 1e6) cannot push the model into unseen territory.
    """

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.q_low, axis=0)
        self.upper_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features)


NUMERIC_COLS = config.NUMERIC_FEATURES + config.ENGINEERED_FEATURES


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Feature engineering + column-wise imputation / clipping / scaling / encoding.

    ``scale_numeric`` matters for linear models; trees ignore it but it is
    harmless, so both models share the exact same preprocessing code path.
    """
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("clip", OutlierClipper()),
    ]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown="ignore": an unseen category becomes an all-zero
            # one-hot vector instead of crashing the service.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    columns = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_COLS),
            ("bin", SimpleImputer(strategy="most_frequent"), config.BINARY_NUMERIC_FEATURES),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])

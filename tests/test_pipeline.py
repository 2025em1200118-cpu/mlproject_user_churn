"""Leakage and split-integrity tests."""
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import clean, load_raw, split, xy
from src.features import FeatureEngineer, build_preprocessor


def _splits():
    return split(clean(load_raw()))


def test_split_sizes_and_no_id_overlap():
    train, val, test = _splits()
    ids = [set(p[config.ID_COL]) for p in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    total = len(train) + len(val) + len(test)
    assert abs(len(test) / total - config.TEST_SIZE) < 0.01


def test_split_is_stratified():
    train, val, test = _splits()
    rates = [p[config.TARGET_COL].mean() for p in (train, val, test)]
    assert max(rates) - min(rates) < 0.01


def test_split_is_deterministic():
    a, _, _ = _splits()
    b, _, _ = _splits()
    assert a[config.ID_COL].tolist() == b[config.ID_COL].tolist()


def test_preprocessor_statistics_come_from_train_only():
    train, val, _ = _splits()
    X_tr, _ = xy(train)
    X_va, _ = xy(val)
    prep = build_preprocessor(scale_numeric=True).fit(X_tr)
    num = prep.named_steps["columns"].named_transformers_["num"]
    engineered = FeatureEngineer().transform(X_tr)
    # Imputer medians equal TRAIN medians
    expected_median = engineered["TotalCharges"].median()
    assert np.isclose(num.named_steps["impute"].statistics_[2], expected_median)
    # Refitting on train+val would change the statistics -> proves val was not used
    prep_leaky = build_preprocessor(scale_numeric=True).fit(pd.concat([X_tr, X_va]))
    leaky_mean = prep_leaky.named_steps["columns"].named_transformers_["num"].named_steps["scale"].mean_
    assert not np.allclose(num.named_steps["scale"].mean_, leaky_mean)


def test_unseen_category_does_not_crash_transform():
    train, _, _ = _splits()
    X_tr, _ = xy(train)
    prep = build_preprocessor().fit(X_tr)
    row = X_tr.iloc[[0]].copy()
    row["Contract"] = "Ten year"
    out = prep.transform(row)
    assert np.isfinite(out).all()


def test_feature_engineer_handles_zero_tenure():
    df = pd.DataFrame([{c: "No" for c in config.CATEGORICAL_FEATURES}])
    df["tenure"], df["MonthlyCharges"], df["TotalCharges"], df["SeniorCitizen"] = 0, 50.0, np.nan, 0
    out = FeatureEngineer().transform(df)
    assert np.isnan(out["avg_monthly_spend"].iloc[0])  # NaN, not inf -> imputed later

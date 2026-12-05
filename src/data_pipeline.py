"""Phase 1 - ingestion, cleaning and leak-free splitting.

Run:  python -m src.data_pipeline

Design notes
------------
* Cleaning here is *row-local only* (type casting, target mapping). Nothing in
  this module learns a statistic from the data, so it cannot leak information
  across partitions. Every learned transform (imputation, scaling, encoding,
  clipping) lives in the sklearn Pipeline in ``src/features.py`` and is fitted
  on the training partition only.
* The Telco dataset is a cross-sectional snapshot with no event timestamps, so
  a time-cutoff split is not possible. The target is imbalanced (~26.5%
  churners), so we use a *stratified* 70/15/15 split to keep the class ratio
  identical in train / validation / test.
"""
from __future__ import annotations

import argparse
import logging
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config

logger = logging.getLogger(__name__)


def fetch_raw_data(force: bool = False) -> None:
    """Download the public IBM Telco churn CSV if it is not already on disk."""
    path = config.RAW_DATA_PATH
    if path.exists() and not force:
        logger.info("Raw data already present at %s", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading dataset from %s", config.DATA_URL)
    urllib.request.urlretrieve(config.DATA_URL, path)
    logger.info("Saved to %s", path)


def load_raw(path=config.RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        fetch_raw_data()
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-local cleaning only (no statistics are learned here)."""
    df = df.copy()
    # TotalCharges is stored as text; 11 brand-new customers have " " -> NaN.
    # They are left as NaN and imputed by the pipeline's (train-fitted) imputer.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = (df[config.TARGET_COL].str.strip() == "Yes").astype(int)
    # Drop exact duplicate customers (none expected, but guards future data drops)
    df = df.drop_duplicates(subset=[config.ID_COL]).reset_index(drop=True)
    return df


def split(df: pd.DataFrame):
    """Stratified train / validation / test split (70 / 15 / 15)."""
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET_COL],
        random_state=config.RANDOM_STATE,
    )
    val_fraction_of_remaining = config.VAL_SIZE / (1 - config.TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=val_fraction_of_remaining,
        stratify=train_val[config.TARGET_COL],
        random_state=config.RANDOM_STATE,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def xy(df: pd.DataFrame):
    """Split a frame into (features, target). The ID column is not a feature."""
    return df[config.RAW_FEATURES], df[config.TARGET_COL]


def run() -> dict:
    df = clean(load_raw())
    train, val, test = split(df)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(config.PROCESSED_DIR / f"{name}.csv", index=False)

    # Unlabeled "unseen" file for the batch CLI demo (test rows without target)
    test.drop(columns=[config.TARGET_COL]).to_csv(
        config.PROCESSED_DIR / "unseen_customers.csv", index=False
    )

    summary = {
        name: {"rows": len(part), "churn_rate": round(float(part[config.TARGET_COL].mean()), 4)}
        for name, part in [("train", train), ("val", val), ("test", test)]
    }
    logger.info("Split summary: %s", summary)
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Fetch, clean and split the churn dataset")
    parser.add_argument("--fetch-only", action="store_true", help="Only download the raw CSV")
    parser.add_argument("--force", action="store_true", help="Re-download even if present")
    args = parser.parse_args()
    fetch_raw_data(force=args.force)
    if not args.fetch_only:
        print(run())

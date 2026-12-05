"""Artifact integrity, API behaviour, batch CLI, fallback and drift tests."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from serving.inference import ChurnPredictor
from src import config
from src.monitoring.drift import build_reference_profile, drift_report, psi, simulate_drift


# ----------------------------------------------------------------- artifact
def test_artifact_bundle_contents():
    bundle = joblib.load(config.MODEL_PATH)
    for key in ["pipeline", "threshold", "model_version", "raw_features"]:
        assert key in bundle
    assert 0 < bundle["threshold"] < 1


def test_predictions_valid_and_deterministic():
    p = ChurnPredictor()
    df = pd.read_csv(config.PROCESSED_DIR / "unseen_customers.csv").head(200)
    a, b = p.predict_frame(df), p.predict_frame(df)
    assert a["churn_probability"].between(0, 1).all()
    assert np.allclose(a["churn_probability"], b["churn_probability"])
    assert (a[config.ID_COL].values == df[config.ID_COL].values).all()


def test_test_set_performance_beats_baseline():
    m = json.loads(config.METRICS_PATH.read_text())
    prod = m["results"][m["production_model"]]["test"]["pr_auc"]
    heuristic = m["results"]["Heuristic (contract x tenure)"]["test"]["pr_auc"]
    assert prod > heuristic


# ---------------------------------------------------------------------- API
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_ok(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "model" and 0 <= body["churn_probability"] <= 1
    assert body["churn_prediction"] == int(body["churn_probability"] >= body["threshold"])


def test_predict_malformed_rejected(client, valid_payload):
    valid_payload["tenure"] = -3
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 422 and r.json()["errors"][0]["field"] == "tenure"


def test_predict_unseen_and_outlier_warn(client, valid_payload):
    valid_payload["PaymentMethod"] = "Crypto wallet"
    valid_payload["MonthlyCharges"] = 50_000
    body = client.post("/predict", json=valid_payload).json()
    assert any(w.startswith("unseen_category") for w in body["warnings"])
    assert any(w.startswith("out_of_range") for w in body["warnings"])


def test_batch_endpoint(client, valid_payload):
    r = client.post("/predict/batch", json={"records": [valid_payload] * 5})
    assert r.status_code == 200 and r.json()["n_records"] == 5


def test_fallback_when_model_fails(client, valid_payload, monkeypatch):
    monkeypatch.setenv("FORCE_FALLBACK", "1")
    body = client.post("/predict", json=valid_payload).json()
    assert body["source"] == "fallback"
    assert client.get("/health").json()["status"] == "degraded"


def test_fallback_when_artifact_missing(tmp_path):
    p = ChurnPredictor(model_path=tmp_path / "missing.joblib")
    out = p.predict_frame(pd.read_csv(config.PROCESSED_DIR / "unseen_customers.csv").head(5))
    assert not p.model_loaded and (out["source"] == "fallback").all()


# -------------------------------------------------------------------- batch
def test_batch_cli(tmp_path):
    from serving.predict_batch import main
    out = tmp_path / "preds.csv"
    code = main(["--input", str(config.PROCESSED_DIR / "unseen_customers.csv"),
                 "--output", str(out), "--chunk-size", "300"])
    assert code == 0
    res = pd.read_csv(out)
    assert len(res) == len(pd.read_csv(config.PROCESSED_DIR / "unseen_customers.csv"))
    assert res[config.ID_COL].is_unique


def test_batch_cli_missing_file(tmp_path):
    from serving.predict_batch import main
    assert main(["--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.csv")]) == 2


# -------------------------------------------------------------------- drift
def test_psi_properties():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0, abs=1e-9)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_drift_detects_simulated_shift():
    train = pd.read_csv(config.PROCESSED_DIR / "train.csv")
    test = pd.read_csv(config.PROCESSED_DIR / "test.csv")
    profile = build_reference_profile(train[config.RAW_FEATURES])
    clean_report = drift_report(profile, test)
    drifted_report = drift_report(profile, simulate_drift(test))
    assert clean_report["n_features_alert"] == 0
    assert drifted_report["retraining_triggered"]

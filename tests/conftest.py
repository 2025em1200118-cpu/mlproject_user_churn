import copy
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["PREDICTION_LOG"] = "off"

from src import config  # noqa: E402


def pytest_sessionstart(session):
    """Train once if the artifacts are missing (fresh clone without artifacts)."""
    if not config.MODEL_PATH.exists() or not (config.PROCESSED_DIR / "test.csv").exists():
        from src import data_pipeline, train
        data_pipeline.run()
        train.main()


@pytest.fixture
def valid_payload():
    from serving.schemas import CustomerFeatures
    return copy.deepcopy(CustomerFeatures.model_config["json_schema_extra"]["example"])


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from serving.app import app
    with TestClient(app) as c:
        yield c

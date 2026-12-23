from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from app.main import app, load_model_bundle
from app.model import DEFAULT_DATA_PATH, train_model


@pytest.fixture(scope="session")
def trained_model_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    model_path = tmp_path_factory.mktemp("models") / "churn_model.joblib"
    train_model(DEFAULT_DATA_PATH, model_path)
    return model_path


@pytest.fixture
def api_client(
    monkeypatch: pytest.MonkeyPatch,
    trained_model_path: Path,
) -> Iterator[TestClient]:
    monkeypatch.setenv("MODEL_PATH", str(trained_model_path))
    load_model_bundle.cache_clear()
    with TestClient(app) as client:
        yield client
    load_model_bundle.cache_clear()

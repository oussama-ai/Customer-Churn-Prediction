from __future__ import annotations

from pathlib import Path
from typing import Iterator
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.main import app, load_model_bundle
from app.model import ARTIFACTS_DIRECTORY, DEFAULT_DATA_PATH, train_model


@pytest.fixture(scope="session")
def trained_model_path() -> Iterator[Path]:
    model_directory = ARTIFACTS_DIRECTORY / f"pytest-{uuid4().hex}"
    model_path = model_directory / "churn_model.joblib"
    try:
        train_model(DEFAULT_DATA_PATH, model_path)
        yield model_path
    finally:
        if model_path.exists():
            model_path.unlink()
        if model_directory.is_dir():
            model_directory.rmdir()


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

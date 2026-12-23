from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import load_model_bundle

SAMPLE_CUSTOMER = {
    "gender": "Female",
    "senior_citizen": "No",
    "partner": "Yes",
    "dependents": "No",
    "tenure_months": 12,
    "phone_service": "Yes",
    "multiple_lines": "No",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "online_backup": "Yes",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "streaming_movies": "No",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 79.85,
    "total_charges": 958.2,
}


def test_health_endpoint(api_client: TestClient) -> None:
    response = api_client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_uses_trained_model(api_client: TestClient) -> None:
    response = api_client.post("/predict", json=SAMPLE_CUSTOMER)
    result = response.json()

    assert response.status_code == 200
    assert result["prediction"] in {"Yes", "No"}
    assert 0 <= result["probability"] <= 1
    assert result["model_version"] == "1.0.0"


def test_predict_rejects_missing_invalid_and_extra_inputs(api_client: TestClient) -> None:
    missing = dict(SAMPLE_CUSTOMER)
    del missing["gender"]
    invalid = {**SAMPLE_CUSTOMER, "contract": "Lifetime"}
    incompatible = {**SAMPLE_CUSTOMER, "internet_service": "No"}
    extra = {**SAMPLE_CUSTOMER, "churn_score": 99}

    assert api_client.post("/predict", json=missing).status_code == 422
    assert api_client.post("/predict", json=invalid).status_code == 422
    assert api_client.post("/predict", json=incompatible).status_code == 422
    assert api_client.post("/predict", json=extra).status_code == 422


def test_predict_without_model_returns_service_unavailable(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODEL_PATH", "missing-model.joblib")
    load_model_bundle.cache_clear()

    response = api_client.post("/predict", json=SAMPLE_CUSTOMER)

    assert response.status_code == 503
    assert "Run `python -m app.train` first" in response.json()["detail"]

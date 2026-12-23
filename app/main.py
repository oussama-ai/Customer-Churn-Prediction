from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from app.model import DEFAULT_MODEL_PATH
from app.schemas import CustomerFeatures, PredictionResponse

app = FastAPI(title="Customer Churn Prediction API", version="1.0.0")
FRONTEND_PATH = Path(__file__).parent / "static" / "index.html"


@lru_cache(maxsize=4)
def load_model_bundle(model_path: str) -> dict[str, Any]:
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found at {path}. Run `python -m app.train` first.")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle or "model_version" not in bundle:
        raise ValueError(f"Model artifact at {path} has an invalid format")
    return bundle


def get_model_bundle() -> dict[str, Any]:
    model_path = os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    return load_model_bundle(model_path)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures) -> PredictionResponse:
    try:
        bundle = get_model_bundle()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    features = pd.DataFrame([customer.to_model_features()])
    pipeline = bundle["pipeline"]
    predicted_class = int(pipeline.predict(features)[0])
    classes = list(pipeline.classes_)
    churn_probability = float(pipeline.predict_proba(features)[0][classes.index(1)])
    return PredictionResponse(
        prediction="Yes" if predicted_class == 1 else "No",
        probability=churn_probability,
        model_version=str(bundle["model_version"]),
    )

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, prepare_data

MODEL_VERSION = "1.0.0"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"
ARTIFACTS_DIRECTORY = PROJECT_ROOT / "artifacts"
DEFAULT_DATA_PATH = Path("data/Telco_customer_churn.xlsx")
DEFAULT_MODEL_PATH = Path("artifacts/churn_model.joblib")


def _resolve_training_path(path: Path, allowed_directory: Path, label: str) -> Path:
    allowed_root = allowed_directory.resolve()
    if allowed_root != allowed_directory:
        raise ValueError(f"{label} directory must not be a symlink")

    candidate = path if path.is_absolute() else PROJECT_ROOT / path
    resolved = candidate.resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as error:
        raise ValueError(f"{label} path must be inside {allowed_root}") from error
    return resolved


def build_pipeline() -> Pipeline:
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical, CATEGORICAL_FEATURES),
            ("numeric", numeric, NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, Any]:
    data_path = _resolve_training_path(data_path, DATA_DIRECTORY, "Dataset")
    model_path = _resolve_training_path(model_path, ARTIFACTS_DIRECTORY, "Model output")
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    frame = pd.read_excel(data_path)
    features, target = prepare_data(frame)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    metrics: dict[str, Any] = {
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
    }

    bundle = {
        "pipeline": pipeline,
        "model_version": MODEL_VERSION,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return metrics


def format_metrics(metrics: dict[str, Any]) -> str:
    return json.dumps(metrics, indent=2)

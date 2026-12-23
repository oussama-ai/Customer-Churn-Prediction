from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]
CATEGORICAL_FEATURES = [
    "Gender",
    "Senior Citizen",
    "Partner",
    "Dependents",
    "Phone Service",
    "Multiple Lines",
    "Internet Service",
    "Online Security",
    "Online Backup",
    "Device Protection",
    "Tech Support",
    "Streaming TV",
    "Streaming Movies",
    "Contract",
    "Paperless Billing",
    "Payment Method",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
TARGET_COLUMN = "Churn Value"


def prepare_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data = frame[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    data["Total Charges"] = pd.to_numeric(data["Total Charges"], errors="coerce")
    data[TARGET_COLUMN] = pd.to_numeric(data[TARGET_COLUMN], errors="coerce")
    data = data.dropna(subset=[TARGET_COLUMN])

    if data.empty:
        raise ValueError("Dataset contains no rows with a valid churn target")
    if not data[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Churn target must contain only 0 and 1")

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN].astype("int64")
    return features, target

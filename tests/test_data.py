import pandas as pd
import pytest

from app.data import FEATURE_COLUMNS, TARGET_COLUMN, prepare_data


def test_prepare_data_selects_features_and_converts_target() -> None:
    frame = pd.DataFrame(
        [
            {**{column: "sample" for column in FEATURE_COLUMNS}, "Tenure Months": 3,
             "Monthly Charges": 40.0, "Total Charges": "120.00", TARGET_COLUMN: "1",
             "CustomerID": "excluded"},
            {**{column: "sample" for column in FEATURE_COLUMNS}, "Tenure Months": 7,
             "Monthly Charges": 60.0, "Total Charges": "not available", TARGET_COLUMN: 0,
             "CustomerID": "also excluded"},
        ]
    )

    features, target = prepare_data(frame)

    assert features.columns.tolist() == FEATURE_COLUMNS
    assert features["Total Charges"].isna().tolist() == [False, True]
    assert target.tolist() == [1, 0]


def test_prepare_data_rejects_missing_required_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        prepare_data(pd.DataFrame({TARGET_COLUMN: [1]}))


def test_prepare_data_rejects_invalid_target_values() -> None:
    frame = pd.DataFrame(
        [{**{column: "sample" for column in FEATURE_COLUMNS}, TARGET_COLUMN: 2}]
    )

    with pytest.raises(ValueError, match="only 0 and 1"):
        prepare_data(frame)

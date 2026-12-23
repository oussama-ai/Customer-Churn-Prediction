from pathlib import Path

import pytest

from app.model import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, train_model


def test_train_rejects_dataset_path_outside_data_directory() -> None:
    with pytest.raises(ValueError, match="Dataset path must be inside"):
        train_model(Path("../README.md"), DEFAULT_MODEL_PATH)


def test_train_rejects_model_output_outside_artifacts_directory() -> None:
    with pytest.raises(ValueError, match="Model output path must be inside"):
        train_model(DEFAULT_DATA_PATH, Path("../outside.joblib"))

from __future__ import annotations

import argparse
from pathlib import Path

from app.model import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, format_metrics, train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the customer churn prediction model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()

    metrics = train_model(args.data, args.output)
    print(f"Saved trained model to {args.output}")
    print(format_metrics(metrics))


if __name__ == "__main__":
    main()

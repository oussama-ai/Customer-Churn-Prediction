# Customer Churn Prediction

A small end-to-end churn prediction application built with Pandas, scikit-learn, FastAPI, and a plain HTML/CSS/JavaScript frontend. A Random Forest is trained on the IBM Telco Customer Churn data; the API loads the saved preprocessing-and-model pipeline and uses it for real predictions.

## Dataset

The supplied `data/Telco_customer_churn.xlsx` workbook contains 7,043 customer records. It is an extended version of IBM's Telco Customer Churn sample data, distributed as the [IBM Telco Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset).

If the workbook is not present in your checkout, download it from the Kaggle dataset page (sign in and accept its terms if prompted), then place `Telco_customer_churn.xlsx` in the `data/` directory. The training code uses customer service and account fields and excludes customer identifiers, geographic fields, churn score/reason, CLTV, and other outcome-derived fields to avoid target leakage.

## Project layout

| File | Purpose |
| --- | --- |
| `app/data.py` | Feature definitions, dataset validation, and feature/label preparation. |
| `app/model.py` | Preprocessing and Random Forest pipeline, train/test split, evaluation metrics, and Joblib persistence. |
| `app/train.py` | Command-line entry point for training and reporting metrics. |
| `app/schemas.py` | Typed request/response models and input validation for the API. |
| `app/main.py` | FastAPI health and prediction endpoints, plus static frontend hosting. |
| `app/static/index.html` | Browser form and JavaScript client for predictions. |
| `tests/` | Preprocessing, model artifact, and API validation tests. |
| `Dockerfile` | Installs dependencies, trains the model from the dataset, and starts the web application. |
| `.github/workflows/ci.yml` | Tests and SonarQube Cloud Quality Gate before publishing a SHA-tagged image to GHCR. |
| `sonar-project.properties` | SonarQube Cloud project and source configuration. |

## Requirements

- Python 3.10 or later
- Docker (optional, for container use)
- Kaggle account to obtain the dataset if it is not already in `data/`

## Install and train locally

From the repository root, create and activate a virtual environment.

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Train the model. The command prints precision, recall, F1-score, and a confusion matrix, and saves the fitted preprocessing and classifier pipeline to `artifacts/churn_model.joblib`.

```bash
python -m app.train
```

To supply different paths:

```bash
python -m app.train --data data/Telco_customer_churn.xlsx --output artifacts/churn_model.joblib
```

For safety, training accepts dataset files only from the project `data/` directory and saves model artifacts only under `artifacts/`. Relative paths are resolved from the repository root.

The split is stratified and reproducible. The saved artifact contains the fitted scikit-learn pipeline, model version, and evaluation metrics. The API does not generate fallback or mock predictions: train the artifact before starting the API.

## Run and test

```bash
uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000). Interactive API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

```bash
pytest
```

The CI workflow also generates a coverage report for SonarQube Cloud:

```bash
pytest --cov=app --cov-report=term-missing
```

The API also supports:

- `GET /health` — returns `{"status":"ok"}`.
- `POST /predict` — accepts customer account/service fields and returns `prediction` (`Yes` or `No`), `probability` (probability of churn), and `model_version`.

Example request:

```json
{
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
  "total_charges": 958.2
}
```

Missing fields, unknown categories, and out-of-range values are rejected with HTTP 422 and a validation detail. A missing trained model returns HTTP 503 rather than a made-up prediction.

## Docker

The image includes the workbook, trains the artifact during its build, and serves the application on port 8000:

```bash
docker build -t customer-churn-prediction .
docker run --rm --env-file .env -p 8000:8000 customer-churn-prediction
```

Create `.env` from `.env.example` before using `--env-file`. Open [http://localhost:8000](http://localhost:8000). The Docker build intentionally starts from the included dataset and creates its model inside the image. For local execution the default model path is `artifacts/churn_model.joblib`; set `MODEL_PATH` in your shell only if you saved it elsewhere.

## CI, quality gate, and image publishing

The GitHub Actions workflow runs for pull requests to `main` and pushes to `main`. It installs dependencies, trains the model, runs Pytest, submits the SonarQube Cloud analysis, and waits for a passing Quality Gate. Only after that validation job succeeds on a push to `main` does a separate job build and push `ghcr.io/<owner>/<repository>:<full-commit-sha>`. It does not publish `latest`.

Configure these repository settings before enabling the workflow:

- GitHub Actions secret `SONAR_TOKEN`.
- GitHub Actions variables `SONAR_ORGANIZATION` and `SONAR_PROJECT_KEY`, matching the SonarQube Cloud project.
- Enable GitHub Actions package write permissions if the repository's organization policy requires it. The workflow uses the built-in `GITHUB_TOKEN` for GHCR and grants `packages: write` only to the publishing job.

If your production branch is not `main`, update the workflow branch filters and publishing condition. Never put credentials in `.env.example` or commit a real `.env`.

# TriageAI — Automated Flaky Test & Bug Severity Predictor


TriageAI classifies failing CI tests as either **FLAKY** or **REAL_BUG** and explains every prediction using per-feature **SHAP** contributions.

## Architecture Overview

- **ML Pipeline (`src/ml/`)**
  - `data_loader.py`: Generates a reproducible imbalanced CI failure dataset (`data/raw/test_runs.csv`, 2,000 rows, 12% flaky) with timing, failure-history, git-diff, error-signature, and retry signals.
  - `train.py`: Performs an 80/20 stratified split, applies **SMOTE** solely to the training split, trains an **XGBoost** (`XGBClassifier`), logs metrics and artifacts to **MLflow**, and exports `models/xgb_flaky_model.json`.
  - `predict.py`: Loads the trained model and uses `shap.TreeExplainer` to output `prediction`, `flaky_probability`, and the top 3 `top_reasons`.
- **Backend API & Persistence (`src/api/`)**
  - `main.py`: **FastAPI** service with Pydantic validation (`GET /health`, `POST /predict`, `GET /history`).
  - `db.py`: Lightweight **SQLite** logger (`triage_history.db`) storing predictions and SHAP explanations.
- **Dashboard & CLI (`src/ui/`, `src/cli/`)**
  - `src/ui/app.py`: **Streamlit** dashboard with quick-fill presets, live API health indicator, local model fallback, Altair SHAP bar charts, and triage history table.
  - `src/cli/main.py`: **Typer** + Rich CLI for terminal predictions (`predict`).
- **Production Tooling**
  - **Pytest** unit and integration suite (`tests/`) with coverage reporting.
  - **Docker** & **Docker Compose** (`api` on `:8000`, `ui` on `:8501`).
  - **GitHub Actions CI** (`.github/workflows/ci.yml`) running `pytest --cov=src --cov-report=term-missing` on pushes and PRs to `main`.

## Project Structure

```text
Triage_AI/
├── .github/workflows/ci.yml   # GitHub Actions CI pipeline
├── data/
│   ├── raw/                   # Raw/synthetic test-run datasets
│   └── processed/             # Reserved for processed datasets
├── models/
│   └── xgb_flaky_model.json   # Trained XGBoost model artifact
├── src/
│   ├── api/                   # FastAPI app & SQLite history helper
│   ├── cli/                   # Typer CLI commands
│   ├── ml/                    # Dataset generation, training, and SHAP inference
│   └── ui/                    # Streamlit dashboard
├── tests/                     # Pytest unit & integration tests
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── README.md
└── requirements.txt
```

## Local Setup

1. Create and activate the virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Upgrade `pip` and install dependencies (on macOS, install OpenMP for XGBoost via `brew install libomp`):

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Configure environment variables (optional for future GitHub integration):

   ```bash
   cp .env.example .env
   ```

## Running Locally

### 1. Regenerate Data & Retrain Model (Optional — `models/xgb_flaky_model.json` is included)

```bash
python -m src.ml.data_loader
python -m src.ml.train
```

### 2. Start the FastAPI Backend

```bash
uvicorn src.api.main:app --reload
```

API docs are available at `http://127.0.0.1:8000/docs`.

### 3. Start the Streamlit Dashboard

```bash
streamlit run src/ui/app.py
```

Open `http://localhost:8501` in your browser.

### 4. Run the Typer CLI

```bash
python -m src.cli.main predict \
  --test-name tests/e2e/test_checkout.py::test_timeout \
  --duration 42.5 \
  --avg-duration 14.0 \
  --fail-rate 0.36 \
  --no-git-touched \
  --timeout \
  --network \
  --no-assertion \
  --retries 3
```

## Running with Docker Compose

Build and start both the FastAPI backend (`:8000`) and Streamlit UI (`:8501`):

```bash
docker compose up --build
```

Stop the containers:

```bash
docker compose down
```

## Running Tests & Coverage

```bash
pytest --cov=src --cov-report=term-missing
```

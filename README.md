# TriageAI

Automated Flaky Test & Bug Severity Predictor built with FastAPI, Streamlit, XGBoost, SHAP, SQLite, MLflow, Pytest, and Docker.

## Project Structure

```text
Triage_AI/
├── data/
│   ├── raw/            # Raw datasets and ingested issue/test logs
│   └── processed/      # Cleaned and feature-engineered datasets
├── src/
│   ├── api/            # FastAPI backend endpoints and schemas
│   ├── cli/            # Typer CLI commands
│   ├── ml/             # Training, evaluation, SHAP explainability, and MLflow tracking
│   └── ui/             # Streamlit dashboard
├── tests/              # Pytest unit and integration tests
├── .env.example        # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Setup

1. Create and activate the virtual environment:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Upgrade `pip` and install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

   Then add your `GITHUB_TOKEN` value to `.env`.

"""Model training, SMOTE resampling, evaluation, and MLflow logging for TriageAI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# Silence MLflow's optional agent-hint stdout message during CLI/API runs
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.ml.data_loader import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_dataset,
)

DEFAULT_EXPERIMENT_NAME = "triageai-flaky-predictor"


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def evaluate_classifier(
    model: XGBClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute Precision, Recall, F1-score, and ROC-AUC on the test set."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    }


def train_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train XGBClassifier with SMOTE on training split and log to local MLflow."""
    df = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_dataset(df, test_size=0.2, random_state=random_state)

    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    xgb_params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.06,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "eval_metric": "logloss",
        "random_state": random_state,
    }
    model = XGBClassifier(**xgb_params)
    model.fit(X_train_resampled, y_train_resampled)

    metrics = evaluate_classifier(model, X_test, y_test)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    tracking_db = PROJECT_ROOT / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{tracking_db}")
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=mlruns_dir.as_uri())
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="xgb-smote-baseline") as run:
        mlflow.log_params(
            {
                **xgb_params,
                "test_size": 0.2,
                "smote_applied": True,
                "train_rows_before_smote": len(X_train),
                "train_rows_after_smote": len(X_train_resampled),
                "test_rows": len(X_test),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        run_id = run.info.run_id

    return {
        "metrics": metrics,
        "model_path": str(model_path),
        "mlflow_run_id": run_id,
        "train_rows_before_smote": len(X_train),
        "train_rows_after_smote": len(X_train_resampled),
        "test_rows": len(X_test),
    }


if __name__ == "__main__":
    summary = train_model()
    print(
        f"Training complete (train={summary['train_rows_before_smote']} -> "
        f"SMOTE={summary['train_rows_after_smote']}, test={summary['test_rows']})"
    )
    print(f"Model saved to: {summary['model_path']}")
    print(f"MLflow run ID: {summary['mlflow_run_id']}")
    print("Evaluation metrics on untouched test set:")
    for name, value in summary["metrics"].items():
        print(f"  {name}: {value:.4f}")

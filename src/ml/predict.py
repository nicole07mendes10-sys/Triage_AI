"""Inference and SHAP explainability for TriageAI flaky-test predictions."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.ml.data_loader import DEFAULT_MODEL_PATH, FEATURE_COLUMNS


class FlakyTestPredictor:
    """Loads the trained XGBoost classifier and generates SHAP-explained predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        threshold: float = 0.5,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. Run `python -m src.ml.train` first."
            )
        self.model_path = model_path
        self.threshold = threshold
        self.model = XGBClassifier()
        self.model.load_model(str(model_path))
        self.explainer = shap.TreeExplainer(self.model)

    def _prepare_dataframe(self, test_failure: dict[str, Any]) -> pd.DataFrame:
        """Validate input keys, derive duration_ratio if omitted, and align column order."""
        payload = dict(test_failure)
        if "duration_ratio" not in payload and {
            "duration_sec",
            "avg_duration_sec",
        }.issubset(payload):
            avg_duration = float(payload["avg_duration_sec"])
            payload["duration_ratio"] = float(payload["duration_sec"]) / max(avg_duration, 1e-6)

        missing = [col for col in FEATURE_COLUMNS if col not in payload]
        if missing:
            raise ValueError(f"Missing required feature(s): {', '.join(missing)}")

        row = {col: float(payload[col]) for col in FEATURE_COLUMNS}
        return pd.DataFrame([row], columns=FEATURE_COLUMNS)

    def _extract_shap_row(self, X: pd.DataFrame) -> np.ndarray:
        """Normalize TreeExplainer output to a 1D array matching FEATURE_COLUMNS."""
        raw_values = self.explainer.shap_values(X)
        if isinstance(raw_values, list):
            arr = np.asarray(raw_values[-1])
        else:
            arr = np.asarray(raw_values)

        if arr.ndim == 3:
            # Binary classifiers may return shape (n_samples, n_features, 2)
            return arr[0, :, -1]
        if arr.ndim == 2:
            return arr[0]
        return arr

    def predict(self, test_failure: dict[str, Any], top_k: int = 3) -> dict[str, Any]:
        """Predict whether a test failure is FLAKY or REAL_BUG with top SHAP reasons."""
        X = self._prepare_dataframe(test_failure)
        flaky_prob = float(self.model.predict_proba(X)[0, 1])
        prediction = "FLAKY" if flaky_prob >= self.threshold else "REAL_BUG"

        shap_row = self._extract_shap_row(X)
        contributions = []
        for idx, feature in enumerate(FEATURE_COLUMNS):
            shap_val = float(shap_row[idx])
            raw_val = float(X.iloc[0, idx])
            contributions.append(
                {
                    "feature": feature,
                    "value": int(raw_val) if raw_val.is_integer() else round(raw_val, 4),
                    "shap_value": round(shap_val, 4),
                    "direction": "toward_flaky" if shap_val >= 0 else "toward_real_bug",
                }
            )

        top_reasons = sorted(
            contributions,
            key=lambda item: abs(item["shap_value"]),
            reverse=True,
        )[:top_k]

        return {
            "prediction": prediction,
            "flaky_probability": round(flaky_prob, 4),
            "top_reasons": top_reasons,
        }


@lru_cache(maxsize=4)
def get_predictor(model_path: str = str(DEFAULT_MODEL_PATH)) -> FlakyTestPredictor:
    """Return a cached FlakyTestPredictor instance for the given model path."""
    return FlakyTestPredictor(model_path=Path(model_path))


def predict_failure(
    test_failure: dict[str, Any],
    model_path: Path = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> dict[str, Any]:
    """Convenience function to score a single test-failure dictionary."""
    predictor = get_predictor(str(model_path))
    return predictor.predict(test_failure, top_k=top_k)


if __name__ == "__main__":
    sample_flaky = {
        "duration_sec": 42.5,
        "avg_duration_sec": 14.0,
        "historical_fail_rate": 0.36,
        "git_diff_touched": 0,
        "has_timeout_error": 1,
        "has_network_error": 1,
        "has_assertion_error": 0,
        "retry_count": 3,
    }
    sample_real_bug = {
        "duration_sec": 9.8,
        "avg_duration_sec": 9.5,
        "historical_fail_rate": 0.02,
        "git_diff_touched": 1,
        "has_timeout_error": 0,
        "has_network_error": 0,
        "has_assertion_error": 1,
        "retry_count": 0,
    }

    print("Sample 1 (expected FLAKY):")
    print(json.dumps(predict_failure(sample_flaky), indent=2))
    print("\nSample 2 (expected REAL_BUG):")
    print(json.dumps(predict_failure(sample_real_bug), indent=2))

"""Unit tests for TriageAI data generation and SHAP inference."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import pytest

from src.ml.data_loader import FEATURE_COLUMNS, TARGET_COLUMN, generate_dataset
from src.ml.predict import FlakyTestPredictor, predict_failure


def test_generate_dataset_schema_and_balance() -> None:
    df = generate_dataset(n_samples=500, flaky_ratio=0.12, seed=42)

    assert len(df) == 500
    assert list(df.columns) == [*FEATURE_COLUMNS, TARGET_COLUMN]
    assert not df.isna().any().any()
    assert int(df[TARGET_COLUMN].sum()) == 60

    binary_cols = [
        "git_diff_touched",
        "has_timeout_error",
        "has_network_error",
        "has_assertion_error",
        TARGET_COLUMN,
    ]
    for col in binary_cols:
        assert set(df[col].unique()).issubset({0, 1})


@pytest.mark.parametrize("bad_ratio", [0.0, 1.0, -0.2, 1.5])
def test_generate_dataset_invalid_ratio(bad_ratio: float) -> None:
    with pytest.raises(ValueError, match="flaky_ratio"):
        generate_dataset(n_samples=100, flaky_ratio=bad_ratio)


def test_predictor_output_schema_and_shap_reasons() -> None:
    predictor = FlakyTestPredictor()

    flaky_sample = {
        "duration_sec": 42.5,
        "avg_duration_sec": 14.0,
        "duration_ratio": 3.0357,
        "historical_fail_rate": 0.36,
        "git_diff_touched": 0,
        "has_timeout_error": 1,
        "has_network_error": 1,
        "has_assertion_error": 0,
        "retry_count": 3,
    }
    bug_sample = {
        "duration_sec": 9.8,
        "avg_duration_sec": 9.5,
        "duration_ratio": 1.0316,
        "historical_fail_rate": 0.02,
        "git_diff_touched": 1,
        "has_timeout_error": 0,
        "has_network_error": 0,
        "has_assertion_error": 1,
        "retry_count": 0,
    }

    for sample, expected_label in [(flaky_sample, "FLAKY"), (bug_sample, "REAL_BUG")]:
        result = predictor.predict(sample)
        assert set(result.keys()) == {"prediction", "flaky_probability", "top_reasons"}
        assert result["prediction"] == expected_label
        assert 0.0 <= result["flaky_probability"] <= 1.0

        reasons = result["top_reasons"]
        assert len(reasons) == 3
        abs_shaps = [abs(r["shap_value"]) for r in reasons]
        assert abs_shaps == sorted(abs_shaps, reverse=True)

        for reason in reasons:
            assert reason["feature"] in FEATURE_COLUMNS
            assert isinstance(reason["value"], (int, float))
            assert isinstance(reason["shap_value"], float)
            assert reason["direction"] in {"toward_flaky", "toward_real_bug"}


def test_predict_failure_derives_duration_ratio_and_checks_missing() -> None:
    sample_without_ratio = {
        "duration_sec": 30.0,
        "avg_duration_sec": 10.0,
        "historical_fail_rate": 0.35,
        "git_diff_touched": 0,
        "has_timeout_error": 1,
        "has_network_error": 0,
        "has_assertion_error": 0,
        "retry_count": 2,
    }
    result = predict_failure(sample_without_ratio)
    assert result["prediction"] in {"FLAKY", "REAL_BUG"}
    assert 0.0 <= result["flaky_probability"] <= 1.0
    assert len(result["top_reasons"]) == 3

    with pytest.raises(ValueError, match="Missing required feature"):
        predict_failure({"duration_sec": 10.0})

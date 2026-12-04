"""Synthetic dataset generator and loader for TriageAI flaky-test prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_runs.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "xgb_flaky_model.json"

FEATURE_COLUMNS: list[str] = [
    "duration_sec",
    "avg_duration_sec",
    "duration_ratio",
    "historical_fail_rate",
    "git_diff_touched",
    "has_timeout_error",
    "has_network_error",
    "has_assertion_error",
    "retry_count",
]
TARGET_COLUMN = "is_flaky"


def _sample_class_rows(
    rng: np.random.Generator,
    n_rows: int,
    is_flaky: int,
) -> pd.DataFrame:
    """Generate realistic feature distributions for flaky or real-bug test runs."""
    if is_flaky == 1:
        avg_duration = np.clip(rng.lognormal(mean=2.5, sigma=0.75, size=n_rows), 0.5, 180.0)
        raw_ratio = np.clip(rng.normal(loc=1.85, scale=0.85, size=n_rows), 0.4, 6.0)
        historical_fail_rate = rng.beta(a=3.2, b=6.5, size=n_rows)
        git_diff_touched = rng.binomial(1, 0.18, size=n_rows)
        has_timeout_error = rng.binomial(1, 0.45, size=n_rows)
        has_network_error = rng.binomial(1, 0.38, size=n_rows)
        has_assertion_error = rng.binomial(1, 0.28, size=n_rows)
        retry_count = rng.choice([0, 1, 2, 3, 4], size=n_rows, p=[0.12, 0.28, 0.32, 0.20, 0.08])
    else:
        avg_duration = np.clip(rng.lognormal(mean=2.3, sigma=0.70, size=n_rows), 0.5, 180.0)
        raw_ratio = np.clip(rng.normal(loc=1.05, scale=0.28, size=n_rows), 0.3, 3.5)
        historical_fail_rate = rng.beta(a=1.2, b=18.0, size=n_rows)
        git_diff_touched = rng.binomial(1, 0.76, size=n_rows)
        has_timeout_error = rng.binomial(1, 0.06, size=n_rows)
        has_network_error = rng.binomial(1, 0.05, size=n_rows)
        has_assertion_error = rng.binomial(1, 0.80, size=n_rows)
        retry_count = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.72, 0.20, 0.06, 0.02])

    avg_duration = np.round(avg_duration, 3)
    duration_sec = np.round(avg_duration * raw_ratio, 3)
    duration_ratio = np.round(duration_sec / avg_duration, 4)

    return pd.DataFrame(
        {
            "duration_sec": duration_sec,
            "avg_duration_sec": avg_duration,
            "duration_ratio": duration_ratio,
            "historical_fail_rate": np.round(historical_fail_rate, 4),
            "git_diff_touched": git_diff_touched.astype(int),
            "has_timeout_error": has_timeout_error.astype(int),
            "has_network_error": has_network_error.astype(int),
            "has_assertion_error": has_assertion_error.astype(int),
            "retry_count": retry_count.astype(int),
            TARGET_COLUMN: np.full(n_rows, is_flaky, dtype=int),
        }
    )


def generate_dataset(
    n_samples: int = 2000,
    flaky_ratio: float = 0.12,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a reproducible, imbalanced dataset of failed test runs."""
    if not 0.0 < flaky_ratio < 1.0:
        raise ValueError("flaky_ratio must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    n_flaky = round(n_samples * flaky_ratio)
    n_real = n_samples - n_flaky

    flaky_df = _sample_class_rows(rng, n_flaky, is_flaky=1)
    real_df = _sample_class_rows(rng, n_real, is_flaky=0)

    combined = pd.concat([real_df, flaky_df], ignore_index=True)
    return combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def save_dataset(df: pd.DataFrame, output_path: Path = DEFAULT_DATA_PATH) -> Path:
    """Persist the generated dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the test-run dataset from CSV."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python -m src.ml.data_loader` first."
        )
    return pd.read_csv(data_path)


if __name__ == "__main__":
    dataset = generate_dataset()
    saved_path = save_dataset(dataset)
    flaky_count = int(dataset[TARGET_COLUMN].sum())
    real_count = len(dataset) - flaky_count
    print(f"Saved {len(dataset)} rows to {saved_path}")
    print(f"Class balance -> Real Bugs (0): {real_count}, Flaky (1): {flaky_count} ({flaky_count / len(dataset):.1%})")

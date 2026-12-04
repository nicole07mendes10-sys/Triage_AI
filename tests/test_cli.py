"""Tests for the TriageAI Typer CLI."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from typer.testing import CliRunner

from src.cli.main import app

runner = CliRunner()


def test_cli_predict_flaky() -> None:
    result = runner.invoke(
        app,
        [
            "predict",
            "--test-name",
            "tests/e2e/test_checkout.py::test_timeout",
            "--duration",
            "42.5",
            "--avg-duration",
            "14.0",
            "--fail-rate",
            "0.36",
            "--no-git-touched",
            "--timeout",
            "--network",
            "--no-assertion",
            "--retries",
            "3",
        ],
    )
    assert result.exit_code == 0
    assert "FLAKY" in result.stdout
    assert "Top 3 SHAP Reasons" in result.stdout


def test_cli_predict_real_bug() -> None:
    result = runner.invoke(
        app,
        [
            "predict",
            "--test-name",
            "tests/unit/test_pricing.py::test_discount",
            "--duration",
            "9.8",
            "--avg-duration",
            "9.5",
            "--fail-rate",
            "0.02",
            "--git-touched",
            "--no-timeout",
            "--no-network",
            "--assertion",
            "--retries",
            "0",
        ],
    )
    assert result.exit_code == 0
    assert "REAL_BUG" in result.stdout
    assert "Top 3 SHAP Reasons" in result.stdout


def test_cli_predict_invalid_fail_rate() -> None:
    result = runner.invoke(
        app,
        [
            "predict",
            "--duration",
            "10.0",
            "--avg-duration",
            "10.0",
            "--fail-rate",
            "1.5",
        ],
    )
    assert result.exit_code != 0

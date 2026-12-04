"""Tests for the TriageAI Typer CLI."""

from __future__ import annotations

import os
from subprocess import CompletedProcess

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import pytest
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


def test_cli_run_all_passed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd, capture_output=True, text=True, check=False):
        return CompletedProcess(args=cmd, returncode=0, stdout="2 passed in 0.12s", stderr="")

    monkeypatch.setattr("src.cli.main.subprocess.run", fake_run)
    result = runner.invoke(app, ["run", "tests/test_ml.py"])
    assert result.exit_code == 0
    assert "All tests passed" in result.stdout


def test_cli_run_extracts_signals_and_triages(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd, capture_output=True, text=True, check=False):
        if cmd[:2] == ["git", "diff"]:
            return CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")
        return CompletedProcess(
            args=cmd,
            returncode=1,
            stdout=(
                "FAILED tests/e2e/test_checkout.py::test_timeout - "
                "TimeoutError: ReadTimeout during network socket call\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("src.cli.main.subprocess.run", fake_run)
    result = runner.invoke(
        app,
        ["run", "tests/e2e/test_checkout.py", "--fail-rate", "0.36", "--retries", "3"],
    )
    assert result.exit_code == 0
    assert "timeout=1" in result.stdout
    assert "network=1" in result.stdout
    assert "Top 3 SHAP Reasons" in result.stdout

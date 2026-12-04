"""Typer CLI for TriageAI flaky-test triage predictions."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.ml.predict import predict_failure

app = typer.Typer(
    help="TriageAI CLI — Classify failing tests as FLAKY or REAL_BUG with SHAP explanations."
)
console = Console()


@app.callback()
def cli() -> None:
    """TriageAI command-line interface."""


@app.command("predict")
def predict(
    test_name: str = typer.Option(
        "unnamed_test",
        "--test-name",
        help="Identifier or path of the failing test.",
    ),
    duration: float = typer.Option(
        ...,
        "--duration",
        min=0.001,
        help="Observed failing run duration in seconds.",
    ),
    avg_duration: float = typer.Option(
        ...,
        "--avg-duration",
        min=0.001,
        help="Historical average duration of this test in seconds.",
    ),
    fail_rate: float = typer.Option(
        ...,
        "--fail-rate",
        min=0.0,
        max=1.0,
        help="Historical failure rate in [0.0, 1.0].",
    ),
    git_touched: bool = typer.Option(
        False,
        "--git-touched/--no-git-touched",
        help="Whether the current git diff touched this test or module.",
    ),
    timeout: bool = typer.Option(
        False,
        "--timeout/--no-timeout",
        help="Whether a timeout error occurred in the failure log.",
    ),
    network: bool = typer.Option(
        False,
        "--network/--no-network",
        help="Whether a network error occurred in the failure log.",
    ),
    assertion: bool = typer.Option(
        False,
        "--assertion/--no-assertion",
        help="Whether an assertion error occurred in the failure log.",
    ),
    retries: int = typer.Option(
        0,
        "--retries",
        min=0,
        help="Number of retries observed for this test run.",
    ),
) -> None:
    """Predict whether a test failure is FLAKY or a REAL_BUG and explain why."""
    features = {
        "duration_sec": duration,
        "avg_duration_sec": avg_duration,
        "historical_fail_rate": fail_rate,
        "git_diff_touched": int(git_touched),
        "has_timeout_error": int(timeout),
        "has_network_error": int(network),
        "has_assertion_error": int(assertion),
        "retry_count": retries,
    }

    result = predict_failure(features)
    prediction = result["prediction"]
    prob_pct = result["flaky_probability"] * 100
    border_style = "yellow" if prediction == "FLAKY" else "red"

    console.print(
        Panel(
            f"[bold]Test:[/bold] {test_name}\n"
            f"[bold]Verdict:[/bold] {prediction}\n"
            f"[bold]Flaky Probability:[/bold] {prob_pct:.2f}%",
            title="TriageAI Verdict",
            border_style=border_style,
        )
    )

    table = Table(title="Top 3 SHAP Reasons")
    table.add_column("Feature", style="cyan")
    table.add_column("Value", justify="right")
    table.add_column("SHAP Impact", justify="right")
    table.add_column("Direction", style="magenta")

    for reason in result["top_reasons"]:
        table.add_row(
            reason["feature"],
            str(reason["value"]),
            f"{reason['shap_value']:+.4f}",
            reason["direction"],
        )

    console.print(table)


if __name__ == "__main__":
    app()

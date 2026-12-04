"""Typer CLI for TriageAI flaky-test triage predictions."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.ml.predict import FlakyTestPredictor, predict_failure

app = typer.Typer(
    help="TriageAI CLI — Classify failing tests as FLAKY or REAL_BUG with SHAP explanations."
)
console = Console()

_FAILED_NODE_RE = re.compile(r"^(?:FAILED|ERROR)\s+([^\s]+)", re.MULTILINE)


def _render_verdict(test_name: str, result: dict[str, Any]) -> None:
    """Print the prediction verdict panel and top 3 SHAP reasons table."""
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


def _extract_failed_nodes(log_text: str) -> list[str]:
    """Extract failing pytest node IDs from pytest stdout/stderr."""
    return list(dict.fromkeys(_FAILED_NODE_RE.findall(log_text)))


def _get_git_touched_files() -> set[str]:
    """Return normalized relative paths modified in the working tree or index."""
    touched: set[str] = set()
    for git_args in (["git", "diff", "--name-only"], ["git", "diff", "--cached", "--name-only"]):
        proc = subprocess.run(git_args, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                cleaned = line.strip()
                if cleaned:
                    touched.add(Path(cleaned).as_posix())
    return touched


def _is_test_touched(failed_nodes: list[str], target_path: str | None, touched_files: set[str]) -> int:
    """Check whether any failing test file or target path appears in git diff."""
    if not touched_files:
        return 0

    candidates: list[str] = [node.split("::")[0] for node in failed_nodes]
    if target_path:
        candidates.append(target_path.split("::")[0])

    for candidate in candidates:
        norm = Path(candidate).as_posix().lstrip("./")
        if norm in touched_files or any(norm.endswith(f"/{t}") or t.endswith(f"/{norm}") for t in touched_files):
            return 1
    return 0


def _detect_error_signals(log_text: str) -> tuple[int, int, int]:
    """Detect timeout, network, and assertion error signatures from test output."""
    lower = log_text.lower()
    has_timeout = int(
        any(kw in lower for kw in ("timeouterror", "timed out", "timeout", "readtimeout", "connecttimeout"))
    )
    has_network = int(
        any(
            kw in lower
            for kw in (
                "connectionerror",
                "connection refused",
                "connection reset",
                "name or service not known",
                "nodename nor servname",
                "network",
                "socket",
                "dns",
            )
        )
    )
    has_assertion = int(
        any(kw in lower for kw in ("assertionerror", "e       assert", "\nassert "))
        or bool(re.search(r"\bassert\b", lower))
    )
    return has_timeout, has_network, has_assertion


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
    _render_verdict(test_name, result)


@app.command("run")
def run_tests(
    path: str | None = typer.Argument(
        None,
        help="Optional pytest path or node ID to execute and triage.",
    ),
    avg_duration: float | None = typer.Option(
        None,
        "--avg-duration",
        min=0.001,
        help="Optional baseline duration in seconds (defaults to observed duration).",
    ),
    fail_rate: float = typer.Option(
        0.05,
        "--fail-rate",
        min=0.0,
        max=1.0,
        help="Estimated historical failure rate in [0.0, 1.0].",
    ),
    retries: int = typer.Option(
        0,
        "--retries",
        min=0,
        help="Observed retry count for the run.",
    ),
) -> None:
    """Run pytest, extract failure signals automatically, and predict FLAKY vs REAL_BUG."""
    cmd = [sys.executable, "-m", "pytest"]
    if path:
        cmd.append(path)

    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    duration_sec = round(max(time.perf_counter() - start, 0.001), 3)
    combined_log = f"{proc.stdout or ''}\n{proc.stderr or ''}".strip()

    if proc.returncode == 0:
        console.print(
            Panel(
                f"[bold green]All tests passed[/bold green] in {duration_sec:.2f}s — no failures to triage.",
                title="TriageAI Run",
                border_style="green",
            )
        )
        return

    failed_nodes = _extract_failed_nodes(combined_log)
    touched_files = _get_git_touched_files()
    git_diff_touched = _is_test_touched(failed_nodes, path, touched_files)
    has_timeout, has_network, has_assertion = _detect_error_signals(combined_log)

    baseline_avg = avg_duration if avg_duration is not None else duration_sec
    features = {
        "duration_sec": duration_sec,
        "avg_duration_sec": baseline_avg,
        "historical_fail_rate": fail_rate,
        "git_diff_touched": git_diff_touched,
        "has_timeout_error": has_timeout,
        "has_network_error": has_network,
        "has_assertion_error": has_assertion,
        "retry_count": retries,
    }

    target_label = ", ".join(failed_nodes) if failed_nodes else (path or "pytest_suite")
    console.print(
        f"[bold]Pytest exited with code {proc.returncode}[/bold] in {duration_sec:.2f}s | "
        f"git_touched={git_diff_touched}, timeout={has_timeout}, "
        f"network={has_network}, assertion={has_assertion}"
    )

    predictor = FlakyTestPredictor()
    result = predictor.predict(features)
    _render_verdict(target_label, result)


if __name__ == "__main__":
    app()

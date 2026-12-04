"""Lightweight SQLite persistence for TriageAI prediction history."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_FILENAME = "triage_history.db"


def resolve_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve the SQLite database path from argument, env var, or project root."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("TRIAGE_DB_PATH")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / DEFAULT_DB_FILENAME


def init_db(db_path: Path | str | None = None) -> Path:
    """Create the triage_history table if it does not already exist."""
    resolved = resolve_db_path(db_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(resolved)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS triage_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    test_name TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    flaky_probability REAL NOT NULL,
                    top_reasons TEXT NOT NULL
                )
                """
            )
    return resolved


def log_prediction(
    test_name: str,
    prediction: str,
    flaky_probability: float,
    top_reasons: list[dict[str, Any]],
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Insert a prediction event into SQLite and return the stored record."""
    resolved = init_db(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    reasons_json = json.dumps(top_reasons)

    with closing(sqlite3.connect(resolved)) as conn:
        with conn:
            cursor = conn.execute(
                """
                INSERT INTO triage_history (
                    timestamp,
                    test_name,
                    prediction,
                    flaky_probability,
                    top_reasons
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (timestamp, test_name, prediction, flaky_probability, reasons_json),
            )
            record_id = int(cursor.lastrowid)

    return {
        "id": record_id,
        "timestamp": timestamp,
        "test_name": test_name,
        "prediction": prediction,
        "flaky_probability": flaky_probability,
        "top_reasons": top_reasons,
    }


def get_recent_history(
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent prediction records ordered newest first."""
    resolved = init_db(db_path)
    with closing(sqlite3.connect(resolved)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp, test_name, prediction, flaky_probability, top_reasons
            FROM triage_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "test_name": row["test_name"],
            "prediction": row["prediction"],
            "flaky_probability": row["flaky_probability"],
            "top_reasons": json.loads(row["top_reasons"]),
        }
        for row in rows
    ]

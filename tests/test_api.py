"""Integration tests for FastAPI endpoints and SQLite history persistence."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_triage_history.db"
    monkeypatch.setenv("TRIAGE_DB_PATH", str(db_file))
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_and_history_endpoints(client: TestClient) -> None:
    flaky_payload = {
        "test_name": "tests/e2e/test_checkout.py::test_timeout",
        "duration_sec": 42.5,
        "avg_duration_sec": 14.0,
        "historical_fail_rate": 0.36,
        "git_diff_touched": 0,
        "has_timeout_error": 1,
        "has_network_error": 1,
        "has_assertion_error": 0,
        "retry_count": 3,
    }
    bug_payload = {
        "test_name": "tests/unit/test_pricing.py::test_discount",
        "duration_sec": 9.8,
        "avg_duration_sec": 9.5,
        "historical_fail_rate": 0.02,
        "git_diff_touched": 1,
        "has_timeout_error": 0,
        "has_network_error": 0,
        "has_assertion_error": 1,
        "retry_count": 0,
    }

    r1 = client.post("/predict", json=flaky_payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["id"] == 1
    assert d1["test_name"] == flaky_payload["test_name"]
    assert d1["prediction"] == "FLAKY"
    assert 0.0 <= d1["flaky_probability"] <= 1.0
    assert len(d1["top_reasons"]) == 3

    r2 = client.post("/predict", json=bug_payload)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["id"] == 2
    assert d2["prediction"] == "REAL_BUG"
    assert len(d2["top_reasons"]) == 3

    history_resp = client.get("/history")
    assert history_resp.status_code == 200
    history = history_resp.json()
    assert history["count"] == 2
    assert [item["id"] for item in history["items"]] == [2, 1]

    limited_resp = client.get("/history", params={"limit": 1})
    assert limited_resp.status_code == 200
    assert limited_resp.json()["count"] == 1
    assert limited_resp.json()["items"][0]["id"] == 2


@pytest.mark.parametrize(
    "invalid_payload",
    [
        {
            "test_name": "tests/test_bad.py::test_negative_duration",
            "duration_sec": -1.0,
            "avg_duration_sec": 5.0,
            "historical_fail_rate": 0.1,
            "git_diff_touched": 0,
            "has_timeout_error": 0,
            "has_network_error": 0,
            "has_assertion_error": 1,
            "retry_count": 0,
        },
        {
            "test_name": "tests/test_bad.py::test_bad_rate",
            "duration_sec": 5.0,
            "avg_duration_sec": 5.0,
            "historical_fail_rate": 1.5,
            "git_diff_touched": 0,
            "has_timeout_error": 0,
            "has_network_error": 0,
            "has_assertion_error": 1,
            "retry_count": 0,
        },
        {
            "duration_sec": 5.0,
            "avg_duration_sec": 5.0,
        },
    ],
)
def test_predict_invalid_payload_returns_422(
    client: TestClient,
    invalid_payload: dict,
) -> None:
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422

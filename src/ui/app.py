"""Streamlit dashboard for TriageAI flaky-test prediction and SHAP explanations."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import altair as alt
import httpx
import pandas as pd
import streamlit as st

from src.api.db import get_recent_history
from src.ml.predict import predict_failure

DEFAULT_API_URL = os.getenv("TRIAGE_API_URL", "http://127.0.0.1:8000").rstrip("/")

PRESETS: dict[str, dict[str, Any]] = {
    "flaky": {
        "test_name": "tests/e2e/test_checkout.py::test_payment_gateway_timeout",
        "duration_sec": 42.5,
        "avg_duration_sec": 14.0,
        "historical_fail_rate": 0.36,
        "git_diff_touched": False,
        "has_timeout_error": True,
        "has_network_error": True,
        "has_assertion_error": False,
        "retry_count": 3,
    },
    "real_bug": {
        "test_name": "tests/unit/test_pricing.py::test_discount_calculation",
        "duration_sec": 9.8,
        "avg_duration_sec": 9.5,
        "historical_fail_rate": 0.02,
        "git_diff_touched": True,
        "has_timeout_error": False,
        "has_network_error": False,
        "has_assertion_error": True,
        "retry_count": 0,
    },
}


def _init_session_state() -> None:
    """Seed Streamlit session state with defaults on first load."""
    for key, value in PRESETS["flaky"].items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("used_fallback", False)


def _apply_preset(preset_key: str) -> None:
    """Populate input widgets with a chosen preset."""
    for key, value in PRESETS[preset_key].items():
        st.session_state[key] = value


def _check_api_health(api_url: str) -> tuple[bool, str]:
    """Ping FastAPI /health and return (is_online, status_detail)."""
    try:
        resp = httpx.get(f"{api_url}/health", timeout=2.0)
        resp.raise_for_status()
        data = resp.json()
        if data.get("model_loaded"):
            return True, f"Connected ({api_url})"
        return False, "API reachable, but model is not loaded."
    except httpx.HTTPError:
        return False, f"Offline ({api_url})"


def _submit_prediction(
    payload: dict[str, Any],
    api_url: str,
    api_online: bool,
) -> tuple[dict[str, Any], bool]:
    """Call FastAPI /predict when online, or fall back to local inference."""
    if api_online:
        try:
            resp = httpx.post(f"{api_url}/predict", json=payload, timeout=5.0)
            resp.raise_for_status()
            return resp.json(), False
        except httpx.HTTPError:
            pass

    features = {k: v for k, v in payload.items() if k != "test_name"}
    local_result = predict_failure(features)
    return {"test_name": payload["test_name"], **local_result}, True


def _fetch_history(api_url: str, api_online: bool) -> tuple[list[dict[str, Any]], str]:
    """Fetch recent predictions from /history or directly from local SQLite."""
    if api_online:
        try:
            resp = httpx.get(f"{api_url}/history", params={"limit": 20}, timeout=3.0)
            resp.raise_for_status()
            return resp.json().get("items", []), "API (/history)"
        except httpx.HTTPError:
            pass
    return get_recent_history(limit=20), "Local SQLite fallback"


def _render_banner(result: dict[str, Any], used_fallback: bool) -> None:
    """Render a color-coded verdict banner for the prediction."""
    prediction = result["prediction"]
    prob_pct = result["flaky_probability"] * 100
    is_flaky = prediction == "FLAKY"

    bg_color = "#FFF4E5" if is_flaky else "#FDECEA"
    border_color = "#D97706" if is_flaky else "#DC2626"
    text_color = "#92400E" if is_flaky else "#991B1B"
    label = "FLAKY TEST DETECTED" if is_flaky else "REAL BUG LIKELY"

    st.markdown(
        f"""
        <div style="
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            background-color: {bg_color};
            border-left: 6px solid {border_color};
            color: {text_color};
            margin-bottom: 1rem;
        ">
            <div style="font-size: 1.25rem; font-weight: 700;">{label}</div>
            <div style="font-size: 0.95rem; margin-top: 0.25rem;">
                Test: <code>{result['test_name']}</code> &bull;
                Flaky Probability: <strong>{prob_pct:.2f}%</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if used_fallback:
        st.info("FastAPI server was unavailable — prediction ran via local model fallback (not logged to API history).")


def _render_shap_chart(top_reasons: list[dict[str, Any]]) -> None:
    """Render a horizontal bar chart of the top 3 SHAP contributions."""
    if not top_reasons:
        st.write("No SHAP contributions available.")
        return

    chart_df = pd.DataFrame(top_reasons)
    chart_df["label"] = chart_df.apply(
        lambda row: f"{row['feature']} = {row['value']}",
        axis=1,
    )
    chart_df["abs_shap"] = chart_df["shap_value"].abs()

    chart = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("shap_value:Q", title="SHAP Contribution (log-odds)"),
            y=alt.Y("label:N", sort=alt.SortField("abs_shap", order="descending"), title="Feature"),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["toward_flaky", "toward_real_bug"],
                    range=["#D97706", "#DC2626"],
                ),
                legend=alt.Legend(title="Direction"),
            ),
            tooltip=["feature", "value", "shap_value", "direction"],
        )
        .properties(height=180)
    )
    st.altair_chart(chart, width="stretch")


def main() -> None:
    st.set_page_config(page_title="TriageAI", page_icon="🧪", layout="wide")
    _init_session_state()

    st.title("TriageAI — Flaky Test & Bug Severity Predictor")
    st.caption("XGBoost classification with SHAP explainability and SQLite triage history.")

    with st.sidebar:
        st.header("Backend Status")
        api_url = st.text_input("FastAPI URL", value=DEFAULT_API_URL).rstrip("/")
        api_online, status_detail = _check_api_health(api_url)
        if api_online:
            st.success(f"API Online: {status_detail}")
        else:
            st.warning(f"API {status_detail}")
            st.code("uvicorn src.api.main:app --reload", language="bash")
            st.caption("Local model fallback remains active while the API is offline.")

    st.subheader("Quick-Fill Presets")
    preset_col1, preset_col2, _ = st.columns([1, 1, 3])
    with preset_col1:
        st.button(
            "Sample Flaky Timeout",
            on_click=_apply_preset,
            args=("flaky",),
            width="stretch",
        )
    with preset_col2:
        st.button(
            "Sample Real Bug",
            on_click=_apply_preset,
            args=("real_bug",),
            width="stretch",
        )

    with st.form("triage_form"):
        st.subheader("Test Failure Signals")
        st.text_input("Test Name", key="test_name")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.number_input("Duration (sec)", min_value=0.01, step=0.5, key="duration_sec")
            st.number_input("Avg Duration (sec)", min_value=0.01, step=0.5, key="avg_duration_sec")
        with col2:
            st.slider("Historical Fail Rate", min_value=0.0, max_value=1.0, step=0.01, key="historical_fail_rate")
            st.number_input("Retry Count", min_value=0, step=1, key="retry_count")
        with col3:
            st.checkbox("Git Diff Touched This File/Module", key="git_diff_touched")
            st.checkbox("Timeout Error Detected", key="has_timeout_error")
            st.checkbox("Network Error Detected", key="has_network_error")
            st.checkbox("Assertion Error Detected", key="has_assertion_error")

        ratio = st.session_state["duration_sec"] / max(st.session_state["avg_duration_sec"], 1e-6)
        st.caption(f"Computed duration_ratio: **{ratio:.4f}x**")

        submitted = st.form_submit_button("Run Triage Prediction", type="primary")

    if submitted:
        payload = {
            "test_name": st.session_state["test_name"].strip() or "unnamed_test",
            "duration_sec": float(st.session_state["duration_sec"]),
            "avg_duration_sec": float(st.session_state["avg_duration_sec"]),
            "historical_fail_rate": float(st.session_state["historical_fail_rate"]),
            "git_diff_touched": int(bool(st.session_state["git_diff_touched"])),
            "has_timeout_error": int(bool(st.session_state["has_timeout_error"])),
            "has_network_error": int(bool(st.session_state["has_network_error"])),
            "has_assertion_error": int(bool(st.session_state["has_assertion_error"])),
            "retry_count": int(st.session_state["retry_count"]),
        }
        result, used_fallback = _submit_prediction(payload, api_url, api_online)
        st.session_state["last_result"] = result
        st.session_state["used_fallback"] = used_fallback

    if st.session_state["last_result"] is not None:
        st.subheader("Prediction Verdict")
        _render_banner(st.session_state["last_result"], st.session_state["used_fallback"])
        st.subheader("Top 3 SHAP Explanations")
        _render_shap_chart(st.session_state["last_result"]["top_reasons"])

    st.divider()
    st.subheader("Recent Triage History")
    history_items, source_label = _fetch_history(api_url, api_online)
    st.caption(f"Source: {source_label}")

    if history_items:
        rows = [
            {
                "Timestamp": item["timestamp"],
                "Test Name": item["test_name"],
                "Prediction": item["prediction"],
                "Flaky Prob": f"{item['flaky_probability']:.2%}",
                "Top Reason": (
                    f"{item['top_reasons'][0]['feature']} "
                    f"({item['top_reasons'][0]['shap_value']:+.4f})"
                    if item.get("top_reasons")
                    else "—"
                ),
            }
            for item in history_items
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No predictions logged yet. Run a triage prediction above to populate history.")


if __name__ == "__main__":
    main()

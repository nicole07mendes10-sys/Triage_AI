"""FastAPI backend for TriageAI flaky-test prediction and history logging."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from src.api.db import get_recent_history, init_db, log_prediction
from src.ml.predict import FlakyTestPredictor


class PredictRequest(BaseModel):
    """Input payload describing a failing test run."""

    test_name: str = Field(..., min_length=1, max_length=256)
    duration_sec: float = Field(..., gt=0)
    avg_duration_sec: float = Field(..., gt=0)
    duration_ratio: float | None = Field(default=None, gt=0)
    historical_fail_rate: float = Field(..., ge=0.0, le=1.0)
    git_diff_touched: int = Field(..., ge=0, le=1)
    has_timeout_error: int = Field(..., ge=0, le=1)
    has_network_error: int = Field(..., ge=0, le=1)
    has_assertion_error: int = Field(..., ge=0, le=1)
    retry_count: int = Field(..., ge=0)


class ShapReason(BaseModel):
    """Single SHAP feature contribution explaining the prediction."""

    feature: str
    value: float | int
    shap_value: float
    direction: Literal["toward_flaky", "toward_real_bug"]


class PredictionRecord(BaseModel):
    """Persisted prediction result returned by /predict and /history."""

    id: int
    timestamp: str
    test_name: str
    prediction: Literal["FLAKY", "REAL_BUG"]
    flaky_probability: float
    top_reasons: list[ShapReason]


class HealthResponse(BaseModel):
    """Health check response."""

    status: Literal["ok"]
    model_loaded: bool


class HistoryResponse(BaseModel):
    """Recent prediction history response."""

    count: int
    items: list[PredictionRecord]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite storage and load the ML predictor once on startup."""
    init_db()
    app.state.predictor = FlakyTestPredictor()
    yield


app = FastAPI(
    title="TriageAI API",
    description="Automated Flaky Test & Bug Severity Predictor with SHAP explainability.",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_predictor(request: Request) -> FlakyTestPredictor:
    """Retrieve the cached predictor from app state or load it on demand."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        predictor = FlakyTestPredictor()
        request.app.state.predictor = predictor
    return predictor


@app.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Return service health and model readiness."""
    try:
        predictor = _get_predictor(request)
        model_loaded = predictor is not None
    except FileNotFoundError:
        model_loaded = False
    return HealthResponse(status="ok", model_loaded=model_loaded)


@app.post("/predict", response_model=PredictionRecord)
def predict_test(payload: PredictRequest, request: Request) -> PredictionRecord:
    """Score a test failure with XGBoost + SHAP and log the result to SQLite."""
    try:
        predictor = _get_predictor(request)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features = payload.model_dump(exclude={"test_name"}, exclude_none=True)
    result = predictor.predict(features)

    stored = log_prediction(
        test_name=payload.test_name,
        prediction=result["prediction"],
        flaky_probability=result["flaky_probability"],
        top_reasons=result["top_reasons"],
    )
    return PredictionRecord(**stored)


@app.get("/history", response_model=HistoryResponse)
def read_history(limit: int = Query(default=20, ge=1, le=100)) -> HistoryResponse:
    """Return the most recent predictions stored in SQLite."""
    items = get_recent_history(limit=limit)
    return HistoryResponse(count=len(items), items=items)

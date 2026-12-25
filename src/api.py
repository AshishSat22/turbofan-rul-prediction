"""FastAPI inference service for NASA C-MAPSS FD001 RUL prediction (ONNX)."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    from .features import build_temporal_features
except ImportError:
    from features import build_temporal_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PREPROCESS_CONFIG_PATH = ARTIFACTS_DIR / "preprocess_config.json"
ONNX_MODEL_PATH = ARTIFACTS_DIR / "rul_model.onnx"

CRITICAL_THRESHOLD = 25.0
WARNING_THRESHOLD = 60.0

AlertLevel = Literal["CRITICAL", "WARNING", "NOMINAL"]


def classify_rul(predicted_rul: float) -> tuple[AlertLevel, str]:
    """Map predicted RUL (cycles) to deterministic maintenance alert tier."""
    if predicted_rul < CRITICAL_THRESHOLD:
        return "CRITICAL", "Schedule immediate inspection"
    if predicted_rul <= WARNING_THRESHOLD:
        return "WARNING", "Plan maintenance within next service window"
    return "NOMINAL", "Continue normal operation"


class CycleReading(BaseModel):
    """Single engine cycle snapshot containing active non-constant sensor readings.

    Extra fields (e.g. op_1..op_3 or dropped constant sensors from raw C-MAPSS
    rows) are ignored so full 26-column rows and minimal 15-sensor payloads both work.
    """

    model_config = ConfigDict(extra="ignore")

    cycle: int = Field(..., ge=1, description="Operational cycle index (>= 1)")
    s_2: float = Field(..., allow_inf_nan=False)
    s_3: float = Field(..., allow_inf_nan=False)
    s_4: float = Field(..., allow_inf_nan=False)
    s_6: float = Field(..., allow_inf_nan=False)
    s_7: float = Field(..., allow_inf_nan=False)
    s_8: float = Field(..., allow_inf_nan=False)
    s_9: float = Field(..., allow_inf_nan=False)
    s_11: float = Field(..., allow_inf_nan=False)
    s_12: float = Field(..., allow_inf_nan=False)
    s_13: float = Field(..., allow_inf_nan=False)
    s_14: float = Field(..., allow_inf_nan=False)
    s_15: float = Field(..., allow_inf_nan=False)
    s_17: float = Field(..., allow_inf_nan=False)
    s_20: float = Field(..., allow_inf_nan=False)
    s_21: float = Field(..., allow_inf_nan=False)


class PredictRequest(BaseModel):
    """Inference payload for a single engine's recent cycle history."""

    unit_id: int = Field(..., ge=1, description="Engine unit identifier")
    readings: list[CycleReading] = Field(
        ...,
        min_length=1,
        description="Chronological list of recent cycle sensor readings for this engine",
    )

    @field_validator("readings")
    @classmethod
    def check_unique_cycles(cls, readings: list[CycleReading]) -> list[CycleReading]:
        cycles = [r.cycle for r in readings]
        if len(cycles) != len(set(cycles)):
            raise ValueError("Duplicate cycle numbers are not allowed in readings.")
        return readings


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    model_type: str
    onnx_path: str
    n_features: int
    alert_thresholds: dict[str, float]


class PredictResponse(BaseModel):
    unit_id: int
    predicted_rul: float
    alert_level: AlertLevel
    recommended_action: str
    inference_ms: float


def load_inference_bundle(
    config_path: Path = PREPROCESS_CONFIG_PATH,
    model_path: Path = ONNX_MODEL_PATH,
) -> dict:
    """Load preprocessing config and create a single CPU ONNX Runtime session."""
    if not config_path.exists():
        raise FileNotFoundError(f"Preprocess config not found: {config_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    fe_cfg = config["feature_engineering"]
    return {
        "config": config,
        "session": session,
        "input_name": config["input_name"],
        "output_name": config["output_name"],
        "active_sensors": config["active_sensors"],
        "feature_cols": config["feature_cols"],
        "windows": tuple(int(w) for w in fe_cfg["windows"]),
        "baseline_cycles": int(fe_cfg["baseline_cycles"]),
        "slope_lag": int(fe_cfg["slope_lag"]),
        "model_version": config["winning_experiment"],
        "model_type": config["model_type"],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ONNX model and preprocessing config once at startup."""
    bundle = load_inference_bundle()
    app.state.bundle = bundle
    yield
    app.state.bundle = None


app = FastAPI(
    title="NASA C-MAPSS Jet Engine RUL Prediction API",
    version="1.0.0",
    description="ONNX-backed Remaining Useful Life inference with deterministic maintenance alerts.",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return service health, loaded model status, and version metadata."""
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None or bundle.get("session") is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=bundle["model_version"],
        model_type=bundle["model_type"],
        onnx_path=bundle["config"]["onnx_model_path"],
        n_features=len(bundle["feature_cols"]),
        alert_thresholds={
            "critical_lt": CRITICAL_THRESHOLD,
            "warning_lte": WARNING_THRESHOLD,
            "nominal_gt": WARNING_THRESHOLD,
        },
    )


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Run causal feature engineering and ONNX inference for an engine's cycle readings."""
    bundle = getattr(request.app.state, "bundle", None)
    if bundle is None or bundle.get("session") is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    rows = [r.model_dump() for r in payload.readings]
    df = pd.DataFrame(rows)
    df["unit_id"] = payload.unit_id

    feat_df = build_temporal_features(
        df,
        sensor_cols=bundle["active_sensors"],
        windows=bundle["windows"],
        baseline_cycles=bundle["baseline_cycles"],
        slope_lag=bundle["slope_lag"],
    )
    last_row = feat_df.sort_values("cycle", kind="mergesort").iloc[-1:]
    X = last_row[bundle["feature_cols"]].to_numpy(dtype=np.float64)

    t0 = time.perf_counter_ns()
    raw_out = bundle["session"].run([bundle["output_name"]], {bundle["input_name"]: X})[0]
    t1 = time.perf_counter_ns()

    inference_ms = round((t1 - t0) / 1e6, 3)
    predicted_rul = round(float(np.asarray(raw_out).reshape(-1)[0]), 2)
    alert_level, recommended_action = classify_rul(predicted_rul)

    return PredictResponse(
        unit_id=payload.unit_id,
        predicted_rul=predicted_rul,
        alert_level=alert_level,
        recommended_action=recommended_action,
        inference_ms=inference_ms,
    )

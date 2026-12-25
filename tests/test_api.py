"""End-to-end API tests for src/api.py using real FD001 engine slices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from src.api import app, classify_rul
from src.eda import SENSOR_COLS, load_cmapss_split
from src.features import build_temporal_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREPROCESS_CONFIG = json.loads(
    (PROJECT_ROOT / "artifacts" / "preprocess_config.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as tc:
        yield tc


@pytest.fixture(scope="module")
def test_df():
    return load_cmapss_split("test_FD001.txt")


def _engine_payload(test_df, unit_id: int, include_all_cols: bool = False, max_rows: int | None = None) -> dict:
    eng = test_df[test_df["unit_id"] == unit_id].sort_values("cycle")
    if max_rows is not None:
        eng = eng.iloc[:max_rows]
    cols = ["cycle", *(SENSOR_COLS if include_all_cols else PREPROCESS_CONFIG["active_sensors"])]
    return {
        "unit_id": int(unit_id),
        "readings": eng[cols].to_dict(orient="records"),
    }


def _direct_onnx_predict(test_df, unit_id: int) -> float:
    eng = test_df[test_df["unit_id"] == unit_id].sort_values("cycle")
    fe_cfg = PREPROCESS_CONFIG["feature_engineering"]
    feat_df = build_temporal_features(
        eng,
        sensor_cols=PREPROCESS_CONFIG["active_sensors"],
        windows=tuple(fe_cfg["windows"]),
        baseline_cycles=int(fe_cfg["baseline_cycles"]),
        slope_lag=int(fe_cfg["slope_lag"]),
    )
    X = feat_df.iloc[-1:][PREPROCESS_CONFIG["feature_cols"]].to_numpy(dtype=np.float64)
    session = ort.InferenceSession(
        str(PROJECT_ROOT / "artifacts" / "rul_model.onnx"),
        providers=["CPUExecutionProvider"],
    )
    out = session.run(
        [PREPROCESS_CONFIG["output_name"]],
        {PREPROCESS_CONFIG["input_name"]: X},
    )[0]
    return float(np.asarray(out).reshape(-1)[0])


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "lgbm_fe_optuna"
    assert body["n_features"] == 180
    assert body["alert_thresholds"] == {
        "critical_lt": 25.0,
        "warning_lte": 60.0,
        "nominal_gt": 60.0,
    }


def test_model_session_reused_across_requests(client: TestClient, test_df) -> None:
    sess_before = app.state.bundle["session"]
    r1 = client.post("/predict", json=_engine_payload(test_df, 34))
    r2 = client.post("/predict", json=_engine_payload(test_df, 78))
    sess_after = app.state.bundle["session"]
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert sess_before is sess_after


def test_predict_critical_engine_parity(client: TestClient, test_df) -> None:
    # Real FD001 test engine #34 (true RUL = 7)
    resp = client.post("/predict", json=_engine_payload(test_df, 34))
    assert resp.status_code == 200
    body = resp.json()

    expected = round(_direct_onnx_predict(test_df, 34), 2)
    assert body["unit_id"] == 34
    assert body["predicted_rul"] == expected
    assert body["predicted_rul"] < 25.0
    assert body["alert_level"] == "CRITICAL"
    assert body["recommended_action"] == "Schedule immediate inspection"
    assert isinstance(body["inference_ms"], float)
    assert body["inference_ms"] >= 0.0


def test_predict_nominal_engine_with_full_26_cols(client: TestClient, test_df) -> None:
    # Real FD001 test engine #78 (true RUL = 107), sending full 21 sensors to verify extra="ignore"
    resp = client.post("/predict", json=_engine_payload(test_df, 78, include_all_cols=True))
    assert resp.status_code == 200
    body = resp.json()

    expected = round(_direct_onnx_predict(test_df, 78), 2)
    assert body["unit_id"] == 78
    assert body["predicted_rul"] == expected
    assert body["predicted_rul"] > 60.0
    assert body["alert_level"] == "NOMINAL"
    assert body["recommended_action"] == "Continue normal operation"
    assert body["inference_ms"] >= 0.0


def test_predict_warning_real_engine(client: TestClient, test_df) -> None:
    # Find a real FD001 test engine whose ONNX prediction sits in [25, 60] (engine #17 is ~58)
    resp = client.post("/predict", json=_engine_payload(test_df, 17))
    assert resp.status_code == 200
    body = resp.json()

    assert 25.0 <= body["predicted_rul"] <= 60.0
    assert body["alert_level"] == "WARNING"
    assert body["recommended_action"] == "Plan maintenance within next service window"


def test_predict_short_slice_under_5_cycles(client: TestClient, test_df) -> None:
    # Verify min_periods=1 causal pipeline works when engine has < 5 cycles
    resp = client.post("/predict", json=_engine_payload(test_df, 1, max_rows=3))
    assert resp.status_code == 200
    body = resp.json()
    assert body["unit_id"] == 1
    assert np.isfinite(body["predicted_rul"])
    assert body["alert_level"] in {"CRITICAL", "WARNING", "NOMINAL"}


@pytest.mark.parametrize(
    "rul,expected_level,expected_action",
    [
        (0.0, "CRITICAL", "Schedule immediate inspection"),
        (24.99, "CRITICAL", "Schedule immediate inspection"),
        (25.0, "WARNING", "Plan maintenance within next service window"),
        (42.5, "WARNING", "Plan maintenance within next service window"),
        (60.0, "WARNING", "Plan maintenance within next service window"),
        (60.01, "NOMINAL", "Continue normal operation"),
        (125.0, "NOMINAL", "Continue normal operation"),
    ],
)
def test_alert_tier_boundaries(rul: float, expected_level: str, expected_action: str) -> None:
    level, action = classify_rul(rul)
    assert level == expected_level
    assert action == expected_action


def test_malformed_inputs_return_422(client: TestClient, test_df) -> None:
    valid = _engine_payload(test_df, 1, max_rows=5)

    # 1. Missing unit_id
    p1 = {"readings": valid["readings"]}
    assert client.post("/predict", json=p1).status_code == 422

    # 2. Invalid unit_id (< 1)
    p2 = {"unit_id": 0, "readings": valid["readings"]}
    assert client.post("/predict", json=p2).status_code == 422

    # 3. Empty readings list
    p3 = {"unit_id": 1, "readings": []}
    assert client.post("/predict", json=p3).status_code == 422

    # 4. Missing required sensor (s_11)
    bad_reading = dict(valid["readings"][0])
    bad_reading.pop("s_11")
    p4 = {"unit_id": 1, "readings": [bad_reading]}
    assert client.post("/predict", json=p4).status_code == 422

    # 5. Non-numeric sensor value
    bad_type = dict(valid["readings"][0])
    bad_type["s_4"] = "not_a_float"
    p5 = {"unit_id": 1, "readings": [bad_type]}
    assert client.post("/predict", json=p5).status_code == 422

    # 6. Non-positive cycle index
    bad_cycle = dict(valid["readings"][0])
    bad_cycle["cycle"] = 0
    p6 = {"unit_id": 1, "readings": [bad_cycle]}
    assert client.post("/predict", json=p6).status_code == 422

    # 7. Duplicate cycle indices
    p7 = {"unit_id": 1, "readings": [valid["readings"][0], valid["readings"][0]]}
    assert client.post("/predict", json=p7).status_code == 422

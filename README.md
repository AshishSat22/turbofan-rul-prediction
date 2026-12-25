# Jet Engine Remaining Useful Life (RUL) Prediction — NASA C-MAPSS (FD001)

End-to-end predictive maintenance pipeline that forecasts Remaining Useful Life for turbofan engines using causal time-series feature engineering, rigorous anti-leakage cross-validation, PyTorch sequence-model benchmarking, TreeSHAP explainability, exact `float64` ONNX export, and a FastAPI inference service.

## Overview & Business Impact

In commercial and defense aviation, maintenance scheduling carries a sharply **asymmetric cost**:
- **Early prediction** (predicting failure too soon) leads to conservative, slightly premature shop visits — measurable operational cost.
- **Late / over-optimistic prediction** (predicting remaining life that exceeds actual life) risks unplanned AOG (Aircraft on Ground) events, disrupted fleets, or in-flight engine failures — orders of magnitude more expensive and safety-critical.

This project optimizes **RMSE** alongside the official **NASA PHM08 Asymmetric Score**, where for error $d = \hat{y} - y$:

$$s(d) = \begin{cases} e^{-d/13} - 1, & d < 0 \text{ (early)} \\ e^{d/10} - 1, & d \ge 0 \text{ (late, penalized more heavily)} \end{cases}$$

Our best model (`lgbm_fe_optuna`) reduces holdout test **PHM08 Score by 65.8%** (`875.08 → 298.96`) and **Test RMSE by 19.8%** (`17.98 → 14.43` cycles) over the raw-sensor baseline, while serving predictions at **0.100 ms p95 CPU latency** via ONNX Runtime.

---

## Validation & Anti-Leakage Design

All experiments share the exact same strict validation protocol (see [`docs/spec.md`](docs/spec.md)):

- **Group-based CV (`GroupKFold(n_splits=5)` by `unit_id`):** Random row-level splits leak future/adjacent cycles of the same engine into validation. Every split isolates 80 training engines from 20 unseen validation engines (exact val row counts: `[4120, 4133, 4126, 4125, 4127]`).
- **Piecewise-linear RUL capping (`CAP = 125`):** Training labels are clipped at 125 cycles because early healthy operation exhibits negligible observable degradation. Holdout test evaluation compares predictions against **unclipped** ground-truth labels in `RUL_FD001.txt` (100 engines, range `[7, 145]`).
- **Fold-isolated preprocessing:** Zero-variance sensors (`s_1, s_5, s_10, s_16, s_18, s_19`) are detected and dropped using **training-fold statistics only**. For PyTorch sequence models, `StandardScaler` is fit strictly on each training fold's raw sensors and applied to validation and test folds.
- **Strictly causal temporal features:** Rolling mean/std (`ddof=0`), EMA (`adjust=False`), healthy-baseline deltas (causal expanding mean over each engine's first 5 cycles), and 5-cycle lag differences are grouped per `unit_id` with `min_periods=1` — programmatically verified in [`src/features.py`](src/features.py) for zero future leakage, zero cross-engine leakage, and zero NaNs.

---

## Model Benchmark (FD001, 5-Fold `GroupKFold`)

| Experiment | Model | Input / Features | CV OOF RMSE (all cycles) | CV Fold RMSE (Mean ± Std) | CV Last-Cycle RMSE | Test RMSE (unclipped) | Test PHM08 Score |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `baseline_lgbm_raw_sensors` | LightGBMRegressor | 15 raw sensors | 18.5282 | 18.4578 ± 1.6168 | 3.9838 | 17.9822 | 875.08 |
| **`lgbm_fe_optuna`** | **LightGBMRegressor (Optuna, 30 trials)** | **180 causal FE features (w=5,15,30 + delta + diff5)** | **12.1302** | **12.1184 ± 0.5431** | 3.3141 | **14.4285** | **298.96** |
| `cnn1d_seq30` | CompactCNN1D (12,033 params) | 30-cycle × 15 scaled sensors (left-padded) | 17.1579 | 17.1167 ± 1.1901 | 6.1598 | 18.0544 | 753.10 |
| `lstm_seq30` | CompactLSTM (22,849 params) | 30-cycle × 15 scaled sensors (left-padded) | 12.8501 | 12.8468 ± 0.2978 | **2.5843** | 14.7362 | 414.32 |

*All holdout test predictions average the 5 fold models. Full per-fold metrics and hyperparameters are logged in [`experiments/results.json`](experiments/results.json) and [`experiments/model_comparison.md`](experiments/model_comparison.md).*

**Summary:**
- `lgbm_fe_optuna` wins on both holdout test metrics (`RMSE 14.4285`, `PHM08 298.96`) and overall CV OOF RMSE (`12.1302`).
- `lstm_seq30` is a close runner-up (`Test RMSE 14.7362`, lowest fold variance `± 0.2978`, and best last-cycle CV RMSE `2.5843`) without hand-engineered rolling/EMA features.
- `cnn1d_seq30` improved CV RMSE vs. the raw baseline (`17.1579` vs `18.5282`), but its shallow local `k=3` receptive field with global average pooling smooths away progressive end-of-window wear signals.

---

## Explainability & Diagnostics

Exact 5-fold ensemble TreeSHAP values were computed on all 100 test last-cycle snapshots (`max |base + sum(shap) - pred| = 2.27e-13`, expected baseline RUL = `86.82` cycles).

### Global Feature Importance (SHAP Beeswarm)
![Global SHAP Beeswarm](experiments/explainability/shap_beeswarm.png)

### Local Maintenance Alert Explanation (Critical Engine `#34`)
![Critical Engine #34 SHAP Waterfall](experiments/explainability/shap_waterfall_critical_u34.png)

### Error Analysis (100 Holdout Test Engines)
![Test Predicted vs Actual RUL](experiments/explainability/test_pred_vs_actual.png)

### Full-Lifecycle Validation Degradation Curves (Fold 1 OOF)
![Validation Degradation Curves](experiments/explainability/val_degradation_curves.png)

**Key Takeaways:**
1. **Engine-specific baseline normalization dominates:** **7 of the top 10** SHAP drivers are `*_delta_init5` features, led by `s_11_delta_init5` (`mean |SHAP| = 5.96` cycles — nearly 2× the #2 feature `s_4_roll_mean_5` at `3.04`). Subtracting each engine's initial 5-cycle mean removes manufacturing-wear offsets across the fleet.
2. **Actionable local attribution:** For Critical test engine `#34` (predicted **`5.32`** vs. true `7` cycles), elevated drift in `s_11_delta_init5` (`+0.89 → -9.78`), `s_4_roll_mean_5` (`1427.36 → -6.88`), and `s_3_roll_mean_15` (`1596.48 → -5.75`) clearly explains the alert — contrasting with Healthy engine `#78` (predicted `123.36` vs. true `107` cycles; see [`shap_waterfall_healthy_u78.png`](experiments/explainability/shap_waterfall_healthy_u78.png)).
3. **Tight critical-zone calibration & PHM08 drivers:** Across the 100 test engines, 56 late predictions account for `42.1%` of PHM08 (`125.74`, led by `u50`, `u15`, `u67`), while 44 early predictions account for `57.9%` (`173.22`, dominated by conservative outlier `u12` at `d = -52.5`, penalty `55.65`). Predictions track closely in the safety-critical zone (`true RUL < 40`) and converge to `1.03–2.63` cycles at failure on the 4 Fold-1 validation curves.

---

## ONNX Export & FastAPI Quickstart

The winning 5-fold LightGBM ensemble (`4,268` trees) is exported to [`artifacts/rul_model.onnx`](artifacts/rul_model.onnx) (`3.34 MB`) using **`ai.onnx.ml` opset 5 `TreeEnsemble` in IEEE-754 `float64`** — eliminating `float32` split-boundary drift observed with default `onnxmltools` opset-1 conversion (`max_abs_diff = 7.36` cycles in `float32` vs. **`1.42e-13`** in `float64`).

| Metric | Value |
| :--- | ---: |
| ONNX artifact size | `3.34 MB` |
| Parity vs. native (`100` test engines) | `max_abs_diff = 1.42e-13` (pass `< 1e-4`) |
| CPU latency **p50** (`batch=1`, 1,000 runs) | `0.058 ms` |
| CPU latency **p95** (`batch=1`, 1,000 runs) | **`0.100 ms`** |
| CPU latency **p99** (`batch=1`, 1,000 runs) | `0.227 ms` |

*Source: [`experiments/inference_benchmark.json`](experiments/inference_benchmark.json) (`onnxruntime 1.30.0`, `CPUExecutionProvider`, 50 warm-up + 1,000 timed runs).*

### Maintenance Alert Thresholds
| Alert Level | Condition | Recommended Action |
| :--- | :--- | :--- |
| **`CRITICAL`** | `predicted_rul < 25` | Schedule immediate inspection |
| **`WARNING`** | `25 <= predicted_rul <= 60` | Plan maintenance within next service window |
| **`NOMINAL`** | `predicted_rul > 60` | Continue normal operation |

### Setup & Run API

```bash
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Predict RUL (real sensor reading from `test_FD001.txt`, engine `#34`, cycle `203`)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "unit_id": 34,
    "readings": [
      {
        "cycle": 203,
        "s_2": 643.74, "s_3": 1600.38, "s_4": 1427.49, "s_6": 21.61,
        "s_7": 551.77, "s_8": 2388.29, "s_9": 9036.27, "s_11": 48.13,
        "s_12": 519.44, "s_13": 2388.25, "s_14": 8122.11, "s_15": 8.5158,
        "s_17": 397.0, "s_20": 38.62, "s_21": 23.0641
      }
    ]
  }'
```

*(For full accuracy, send the engine's chronological cycle history — including its first 5 healthy cycles for `delta_init5` and up to 30+ recent cycles for rolling/EMA features. Full 26-column raw C-MAPSS rows are also accepted; extra fields are safely ignored.)*

### Run API Tests

```bash
python -m pytest -v tests/test_api.py
```

Latest result: **`14 passed`** (`tests/test_api.py` covers `/health`, session reuse, real Critical/Warning/Nominal engine slices, ONNX parity, `<5`-cycle handling, boundary conditions, and `422` validation errors).

---

## Project Structure

```text
├── artifacts/
│   ├── preprocess_config.json    # Exact feature contract, sensors, and thresholds
│   └── rul_model.onnx            # Exported float64 5-fold LightGBM ONNX graph
├── docs/
│   └── spec.md                   # Schema, anti-leakage rules, and roadmap
├── experiments/
│   ├── eda/                      # Integrity stats, correlation & degradation plots
│   ├── explainability/           # SHAP beeswarm, waterfalls, error & OOF curves
│   ├── models/                   # Saved joblib & PyTorch fold bundles
│   ├── inference_benchmark.json  # ONNX parity & CPU latency percentiles
│   ├── model_comparison.md       # Auto-generated benchmark comparison
│   └── results.json              # Full CV and test logs for all experiments
├── src/
│   ├── api.py                    # FastAPI + ONNX Runtime inference service
│   ├── eda.py                    # Data verification & exploratory plots
│   ├── export_onnx.py            # Winning-model float64 ONNX export & benchmark
│   ├── explain.py                # Ensemble TreeSHAP & error diagnostics
│   ├── features.py               # Causal per-engine temporal feature engineering
│   ├── metrics.py                # RMSE & NASA PHM08 asymmetric score
│   ├── train_baseline.py         # 5-fold GroupKFold raw-sensor LightGBM baseline
│   ├── train_dl.py               # 1D-CNN & 1-layer LSTM PyTorch benchmarks
│   └── train_lgbm_fe.py          # Optuna-tuned LightGBM with engineered features
└── tests/
    └── test_api.py               # End-to-end TestClient & boundary tests
```

### Reproducing the Pipeline

```bash
python src/eda.py
python src/train_baseline.py
python src/train_lgbm_fe.py
python src/train_dl.py
python src/explain.py
python src/export_onnx.py
python -m pytest -v tests/test_api.py
```

*(Note: Raw C-MAPSS data is expected in `data/raw/` or `data/raw/archive/CMaps/`.)*

---

## Next Steps

- **Multi-operating-condition subsets (`FD002` & `FD004`):** Cluster the 6 flight-regime settings (`op_1, op_2, op_3`) using K-Means (fit per training fold) and apply **regime-conditioned sensor normalization** before computing rolling/delta features.
- **Multi-fault-mode generalization (`FD003` & `FD004`):** Benchmark LightGBM + LSTM ensembling/blending (leveraging LSTM's lower fold variance and superior last-cycle CV RMSE of `2.5843`) and evaluate bidirectional/attention sequence models with asymmetric PHM08-aware loss functions.
- **Deployment hardening:** Containerize `src/api.py` with Docker, add structured request logging + Prometheus latency/alert-tier metrics, and monitor online sensor drift against the training regime distribution.

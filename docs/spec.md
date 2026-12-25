# Project Specification: Jet Engine RUL Prediction (NASA C-MAPSS)

## 1. Data Schema
- Source: `data/raw/train_FD001.txt`, `data/raw/test_FD001.txt`, `data/raw/RUL_FD001.txt`
- Format: Space-separated (`sep=r"\s+"`), no header, 26 columns:
  - `unit_id` (int): Engine identifier
  - `cycle` (int): Operational time step
  - `op_1`, `op_2`, `op_3` (float): Operational settings
  - `s_1` ... `s_21` (float): 21 sensor measurements

## 2. Target Engineering
- Training RUL: `RUL = max_cycle_for_unit - cycle`
- Apply piecewise-linear clipping at `CAP = 125` cycles (`rul.clip(upper=125)`) during training, since degradation is not observable in early healthy cycles.
- Test Evaluation: Predict RUL at the **last available cycle** for each test `unit_id` and compare against `RUL_FD001.txt` (do NOT clip ground-truth test labels).

## 3. Validation Strategy (Strict Anti-Leakage)
- NEVER use random K-Fold or random train/val splits.
- Use `GroupKFold(n_splits=5)` grouped strictly by `unit_id`.
- Drop zero-variance / constant sensors using **training fold statistics only**.
- Fit all scalers (`StandardScaler` / `MinMaxScaler`) inside each training fold only.

## 4. Evaluation Metrics
Report BOTH metrics on validation folds and the holdout test set (lower is better):
1. **RMSE**: Root Mean Squared Error.
2. **NASA PHM08 Asymmetric Score**:
   - Let $d = \hat{y} - y$ (predicted minus true RUL).
   - If $d < 0$ (early prediction): $s = e^{-d/13} - 1$
   - If $d \ge 0$ (late prediction): $s = e^{d/10} - 1$
   - Total Score = $\sum s$ across all evaluated engines.

## 5. Modeling Roadmap
1. **Baseline:** LightGBM Regressor on raw non-constant sensors.
2. **Feature Engineering:** Per-engine rolling mean, rolling std, and exponential moving average (windows: 5, 15, 30 cycles) + delta from initial baseline cycles.
3. **Model Comparison:** LightGBM vs. XGBoost vs. 1D-CNN/LSTM (sliding window = 30 cycles).
4. **Explainability & Packaging:** SHAP feature importance, per-engine predicted vs. actual degradation curves, and a FastAPI inference endpoint (`predict.py`) with maintenance alert thresholds (Nominal / Warning / Critical).
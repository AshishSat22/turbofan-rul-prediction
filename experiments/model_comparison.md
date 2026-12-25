# Model Comparison — NASA C-MAPSS FD001

All models were evaluated with the exact same **5-fold `GroupKFold(groups=unit_id)`** split, 
per-fold zero-variance sensor removal (training fold statistics only), training target 
clipping at `CAP = 125`, and unclipped holdout test labels from `RUL_FD001.txt` (100 engines).

## Summary Table

| Experiment | Model | Features / Input | CV OOF RMSE (all cycles) | CV Fold RMSE (Mean ± Std) | CV OOF PHM08 (all cycles) | CV Last-Cycle RMSE | Test RMSE (unclipped) | Test PHM08 Score | Test Pred Range |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `baseline_lgbm_raw_sensors` | LightGBMRegressor | 15 raw sensors | 18.5282 | 18.4578 ± 1.6168 | 295,026.81 | 3.9838 | 17.9822 | 875.08 | [6.05, 125.31] |
| `lgbm_fe_optuna` | LightGBMRegressor | 180 causal FE features (w=5,15,30 + delta + diff5) | **12.1302** | 12.1184 ± 0.5431 | 53,531.57 | 3.3141 | **14.4285** | **298.96** | [5.32, 123.36] |
| `cnn1d_seq30` | CompactCNN1D | 30-cycle × 15 scaled sensors (left-padded) | 17.1579 | 17.1167 ± 1.1901 | 137,134.04 | 6.1598 | 18.0544 | 753.10 | [8.54, 124.01] |
| `lstm_seq30` | CompactLSTM | 30-cycle × 15 scaled sensors (left-padded) | 12.8501 | 12.8468 ± 0.2978 | 64,906.58 | 2.5843 | 14.7362 | 414.32 | [7.38, 122.34] |

## Ranking by Holdout Test RMSE

1. **`lgbm_fe_optuna`** (LightGBMRegressor) — Test RMSE **`14.4285`**, Test PHM08 **`298.96`**, CV OOF RMSE `12.1302`
2. **`lstm_seq30`** (CompactLSTM) — Test RMSE **`14.7362`**, Test PHM08 **`414.32`**, CV OOF RMSE `12.8501`
3. **`baseline_lgbm_raw_sensors`** (LightGBMRegressor) — Test RMSE **`17.9822`**, Test PHM08 **`875.08`**, CV OOF RMSE `18.5282`
4. **`cnn1d_seq30`** (CompactCNN1D) — Test RMSE **`18.0544`**, Test PHM08 **`753.10`**, CV OOF RMSE `17.1579`

## Anti-Leakage & Protocol Notes

- **Constant sensors dropped per fold (strictly training-fold stats):** `s_1, s_5, s_10, s_16, s_18, s_19` (15 active sensors retained).
- **Scaling (PyTorch models):** `StandardScaler` fit strictly inside each training fold's raw sensors and applied to validation and test folds.
- **Sequence windowing:** Causal 30-cycle sliding windows `(B, 30, 15)` grouped per `unit_id`; early cycles (`< 30`) and any short test trajectories are left-padded with each engine's first cycle.
- **Ensembling:** Holdout test predictions for all 4 experiments average the 5 fold models.
- **Lower is better** for both RMSE and NASA PHM08 asymmetric score (late predictions penalized more heavily than early ones).

# turbofan-rul-prediction
Leakage-free turbofan RUL prediction on NASA C-MAPSS FD001 using 5-fold GroupKFold and 180 causal temporal features. Benchmarks LightGBM vs. 1D-CNN/LSTM (14.43 test RMSE, 298.96 PHM08 score, -65.8% vs. baseline) with TreeSHAP explainability and an exact float64 ONNX TreeEnsemble served via FastAPI at 0.10 ms p95 CPU latency.

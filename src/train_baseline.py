"""Baseline LightGBM RUL regressor with 5-fold GroupKFold on unit_id."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from eda import (
    PROJECT_ROOT,
    RUL_CAP,
    SENSOR_COLS,
    add_train_rul,
    load_cmapss_split,
    load_rul_file,
    resolve_data_file,
)
from metrics import evaluate_predictions

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_PATH = EXPERIMENTS_DIR / "results.json"

N_SPLITS = 5
RANDOM_STATE = 42

LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": -1,
}


def find_constant_columns(df: pd.DataFrame, cols: list[str]) -> list[str]:
    """Identify zero-variance / constant columns using the supplied DataFrame only."""
    return [c for c in cols if df[c].nunique(dropna=False) <= 1 or df[c].std(ddof=0) == 0.0]


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)

    train_path = resolve_data_file("train_FD001.txt")
    test_path = resolve_data_file("test_FD001.txt")
    rul_path = resolve_data_file("RUL_FD001.txt")

    train_df = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=RUL_CAP)
    test_df = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")  # unclipped ground truth

    # Last available cycle per test engine, ordered strictly by unit_id (1..100)
    test_last = (
        test_df.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )
    if len(test_last) != len(y_test_true):
        raise ValueError(
            f"Test engine count ({len(test_last)}) != RUL label count ({len(y_test_true)})"
        )

    y_train = train_df["rul_clipped"].to_numpy(dtype=np.float64)
    y_train_raw = train_df["rul_raw"].to_numpy(dtype=np.float64)
    groups = train_df["unit_id"].to_numpy(dtype=int)

    gkf = GroupKFold(n_splits=N_SPLITS)

    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    test_preds_folds = np.zeros((N_SPLITS, len(test_last)), dtype=np.float64)
    fold_records = []

    print(f"Training LightGBM baseline ({N_SPLITS}-fold GroupKFold on unit_id)")
    print(f"Candidate features: {len(SENSOR_COLS)} raw sensors (s_1..s_21); RUL cap={RUL_CAP}")
    print("-" * 78)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y_train, groups=groups), start=1):
        tr_df = train_df.iloc[tr_idx]
        va_df = train_df.iloc[va_idx]

        # Strict anti-leakage: detect constant sensors on training fold only
        dropped_cols = find_constant_columns(tr_df, SENSOR_COLS)
        feature_cols = [c for c in SENSOR_COLS if c not in dropped_cols]

        X_tr = tr_df[feature_cols]
        y_tr = y_train[tr_idx]
        X_va = va_df[feature_cols]
        y_va = y_train[va_idx]
        y_va_raw = y_train_raw[va_idx]

        # Confirm zero unit_id overlap
        tr_units = set(tr_df["unit_id"].unique())
        va_units = set(va_df["unit_id"].unique())
        assert tr_units.isdisjoint(va_units), "Data leakage detected: overlapping unit_id!"

        model = lgb.LGBMRegressor(**LGBM_PARAMS)
        model.fit(X_tr, y_tr)

        va_pred = model.predict(X_va)
        oof_preds[va_idx] = va_pred

        # Evaluate on all cycles in validation fold (vs clipped training target)
        fold_all_clipped = evaluate_predictions(y_va, va_pred)
        # Evaluate on last cycle per validation engine (true RUL = 0)
        va_last_mask = va_df["cycle"] == va_df.groupby("unit_id")["cycle"].transform("max")
        fold_last_engine = evaluate_predictions(
            y_va_raw[va_last_mask.to_numpy()], va_pred[va_last_mask.to_numpy()]
        )

        test_preds_folds[fold - 1] = model.predict(test_last[feature_cols])

        fold_records.append(
            {
                "fold": fold,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_engines": int(len(tr_units)),
                "n_val_engines": int(len(va_units)),
                "n_features": int(len(feature_cols)),
                "dropped_constant_sensors": dropped_cols,
                "val_all_cycles_clipped": fold_all_clipped,
                "val_last_cycle": fold_last_engine,
            }
        )

        print(
            f"Fold {fold}: n_feat={len(feature_cols):2d} (dropped={len(dropped_cols)}) | "
            f"Val(all) RMSE={fold_all_clipped['rmse']:.4f}, PHM08={fold_all_clipped['phm08_score']:.2f} | "
            f"Val(last) RMSE={fold_last_engine['rmse']:.4f}, PHM08={fold_last_engine['phm08_score']:.2f}"
        )

    # Aggregate CV metrics
    oof_all_clipped = evaluate_predictions(y_train, oof_preds)
    oof_last_mask = (
        train_df["cycle"] == train_df.groupby("unit_id")["cycle"].transform("max")
    ).to_numpy()
    oof_last_cycle = evaluate_predictions(y_train_raw[oof_last_mask], oof_preds[oof_last_mask])

    fold_rmses = [r["val_all_cycles_clipped"]["rmse"] for r in fold_records]
    fold_phm08s = [r["val_all_cycles_clipped"]["phm08_score"] for r in fold_records]
    fold_last_rmses = [r["val_last_cycle"]["rmse"] for r in fold_records]
    fold_last_phm08s = [r["val_last_cycle"]["phm08_score"] for r in fold_records]

    # Holdout test evaluation: average of 5 fold models (unclipped ground truth)
    y_test_pred = test_preds_folds.mean(axis=0)
    test_metrics_raw = evaluate_predictions(y_test_true, y_test_pred)
    y_test_pred_nonneg = np.clip(y_test_pred, a_min=0.0, a_max=None)
    test_metrics_nonneg = evaluate_predictions(y_test_true, y_test_pred_nonneg)

    print("-" * 78)
    print(
        f"CV OOF (all {oof_all_clipped['n_samples']} cycles vs clipped): "
        f"RMSE={oof_all_clipped['rmse']:.4f} (fold mean {np.mean(fold_rmses):.4f} ± {np.std(fold_rmses):.4f}) | "
        f"PHM08={oof_all_clipped['phm08_score']:.2f} (fold mean {np.mean(fold_phm08s):.2f} ± {np.std(fold_phm08s):.2f})"
    )
    print(
        f"CV OOF (last cycle, {oof_last_cycle['n_samples']} engines):    "
        f"RMSE={oof_last_cycle['rmse']:.4f} (fold mean {np.mean(fold_last_rmses):.4f} ± {np.std(fold_last_rmses):.4f}) | "
        f"PHM08={oof_last_cycle['phm08_score']:.2f} (fold mean {np.mean(fold_last_phm08s):.2f} ± {np.std(fold_last_phm08s):.2f})"
    )
    print(
        f"Test (100 engines, unclipped truth, raw preds):    "
        f"RMSE={test_metrics_raw['rmse']:.4f} | PHM08={test_metrics_raw['phm08_score']:.2f} "
        f"| pred range=[{y_test_pred.min():.2f}, {y_test_pred.max():.2f}]"
    )
    if (y_test_pred < 0).any():
        print(
            f"Test (clipped pred >= 0):                          "
            f"RMSE={test_metrics_nonneg['rmse']:.4f} | PHM08={test_metrics_nonneg['phm08_score']:.2f}"
        )

    run_record = {
        "experiment": "baseline_lgbm_raw_sensors",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "LightGBMRegressor",
        "feature_set": "raw_non_constant_sensors_per_fold",
        "candidate_sensors": SENSOR_COLS,
        "rul_cap_train": RUL_CAP,
        "cv_strategy": f"GroupKFold(n_splits={N_SPLITS}, groups=unit_id)",
        "data_paths": {
            "train": str(train_path.relative_to(PROJECT_ROOT)),
            "test": str(test_path.relative_to(PROJECT_ROOT)),
            "rul": str(rul_path.relative_to(PROJECT_ROOT)),
        },
        "hyperparameters": LGBM_PARAMS,
        "cv_summary": {
            "oof_all_cycles_clipped": oof_all_clipped,
            "fold_mean_std_all_cycles_clipped": {
                "rmse_mean": float(np.mean(fold_rmses)),
                "rmse_std": float(np.std(fold_rmses)),
                "phm08_score_mean": float(np.mean(fold_phm08s)),
                "phm08_score_std": float(np.std(fold_phm08s)),
            },
            "oof_last_cycle": oof_last_cycle,
            "fold_mean_std_last_cycle": {
                "rmse_mean": float(np.mean(fold_last_rmses)),
                "rmse_std": float(np.std(fold_last_rmses)),
                "phm08_score_mean": float(np.mean(fold_last_phm08s)),
                "phm08_score_std": float(np.std(fold_last_phm08s)),
            },
        },
        "test_metrics": {
            "ensemble_method": "mean_of_5_fold_models",
            "ground_truth": "unclipped_RUL_FD001",
            "raw_predictions": test_metrics_raw,
            "non_negative_clipped_predictions": test_metrics_nonneg,
            "pred_min": float(y_test_pred.min()),
            "pred_max": float(y_test_pred.max()),
            "pred_mean": float(y_test_pred.mean()),
            "n_negative_preds": int((y_test_pred < 0).sum()),
        },
        "folds": fold_records,
    }

    # Append or create experiments/results.json as a list of runs (preserving history)
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if isinstance(existing, list):
            history = existing
        else:
            history = [existing]
    else:
        history = []

    history.append(run_record)
    RESULTS_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nLogged baseline results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

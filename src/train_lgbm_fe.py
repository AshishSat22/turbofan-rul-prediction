"""LightGBM with engineered temporal features and Optuna tuning (5-fold GroupKFold)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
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
from features import (
    DEFAULT_BASELINE_CYCLES,
    DEFAULT_SLOPE_LAG,
    DEFAULT_WINDOWS,
    build_temporal_features,
    sensor_feature_names,
)
from metrics import evaluate_predictions, rmse
from train_baseline import find_constant_columns

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = EXPERIMENTS_DIR / "models"
RESULTS_PATH = EXPERIMENTS_DIR / "results.json"
MODEL_ARTIFACT_PATH = MODELS_DIR / "lgbm_fe.joblib"

N_SPLITS = 5
N_TRIALS = 30
EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 2000
RANDOM_STATE = 42


def build_base_params(trial_params: dict) -> dict:
    """Merge Optuna-suggested hyperparameters with fixed LightGBM settings."""
    return {
        "objective": "regression",
        "metric": "rmse",
        "n_estimators": MAX_ESTIMATORS,
        "subsample_freq": 1,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": -1,
        **trial_params,
    }


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    train_path = resolve_data_file("train_FD001.txt")
    test_path = resolve_data_file("test_FD001.txt")
    rul_path = resolve_data_file("RUL_FD001.txt")

    raw_train = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=RUL_CAP)
    raw_test = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")  # unclipped ground truth

    # Build causal per-engine temporal features strictly grouped by unit_id.
    # Feature selection (dropping constant sensors) still happens strictly per fold below.
    print("Engineering causal per-engine temporal features...")
    train_df = build_temporal_features(
        raw_train,
        SENSOR_COLS,
        windows=DEFAULT_WINDOWS,
        baseline_cycles=DEFAULT_BASELINE_CYCLES,
        slope_lag=DEFAULT_SLOPE_LAG,
    )
    test_df = build_temporal_features(
        raw_test,
        SENSOR_COLS,
        windows=DEFAULT_WINDOWS,
        baseline_cycles=DEFAULT_BASELINE_CYCLES,
        slope_lag=DEFAULT_SLOPE_LAG,
    )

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

    # Precompute exact same GroupKFold splits and per-fold anti-leakage feature sets
    gkf = GroupKFold(n_splits=N_SPLITS)
    fold_splits = []
    for fold, (tr_idx, va_idx) in enumerate(
        gkf.split(train_df, y_train, groups=groups), start=1
    ):
        tr_units = set(train_df.iloc[tr_idx]["unit_id"].unique())
        va_units = set(train_df.iloc[va_idx]["unit_id"].unique())
        assert tr_units.isdisjoint(va_units), "Data leakage detected: overlapping unit_id!"

        dropped_sensors = find_constant_columns(train_df.iloc[tr_idx], SENSOR_COLS)
        active_sensors = [c for c in SENSOR_COLS if c not in dropped_sensors]
        feature_cols = sensor_feature_names(
            active_sensors,
            windows=DEFAULT_WINDOWS,
            baseline_cycles=DEFAULT_BASELINE_CYCLES,
            slope_lag=DEFAULT_SLOPE_LAG,
        )
        fold_splits.append(
            {
                "fold": fold,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "tr_units": tr_units,
                "va_units": va_units,
                "dropped_sensors": dropped_sensors,
                "active_sensors": active_sensors,
                "feature_cols": feature_cols,
            }
        )

    n_feat_sample = len(fold_splits[0]["feature_cols"])
    print(
        f"Prepared {N_SPLITS}-fold GroupKFold | "
        f"{len(fold_splits[0]['active_sensors'])} non-constant sensors -> {n_feat_sample} features/fold"
    )
    print(
        f"Running Optuna search ({N_TRIALS} trials, objective=OOF RMSE, "
        f"early_stopping={EARLY_STOPPING_ROUNDS})..."
    )
    print("-" * 78)

    def objective(trial: optuna.Trial) -> float:
        trial_params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        }
        params = build_base_params(trial_params)
        oof = np.zeros(len(train_df), dtype=np.float64)

        for sp in fold_splits:
            tr_idx, va_idx = sp["tr_idx"], sp["va_idx"]
            fcols = sp["feature_cols"]
            X_tr = train_df.iloc[tr_idx][fcols]
            X_va = train_df.iloc[va_idx][fcols]
            y_tr = y_train[tr_idx]
            y_va = y_train[va_idx]

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
            )
            oof[va_idx] = model.predict(X_va)

        score = rmse(y_train, oof)
        if trial.number == 0 or (trial.number + 1) % 5 == 0:
            best_so_far = min(score, trial.study.best_value) if len(trial.study.trials) > 1 and trial.study.best_trial is not None else score
            print(
                f"  Trial {trial.number + 1:2d}/{N_TRIALS}: OOF RMSE={score:.4f} "
                f"(best={best_so_far:.4f})"
            )
        return score

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    best_trial_params = study.best_params
    best_params = build_base_params(best_trial_params)
    print("-" * 78)
    print(f"Best trial #{study.best_trial.number + 1}: OOF RMSE={study.best_value:.4f}")
    print("Best hyperparameters:", json.dumps(best_trial_params, indent=2))
    print("-" * 78)

    # Final 5-fold evaluation & artifact capture using best hyperparameters
    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    test_preds_folds = np.zeros((N_SPLITS, len(test_last)), dtype=np.float64)
    fold_models: list[lgb.LGBMRegressor] = []
    fold_records: list[dict] = []
    best_iterations: list[int] = []

    for sp in fold_splits:
        fold = sp["fold"]
        tr_idx, va_idx = sp["tr_idx"], sp["va_idx"]
        fcols = sp["feature_cols"]
        va_df = train_df.iloc[va_idx]

        X_tr = train_df.iloc[tr_idx][fcols]
        y_tr = y_train[tr_idx]
        X_va = va_df[fcols]
        y_va = y_train[va_idx]
        y_va_raw = y_train_raw[va_idx]

        model = lgb.LGBMRegressor(**best_params)
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        best_iter = int(model.best_iteration_)
        best_iterations.append(best_iter)
        fold_models.append(model)

        va_pred = model.predict(X_va)
        oof_preds[va_idx] = va_pred

        fold_all_clipped = evaluate_predictions(y_va, va_pred)
        va_last_mask = (
            va_df["cycle"] == va_df.groupby("unit_id")["cycle"].transform("max")
        ).to_numpy()
        fold_last_engine = evaluate_predictions(
            y_va_raw[va_last_mask], va_pred[va_last_mask]
        )

        test_preds_folds[fold - 1] = model.predict(test_last[fcols])

        fold_records.append(
            {
                "fold": fold,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_engines": int(len(sp["tr_units"])),
                "n_val_engines": int(len(sp["va_units"])),
                "n_active_sensors": int(len(sp["active_sensors"])),
                "n_features": int(len(fcols)),
                "dropped_constant_sensors": sp["dropped_sensors"],
                "best_iteration": best_iter,
                "val_all_cycles_clipped": fold_all_clipped,
                "val_last_cycle": fold_last_engine,
            }
        )

        print(
            f"Fold {fold}: iter={best_iter:4d} | n_feat={len(fcols):3d} | "
            f"Val(all) RMSE={fold_all_clipped['rmse']:.4f}, PHM08={fold_all_clipped['phm08_score']:.2f} | "
            f"Val(last) RMSE={fold_last_engine['rmse']:.4f}, PHM08={fold_last_engine['phm08_score']:.2f}"
        )

    oof_all_clipped = evaluate_predictions(y_train, oof_preds)
    oof_last_mask = (
        train_df["cycle"] == train_df.groupby("unit_id")["cycle"].transform("max")
    ).to_numpy()
    oof_last_cycle = evaluate_predictions(y_train_raw[oof_last_mask], oof_preds[oof_last_mask])

    fold_rmses = [r["val_all_cycles_clipped"]["rmse"] for r in fold_records]
    fold_phm08s = [r["val_all_cycles_clipped"]["phm08_score"] for r in fold_records]
    fold_last_rmses = [r["val_last_cycle"]["rmse"] for r in fold_records]
    fold_last_phm08s = [r["val_last_cycle"]["phm08_score"] for r in fold_records]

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

    # Save best model bundle (5-fold ensemble + metadata for inference & reproducibility)
    artifact = {
        "model_type": "LightGBMRegressor_5FoldEnsemble",
        "fold_models": fold_models,
        "feature_cols": fold_splits[0]["feature_cols"],
        "fold_feature_cols": [sp["feature_cols"] for sp in fold_splits],
        "active_sensors": fold_splits[0]["active_sensors"],
        "dropped_constant_sensors": fold_splits[0]["dropped_sensors"],
        "best_params": best_params,
        "best_iterations": best_iterations,
        "feature_config": {
            "windows": list(DEFAULT_WINDOWS),
            "baseline_cycles": DEFAULT_BASELINE_CYCLES,
            "slope_lag": DEFAULT_SLOPE_LAG,
            "rul_cap": RUL_CAP,
        },
        "cv_oof_all_cycles_clipped": oof_all_clipped,
        "cv_oof_last_cycle": oof_last_cycle,
        "test_metrics_raw": test_metrics_raw,
    }
    joblib.dump(artifact, MODEL_ARTIFACT_PATH)
    print(f"\nSaved best model bundle to {MODEL_ARTIFACT_PATH}")

    run_record = {
        "experiment": "lgbm_fe_optuna",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": "LightGBMRegressor",
        "feature_set": "raw_plus_causal_rolling_ema_delta_slope_per_fold",
        "feature_config": {
            "windows": list(DEFAULT_WINDOWS),
            "baseline_cycles": DEFAULT_BASELINE_CYCLES,
            "slope_lag": DEFAULT_SLOPE_LAG,
            "features_per_sensor": 1 + 3 * len(DEFAULT_WINDOWS) + 2,
            "n_features_per_fold": n_feat_sample,
        },
        "candidate_sensors": SENSOR_COLS,
        "rul_cap_train": RUL_CAP,
        "cv_strategy": f"GroupKFold(n_splits={N_SPLITS}, groups=unit_id)",
        "data_paths": {
            "train": str(train_path.relative_to(PROJECT_ROOT)),
            "test": str(test_path.relative_to(PROJECT_ROOT)),
            "rul": str(rul_path.relative_to(PROJECT_ROOT)),
        },
        "optuna": {
            "n_trials": N_TRIALS,
            "sampler": f"TPESampler(seed={RANDOM_STATE})",
            "objective": "oof_all_cycles_clipped_rmse",
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "best_trial_number": int(study.best_trial.number + 1),
            "best_value": float(study.best_value),
        },
        "hyperparameters": best_params,
        "best_iterations": best_iterations,
        "model_artifact": str(MODEL_ARTIFACT_PATH.relative_to(PROJECT_ROOT)),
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

    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        history = existing if isinstance(existing, list) else [existing]
    else:
        history = []

    history.append(run_record)
    RESULTS_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Appended experiment results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

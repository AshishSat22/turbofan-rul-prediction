"""PyTorch sequence model benchmarks (1D-CNN & 1-layer LSTM) on NASA C-MAPSS FD001.

Uses the exact same 5-fold GroupKFold(groups=unit_id) split as baseline and
feature-engineered LightGBM, with strict per-fold constant-sensor removal and
StandardScaler fitting on training fold raw sensors only.
"""

from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from eda import (
    PROJECT_ROOT,
    RUL_CAP,
    SENSOR_COLS,
    add_train_rul,
    load_cmapss_split,
    load_rul_file,
    resolve_data_file,
)
from metrics import evaluate_predictions, rmse
from train_baseline import find_constant_columns

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
MODELS_DIR = EXPERIMENTS_DIR / "models"
RESULTS_PATH = EXPERIMENTS_DIR / "results.json"
COMPARISON_MD_PATH = EXPERIMENTS_DIR / "model_comparison.md"

N_SPLITS = 5
WINDOW_SIZE = 30
RANDOM_STATE = 42
BATCH_SIZE = 128
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 10
LR_PATIENCE = 4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_all_cycle_windows(
    df: pd.DataFrame,
    scaled_values: np.ndarray,
    window_size: int = WINDOW_SIZE,
) -> np.ndarray:
    """Build strictly causal (N, W, F) windows aligned 1:1 with `df` row order.

    For early cycles (t < W), the engine's first cycle is left-padded so every
    cycle in `df` receives a window with zero future and zero cross-engine leakage.
    """
    n_rows, n_feat = scaled_values.shape
    windows = np.empty((n_rows, window_size, n_feat), dtype=np.float32)

    order_df = df[["unit_id", "cycle"]].copy()
    order_df["_pos"] = np.arange(n_rows)

    for _, grp in order_df.groupby("unit_id", sort=False):
        grp_sorted = grp.sort_values("cycle", kind="mergesort")
        pos = grp_sorted["_pos"].to_numpy()
        arr = scaled_values[pos].astype(np.float32, copy=False)

        pad = np.repeat(arr[:1], window_size - 1, axis=0)
        padded = np.concatenate([pad, arr], axis=0)
        # sliding_window_view over axis=0 -> (T, F, W) -> transpose to (T, W, F)
        eng_win = sliding_window_view(padded, window_shape=window_size, axis=0).transpose(
            0, 2, 1
        )
        windows[pos] = eng_win

    return windows


def build_test_last_windows(
    df: pd.DataFrame,
    scaled_values: np.ndarray,
    window_size: int = WINDOW_SIZE,
) -> np.ndarray:
    """Build (n_engines, W, F) last-cycle windows ordered strictly by unit_id.

    Test engines shorter than `window_size` are left-padded with their first cycle.
    """
    n_feat = scaled_values.shape[1]
    order_df = df[["unit_id", "cycle"]].copy()
    order_df["_pos"] = np.arange(len(df))

    unit_ids = sorted(order_df["unit_id"].unique())
    windows = np.empty((len(unit_ids), window_size, n_feat), dtype=np.float32)

    for i, uid in enumerate(unit_ids):
        grp = order_df[order_df["unit_id"] == uid].sort_values("cycle", kind="mergesort")
        arr = scaled_values[grp["_pos"].to_numpy()].astype(np.float32, copy=False)
        if len(arr) >= window_size:
            windows[i] = arr[-window_size:]
        else:
            pad = np.repeat(arr[:1], window_size - len(arr), axis=0)
            windows[i] = np.concatenate([pad, arr], axis=0)

    return windows


class CompactCNN1D(nn.Module):
    """Compact 1D-CNN for 30-cycle multivariate sensor windows."""

    def __init__(self, num_features: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        # Concat global average pool and last-timestep representation
        self.head = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, F) -> (B, F, W)
        h = self.conv(x.transpose(1, 2))
        avg_pool = h.mean(dim=-1)
        last_step = h[:, :, -1]
        feat = torch.cat([avg_pool, last_step], dim=-1)
        return self.head(feat).squeeze(-1)


class CompactLSTM(nn.Module):
    """Compact 1-layer LSTM for 30-cycle multivariate sensor windows."""

    def __init__(
        self,
        num_features: int,
        hidden_size: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_one_fold(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    device: torch.device,
) -> tuple[nn.Module, int, float, int]:
    """Train a single PyTorch model fold with AdamW, ReduceLROnPlateau, and early stopping."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=LR_PATIENCE, min_lr=1e-5
    )
    criterion = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    n_train = len(X_tr_t)

    best_rmse = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n_train, device=device)

        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_preds = predict_batched(model, X_va_t)
        va_rmse = rmse(y_va, va_preds)
        scheduler.step(va_rmse)

        if va_rmse < best_rmse - 1e-4:
            best_rmse = va_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= EARLY_STOPPING_PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_rmse, epochs_run


@torch.no_grad()
def predict_batched(
    model: nn.Module, x_tensor: torch.Tensor, batch_size: int = 512
) -> np.ndarray:
    preds = []
    for start in range(0, len(x_tensor), batch_size):
        preds.append(model(x_tensor[start : start + batch_size]).cpu().numpy())
    return np.concatenate(preds, axis=0).astype(np.float64)


def run_cv_experiment(
    experiment_name: str,
    model_label: str,
    model_fn,
    arch_description: dict,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    y_train_raw: np.ndarray,
    y_test_true: np.ndarray,
    fold_splits: list[dict],
    fold_windows: list[dict],
    device: torch.device,
    data_paths: dict[str, str],
) -> dict:
    """Run 5-fold GroupKFold CV and holdout test evaluation for one sequence model."""
    print(f"\n=== Training {experiment_name} ({model_label}) on {device} ===")
    t0 = time.perf_counter()

    oof_preds = np.zeros(len(train_df), dtype=np.float64)
    test_preds_folds = np.zeros((N_SPLITS, len(y_test_true)), dtype=np.float64)
    fold_records = []
    saved_folds = []
    param_count = 0

    for sp, fw in zip(fold_splits, fold_windows):
        fold = sp["fold"]
        seed_everything(RANDOM_STATE + fold * 100)

        model = model_fn(num_features=len(sp["active_sensors"]))
        param_count = count_parameters(model)

        tr_idx, va_idx = sp["tr_idx"], sp["va_idx"]
        va_df = train_df.iloc[va_idx]
        y_va = y_train[va_idx]
        y_va_raw = y_train_raw[va_idx]

        model, best_epoch, best_va_rmse, epochs_run = train_one_fold(
            model,
            fw["X_tr"],
            y_train[tr_idx],
            fw["X_va"],
            y_va,
            device=device,
        )

        model.eval()
        va_pred = predict_batched(model, torch.from_numpy(fw["X_va"]).to(device))
        oof_preds[va_idx] = va_pred

        fold_all_clipped = evaluate_predictions(y_va, va_pred)
        va_last_mask = (
            va_df["cycle"] == va_df.groupby("unit_id")["cycle"].transform("max")
        ).to_numpy()
        fold_last_engine = evaluate_predictions(
            y_va_raw[va_last_mask], va_pred[va_last_mask]
        )

        test_pred = predict_batched(model, torch.from_numpy(fw["X_test"]).to(device))
        test_preds_folds[fold - 1] = test_pred

        saved_folds.append(
            {
                "fold": fold,
                "active_sensors": sp["active_sensors"],
                "scaler_mean": fw["scaler_mean"],
                "scaler_scale": fw["scaler_scale"],
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            }
        )

        fold_records.append(
            {
                "fold": fold,
                "n_train_rows": int(len(tr_idx)),
                "n_val_rows": int(len(va_idx)),
                "n_train_engines": int(len(sp["tr_units"])),
                "n_val_engines": int(len(sp["va_units"])),
                "n_features": int(len(sp["active_sensors"])),
                "dropped_constant_sensors": sp["dropped_sensors"],
                "best_epoch": int(best_epoch),
                "epochs_run": int(epochs_run),
                "val_all_cycles_clipped": fold_all_clipped,
                "val_last_cycle": fold_last_engine,
            }
        )
        print(
            f"Fold {fold}: best_ep={best_epoch:2d}/{epochs_run:2d} | "
            f"Val(all) RMSE={fold_all_clipped['rmse']:.4f}, PHM08={fold_all_clipped['phm08_score']:.2f} | "
            f"Val(last) RMSE={fold_last_engine['rmse']:.4f}, PHM08={fold_last_engine['phm08_score']:.2f}"
        )

    elapsed_s = time.perf_counter() - t0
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
    print(f"Params: {param_count:,} | Runtime: {elapsed_s:.1f}s")
    print(
        f"CV OOF (all {oof_all_clipped['n_samples']} cycles vs clipped): "
        f"RMSE={oof_all_clipped['rmse']:.4f} (fold mean {np.mean(fold_rmses):.4f} ± {np.std(fold_rmses):.4f}) | "
        f"PHM08={oof_all_clipped['phm08_score']:.2f}"
    )
    print(
        f"CV OOF (last cycle, {oof_last_cycle['n_samples']} engines):    "
        f"RMSE={oof_last_cycle['rmse']:.4f} (fold mean {np.mean(fold_last_rmses):.4f} ± {np.std(fold_last_rmses):.4f}) | "
        f"PHM08={oof_last_cycle['phm08_score']:.2f}"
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

    artifact_path = MODELS_DIR / f"{experiment_name}.pt"
    torch.save(
        {
            "experiment": experiment_name,
            "model_label": model_label,
            "window_size": WINDOW_SIZE,
            "rul_cap": RUL_CAP,
            "architecture": arch_description,
            "trainable_params": param_count,
            "folds": saved_folds,
        },
        artifact_path,
    )
    print(f"Saved weights bundle to {artifact_path}")

    return {
        "experiment": experiment_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_label,
        "feature_set": f"raw_non_constant_sensors_scaled_window{WINDOW_SIZE}_left_padded",
        "window_size": WINDOW_SIZE,
        "scaling": "StandardScaler fit strictly on each training fold raw sensors",
        "candidate_sensors": SENSOR_COLS,
        "rul_cap_train": RUL_CAP,
        "cv_strategy": f"GroupKFold(n_splits={N_SPLITS}, groups=unit_id)",
        "data_paths": data_paths,
        "architecture": {**arch_description, "trainable_params": int(param_count)},
        "training_config": {
            "framework": f"PyTorch {torch.__version__}",
            "device": str(device),
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": f"ReduceLROnPlateau(factor=0.5, patience={LR_PATIENCE})",
            "loss": "MSELoss",
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "grad_clip_norm": 5.0,
            "seed": RANDOM_STATE,
            "runtime_seconds": round(elapsed_s, 2),
        },
        "model_artifact": str(artifact_path.relative_to(PROJECT_ROOT)),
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


def write_model_comparison_md(history: list[dict]) -> None:
    """Generate experiments/model_comparison.md directly from experiments/results.json."""
    best_test_rmse = min(r["test_metrics"]["raw_predictions"]["rmse"] for r in history)
    best_test_phm = min(r["test_metrics"]["raw_predictions"]["phm08_score"] for r in history)
    best_cv_rmse = min(r["cv_summary"]["oof_all_cycles_clipped"]["rmse"] for r in history)

    lines = [
        "# Model Comparison — NASA C-MAPSS FD001",
        "",
        "All models were evaluated with the exact same **5-fold `GroupKFold(groups=unit_id)`** split, ",
        "per-fold zero-variance sensor removal (training fold statistics only), training target ",
        "clipping at `CAP = 125`, and unclipped holdout test labels from `RUL_FD001.txt` (100 engines).",
        "",
        "## Summary Table",
        "",
        "| Experiment | Model | Features / Input | CV OOF RMSE (all cycles) | CV Fold RMSE (Mean ± Std) | CV OOF PHM08 (all cycles) | CV Last-Cycle RMSE | Test RMSE (unclipped) | Test PHM08 Score | Test Pred Range |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    for r in history:
        cv_all = r["cv_summary"]["oof_all_cycles_clipped"]
        cv_fold = r["cv_summary"]["fold_mean_std_all_cycles_clipped"]
        cv_last = r["cv_summary"]["oof_last_cycle"]
        tm = r["test_metrics"]
        traw = tm["raw_predictions"]

        cv_rmse_str = f"**{cv_all['rmse']:.4f}**" if cv_all["rmse"] == best_cv_rmse else f"{cv_all['rmse']:.4f}"
        te_rmse_str = f"**{traw['rmse']:.4f}**" if traw["rmse"] == best_test_rmse else f"{traw['rmse']:.4f}"
        te_phm_str = f"**{traw['phm08_score']:.2f}**" if traw["phm08_score"] == best_test_phm else f"{traw['phm08_score']:.2f}"

        feat_desc = {
            "raw_non_constant_sensors_per_fold": "15 raw sensors",
            "raw_plus_causal_rolling_ema_delta_slope_per_fold": "180 causal FE features (w=5,15,30 + delta + diff5)",
            f"raw_non_constant_sensors_scaled_window{WINDOW_SIZE}_left_padded": f"30-cycle × 15 scaled sensors (left-padded)",
        }.get(r["feature_set"], r["feature_set"])

        lines.append(
            f"| `{r['experiment']}` | {r['model']} | {feat_desc} | "
            f"{cv_rmse_str} | {cv_fold['rmse_mean']:.4f} ± {cv_fold['rmse_std']:.4f} | "
            f"{cv_all['phm08_score']:,.2f} | {cv_last['rmse']:.4f} | "
            f"{te_rmse_str} | {te_phm_str} | [{tm['pred_min']:.2f}, {tm['pred_max']:.2f}] |"
        )

    lines.extend(
        [
            "",
            "## Ranking by Holdout Test RMSE",
            "",
        ]
    )
    ranked = sorted(history, key=lambda r: r["test_metrics"]["raw_predictions"]["rmse"])
    for rank, r in enumerate(ranked, start=1):
        traw = r["test_metrics"]["raw_predictions"]
        cv_rmse = r["cv_summary"]["oof_all_cycles_clipped"]["rmse"]
        lines.append(
            f"{rank}. **`{r['experiment']}`** ({r['model']}) — Test RMSE **`{traw['rmse']:.4f}`**, "
            f"Test PHM08 **`{traw['phm08_score']:.2f}`**, CV OOF RMSE `{cv_rmse:.4f}`"
        )

    lines.extend(
        [
            "",
            "## Anti-Leakage & Protocol Notes",
            "",
            "- **Constant sensors dropped per fold (strictly training-fold stats):** `s_1, s_5, s_10, s_16, s_18, s_19` (15 active sensors retained).",
            "- **Scaling (PyTorch models):** `StandardScaler` fit strictly inside each training fold's raw sensors and applied to validation and test folds.",
            "- **Sequence windowing:** Causal 30-cycle sliding windows `(B, 30, 15)` grouped per `unit_id`; early cycles (`< 30`) and any short test trajectories are left-padded with each engine's first cycle.",
            "- **Ensembling:** Holdout test predictions for all 4 experiments average the 5 fold models.",
            "- **Lower is better** for both RMSE and NASA PHM08 asymmetric score (late predictions penalized more heavily than early ones).",
            "",
        ]
    )

    COMPARISON_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote comparison table to {COMPARISON_MD_PATH}")


def main() -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_path = resolve_data_file("train_FD001.txt")
    test_path = resolve_data_file("test_FD001.txt")
    rul_path = resolve_data_file("RUL_FD001.txt")
    data_paths = {
        "train": str(train_path.relative_to(PROJECT_ROOT)),
        "test": str(test_path.relative_to(PROJECT_ROOT)),
        "rul": str(rul_path.relative_to(PROJECT_ROOT)),
    }

    train_df = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=RUL_CAP)
    test_df = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")

    y_train = train_df["rul_clipped"].to_numpy(dtype=np.float64)
    y_train_raw = train_df["rul_raw"].to_numpy(dtype=np.float64)
    groups = train_df["unit_id"].to_numpy(dtype=int)

    gkf = GroupKFold(n_splits=N_SPLITS)
    fold_splits = []
    fold_windows = []

    print(
        f"Building {WINDOW_SIZE}-cycle causal sliding windows across {N_SPLITS}-fold GroupKFold..."
    )
    for fold, (tr_idx, va_idx) in enumerate(
        gkf.split(train_df, y_train, groups=groups), start=1
    ):
        tr_df = train_df.iloc[tr_idx]
        va_df = train_df.iloc[va_idx]
        tr_units = set(tr_df["unit_id"].unique())
        va_units = set(va_df["unit_id"].unique())
        assert tr_units.isdisjoint(va_units), "Data leakage detected: overlapping unit_id!"

        dropped = find_constant_columns(tr_df, SENSOR_COLS)
        active = [c for c in SENSOR_COLS if c not in dropped]

        # Strict anti-leakage: fit StandardScaler on training fold raw sensors ONLY
        scaler = StandardScaler()
        tr_scaled = scaler.fit_transform(tr_df[active].to_numpy(dtype=np.float64))
        va_scaled = scaler.transform(va_df[active].to_numpy(dtype=np.float64))
        te_scaled = scaler.transform(test_df[active].to_numpy(dtype=np.float64))

        X_tr_win = build_all_cycle_windows(tr_df, tr_scaled, window_size=WINDOW_SIZE)
        X_va_win = build_all_cycle_windows(va_df, va_scaled, window_size=WINDOW_SIZE)
        X_te_win = build_test_last_windows(test_df, te_scaled, window_size=WINDOW_SIZE)
        assert X_te_win.shape[0] == len(y_test_true)

        fold_splits.append(
            {
                "fold": fold,
                "tr_idx": tr_idx,
                "va_idx": va_idx,
                "tr_units": tr_units,
                "va_units": va_units,
                "dropped_sensors": dropped,
                "active_sensors": active,
            }
        )
        fold_windows.append(
            {
                "X_tr": X_tr_win,
                "X_va": X_va_win,
                "X_test": X_te_win,
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
            }
        )
        print(
            f"  Fold {fold}: active={len(active)} | X_tr={X_tr_win.shape}, "
            f"X_va={X_va_win.shape}, X_test={X_te_win.shape}"
        )

    cnn_record = run_cv_experiment(
        experiment_name="cnn1d_seq30",
        model_label="CompactCNN1D",
        model_fn=lambda num_features: CompactCNN1D(num_features=num_features, dropout=0.25),
        arch_description={
            "type": "1D-CNN",
            "conv_channels": [32, 64],
            "kernel_size": 3,
            "pooling": "concat(GlobalAvgPool, LastStep)",
            "mlp": [128, 32, 1],
            "dropout": 0.25,
            "norm": "BatchNorm1d",
        },
        train_df=train_df,
        test_df=test_df,
        y_train=y_train,
        y_train_raw=y_train_raw,
        y_test_true=y_test_true,
        fold_splits=fold_splits,
        fold_windows=fold_windows,
        device=device,
        data_paths=data_paths,
    )

    lstm_record = run_cv_experiment(
        experiment_name="lstm_seq30",
        model_label="CompactLSTM",
        model_fn=lambda num_features: CompactLSTM(
            num_features=num_features, hidden_size=64, dropout=0.25
        ),
        arch_description={
            "type": "1-layer LSTM",
            "hidden_size": 64,
            "num_layers": 1,
            "readout": "last_timestep",
            "mlp": [64, 32, 1],
            "dropout": [0.25, 0.20],
        },
        train_df=train_df,
        test_df=test_df,
        y_train=y_train,
        y_train_raw=y_train_raw,
        y_test_true=y_test_true,
        fold_splits=fold_splits,
        fold_windows=fold_windows,
        device=device,
        data_paths=data_paths,
    )

    # Append both experiments to experiments/results.json
    if RESULTS_PATH.exists():
        existing = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        history = existing if isinstance(existing, list) else [existing]
    else:
        history = []

    history.extend([cnn_record, lstm_record])
    RESULTS_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\nAppended cnn1d_seq30 and lstm_seq30 to {RESULTS_PATH}")

    write_model_comparison_md(history)


if __name__ == "__main__":
    main()

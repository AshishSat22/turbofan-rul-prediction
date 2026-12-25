"""Explainability & error-analysis diagnostics for saved LightGBM FE model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.model_selection import GroupKFold

from eda import (
    PROJECT_ROOT,
    RUL_CAP,
    SENSOR_COLS,
    add_train_rul,
    load_cmapss_split,
    load_rul_file,
)
from features import build_temporal_features
from metrics import evaluate_predictions, phm08_score_per_sample

MODEL_PATH = PROJECT_ROOT / "experiments" / "models" / "lgbm_fe.joblib"
OUT_DIR = PROJECT_ROOT / "experiments" / "explainability"
N_SPLITS = 5


def compute_ensemble_shap(
    fold_models: list,
    fold_feature_cols: list[list[str]],
    X_full: pd.DataFrame,
) -> tuple[shap.Explanation, np.ndarray]:
    """Compute exact 5-fold ensemble TreeSHAP values aligned to common features."""
    canonical_cols = fold_feature_cols[0]
    shap_sum = np.zeros((len(X_full), len(canonical_cols)), dtype=np.float64)
    base_sum = 0.0
    pred_sum = np.zeros(len(X_full), dtype=np.float64)

    for model, fcols in zip(fold_models, fold_feature_cols):
        if fcols != canonical_cols:
            raise ValueError(
                "Fold models have differing feature lists; cannot average SHAP directly."
            )
        X_in = X_full[fcols]
        pred_sum += model.predict(X_in)

        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_in)
        ev = explainer.expected_value
        base_val = float(np.asarray(ev).ravel()[0])

        shap_sum += np.asarray(sv, dtype=np.float64)
        base_sum += base_val

    n_folds = float(len(fold_models))
    mean_shap = shap_sum / n_folds
    mean_base = base_sum / n_folds
    mean_pred = pred_sum / n_folds

    # Sanity check: SHAP additivity matches ensemble prediction
    reconstructed = mean_base + mean_shap.sum(axis=1)
    max_diff = float(np.max(np.abs(reconstructed - mean_pred)))
    assert max_diff < 1e-3, f"SHAP additivity check failed (max_diff={max_diff})"
    print(f"SHAP additivity verified: max |base + sum(shap) - pred| = {max_diff:.2e}")

    explanation = shap.Explanation(
        values=mean_shap,
        base_values=np.full(len(X_full), mean_base, dtype=np.float64),
        data=X_full[canonical_cols].to_numpy(dtype=np.float64),
        feature_names=canonical_cols,
    )
    return explanation, mean_pred


def plot_global_shap(explanation: shap.Explanation, out_dir: Path) -> pd.DataFrame:
    """Save global SHAP beeswarm summary and top-15 mean |SHAP| bar chart."""
    # 1. Beeswarm plot (top 20 features)
    plt.figure(figsize=(11, 7.5))
    shap.plots.beeswarm(explanation, max_display=20, show=False)
    plt.title(
        "Global SHAP Beeswarm — Test Last-Cycle Snapshots (5-Fold LightGBM FE Ensemble)",
        fontsize=12,
        pad=14,
    )
    plt.xlabel("SHAP Value (impact on predicted RUL, cycles)")
    plt.tight_layout()
    plt.savefig(out_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Top-15 mean |SHAP| bar chart (clean custom styling for readability)
    mean_abs = np.abs(explanation.values).mean(axis=0)
    imp_df = (
        pd.DataFrame({"feature": explanation.feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    top15 = imp_df.head(15).iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 6.2))
    bars = ax.barh(top15["feature"], top15["mean_abs_shap"], color="#2a6f97")
    for bar, val in zip(bars, top15["mean_abs_shap"]):
        ax.text(
            val + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}",
            va="center",
            fontsize=8.5,
            color="#222222",
        )
    ax.set_xlabel("Mean |SHAP Value| (cycles)")
    ax.set_title(
        "Top 15 Features Driving RUL Predictions (Test Last-Cycle Snapshots)",
        fontsize=12.5,
        pad=12,
    )
    ax.set_xlim(0, top15["mean_abs_shap"].max() * 1.15)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "shap_top15_bar.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return imp_df


def plot_local_waterfall(
    explanation: shap.Explanation,
    row_idx: int,
    unit_id: int,
    status: str,
    y_pred: float,
    y_true: float,
    out_path: Path,
) -> None:
    """Save an individual SHAP waterfall plot for a single test engine."""
    plt.figure(figsize=(10.5, 6.8))
    shap.plots.waterfall(explanation[row_idx], max_display=12, show=False)
    plt.title(
        f"{status} Alert — Test Engine #{unit_id} | "
        f"Predicted RUL: {y_pred:.1f} cycles | True RUL: {y_true:.0f} cycles",
        fontsize=11.5,
        pad=18,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_test_pred_vs_actual(
    test_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> dict:
    """Plot predicted vs. actual RUL and asymmetric PHM08 error breakdown."""
    errors = y_pred - y_true  # d > 0: late/over-optimistic (higher penalty)
    penalties = phm08_score_per_sample(y_true, y_pred)
    metrics = evaluate_predictions(y_true, y_pred)

    late_mask = errors >= 0
    early_mask = ~late_mask
    late_phm_sum = float(penalties[late_mask].sum())
    early_phm_sum = float(penalties[early_mask].sum())
    late_phm_pct = 100.0 * late_phm_sum / metrics["phm08_score"]

    # Top-5 worst PHM08 contributors
    worst_idx = np.argsort(penalties)[::-1][:5]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Left: Predicted vs. Actual RUL
    ax = axes[0]
    lims = [0, max(float(y_true.max()), float(y_pred.max()), 150.0) + 5]
    # Shade over-optimistic (late) region above diagonal
    ax.fill_between(
        lims,
        lims,
        [lims[1], lims[1]],
        color="#d62828",
        alpha=0.06,
        label="Late / Over-optimistic region (d ≥ 0)",
    )
    ax.plot(lims, lims, "--", color="#264653", linewidth=1.3, label="Perfect prediction (y = x)")

    sizes = 35 + 4.5 * penalties
    ax.scatter(
        y_true[early_mask],
        y_pred[early_mask],
        s=sizes[early_mask],
        color="#2a6f97",
        alpha=0.75,
        edgecolors="white",
        linewidth=0.6,
        label=f"Early (d < 0, n={int(early_mask.sum())}, PHM={early_phm_sum:.1f})",
    )
    ax.scatter(
        y_true[late_mask],
        y_pred[late_mask],
        s=sizes[late_mask],
        color="#d62828",
        alpha=0.82,
        edgecolors="white",
        linewidth=0.6,
        label=f"Late (d ≥ 0, n={int(late_mask.sum())}, PHM={late_phm_sum:.1f})",
    )

    for idx in worst_idx:
        uid = int(test_meta.iloc[idx]["unit_id"])
        ax.annotate(
            f"u{uid} (d={errors[idx]:+.0f})",
            (y_true[idx], y_pred[idx]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
            color="#7a0010" if errors[idx] >= 0 else "#1d3557",
            fontweight="bold",
        )

    ax.axhline(RUL_CAP, color="#6c757d", linestyle=":", linewidth=1.0, label=f"Train CAP = {RUL_CAP}")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True RUL (unclipped, cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title(
        f"Test Set Predicted vs. Actual (n=100)\n"
        f"RMSE = {metrics['rmse']:.2f} | PHM08 = {metrics['phm08_score']:.2f} "
        f"({late_phm_pct:.1f}% from late predictions)"
    )
    ax.legend(fontsize=8.2, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    # Right: Residual distribution & sorted per-engine PHM08 penalty
    ax2 = axes[1]
    order = np.argsort(errors)
    sorted_err = errors[order]
    colors = ["#d62828" if e >= 0 else "#2a6f97" for e in sorted_err]
    ax2.bar(np.arange(len(sorted_err)), sorted_err, color=colors, width=0.9, alpha=0.85)
    ax2.axhline(0, color="#222222", linewidth=1.0)
    ax2.axhline(15, color="#d62828", linestyle=":", linewidth=0.9, alpha=0.7)
    ax2.axhline(-15, color="#2a6f97", linestyle=":", linewidth=0.9, alpha=0.7)
    ax2.set_xlabel("Test Engines (sorted by error d = y_pred − y_true)")
    ax2.set_ylabel("Prediction Error d (cycles)")
    ax2.set_title(
        "Asymmetric Error Profile Across 100 Test Engines\n"
        "(Red = Late/Over-optimistic, exp(d/10)−1 | Blue = Early, exp(−d/13)−1)"
    )
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "NASA C-MAPSS FD001: LightGBM FE Error Analysis (Holdout Test Set)",
        fontsize=13,
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    worst_engines = [
        {
            "unit_id": int(test_meta.iloc[idx]["unit_id"]),
            "y_true": float(y_true[idx]),
            "y_pred": float(y_pred[idx]),
            "error_d": float(errors[idx]),
            "phm08_penalty": float(penalties[idx]),
        }
        for idx in worst_idx
    ]
    return {
        "n_late": int(late_mask.sum()),
        "n_early": int(early_mask.sum()),
        "late_phm08_sum": late_phm_sum,
        "early_phm08_sum": early_phm_sum,
        "late_phm08_pct": late_phm_pct,
        "top5_worst_phm08_engines": worst_engines,
    }


def plot_val_degradation_curves(
    train_fe: pd.DataFrame,
    fold0_model,
    fold0_features: list[str],
    out_path: Path,
) -> list[dict]:
    """Plot full-lifecycle out-of-fold predicted vs. actual curves for 4 val engines."""
    y_dummy = train_fe["rul_clipped"].to_numpy(dtype=np.float64)
    groups = train_fe["unit_id"].to_numpy(dtype=int)
    gkf = GroupKFold(n_splits=N_SPLITS)
    _, va_idx = next(gkf.split(train_fe, y_dummy, groups=groups))

    val_df = train_fe.iloc[va_idx].copy()
    val_df["pred_rul"] = fold0_model.predict(val_df[fold0_features])

    # Select 4 representative validation engines spanning short -> long lifetime
    lengths = val_df.groupby("unit_id")["cycle"].max().sort_values()
    pick_pos = [0, len(lengths) // 3, (2 * len(lengths)) // 3, len(lengths) - 1]
    selected_units = [int(lengths.index[p]) for p in pick_pos]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.2))
    axes_flat = axes.ravel()
    engine_stats = []

    for ax, uid in zip(axes_flat, selected_units):
        eng = val_df[val_df["unit_id"] == uid].sort_values("cycle")
        cyc = eng["cycle"].to_numpy()
        y_raw = eng["rul_raw"].to_numpy()
        y_clip = eng["rul_clipped"].to_numpy()
        y_hat = eng["pred_rul"].to_numpy()
        m = evaluate_predictions(y_clip, y_hat)

        # Shaded maintenance alert bands
        ax.axhspan(0, 25, color="#d62828", alpha=0.07, label="Critical (<25)")
        ax.axhspan(25, 50, color="#f77f00", alpha=0.07, label="Warning (25–50)")

        ax.plot(cyc, y_raw, color="#adb5bd", linestyle=":", linewidth=1.3, label="Actual RUL (raw)")
        ax.plot(cyc, y_clip, color="#264653", linewidth=2.0, label=f"Target RUL (cap={RUL_CAP})")
        ax.plot(cyc, y_hat, color="#2a6f97", linewidth=1.6, alpha=0.92, label="Predicted RUL (OOF)")

        ax.set_title(
            f"Validation Engine #{uid} (life={int(cyc.max())} cycles) | "
            f"RMSE={m['rmse']:.2f}, PHM08={m['phm08_score']:.1f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Remaining Useful Life (cycles)")
        ax.set_ylim(-5, max(145.0, float(y_raw.max()) * 1.03))
        ax.grid(alpha=0.25)

        engine_stats.append(
            {
                "unit_id": uid,
                "max_cycle": int(cyc.max()),
                "rmse_vs_clipped": m["rmse"],
                "phm08_vs_clipped": m["phm08_score"],
                "last_cycle_pred": float(y_hat[-1]),
            }
        )

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Full-Lifecycle Out-of-Fold Degradation Curves (Fold 1 LightGBM FE Validation Engines)",
        fontsize=13,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return engine_stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    artifact = joblib.load(MODEL_PATH)
    fold_models = artifact["fold_models"]
    fold_feature_cols = artifact["fold_feature_cols"]
    feat_cfg = artifact["feature_config"]
    windows = tuple(feat_cfg["windows"])
    baseline_cycles = int(feat_cfg["baseline_cycles"])
    slope_lag = int(feat_cfg["slope_lag"])

    print(f"Loaded {artifact['model_type']} from {MODEL_PATH} ({len(fold_models)} folds)")

    # Build identical causal temporal features for train & test
    raw_train = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=int(feat_cfg["rul_cap"]))
    raw_test = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")

    train_fe = build_temporal_features(
        raw_train,
        SENSOR_COLS,
        windows=windows,
        baseline_cycles=baseline_cycles,
        slope_lag=slope_lag,
    )
    test_fe = build_temporal_features(
        raw_test,
        SENSOR_COLS,
        windows=windows,
        baseline_cycles=baseline_cycles,
        slope_lag=slope_lag,
    )
    test_last = (
        test_fe.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    # 1. Global SHAP on test last-cycle snapshots (exact 5-fold ensemble SHAP)
    print("Computing exact 5-fold TreeSHAP values on 100 test last-cycle snapshots...")
    explanation, y_test_pred = compute_ensemble_shap(
        fold_models, fold_feature_cols, test_last
    )
    imp_df = plot_global_shap(explanation, OUT_DIR)
    print("Top 10 features by mean |SHAP|:")
    print(imp_df.head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # 2. Local SHAP waterfalls: 1 Critical (pred < 25) & 1 Healthy (pred > 100)
    crit_candidates = np.where(y_test_pred < 25.0)[0]
    healthy_candidates = np.where(y_test_pred > 100.0)[0]
    if len(crit_candidates) == 0 or len(healthy_candidates) == 0:
        raise RuntimeError(
            f"Could not find required contrasting engines: "
            f"critical(<25)={len(crit_candidates)}, healthy(>100)={len(healthy_candidates)}"
        )

    # Pick representative contrasting engines: lowest predicted RUL (<25) and a high-RUL engine (>100)
    crit_idx = int(crit_candidates[np.argmin(y_test_pred[crit_candidates])])
    # Choose the engine with predicted RUL near the upper healthy tier (highest true & pred > 100)
    healthy_idx = int(healthy_candidates[np.argmax(y_test_pred[healthy_candidates])])

    crit_uid = int(test_last.iloc[crit_idx]["unit_id"])
    healthy_uid = int(test_last.iloc[healthy_idx]["unit_id"])
    crit_path = OUT_DIR / f"shap_waterfall_critical_u{crit_uid}.png"
    healthy_path = OUT_DIR / f"shap_waterfall_healthy_u{healthy_uid}.png"

    plot_local_waterfall(
        explanation,
        crit_idx,
        crit_uid,
        "CRITICAL",
        float(y_test_pred[crit_idx]),
        float(y_test_true[crit_idx]),
        crit_path,
    )
    plot_local_waterfall(
        explanation,
        healthy_idx,
        healthy_uid,
        "HEALTHY",
        float(y_test_pred[healthy_idx]),
        float(y_test_true[healthy_idx]),
        healthy_path,
    )
    print(
        f"Saved local waterfalls:\n"
        f"  Critical: engine #{crit_uid} (pred={y_test_pred[crit_idx]:.2f}, true={y_test_true[crit_idx]:.0f}) -> {crit_path.name}\n"
        f"  Healthy : engine #{healthy_uid} (pred={y_test_pred[healthy_idx]:.2f}, true={y_test_true[healthy_idx]:.0f}) -> {healthy_path.name}"
    )

    # 3. Error Analysis: Predicted vs. Actual (all 100 test engines)
    error_summary = plot_test_pred_vs_actual(
        test_last, y_test_true, y_test_pred, OUT_DIR / "test_pred_vs_actual.png"
    )
    print(
        f"Test error breakdown: late={error_summary['n_late']}, early={error_summary['n_early']} | "
        f"PHM08 from late={error_summary['late_phm08_sum']:.2f} ({error_summary['late_phm08_pct']:.1f}%)"
    )

    # 4. Full-lifecycle predicted vs. actual degradation curves (4 Fold-1 validation engines)
    val_curve_stats = plot_val_degradation_curves(
        train_fe, fold_models[0], fold_feature_cols[0], OUT_DIR / "val_degradation_curves.png"
    )
    print("Saved 4 OOF validation degradation curves:", [e["unit_id"] for e in val_curve_stats])

    summary = {
        "model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "expected_value_base_rul": float(explanation.base_values[0]),
        "test_metrics": evaluate_predictions(y_test_true, y_test_pred),
        "top_15_features": imp_df.head(15).to_dict(orient="records"),
        "local_examples": {
            "critical": {
                "unit_id": crit_uid,
                "pred_rul": float(y_test_pred[crit_idx]),
                "true_rul": float(y_test_true[crit_idx]),
                "plot": str(crit_path.relative_to(PROJECT_ROOT)),
            },
            "healthy": {
                "unit_id": healthy_uid,
                "pred_rul": float(y_test_pred[healthy_idx]),
                "true_rul": float(y_test_true[healthy_idx]),
                "plot": str(healthy_path.relative_to(PROJECT_ROOT)),
            },
        },
        "error_analysis": error_summary,
        "validation_degradation_engines": val_curve_stats,
        "plots_saved": [
            "experiments/explainability/shap_beeswarm.png",
            "experiments/explainability/shap_top15_bar.png",
            str(crit_path.relative_to(PROJECT_ROOT)),
            str(healthy_path.relative_to(PROJECT_ROOT)),
            "experiments/explainability/test_pred_vs_actual.png",
            "experiments/explainability/val_degradation_curves.png",
        ],
    }
    summary_path = OUT_DIR / "explainability_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved diagnostics and summary to {OUT_DIR}")


if __name__ == "__main__":
    main()

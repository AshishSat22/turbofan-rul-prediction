"""Generate publication-ready vector PDF figures and booktabs LaTeX tables for paper/."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from explain import compute_ensemble_shap
from features import build_temporal_features
from metrics import evaluate_predictions

PAPER_DIR = PROJECT_ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
TAB_DIR = PAPER_DIR / "tables"

EDA_SUMMARY_PATH = PROJECT_ROOT / "experiments" / "eda" / "eda_summary.json"
RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.json"
BENCHMARK_PATH = PROJECT_ROOT / "experiments" / "inference_benchmark.json"
EXPLAIN_SUMMARY_PATH = PROJECT_ROOT / "experiments" / "explainability" / "explainability_summary.json"
MODEL_PATH = PROJECT_ROOT / "experiments" / "models" / "lgbm_fe.joblib"

N_SPLITS = 5


def configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.titlesize": 10.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_sensor_degradation_pdf(train_df: pd.DataFrame, out_path: Path) -> None:
    """Export 2x3 degradation plot of the top 6 RUL-correlated sensors."""
    top_sensors = ["s_11", "s_4", "s_12", "s_7", "s_15", "s_21"]
    nice_labels = {
        "s_11": "s₁₁ (HPC Static Press.)",
        "s_4": "s₄ (LPT Outlet Temp.)",
        "s_12": "s₁₂ (Fuel Flow Ratio)",
        "s_7": "s₇ (HPC Total Press.)",
        "s_15": "s₁₅ (Bypass Ratio)",
        "s_21": "s₂₁ (LPT Coolant Bleed)",
    }

    sample_units = sorted(train_df["unit_id"].unique())[:10]
    subset = train_df[train_df["unit_id"].isin(sample_units)]
    agg = train_df.groupby("rul_raw")[top_sensors].agg(["mean", "std"])
    agg = agg.loc[agg.index <= 250]
    x = agg.index.to_numpy()

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.1), sharex=True)
    for ax, col in zip(axes.ravel(), top_sensors):
        for _, grp in subset.groupby("unit_id"):
            ax.plot(grp["rul_raw"], grp[col], color="#94a3b8", alpha=0.28, linewidth=0.55)
        mean = agg[(col, "mean")].to_numpy()
        std = agg[(col, "std")].fillna(0.0).to_numpy()
        ax.plot(x, mean, color="#b91c1c", linewidth=1.45, label="Fleet mean")
        ax.fill_between(x, mean - std, mean + std, color="#b91c1c", alpha=0.14, label="±1 SD")
        ax.axvline(RUL_CAP, color="#1e293b", linestyle=":", linewidth=1.0, label=f"CAP = {RUL_CAP}")
        ax.set_title(nice_labels[col], fontweight="bold", pad=4)
        ax.invert_xaxis()

    for ax in axes[1, :]:
        ax.set_xlabel("Remaining Cycles to Failure")
    axes[0, 0].set_ylabel("Sensor Reading")
    axes[1, 0].set_ylabel("Sensor Reading")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_model_comparison_pdf(history: list[dict], out_path: Path) -> None:
    """Export 3-panel bar chart comparing all 4 models from experiments/results.json."""
    label_map = {
        "baseline_lgbm_raw_sensors": "Baseline\nLGBM",
        "lgbm_fe_optuna": "LGBM + FE\n(Optuna)",
        "cnn1d_seq30": "1D-CNN\n(w=30)",
        "lstm_seq30": "1-Layer LSTM\n(w=30)",
    }
    colors_map = {
        "baseline_lgbm_raw_sensors": "#94a3b8",
        "lgbm_fe_optuna": "#1d4ed8",
        "cnn1d_seq30": "#d97706",
        "lstm_seq30": "#0f766e",
    }

    labels = [label_map.get(r["experiment"], r["experiment"]) for r in history]
    colors = [colors_map.get(r["experiment"], "#475569") for r in history]
    cv_rmse = [r["cv_summary"]["oof_all_cycles_clipped"]["rmse"] for r in history]
    test_rmse = [r["test_metrics"]["raw_predictions"]["rmse"] for r in history]
    test_phm = [r["test_metrics"]["raw_predictions"]["phm08_score"] for r in history]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75))
    panels = [
        ("CV OOF RMSE (cycles)", cv_rmse, "{:.2f}"),
        ("Test RMSE (cycles)", test_rmse, "{:.2f}"),
        ("Test PHM08 Score", test_phm, "{:.1f}"),
    ]
    xpos = np.arange(len(labels))
    for ax, (title, vals, fmt) in zip(axes, panels):
        bars = ax.bar(xpos, vals, color=colors, width=0.62, edgecolor="#1e293b", linewidth=0.4)
        ax.set_title(title, fontweight="bold", pad=6)
        ax.set_xticks(xpos)
        ax.set_xticklabels(labels, fontsize=7.2)
        ax.set_ylim(0, max(vals) * 1.24)
        ax.grid(axis="x", visible=False)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + max(vals) * 0.025,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if v == min(vals) else "normal",
            )
    axes[0].set_ylabel("Lower is better")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_shap_pdfs(
    explanation: shap.Explanation,
    y_test_pred: np.ndarray,
    y_test_true: np.ndarray,
    test_last: pd.DataFrame,
    beeswarm_path: Path,
    waterfall_path: Path,
) -> None:
    """Export native vector PDFs for global SHAP beeswarm and critical waterfall."""
    plt.figure(figsize=(6.4, 4.3))
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.xlabel("SHAP Value (impact on predicted RUL, cycles)", fontsize=8.8)
    plt.xticks(fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
    plt.close()

    crit_candidates = np.where(y_test_pred < 25.0)[0]
    crit_idx = int(crit_candidates[np.argmin(y_test_pred[crit_candidates])])
    crit_uid = int(test_last.iloc[crit_idx]["unit_id"])

    plt.figure(figsize=(6.3, 4.1))
    shap.plots.waterfall(explanation[crit_idx], max_display=10, show=False)
    plt.title(
        f"Test Engine #{crit_uid} — Pred: {y_test_pred[crit_idx]:.2f} cycles | True: {y_test_true[crit_idx]:.0f} cycles",
        fontsize=9.2,
        pad=15,
    )
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=300, bbox_inches="tight")
    plt.close()


def build_degradation_curves_pdf(
    train_fe: pd.DataFrame,
    fold0_model,
    fold0_features: list[str],
    out_path: Path,
) -> None:
    """Export 2x2 OOF validation degradation curves matching API alert thresholds."""
    y_dummy = train_fe["rul_clipped"].to_numpy(dtype=np.float64)
    groups = train_fe["unit_id"].to_numpy(dtype=int)
    gkf = GroupKFold(n_splits=N_SPLITS)
    _, va_idx = next(gkf.split(train_fe, y_dummy, groups=groups))

    val_df = train_fe.iloc[va_idx].copy()
    val_df["pred_rul"] = fold0_model.predict(val_df[fold0_features])

    lengths = val_df.groupby("unit_id")["cycle"].max().sort_values()
    pick_pos = [0, len(lengths) // 3, (2 * len(lengths)) // 3, len(lengths) - 1]
    selected_units = [int(lengths.index[p]) for p in pick_pos]

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.5))
    for ax, uid in zip(axes.ravel(), selected_units):
        eng = val_df[val_df["unit_id"] == uid].sort_values("cycle")
        cyc = eng["cycle"].to_numpy()
        y_raw = eng["rul_raw"].to_numpy()
        y_clip = eng["rul_clipped"].to_numpy()
        y_hat = eng["pred_rul"].to_numpy()
        m = evaluate_predictions(y_clip, y_hat)

        ax.axhspan(0, 25, color="#dc2626", alpha=0.08, label="Critical (<25)")
        ax.axhspan(25, 60, color="#d97706", alpha=0.08, label="Warning (25–60)")
        ax.plot(cyc, y_raw, color="#94a3b8", linestyle=":", linewidth=1.0, label="Actual (raw)")
        ax.plot(cyc, y_clip, color="#0f172a", linewidth=1.45, label=f"Target (cap={RUL_CAP})")
        ax.plot(cyc, y_hat, color="#1d4ed8", linewidth=1.15, alpha=0.92, label="Predicted (OOF)")

        ax.set_title(
            f"Engine #{uid} ({int(cyc.max())} cyc) | RMSE={m['rmse']:.2f}",
            fontweight="bold",
            pad=3,
        )
        ax.set_ylim(-5, max(145.0, float(y_raw.max()) * 1.04))

    for ax in axes[1, :]:
        ax.set_xlabel("Cycle")
    for ax in axes[:, 0]:
        ax.set_ylabel("RUL (cycles)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=5,
        frameon=True,
        fontsize=6.9,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def tex_sensor_list(sensors: list[str]) -> str:
    return ", ".join(s.replace("_", "\\_") for s in sensors)


def write_dataset_summary_tex(eda: dict, out_path: Path) -> None:
    tr = eda["train_integrity"]
    te = eda["test_integrity"]
    tr_s = tr["cycle_length_stats"]
    te_s = te["cycle_length_stats"]
    rul_s = eda["test_rul_stats"]
    const_s = eda["constant_sensors"]
    near_s = eda["near_constant_sensors"]
    active_count = 21 - len(const_s)

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{NASA C-MAPSS FD001 Dataset Summary and Sensor Selection}",
            "\\label{tab:dataset_summary}",
            "\\footnotesize",
            "\\begin{tabular}{@{}lrrr@{}}",
            "\\toprule",
            "\\textbf{Split / Attribute} & \\textbf{Train} & \\textbf{Test} & \\textbf{True RUL} \\\\",
            "\\midrule",
            f"Engines (\\texttt{{unit\\_id}}) & {tr['n_engines']} & {te['n_engines']} & {rul_s['count']} \\\\",
            f"Total Cycle Rows & {tr['shape'][0]:,} & {te['shape'][0]:,} & -- \\\\",
            f"Missing / Duplicate Rows & {tr['missing_values']} / {tr['duplicate_unit_cycle']} & {te['missing_values']} / {te['duplicate_unit_cycle']} & 0 / -- \\\\",
            f"Min -- Max Length (cycles) & {tr_s['min']:.0f} -- {tr_s['max']:.0f} & {te_s['min']:.0f} -- {te_s['max']:.0f} & {rul_s['min']:.0f} -- {rul_s['max']:.0f} \\\\",
            f"Mean $\\pm$ SD (cycles) & {tr_s['mean']:.2f} $\\pm$ {tr_s['std']:.2f} & {te_s['mean']:.2f} $\\pm$ {te_s['std']:.2f} & {rul_s['mean']:.2f} $\\pm$ {rul_s['std']:.2f} \\\\",
            f"Median (IQR) (cycles) & {tr_s['50%']:.1f} ({tr_s['25%']:.1f}--{tr_s['75%']:.1f}) & {te_s['50%']:.1f} ({te_s['25%']:.1f}--{te_s['75%']:.1f}) & {rul_s['median']:.1f} ({rul_s['q25']:.1f}--{rul_s['q75']:.1f}) \\\\",
            "\\midrule",
            f"\\multicolumn{{4}}{{@{{}}p{{0.94\\columnwidth}}@{{}}}}{{\\textbf{{Dropped constant sensors ({len(const_s)}):}} {tex_sensor_list(const_s)} (zero variance on every training fold).}} \\\\",
            f"\\multicolumn{{4}}{{@{{}}p{{0.94\\columnwidth}}@{{}}}}{{\\textbf{{Active sensors ({active_count}):}} {len(eda['informative_sensors'])} informative plus near-constant {tex_sensor_list(near_s)} (2 unique values, $\\sigma = 0.0014$). Operational settings: \\texttt{{op\\_3}} constant (100.0); \\texttt{{op\\_1}}, \\texttt{{op\\_2}} sea-level jitter.}} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    out_path.write_text(tex, encoding="utf-8")


def write_model_benchmark_tex(history: list[dict], out_path: Path) -> None:
    best_cv = min(r["cv_summary"]["oof_all_cycles_clipped"]["rmse"] for r in history)
    best_last = min(r["cv_summary"]["oof_last_cycle"]["rmse"] for r in history)
    best_te_rmse = min(r["test_metrics"]["raw_predictions"]["rmse"] for r in history)
    best_te_phm = min(r["test_metrics"]["raw_predictions"]["phm08_score"] for r in history)

    display_names = {
        "baseline_lgbm_raw_sensors": "Baseline LightGBM (15 raw)",
        "lgbm_fe_optuna": "FE LightGBM + Optuna (180 feat.)",
        "cnn1d_seq30": "1D-CNN ($w=30$, 12.0k params)",
        "lstm_seq30": "1-Layer LSTM ($w=30$, 22.8k params)",
    }

    rows = []
    for r in history:
        name = display_names.get(r["experiment"], r["experiment"].replace("_", "\\_"))
        cv_oof = r["cv_summary"]["oof_all_cycles_clipped"]["rmse"]
        f_mean = r["cv_summary"]["fold_mean_std_all_cycles_clipped"]["rmse_mean"]
        f_std = r["cv_summary"]["fold_mean_std_all_cycles_clipped"]["rmse_std"]
        cv_last = r["cv_summary"]["oof_last_cycle"]["rmse"]
        te_rmse = r["test_metrics"]["raw_predictions"]["rmse"]
        te_phm = r["test_metrics"]["raw_predictions"]["phm08_score"]

        def fmt(val: float, best: float, spec: str) -> str:
            s = spec.format(val)
            return f"\\textbf{{{s}}}" if abs(val - best) < 1e-12 else s

        rows.append(
            f"{name} & {fmt(cv_oof, best_cv, '{:.4f}')} & "
            f"{f_mean:.4f} $\\pm$ {f_std:.4f} & "
            f"{fmt(cv_last, best_last, '{:.4f}')} & "
            f"{fmt(te_rmse, best_te_rmse, '{:.4f}')} & "
            f"{fmt(te_phm, best_te_phm, '{:.2f}')} \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Five-Fold \\texttt{GroupKFold} Benchmark on NASA C-MAPSS FD001 (Lower is Better for All Metrics)}",
            "\\label{tab:model_benchmark}",
            "\\footnotesize",
            "\\begin{tabular}{@{}lrrrrr@{}}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{CV OOF RMSE} & \\textbf{CV Fold RMSE (Mean $\\pm$ SD)} & \\textbf{CV Last-Cycle RMSE} & \\textbf{Test RMSE} & \\textbf{Test PHM08} \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
        ]
    )
    out_path.write_text(tex, encoding="utf-8")


def fmt_sci_tex(val: float, digits: int = 2) -> str:
    mant, exp = f"{val:.{digits}e}".split("e")
    return f"{mant} \\times 10^{{{int(exp)}}}"


def write_inference_latency_tex(bench: dict, out_path: Path) -> None:
    ed = bench["export_details"]
    pc = bench["parity_check"]
    lat = bench["latency_ms"]
    nat = pc["native_test_metrics"]
    onx = pc["onnx_test_metrics"]

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{ONNX Numerical Parity and Single-Request CPU Inference Latency (\\texttt{lgbm\\_fe\\_optuna})}",
            "\\label{tab:inference_latency}",
            "\\footnotesize",
            "\\begin{tabular}{@{}lr@{}}",
            "\\toprule",
            "\\textbf{Metric / Property} & \\textbf{Value} \\\\",
            "\\midrule",
            f"ONNX Runtime Version / Provider & {bench['onnxruntime_version']} / \\texttt{{CPU}} \\\\",
            f"Opsets (\\texttt{{ai.onnx}} / \\texttt{{ai.onnx.ml}}) & {ed['opsets']['ai.onnx']} / {ed['opsets']['ai.onnx.ml']} (\\texttt{{{ed['precision']}}}) \\\\",
            f"Exported Graph Size / Trees & {bench['onnx_size_mb']:.2f}~MB / {ed['n_trees_total']:,} trees \\\\",
            f"Native Test RMSE / PHM08 & {nat['rmse']:.4f} / {nat['phm08_score']:.2f} \\\\",
            f"ONNX Test RMSE / PHM08 & {onx['rmse']:.4f} / {onx['phm08_score']:.2f} \\\\",
            f"Max $|\\Delta\\hat{{y}}|$ Parity Error ($n={pc['n_engines']}$) & ${fmt_sci_tex(pc['max_abs_diff'])}$ (pass $<10^{{-4}}$) \\\\",
            f"Mean $|\\Delta\\hat{{y}}|$ Parity Error & ${fmt_sci_tex(pc['mean_abs_diff'])}$ \\\\",
            "\\midrule",
            f"Benchmark Protocol (batch=1) & {lat['warmup_runs']} warm-up + {lat['timed_runs']:,} runs \\\\",
            f"CPU Latency p50 & {lat['p50_ms']:.3f}~ms \\\\",
            f"CPU Latency p95 & {lat['p95_ms']:.3f}~ms \\\\",
            f"CPU Latency p99 & {lat['p99_ms']:.3f}~ms \\\\",
            f"CPU Latency Mean $\\pm$ SD & {lat['mean_ms']:.3f} $\\pm$ {lat['std_ms']:.3f}~ms \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    out_path.write_text(tex, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    configure_ieee_style()

    eda_summary = json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))
    history = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))

    raw_train = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=RUL_CAP)
    raw_test = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")

    artifact = joblib.load(MODEL_PATH)
    fold_models = artifact["fold_models"]
    fold_feature_cols = artifact["fold_feature_cols"]
    feat_cfg = artifact["feature_config"]

    train_fe = build_temporal_features(
        raw_train,
        SENSOR_COLS,
        windows=tuple(feat_cfg["windows"]),
        baseline_cycles=int(feat_cfg["baseline_cycles"]),
        slope_lag=int(feat_cfg["slope_lag"]),
    )
    test_fe = build_temporal_features(
        raw_test,
        SENSOR_COLS,
        windows=tuple(feat_cfg["windows"]),
        baseline_cycles=int(feat_cfg["baseline_cycles"]),
        slope_lag=int(feat_cfg["slope_lag"]),
    )
    test_last = (
        test_fe.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    print("Generating vector PDF figures in paper/figures/...")
    build_sensor_degradation_pdf(raw_train, FIG_DIR / "sensor_degradation.pdf")
    build_model_comparison_pdf(history, FIG_DIR / "model_comparison.pdf")

    explanation, y_test_pred = compute_ensemble_shap(
        fold_models, fold_feature_cols, test_last
    )
    build_shap_pdfs(
        explanation,
        y_test_pred,
        y_test_true,
        test_last,
        FIG_DIR / "shap_beeswarm.pdf",
        FIG_DIR / "shap_critical_waterfall.pdf",
    )
    build_degradation_curves_pdf(
        train_fe,
        fold_models[0],
        fold_feature_cols[0],
        FIG_DIR / "rul_degradation_curves.pdf",
    )

    print("Generating booktabs LaTeX tables in paper/tables/...")
    write_dataset_summary_tex(eda_summary, TAB_DIR / "dataset_summary.tex")
    write_model_benchmark_tex(history, TAB_DIR / "model_benchmark.tex")
    write_inference_latency_tex(bench, TAB_DIR / "inference_latency.tex")

    print("Paper assets generated successfully:")
    for p in sorted(FIG_DIR.iterdir()):
        print(f"  figure: {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    for p in sorted(TAB_DIR.iterdir()):
        print(f"  table : {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()

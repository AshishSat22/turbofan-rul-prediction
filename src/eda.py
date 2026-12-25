"""Exploratory Data Analysis for NASA C-MAPSS FD001."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EDA_DIR = PROJECT_ROOT / "experiments" / "eda"

OP_COLS = [f"op_{i}" for i in range(1, 4)]
SENSOR_COLS = [f"s_{i}" for i in range(1, 22)]
COLUMNS = ["unit_id", "cycle", *OP_COLS, *SENSOR_COLS]
RUL_CAP = 125


def resolve_data_file(filename: str) -> Path:
    """Resolve raw C-MAPSS file path from data/raw or fallback archive/CMaps."""
    candidates = [
        PROJECT_ROOT / "data" / "raw" / filename,
        PROJECT_ROOT / "data" / "raw" / "archive" / "CMaps" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not find {filename}. Searched: {searched}")


def load_cmapss_split(filename: str) -> pd.DataFrame:
    """Load a space-separated C-MAPSS train/test file with the 26-column schema."""
    path = resolve_data_file(filename)
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(
            f"Expected {len(COLUMNS)} columns in {path}, got {df.shape[1]}"
        )
    df.columns = COLUMNS
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_rul_file(filename: str = "RUL_FD001.txt") -> np.ndarray:
    """Load ground-truth test RUL vector (unclipped)."""
    path = resolve_data_file(filename)
    return pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=np.float64)


def add_train_rul(df: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Compute raw and piecewise-linear capped RUL for training engines."""
    out = df.copy()
    max_cycle = out.groupby("unit_id")["cycle"].transform("max")
    out["rul_raw"] = max_cycle - out["cycle"]
    out["rul_clipped"] = out["rul_raw"].clip(upper=cap)
    return out


def analyze_feature_variability(
    df: pd.DataFrame,
    cols: list[str],
    near_const_std_tol: float = 1e-3,
    near_const_nunique_tol: int = 2,
) -> pd.DataFrame:
    """Summarize variance, uniqueness, and range for operational/sensor columns."""
    rows = []
    for col in cols:
        s = df[col]
        std = float(s.std(ddof=0))
        mean = float(s.mean())
        nunique = int(s.nunique(dropna=False))
        val_min = float(s.min())
        val_max = float(s.max())
        is_constant = bool(std == 0.0 or nunique <= 1)
        is_near_constant = bool(
            (not is_constant)
            and (std < near_const_std_tol or nunique <= near_const_nunique_tol)
        )
        # Note: near-constant columns can still hold weak binary/discrete info;
        # flag separately from strictly constant sensors.
        status = (
            "constant"
            if is_constant
            else ("near_constant" if is_near_constant else "informative")
        )
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "n_unique": nunique,
                "mean": mean,
                "std": std,
                "min": val_min,
                "max": val_max,
                "range": val_max - val_min,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def check_integrity(df: pd.DataFrame, name: str) -> dict:
    """Verify shapes, missing values, duplicates, and cycle continuity."""
    n_missing = int(df.isna().sum().sum())
    n_inf = int(np.isinf(df.select_dtypes(include=[np.number]).to_numpy()).sum())
    n_dupes = int(df.duplicated(subset=["unit_id", "cycle"]).sum())
    unit_counts = df.groupby("unit_id")["cycle"].agg(["min", "max", "count"])
    starts_at_1 = bool((unit_counts["min"] == 1).all())
    contiguous = bool((unit_counts["max"] - unit_counts["min"] + 1 == unit_counts["count"]).all())
    return {
        "split": name,
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "n_engines": int(df["unit_id"].nunique()),
        "missing_values": n_missing,
        "inf_values": n_inf,
        "duplicate_unit_cycle": n_dupes,
        "all_start_at_cycle_1": starts_at_1,
        "all_cycles_contiguous": contiguous,
        "cycle_length_stats": {
            k: float(v)
            for k, v in unit_counts["max"].describe().to_dict().items()
        },
    }


def plot_cycle_distributions(
    train_df: pd.DataFrame, test_df: pd.DataFrame, test_rul: np.ndarray, out_path: Path
) -> None:
    """Save engine cycle-length and test RUL distribution plots."""
    train_len = train_df.groupby("unit_id")["cycle"].max()
    test_len = test_df.groupby("unit_id")["cycle"].max()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    sns.histplot(train_len, bins=18, kde=True, ax=axes[0], color="#2a6f97")
    axes[0].axvline(train_len.mean(), color="#d62828", linestyle="--", label=f"Mean: {train_len.mean():.1f}")
    axes[0].axvline(train_len.median(), color="#f77f00", linestyle=":", label=f"Median: {train_len.median():.1f}")
    axes[0].set_title("Train Engine Run-to-Failure Length")
    axes[0].set_xlabel("Max Cycle")
    axes[0].set_ylabel("Engine Count")
    axes[0].legend()

    sns.histplot(test_len, bins=18, kde=True, ax=axes[1], color="#457b9d")
    axes[1].axvline(test_len.mean(), color="#d62828", linestyle="--", label=f"Mean: {test_len.mean():.1f}")
    axes[1].set_title("Test Observed Trajectory Length")
    axes[1].set_xlabel("Last Observed Cycle")
    axes[1].set_ylabel("Engine Count")
    axes[1].legend()

    sns.histplot(test_rul, bins=18, kde=True, ax=axes[2], color="#2a9d8f")
    axes[2].axvline(test_rul.mean(), color="#d62828", linestyle="--", label=f"Mean: {test_rul.mean():.1f}")
    axes[2].axvline(RUL_CAP, color="#264653", linestyle=":", label=f"Train Cap: {RUL_CAP}")
    axes[2].set_title("Test True RUL (Unclipped)")
    axes[2].set_xlabel("True RUL (Cycles)")
    axes[2].set_ylabel("Engine Count")
    axes[2].legend()

    fig.suptitle("NASA C-MAPSS FD001: Engine Lifecycle Distributions", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_correlations(
    train_df: pd.DataFrame, informative_sensors: list[str], out_path: Path
) -> None:
    """Save sensor correlation heatmap and correlation-with-RUL bar chart."""
    cols = [*informative_sensors, "rul_raw", "rul_clipped"]
    corr = train_df[cols].corr()

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.65, 1.0]}
    )

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=axes[0],
    )
    axes[0].set_title("Pearson Correlation Matrix (Informative Sensors + RUL)")

    rul_corr = (
        corr.loc[informative_sensors, "rul_clipped"]
        .sort_values()
    )
    colors = ["#d62828" if v < 0 else "#2a6f97" for v in rul_corr.values]
    axes[1].barh(rul_corr.index, rul_corr.values, color=colors)
    axes[1].axvline(0.0, color="#333333", linewidth=0.8)
    axes[1].set_xlim(-1.0, 1.0)
    axes[1].set_xlabel("Pearson r with RUL (clipped at 125)")
    axes[1].set_title("Sensor Correlation with Clipped RUL")
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("NASA C-MAPSS FD001: Feature Correlations", fontsize=13, y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_degradation_fleet(
    train_df: pd.DataFrame, sensors: list[str], out_path: Path
) -> None:
    """Plot fleet mean ± std degradation aligned to failure (cycles before failure)."""
    n = len(sensors)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.0 * nrows), sharex=True)
    axes_flat = axes.ravel()

    sample_units = sorted(train_df["unit_id"].unique())[:10]
    subset = train_df[train_df["unit_id"].isin(sample_units)]

    agg = train_df.groupby("rul_raw")[sensors].agg(["mean", "std"])
    # Limit x-axis to 0..250 cycles to failure where engine coverage is good
    agg = agg.loc[agg.index <= 250]

    for ax, col in zip(axes_flat, sensors):
        for uid, grp in subset.groupby("unit_id"):
            ax.plot(grp["rul_raw"], grp[col], color="#8d99ae", alpha=0.25, linewidth=0.8)
        x = agg.index.to_numpy()
        mean = agg[(col, "mean")].to_numpy()
        std = agg[(col, "std")].fillna(0.0).to_numpy()
        ax.plot(x, mean, color="#d62828", linewidth=1.8, label="Fleet mean")
        ax.fill_between(x, mean - std, mean + std, color="#d62828", alpha=0.15)
        ax.axvline(RUL_CAP, color="#264653", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.invert_xaxis()
        ax.grid(alpha=0.25)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    for ax in axes_flat[(nrows - 1) * ncols : n]:
        ax.set_xlabel("Remaining Cycles (RUL raw)")

    fig.suptitle(
        "NASA C-MAPSS FD001: Sensor Degradation Toward Failure (Fleet Mean ± 1 SD; dashed = CAP 125)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_sensor_degradation_engines(
    train_df: pd.DataFrame, sensors: list[str], out_path: Path
) -> None:
    """Plot forward-time traces for 3 representative engines (short, median, long life)."""
    lengths = train_df.groupby("unit_id")["cycle"].max().sort_values()
    rep_units = [
        ("Short", int(lengths.index[0]), int(lengths.iloc[0])),
        ("Median", int(lengths.index[len(lengths) // 2]), int(lengths.iloc[len(lengths) // 2])),
        ("Long", int(lengths.index[-1]), int(lengths.iloc[-1])),
    ]
    palette = {"Short": "#d62828", "Median": "#2a6f97", "Long": "#2a9d8f"}

    top_sensors = sensors[: min(len(sensors), 8)]
    ncols = 4
    nrows = int(np.ceil(len(top_sensors) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.3 * nrows), sharex=False)
    axes_flat = axes.ravel()

    for ax, col in zip(axes_flat, top_sensors):
        for label, uid, max_c in rep_units:
            grp = train_df[train_df["unit_id"] == uid].sort_values("cycle")
            ax.plot(
                grp["cycle"],
                grp[col],
                label=f"{label} (u{uid}, {max_c}c)",
                color=palette[label],
                alpha=0.8,
                linewidth=1.1,
            )
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.grid(alpha=0.25)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.0))

    for ax in axes_flat[len(top_sensors) :]:
        ax.set_visible(False)

    fig.suptitle(
        "NASA C-MAPSS FD001: Top Correlated Sensors Over Cycle (Representative Engines)",
        fontsize=13,
        y=1.05,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    train_path = resolve_data_file("train_FD001.txt")
    test_path = resolve_data_file("test_FD001.txt")
    rul_path = resolve_data_file("RUL_FD001.txt")
    print(f"Loaded paths:\n  train: {train_path}\n  test : {test_path}\n  rul  : {rul_path}")

    train_df = add_train_rul(load_cmapss_split("train_FD001.txt"), cap=RUL_CAP)
    test_df = load_cmapss_split("test_FD001.txt")
    test_rul = load_rul_file("RUL_FD001.txt")

    train_integrity = check_integrity(train_df.drop(columns=["rul_raw", "rul_clipped"]), "train_FD001")
    test_integrity = check_integrity(test_df, "test_FD001")

    print("\n=== Integrity & Shapes ===")
    for info in (train_integrity, test_integrity):
        print(
            f"{info['split']}: shape={tuple(info['shape'])}, engines={info['n_engines']}, "
            f"missing={info['missing_values']}, inf={info['inf_values']}, "
            f"dupes={info['duplicate_unit_cycle']}, starts_at_1={info['all_start_at_cycle_1']}, "
            f"contiguous={info['all_cycles_contiguous']}"
        )
        s = info["cycle_length_stats"]
        print(
            f"  cycle lengths: min={s['min']:.0f}, q25={s['25%']:.1f}, median={s['50%']:.1f}, "
            f"mean={s['mean']:.2f}, std={s['std']:.2f}, q75={s['75%']:.1f}, max={s['max']:.0f}"
        )
    print(
        f"RUL_FD001: shape={test_rul.shape}, missing={int(np.isnan(test_rul).sum())}, "
        f"min={test_rul.min():.0f}, median={np.median(test_rul):.1f}, "
        f"mean={test_rul.mean():.2f}, max={test_rul.max():.0f}"
    )

    op_var = analyze_feature_variability(train_df, OP_COLS, near_const_std_tol=1e-2)
    sensor_var = analyze_feature_variability(train_df, SENSOR_COLS, near_const_std_tol=1e-3, near_const_nunique_tol=2)

    print("\n=== Operational Settings Variability (train_FD001) ===")
    print(op_var[["column", "n_unique", "mean", "std", "min", "max", "status"]].to_string(index=False))

    print("\n=== Sensor Variability (train_FD001) ===")
    print(
        sensor_var[["column", "n_unique", "mean", "std", "min", "max", "range", "status"]].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    constant_sensors = sensor_var.loc[sensor_var["status"] == "constant", "column"].tolist()
    near_constant_sensors = sensor_var.loc[sensor_var["status"] == "near_constant", "column"].tolist()
    informative_sensors = sensor_var.loc[sensor_var["status"] == "informative", "column"].tolist()

    print(f"\nConstant sensors (drop): {constant_sensors}")
    print(f"Near-constant sensors (std < 1e-3 or nunique <= 2): {near_constant_sensors}")
    print(f"Informative sensors ({len(informative_sensors)}): {informative_sensors}")

    # Correlations with clipped RUL for informative sensors
    corr_with_rul = (
        train_df[informative_sensors + ["rul_clipped"]]
        .corr()["rul_clipped"]
        .drop("rul_clipped")
        .reindex(
            train_df[informative_sensors + ["rul_clipped"]]
            .corr()["rul_clipped"]
            .drop("rul_clipped")
            .abs()
            .sort_values(ascending=False)
            .index
        )
    )
    print("\n=== Top Sensors by |Pearson r| with Clipped RUL ===")
    print(corr_with_rul.to_string(float_format=lambda x: f"{x:.4f}"))

    # Save plots
    plot_cycle_distributions(
        train_df, test_df, test_rul, EDA_DIR / "cycle_length_distribution.png"
    )
    plot_correlations(
        train_df, informative_sensors, EDA_DIR / "correlation_heatmap.png"
    )
    plot_sensor_degradation_fleet(
        train_df, informative_sensors, EDA_DIR / "sensor_degradation_fleet.png"
    )
    plot_sensor_degradation_engines(
        train_df, corr_with_rul.index.tolist(), EDA_DIR / "sensor_degradation_engines.png"
    )

    # Also save JSON summary for downstream inspection
    summary = {
        "data_paths": {
            "train": str(train_path.relative_to(PROJECT_ROOT)),
            "test": str(test_path.relative_to(PROJECT_ROOT)),
            "rul": str(rul_path.relative_to(PROJECT_ROOT)),
        },
        "train_integrity": train_integrity,
        "test_integrity": test_integrity,
        "test_rul_stats": {
            "count": int(test_rul.size),
            "min": float(test_rul.min()),
            "q25": float(np.percentile(test_rul, 25)),
            "median": float(np.median(test_rul)),
            "mean": float(test_rul.mean()),
            "std": float(test_rul.std()),
            "q75": float(np.percentile(test_rul, 75)),
            "max": float(test_rul.max()),
        },
        "constant_sensors": constant_sensors,
        "near_constant_sensors": near_constant_sensors,
        "informative_sensors": informative_sensors,
        "op_variability": op_var.to_dict(orient="records"),
        "sensor_variability": sensor_var.to_dict(orient="records"),
        "sensor_corr_with_rul_clipped": {
            k: float(v) for k, v in corr_with_rul.items()
        },
        "plots_saved": [
            "experiments/eda/cycle_length_distribution.png",
            "experiments/eda/correlation_heatmap.png",
            "experiments/eda/sensor_degradation_fleet.png",
            "experiments/eda/sensor_degradation_engines.png",
        ],
    }
    summary_path = EDA_DIR / "eda_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved EDA plots and summary to {EDA_DIR}")


if __name__ == "__main__":
    main()

"""Per-engine causal temporal feature engineering for NASA C-MAPSS."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WINDOWS: tuple[int, ...] = (5, 15, 30)
DEFAULT_BASELINE_CYCLES: int = 5
DEFAULT_SLOPE_LAG: int = 5


def sensor_feature_names(
    sensor_cols: list[str],
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    baseline_cycles: int = DEFAULT_BASELINE_CYCLES,
    slope_lag: int = DEFAULT_SLOPE_LAG,
) -> list[str]:
    """Return ordered raw + engineered feature names for the supplied sensors."""
    names: list[str] = list(sensor_cols)
    for col in sensor_cols:
        for w in windows:
            names.append(f"{col}_roll_mean_{w}")
            names.append(f"{col}_roll_std_{w}")
            names.append(f"{col}_ema_{w}")
        names.append(f"{col}_delta_init{baseline_cycles}")
        names.append(f"{col}_diff_{slope_lag}")
    return names


def build_temporal_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    baseline_cycles: int = DEFAULT_BASELINE_CYCLES,
    slope_lag: int = DEFAULT_SLOPE_LAG,
) -> pd.DataFrame:
    """Create strictly causal, per-engine temporal features grouped by unit_id.

    All rolling, EMA, healthy-baseline delta, and lag-difference features are
    computed exclusively within each engine (`unit_id`) ordered by `cycle`,
    with `min_periods=1` and zero future leakage so early cycles are preserved.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing `unit_id`, `cycle`, and `sensor_cols`.
    sensor_cols : list[str]
        Sensor columns to transform.
    windows : tuple[int, ...], default (5, 15, 30)
        Window lengths (cycles) for rolling mean, rolling std (ddof=0), and EMA.
    baseline_cycles : int, default 5
        Number of initial healthy cycles defining each engine's baseline mean.
        For early cycles (cycle <= baseline_cycles), an expanding causal mean is
        used so cycle t never reads future cycles.
    slope_lag : int, default 5
        Lag in cycles for the short-term slope difference (x_t - x_{t - lag}).
    """
    orig_index = df.index
    work = df.sort_values(["unit_id", "cycle"], kind="mergesort").copy()

    unit_ids = work["unit_id"]
    pos_in_unit = work.groupby("unit_id", sort=False).cumcount()
    in_baseline = pos_in_unit < baseline_cycles
    baseline_count = in_baseline.groupby(unit_ids, sort=False).cumsum()

    new_cols: dict[str, pd.Series] = {}

    for col in sensor_cols:
        grp = work.groupby("unit_id", sort=False)[col]

        for w in windows:
            new_cols[f"{col}_roll_mean_{w}"] = grp.transform(
                lambda s, win=w: s.rolling(window=win, min_periods=1).mean()
            )
            new_cols[f"{col}_roll_std_{w}"] = grp.transform(
                lambda s, win=w: s.rolling(window=win, min_periods=1).std(ddof=0)
            )
            new_cols[f"{col}_ema_{w}"] = grp.transform(
                lambda s, win=w: s.ewm(span=win, min_periods=1, adjust=False).mean()
            )

        # Causal healthy-baseline mean over first `baseline_cycles` cycles
        masked_sum = (
            work[col].where(in_baseline, 0.0).groupby(unit_ids, sort=False).cumsum()
        )
        baseline_mean = masked_sum / baseline_count
        new_cols[f"{col}_delta_init{baseline_cycles}"] = work[col] - baseline_mean

        # Short-term slope: current reading minus reading `slope_lag` cycles prior
        new_cols[f"{col}_diff_{slope_lag}"] = grp.diff(slope_lag).fillna(0.0)

    feat_df = pd.DataFrame(new_cols, index=work.index)
    out = pd.concat([work, feat_df], axis=1)

    # Restore exact original row order and index
    out = out.loc[orig_index]
    return out


if __name__ == "__main__":
    # Programmatic zero-future-leakage and no-NaN verification
    from eda import SENSOR_COLS, load_cmapss_split

    sample = load_cmapss_split("train_FD001.txt")
    sample = sample[sample["unit_id"].isin([1, 2, 3])].copy()
    test_cols = ["s_2", "s_4", "s_11"]

    full_feat = build_temporal_features(sample, test_cols)
    expected = sensor_feature_names(test_cols)
    assert all(c in full_feat.columns for c in expected), "Missing expected feature columns"
    assert full_feat[expected].isna().sum().sum() == 0, "Unexpected NaNs in engineered features"
    assert np.isfinite(full_feat[expected].to_numpy()).all(), "Non-finite values detected"

    # Perturb future cycles (cycle > 10) for unit 1 and verify cycles <= 10 are unchanged
    perturbed = sample.copy()
    mask_future = (perturbed["unit_id"] == 1) & (perturbed["cycle"] > 10)
    perturbed.loc[mask_future, test_cols] += 999.0
    pert_feat = build_temporal_features(perturbed, test_cols)

    check_rows = (sample["unit_id"] == 1) & (sample["cycle"] <= 10)
    np.testing.assert_allclose(
        full_feat.loc[check_rows, expected].to_numpy(),
        pert_feat.loc[check_rows, expected].to_numpy(),
        atol=1e-12,
        err_msg="Future leakage detected in unit 1 cycles <= 10!",
    )

    # Also perturb cycles <= 3 of unit 2 and confirm unit 1 is completely unaffected
    perturbed2 = sample.copy()
    perturbed2.loc[perturbed2["unit_id"] == 2, test_cols] += 500.0
    pert_feat2 = build_temporal_features(perturbed2, test_cols)
    u1_rows = sample["unit_id"] == 1
    np.testing.assert_allclose(
        full_feat.loc[u1_rows, expected].to_numpy(),
        pert_feat2.loc[u1_rows, expected].to_numpy(),
        atol=1e-12,
        err_msg="Cross-engine leakage detected!",
    )

    # Early-cycle causal delta check for unit 1 cycle 1 and cycle 5
    u1 = full_feat[full_feat["unit_id"] == 1].sort_values("cycle")
    assert np.isclose(u1.iloc[0]["s_2_delta_init5"], 0.0)
    assert np.isclose(u1.iloc[0]["s_2_roll_std_5"], 0.0)
    assert np.isclose(u1.iloc[0]["s_2_diff_5"], 0.0)
    assert np.isclose(
        u1.iloc[4]["s_2_delta_init5"],
        u1.iloc[4]["s_2"] - u1.iloc[:5]["s_2"].mean(),
    )
    assert np.isclose(
        u1.iloc[10]["s_2_delta_init5"],
        u1.iloc[10]["s_2"] - u1.iloc[:5]["s_2"].mean(),
    )
    assert np.isclose(
        u1.iloc[10]["s_2_diff_5"],
        u1.iloc[10]["s_2"] - u1.iloc[5]["s_2"],
    )

    print(
        f"features.py checks passed! Generated {len(expected)} features "
        f"for {len(test_cols)} sensors (zero future leakage, zero cross-engine leakage, 0 NaNs)."
    )

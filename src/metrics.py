"""Evaluation metrics for NASA C-MAPSS RUL prediction."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]) -> float:
    """Compute Root Mean Squared Error (lower is better)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def phm08_score_per_sample(
    y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]
) -> np.ndarray:
    """Compute per-engine NASA PHM08 asymmetric score.

    Let d = y_pred - y_true:
      - If d < 0 (early prediction):  s = exp(-d / 13) - 1
      - If d >= 0 (late prediction):  s = exp( d / 10) - 1
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")
    d = yp - yt
    return np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))


def phm08_score(
    y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]
) -> float:
    """Compute total NASA PHM08 asymmetric score (sum over samples; lower is better)."""
    return float(np.sum(phm08_score_per_sample(y_true, y_pred)))


def evaluate_predictions(
    y_true: np.ndarray | list[float], y_pred: np.ndarray | list[float]
) -> dict[str, float | int]:
    """Return a summary dict with RMSE, total PHM08 score, mean PHM08 score, and count."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    scores = phm08_score_per_sample(yt, yp)
    return {
        "n_samples": int(yt.size),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "phm08_score": float(np.sum(scores)),
        "phm08_mean": float(np.mean(scores)),
    }


if __name__ == "__main__":
    # Quick sanity check
    yt = np.array([50.0, 50.0, 50.0])
    yp = np.array([50.0, 40.0, 60.0])  # d = 0, -10 (early), +10 (late)
    s = phm08_score_per_sample(yt, yp)
    assert np.isclose(s[0], 0.0)
    assert s[2] > s[1], "Late prediction must be penalized more heavily than early prediction"
    print("metrics.py sanity check passed:", evaluate_predictions(yt, yp))

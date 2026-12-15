"""The evaluation method: training windows, the forecasting VAR, the COVID mask and the scores.

The notebook (pipeline.ipynb) calls these functions; keeping them here makes them testable and keeps
the notebook to the narrative. Every forecast frame has the columns
window, group, generator, method, variant, series, origin, h, y_true, y_pred.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

LAGS = 2
FIT_END = pd.Timestamp("2015-12-01")
WINDOWS = {                      # every window ends where the test period starts
    "full": pd.Timestamp("1962-07-01"),
    "10y": pd.Timestamp("2006-01-01"),
    "5y": pd.Timestamp("2011-01-01"),
}
COVID = (pd.Timestamp("2020-02-01"), pd.Timestamp("2021-06-01"))
MODEL_KEYS = ["window", "group", "generator", "method", "variant"]
REFERENCE = "real_ols"           # every score is relative to the real-data VAR of the same window


# ---------------------------------------------------------------- windows

def window(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """The rows of a monthly frame inside training window `name` (start .. 2015-12)."""
    if name not in WINDOWS:
        raise ValueError(f"unknown window {name!r}; expected one of {list(WINDOWS)}")
    start = WINDOWS[name]
    if frame.index.min() > start or frame.index.max() < FIT_END:
        raise ValueError(f"data does not cover window {name} ({start:%Y-%m}..{FIT_END:%Y-%m})")
    return frame.loc[start:FIT_END]


def standardize(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Standardize every row with the mean and standard deviation of window `name` only, so a
    short window carries no information from the longer history (test data uses the same constants)."""
    inside = window(frame, name)
    return (frame - inside.mean()) / inside.std()


# ---------------------------------------------------------------- the VAR

def lagged(panel: np.ndarray, lags: int = LAGS) -> tuple[np.ndarray, np.ndarray]:
    """(X, Y) for a VAR with intercept: each X row is [1, y_{t-1}, ..., y_{t-lags}]."""
    panel = np.asarray(panel, dtype=float)
    T = len(panel)
    X = np.hstack([np.ones((T - lags, 1))] + [panel[lags - lag:T - lag] for lag in range(1, lags + 1)])
    return X, panel[lags:]


def pool(panels: np.ndarray, lags: int = LAGS) -> tuple[np.ndarray, np.ndarray]:
    """Stack the lagged rows of several panels; lags never cross from one panel into the next."""
    parts = [lagged(panel, lags) for panel in panels]
    return np.vstack([X for X, _ in parts]), np.vstack([Y for _, Y in parts])


def ols(X: np.ndarray, Y: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) least squares: B minimising sum_i w_i ||Y_i - X_i B||^2."""
    if weights is None:
        return np.linalg.lstsq(X, Y, rcond=None)[0]
    root = np.sqrt(np.asarray(weights, dtype=float))[:, None]
    return np.linalg.lstsq(X * root, Y * root, rcond=None)[0]


def augmented(X_real: np.ndarray, Y_real: np.ndarray, X_syn: np.ndarray, Y_syn: np.ndarray,
              ratio: float) -> np.ndarray:
    """OLS on real plus synthetic rows, the synthetic rows weighted to total `ratio` x the real rows."""
    weights = np.concatenate([np.ones(len(X_real)), np.full(len(X_syn), ratio * len(X_real) / len(X_syn))])
    return ols(np.vstack([X_real, X_syn]), np.vstack([Y_real, Y_syn]), weights)


def mean_model(values: np.ndarray, lags: int = LAGS) -> np.ndarray:
    """Coefficients that always forecast the mean of `values` (the no-model floor)."""
    values = np.asarray(values, dtype=float)
    B = np.zeros((1 + lags * values.shape[1], values.shape[1]))
    B[0] = values.mean(axis=0)
    return B


def forecast(B: np.ndarray, history: np.ndarray, horizons: Sequence[int]) -> dict[int, np.ndarray]:
    """Iterated forecasts from history (..., lags, k) ending at the origin; returns {h: (..., k)}."""
    hist = np.array(history, dtype=float)
    lags = (B.shape[0] - 1) // hist.shape[-1]
    out = {}
    for step in range(1, max(horizons) + 1):
        X = np.concatenate([np.ones(hist.shape[:-2] + (1,))] + [hist[..., -lag, :] for lag in range(1, lags + 1)],
                           axis=-1)
        prediction = X @ B
        hist = np.concatenate([hist[..., 1:, :], prediction[..., None, :]], axis=-2)
        if step in horizons:
            out[step] = prediction
    return out


# ---------------------------------------------------------------- COVID mask

def _month_number(dates: pd.DatetimeIndex | pd.Timestamp) -> np.ndarray:
    return np.asarray(dates.year) * 12 + np.asarray(dates.month)


def touches_covid(origins: pd.DatetimeIndex, h: int | np.ndarray, lags: int = LAGS) -> np.ndarray:
    """True where the target month (origin + h) or an input month (the last `lags` up to the origin)
    falls in the COVID window, Feb 2020 .. Jun 2021."""
    first, last = (_month_number(date) for date in COVID)
    origin = _month_number(pd.DatetimeIndex(origins))
    target = origin + np.asarray(h)
    target_hit = (target >= first) & (target <= last)
    input_hit = (origin >= first) & (origin - lags + 1 <= last)
    return target_hit | input_hit


# ---------------------------------------------------------------- scores

def geomean(values: Sequence[float]) -> float:
    return float(np.exp(np.mean(np.log(np.asarray(values, dtype=float)))))


def relative_rmse(forecasts: pd.DataFrame) -> pd.DataFrame:
    """RMSE over origins per model, series and horizon, divided by the real-data VAR's RMSE."""
    squared = forecasts.assign(se=(forecasts["y_pred"] - forecasts["y_true"]) ** 2)
    rmse = squared.groupby(MODEL_KEYS + ["series", "h"])["se"].mean().pow(0.5).rename("rmse").reset_index()
    cell = ["window", "group", "series", "h"]
    baseline = rmse.loc[rmse["variant"] == REFERENCE, cell + ["rmse"]].rename(columns={"rmse": "baseline"})
    merged = rmse.merge(baseline, on=cell, how="left")
    return merged.assign(rel=merged["rmse"] / merged["baseline"]).drop(columns="baseline")


def scores(rel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Group score = geometric mean over series x horizons; overall = geometric mean over groups."""
    groups = rel.groupby(MODEL_KEYS)["rel"].apply(geomean).rename("score").reset_index()
    overall = (groups.groupby(["window", "generator", "method", "variant"])
               .agg(score=("score", geomean), n_groups=("group", "nunique")).reset_index())
    return groups, overall


def diebold_mariano(d: np.ndarray, h: int, lags: int = 11) -> tuple[float, float]:
    """DM test on a loss difference d (corpus minus reference): Newey-West variance, the
    Harvey-Leybourne-Newbold correction and a two-sided t(T-1) p-value. Positive = corpus worse."""
    d = np.asarray(d, dtype=float)
    T, centered = len(d), d - d.mean()
    variance = centered @ centered / T
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / T
    statistic = d.mean() / np.sqrt(variance / T)
    statistic *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=T - 1))

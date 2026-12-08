"""Shared forecast-target alignment helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def future_levels(
    levels: pd.DataFrame,
    change_dates: pd.DatetimeIndex,
    origin_position: int,
    target: str,
    horizon: int,
) -> np.ndarray:
    """Return target levels strictly after an origin indexed in first differences."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    future_dates = change_dates[origin_position + 1 : origin_position + horizon + 1]
    if len(future_dates) != horizon:
        raise ValueError("The changes index does not contain the requested horizon.")
    if target not in levels:
        raise ValueError(f"Target series is not present in levels: {target}")
    try:
        values = levels.loc[future_dates, target].to_numpy(dtype=float)
    except KeyError as error:
        raise ValueError("A forecast target date is missing from levels.") from error
    if not np.isfinite(values).all():
        raise ValueError("Future target levels must be finite.")
    return values

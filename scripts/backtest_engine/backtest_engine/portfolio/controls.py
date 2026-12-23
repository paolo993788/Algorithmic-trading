"""Volatility targeting and drawdown control.

The exposure applied to the return of day t is computed from information available at the close of
day t - 1. Returns are simple daily returns on capital; a profit in currency becomes a return on a
risk budget with `volatility_targeted`.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import pandas as pd


def ewma_volatility(
    returns: pd.Series, halflife=60.0, min_periods=20, periods_per_year=252.0
) -> pd.Series:
    """Annual volatility estimated with exponential weights on the data up to t - 1, mean zero."""
    variance = (returns**2).ewm(halflife=halflife, min_periods=min_periods).mean().shift(1)
    return np.sqrt(variance * periods_per_year)


def volatility_targeted(
    pnl: pd.Series,
    target=0.10,
    halflife=60.0,
    risk: pd.Series | None = None,
    max_scale: float | None = None,
    min_periods=20,
    periods_per_year=252.0,
) -> pd.Series:
    """Returns or profits scaled to an annual volatility target with past data only.

    `risk` is the daily return or profit of one unit of the position whose volatility is estimated,
    by default `pnl` itself. For a strategy that is often flat, such as pairs trading, pass the
    profit of a unit that is always open: the scaled returns then have the target volatility while
    invested. For a profit in currency the result is the return on a capital of one unit of currency
    per unit of annual volatility.
    """
    vol = ewma_volatility(pnl if risk is None else risk, halflife, min_periods, periods_per_year)
    scale = target / vol.replace(0.0, np.nan)
    if max_scale is not None:
        scale = scale.clip(upper=max_scale)
    return (pnl * scale).fillna(0.0).rename(pnl.name)


def drawdown_control(
    returns: pd.Series, levels=((0.10, 0.5), (0.20, 0.25)), window: int | None = None
) -> pd.DataFrame:
    """Returns with the exposure cut in steps when the drawdown exceeds given thresholds.

    `levels` has pairs of a threshold and the exposure beyond it. The exposure of day t depends on
    the drawdown of the controlled curve at the close of t - 1, from its all-time peak or, with a
    `window`, from its peak over the last `window` days, so that exposure is restored after a long
    drawdown.
    """
    levels = sorted(levels)
    r = returns.fillna(0.0).to_numpy(dtype=float)
    out, mult, dd = np.zeros_like(r), np.ones_like(r), np.zeros_like(r)
    wealth, drawdown = 1.0, 0.0
    peaks = deque([(0, wealth)])  # days that can still be the peak, with decreasing wealth
    for t, r_t in enumerate(r.tolist()):
        exposures = (exposure for threshold, exposure in reversed(levels) if drawdown >= threshold)
        mult[t] = m = next(exposures, 1.0)
        out[t] = m * r_t
        wealth *= 1.0 + m * r_t
        while peaks and peaks[-1][1] <= wealth:
            peaks.pop()
        peaks.append((t + 1, wealth))
        if window is not None and peaks[0][0] < t + 1 - window:
            peaks.popleft()
        dd[t] = drawdown = 1.0 - wealth / peaks[0][1]
    columns = {"returns": out, "multiplier": mult, "drawdown": dd}
    return pd.DataFrame(columns, index=returns.index)

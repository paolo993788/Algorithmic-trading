"""Stability of a strategy over time: breaks in the mean and dependence on single episodes."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd

from .dependence import newey_west_variance


@lru_cache(maxsize=8)
def _sup_wald_null(
    trim: float, n_steps: int = 2000, n_sims: int = 20000, seed: int = 20260926
) -> np.ndarray:
    """Sorted draws of sup (B(pi) - pi B(1))^2 / (pi (1 - pi)) for a Brownian motion B.

    The supremum is over trim <= pi <= 1 - trim.
    """
    rng = np.random.default_rng(seed)
    grid = np.arange(1, n_steps + 1) / n_steps
    inside = (grid >= trim) & (grid <= 1.0 - trim)
    pi = grid[inside]
    out = np.empty(n_sims)
    for start in range(0, n_sims, 1000):
        size = min(1000, n_sims - start)
        B = np.cumsum(rng.standard_normal((size, n_steps)), axis=1) / math.sqrt(n_steps)
        bridge = B[:, inside] - pi * B[:, -1:]
        out[start : start + size] = np.max(bridge**2 / (pi * (1.0 - pi)), axis=1)
    return np.sort(out)


def sup_wald_break(returns, trim: float = 0.15, lags: int | None = None) -> dict:
    """Andrews (1993) sup-Wald test of a single break in the mean return at an unknown date.

    W(m) = (mean before m - mean after m)^2 / (sigma^2_LR (1/m + 1/(T - m))) over the break points m
    in [trim T, (1 - trim) T], with the Newey-West long-run variance of the returns around the mean
    of the full sample, as under the null. If the mean is constant, sup_m W(m) converges to the
    supremum of a squared tied-down Bessel process; the p-value comes from 20,000 simulated paths
    (the 5% critical value is about 8.7 for trim = 0.15; Andrews, 1993, Table 1).
    """
    x = pd.Series(returns).dropna()
    v = x.to_numpy(dtype=float)
    n = v.size
    lrv = newey_west_variance(v - v.mean(), lags)
    m = np.arange(int(math.ceil(trim * n)), int(math.floor((1.0 - trim) * n)) + 1)
    s = np.cumsum(v)
    before = s[m - 1] / m
    after = (s[-1] - s[m - 1]) / (n - m)
    W = (before - after) ** 2 / (lrv * (1.0 / m + 1.0 / (n - m)))
    j = int(np.argmax(W))
    null = _sup_wald_null(float(trim))
    return {
        "statistic": float(W[j]),
        "p": float(1.0 - np.searchsorted(null, W[j], side="left") / null.size),
        "break": x.index[m[j] - 1],
        "mean before": float(before[j]),
        "mean after": float(after[j]),
    }


def episode_dependence(
    returns, n_removed=(0, 5, 10, 20), periods_per_year: float = 252.0
) -> pd.DataFrame:
    """Annual mean and Sharpe ratio without the n best periods, and without the n worst.

    A strategy whose performance disappears without a handful of days depends on single episodes,
    for example the collapse of the oil price in April 2020: its statistics describe those days, not
    an edge that can be repeated.
    """
    r = pd.Series(returns).dropna()
    rows = {}
    for n in n_removed:
        removed = {"best removed": r.nlargest(n), "worst removed": r.nsmallest(n)} if n else {}
        for which, days in (removed or {"none": r.iloc[:0]}).items():
            kept = r.drop(days.index)
            mean, sd = kept.mean(), kept.std(ddof=1)
            sharpe = mean / sd * math.sqrt(periods_per_year) if sd > 0 else np.nan
            rows[(n, which)] = {"annual mean": mean * periods_per_year, "Sharpe": sharpe}
    return pd.DataFrame(rows).T.rename_axis(["periods removed", "which"])

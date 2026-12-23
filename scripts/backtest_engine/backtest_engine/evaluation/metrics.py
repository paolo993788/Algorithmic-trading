"""Performance statistics of returns.

Sharpe ratios are computed on the series as given: no risk-free rate is subtracted, because the
profit of a self-financing long-short strategy is already an excess return.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .. import require_cpp
from .dependence import newey_west_regression


def sharpe_ratio(returns, periods_per_year=252.0) -> float:
    """Annual Sharpe ratio, or 0 if the returns are constant."""
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 else float(r.mean() / sd * math.sqrt(periods_per_year))


def sharpe_by_period(returns: pd.DataFrame, end_of_sample, periods_per_year=252.0) -> pd.DataFrame:
    """Sharpe ratio of each column in full, up to `end_of_sample` and after it, without gaps."""
    inside = returns.index <= pd.Timestamp(end_of_sample)
    halves = {
        "Sharpe full": returns,
        "Sharpe in sample": returns[inside],
        "Sharpe out of sample": returns[~inside],
    }
    return pd.DataFrame({
        name: {column: sharpe_ratio(half[column].dropna(), periods_per_year) for column in half}
        for name, half in halves.items()
    })


def sharpe_interval(
    returns, mean_block=20.0, seed=12345, periods_per_year=252.0, n_boot=10_000, level=0.95
) -> tuple[float, float]:
    """Interval of the annual Sharpe ratio from the stationary bootstrap."""
    tail = (1.0 - level) / 2.0
    draws = bootstrap_sharpe(returns, mean_block, n_boot, seed, periods_per_year)
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return float(low), float(high)


def bootstrap_sharpe(
    returns, mean_block=20.0, n_boot=10_000, seed=12345, periods_per_year=252.0, n_threads=0
) -> np.ndarray:
    """Draws of the annual Sharpe ratio from the stationary bootstrap (C++ engine)."""
    values = np.asarray(returns, dtype=float)
    options = (mean_block, n_boot, seed, periods_per_year, n_threads)
    return require_cpp().stationary_bootstrap_sharpe(values, *options)


def max_drawdown(cumulative) -> float:
    """Largest fall of a curve from its previous peak, in the units of the curve."""
    c = np.asarray(cumulative, dtype=float)
    return float(np.max(np.maximum.accumulate(c) - c))


def performance_summary(returns: pd.Series, periods_per_year=252.0, additive=False) -> dict:
    """Annual statistics of returns or, with `additive`, of a daily profit in currency.

    The drawdown counts from the initial value. It is a share of the peak for returns, and in
    currency for a profit.
    """
    r = returns.dropna().to_numpy(dtype=float)
    mean, sd = r.mean() * periods_per_year, r.std(ddof=1) * math.sqrt(periods_per_year)
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * math.sqrt(periods_per_year)
    if additive:
        worst = max_drawdown(np.concatenate(([0.0], np.cumsum(r))))
    else:
        curve = np.concatenate(([1.0], np.cumprod(1.0 + r)))
        worst = float(np.max(1.0 - curve / np.maximum.accumulate(curve)))
    return {
        "annual mean": mean,
        "annual volatility": sd,
        "Sharpe": mean / sd if sd > 0 else np.nan,
        "Sortino": mean / downside if downside > 0 else np.nan,
        "max drawdown": worst,
        "Calmar": mean / worst if worst > 0 else np.nan,
        "skewness": float(stats.skew(r)),
        "excess kurtosis": float(stats.kurtosis(r)),
        "hit rate": float(np.mean(r[r != 0] > 0)) if np.any(r != 0) else np.nan,
        "observations": r.size,
    }


def monthly_extremes(returns: pd.Series) -> dict:
    """Worst month and share of positive ones, from compounded daily returns."""
    months = (1.0 + returns).resample("ME").prod() - 1.0
    return {"worst month": months.min(), "positive months": (months > 0).mean()}


def monthly_summary(returns: pd.Series, lags=6) -> dict:
    """Annual statistics, in percent, of monthly log returns.

    The t-statistic of the mean has Newey-West errors, and the drawdown is that of the compounded
    value.
    """
    r = returns.dropna()
    cumulative = r.cumsum()
    worst = math.exp(float((cumulative - cumulative.cummax()).min())) - 1.0
    return {
        "mean (% p.a.)": 1200 * r.mean(),
        "volatility (% p.a.)": 100 * math.sqrt(12) * r.std(),
        "Sharpe": math.sqrt(12) * r.mean() / r.std(),
        "NW t (mean)": float(newey_west_regression(r.to_numpy(), lags=lags)["t"][0]),
        "skewness": float(r.skew()),
        "worst month (%)": 100 * r.min(),
        "max drawdown (%)": 100 * worst,
        "months": len(r),
    }


def by_period(returns: pd.DataFrame, periods: dict, summary=performance_summary) -> pd.DataFrame:
    """A summary of every column in named periods, given by their first and last days."""
    rows = {
        (period, name): summary(returns[name].loc[start:end])
        for period, (start, end) in periods.items()
        for name in returns
    }
    return pd.DataFrame(rows).T.rename_axis(["period", "strategy"])

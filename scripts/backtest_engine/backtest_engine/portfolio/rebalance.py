"""Walk-forward portfolio backtest: periodic rebalancing, drifting weights, execution lag and costs.

Timing, with daily data:

- On each rebalance date d (by default the last trading day of each month with at least `lookback`
  returns) the allocator receives the `lookback` returns up to and including d, i.e. only what is
  known at the close of d, and the weights held after their drift, and returns target weights.
- The trade is executed at the close of d + lag trading days: the weights held from then on are the
  targets. Its turnover is sum_i |w_target,i - w_drifted,i| and its cost
  sum_i c_i |w_target,i - w_drifted,i|, charged on the execution day.
- Between trades weights drift with the assets: after day t, w_i <- w_i (1 + r_i,t) / (1 + R_t) with
  R_t = sum_i w_i r_i,t the portfolio return. The value of position i therefore grows by G_i, the
  product of the 1 + r_i since the last trade, and w_i = w_i,0 G_i / V with
  V = 1 + sum_j w_j,0 (G_j - 1): the path between two trades needs no recursion. Returns are treated
  as those of the positions; with excess returns (futures, forwards or funded positions) the result
  is the excess return of the portfolio.
- With `target_vol`, the targets are scaled by target_vol / sigma, where sigma is the annual
  volatility expected from the same window, and by at most `max_leverage`. Portfolios are then
  compared at equal ex-ante risk; the scale is part of the weights, so drift and costs apply to it.

Before the first execution the portfolio holds nothing and earns zero.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd


def rebalance_dates(index: pd.DatetimeIndex, frequency: str = "ME") -> pd.DatetimeIndex:
    """Last trading day of each complete month ("ME"), quarter ("QE") or week ("W-FRI").

    The final period counts only if the data reach within three calendar days of its end, to allow
    for weekends and holidays.
    """
    periods = index.to_period(frequency.replace("ME", "M").replace("QE", "Q"))
    last = pd.Series(index, index=index).groupby(periods).max()
    if len(last) and (last.index[-1].end_time.normalize() - last.iloc[-1]).days > 3:
        last = last.iloc[:-1]
    return pd.DatetimeIndex(last.to_numpy())


def _scaled(target, window, target_vol: float, max_leverage: float, periods_per_year: float):
    """Weights scaled to the volatility target with the covariance of the window."""
    covariance = np.atleast_2d(np.cov(window, rowvar=False))
    vol = np.sqrt(target @ covariance @ target * periods_per_year)
    return target * min(target_vol / vol, max_leverage) if vol > 0 else target


def walk_forward(
    returns: pd.DataFrame,
    allocator: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lookback: int = 504,
    frequency: str = "ME",
    lag: int = 1,
    cost=0.0,
    target_vol: float | None = None,
    max_leverage: float = 4.0,
    periods_per_year: float = 252.0,
) -> dict:
    """Backtest of an allocation rule: `daily` results, `weights` held and `targets` by decision.

    `allocator` takes a window (lookback x N) and the weights held and returns N weights. `cost` is
    per unit of turnover, one number or one for each asset: 1e-4 is one basis point. The daily
    results are gross and net returns, costs, turnover and gross leverage.
    """
    r = returns.to_numpy(dtype=float)
    if not np.isfinite(r).all():
        raise ValueError("returns must be finite (fill or drop missing days first)")
    n_obs, n = r.shape
    c = np.broadcast_to(np.asarray(cost, dtype=float), (n,))
    decisions = returns.index.get_indexer(rebalance_dates(returns.index, frequency))
    decisions = decisions[decisions + 1 >= lookback]
    targets = np.empty((decisions.size, n))
    decided = {int(t): k for k, t in enumerate(decisions)}  # day of each decision
    executed = {t + lag: k for t, k in decided.items() if t + lag < n_obs}  # day of each trade
    w, held = np.zeros(n), np.zeros((n_obs, n))
    costs, turnover = np.zeros(n_obs), np.zeros(n_obs)
    done = -1  # last day whose weights after the close are final
    for t in sorted({*decided, *executed, n_obs - 1}):
        if w.any() and t > done:  # drift from the last event to the close of t
            growth = np.cumprod(1.0 + r[done + 1 : t + 1], axis=0)
            path = w * growth / (1.0 + (growth - 1.0) @ w)[:, None]
            held[done + 1 : t + 1] = path
            w = path[-1]
        if t in decided:  # with the data and the weights known at the close of t
            window = r[t - lookback + 1 : t + 1]
            target = np.asarray(allocator(window, w.copy()), dtype=float)
            if target.shape != (n,) or not np.isfinite(target).all():
                raise ValueError("allocator must return one finite weight per asset")
            if target_vol is not None:
                target = _scaled(target, window, target_vol, max_leverage, periods_per_year)
            targets[decided[t]] = target
        if t in executed:  # at the close of t
            target = targets[executed[t]]
            trade = np.abs(target - w)
            turnover[t] = trade.sum()
            costs[t] = c @ trade
            held[t] = w = target
        done = t
    gross = np.zeros(n_obs)
    gross[1:] = np.einsum("ti,ti->t", held[:-1], r[1:])  # weights of the day before
    daily = {
        "gross": gross,
        "costs": costs,
        "net": gross - costs,
        "turnover": turnover,
        "leverage": np.abs(held).sum(axis=1),
    }
    return {
        "daily": pd.DataFrame(daily, index=returns.index),
        "weights": pd.DataFrame(held, index=returns.index, columns=returns.columns),
        "targets": pd.DataFrame(targets, index=returns.index[decisions], columns=returns.columns),
    }


def break_even_multiplier(strategy: pd.DataFrame, benchmark: pd.DataFrame | None = None) -> float:
    """Multiple of the assumed costs that brings the mean net return to that of the benchmark, or 0.

    Both tables are the `daily` results of `walk_forward`. With costs scaled by k the mean net
    return is mean(gross) - k mean(costs). Above 1 the advantage survives the assumed costs; it is
    NaN when the strategy does not cost more than the benchmark.
    """
    gain, cost = strategy["gross"].mean(), strategy["costs"].mean()
    if benchmark is not None:
        gain, cost = gain - benchmark["gross"].mean(), cost - benchmark["costs"].mean()
    return float(gain / cost) if cost > 0 else float("nan")


def performance(result: dict, start=None, end=None, periods_per_year: float = 252.0) -> dict:
    """Annual statistics of a backtest between two days, in percent where possible."""
    daily = result["daily"].loc[start:end]
    net, gross, year = daily["net"], daily["gross"], np.sqrt(periods_per_year)
    wealth = (1.0 + net).cumprod()
    return {
        "return (% a.)": net.mean() * periods_per_year * 100,
        "vol (% a.)": net.std() * year * 100,
        "Sharpe net": net.mean() / net.std() * year,
        "Sharpe gross": gross.mean() / gross.std() * year,
        "max drawdown (%)": (wealth / wealth.cummax() - 1.0).min() * 100,
        "skew": net.skew(),
        "turnover (x a.)": daily["turnover"].mean() * periods_per_year,
        "costs (bp a.)": daily["costs"].mean() * periods_per_year * 1e4,
        "gross leverage": daily["leverage"].mean(),
    }


def sharpe_at_cost(daily: pd.DataFrame, multiple: float, periods_per_year: float = 252.0) -> float:
    """Annual Sharpe ratio with a multiple of the assumed costs."""
    net = daily["gross"] - multiple * daily["costs"]
    return net.mean() / net.std() * np.sqrt(periods_per_year)

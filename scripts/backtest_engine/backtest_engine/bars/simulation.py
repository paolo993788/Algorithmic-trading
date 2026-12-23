"""Simulated price bars, daily and intraday. They are not market data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _bars(first, path, tick_size: float, volume, index, source: str) -> pd.DataFrame:
    """Bars on the tick grid from the log price at the open, `first`, and after each step, `path`.

    `path` has one row for each bar.
    """
    prices = np.exp(np.column_stack([first, path]))
    opens, high, low, close = (
        np.floor(v / tick_size + 0.5 + 1e-9) * tick_size
        for v in (prices[:, 0], prices.max(axis=1), prices.min(axis=1), prices[:, -1])
    )
    columns = {"open": opens, "high": high, "low": low, "close": close, "volume": volume}
    frame = pd.DataFrame(columns, index=index)
    frame.attrs["source"] = source
    return frame


def daily_bars(
    n=6500,
    start="2000-01-03",
    seed=41,
    level=100.0,
    tick_size=0.01,
    annual_vol=0.18,
    steps_per_day=26,
    trend_sharpe=0.0,
    gap_fraction=0.25,
):
    """Daily bars from a path of `steps_per_day` lognormal steps, after an overnight gap.

    The gap carries `gap_fraction` of the daily variance. The drift is redrawn on average every 250
    days: `trend_sharpe` is the annual Sharpe ratio of these trends, and 0 gives a random walk. The
    volume is lognormal noise.
    """
    rng = np.random.default_rng(seed)
    daily_sd = annual_vol / np.sqrt(252.0)
    gap_sd = daily_sd * np.sqrt(gap_fraction)
    step_sd = daily_sd * np.sqrt((1.0 - gap_fraction) / steps_per_day)
    # Random numbers day by day: a uniform for the change of trend, a normal for the new trend if
    # any, one for the gap and one per step. Then the path in one pass.
    drift, z = np.zeros(n), np.empty((n, 1 + steps_per_day))
    current = 0.0
    for t in range(n):
        if rng.random() < 1.0 / 250.0:
            current = trend_sharpe * daily_sd / np.sqrt(252.0) * rng.standard_normal()
        drift[t] = current
        rng.standard_normal(out=z[t])
    moves = z * np.r_[gap_sd, np.full(steps_per_day, step_sd)] + drift[:, None] / steps_per_day
    log_p = np.log(level) + np.cumsum(moves).reshape(n, -1)
    volume = np.round(np.exp(rng.normal(10.0, 0.4, n)))
    source = f"synthetic daily bars (seed {seed}), not market data"
    days = pd.bdate_range(start, periods=n)
    return _bars(log_p[:, 0], log_p[:, 1:], tick_size, volume, days, source)


def intraday_bars(
    n_days=750,
    start="2018-01-02",
    seed=43,
    level=4000.0,
    tick_size=0.25,
    annual_vol=0.18,
    bar_minutes=5,
    session_start="09:30",
    session_end="16:00",
    opening_drift_persistence=0.0,
    steps_per_bar=10,
):
    """Intraday bars of a regular session, stamped at their close as NinjaTrader does.

    Each bar is a path of `steps_per_bar` lognormal steps: the fewer they are, the larger the jumps
    through the stop prices, which fills by bar ignore. The first bar of the day follows an
    overnight gap. With `opening_drift_persistence` the rest of the day moves in the direction of
    the first bar by that fraction of its move, an intraday momentum that checks the power of the
    tests; without it prices are a martingale.
    """
    rng = np.random.default_rng(seed)
    opening, closing = pd.Timestamp(session_start), pd.Timestamp(session_end)
    bars_per_day = int((closing - opening) / pd.Timedelta(minutes=bar_minutes))
    steps = steps_per_bar
    step_sd = annual_vol / np.sqrt(252.0 * bars_per_day * steps) * np.sqrt(0.8)
    gap_sd = annual_vol / np.sqrt(252.0) * np.sqrt(0.2)
    z = rng.standard_normal((n_days, 1 + bars_per_day * steps))  # by day: the gap, then the steps
    moves = z * np.r_[gap_sd, np.full(bars_per_day * steps, step_sd)]
    first_move = moves[:, 1 : 1 + steps].sum(axis=1, keepdims=True)
    drift = opening_drift_persistence * first_move / (max(bars_per_day - 1, 1) * steps)
    moves[:, 1 + steps :] += drift
    log_p = np.log(level) + np.cumsum(moves).reshape(n_days, -1)
    opens = log_p[:, :-1:steps].ravel()  # each bar opens at the previous close
    minutes = pd.to_timedelta(bar_minutes * np.arange(1, bars_per_day + 1), unit="min")
    ends = opening - opening.normalize() + minutes
    days = pd.bdate_range(start, periods=n_days)
    stamps = pd.DatetimeIndex(np.add.outer(days.to_numpy(), ends.to_numpy()).ravel())
    volume = np.round(np.exp(rng.normal(7.0, 0.5, opens.size)))
    source = f"synthetic {bar_minutes}-minute bars (seed {seed}), not market data"
    return _bars(opens, log_p[:, 1:].reshape(-1, steps), tick_size, volume, stamps, source)

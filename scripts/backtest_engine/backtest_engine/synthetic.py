"""Synthetic stand-ins for the official data, used by the tests and by the
notebooks' offline mode (BACKTEST_ENGINE_DATA_MODE=synthetic). Not market data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _bars(first, path, tick_size, volume, index, source) -> pd.DataFrame:
    """OHLCV bars from the log price at the open, `first` (bars), and after each step, `path` (bars x steps); prices are
    rounded to the tick grid."""
    prices = np.exp(np.column_stack([first, path]))
    o, h, l, c = (np.floor(v / tick_size + 0.5 + 1e-9) * tick_size
                  for v in (prices[:, 0], prices.max(axis=1), prices.min(axis=1), prices[:, -1]))
    frame = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": volume}, index=index)
    frame.attrs["source"] = source
    return frame


def cointegrated_pair(n=6000, alpha=2.0, beta=0.95, half_life=15.0, sigma_x=1.2, sigma_s=1.0, start="2000-01-03", seed=17):
    """x: random walk around 60; y = alpha + beta x + s with s an AR(1) spread of the given half-life."""
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1.0 / half_life)
    x = 60.0 + np.cumsum(sigma_x * rng.standard_normal(n))
    x = np.abs(x - 20.0) + 20.0  # keep prices away from zero
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + sigma_s * rng.standard_normal()
    dates = pd.bdate_range(start, periods=n)
    frame = pd.DataFrame({"y": alpha + beta * x + s, "x": x}, index=dates)
    frame.attrs["source"] = f"synthetic cointegrated pair (seed {seed}), not market data"
    return frame


def trending_prices(n=6500, n_assets=9, start="1999-01-04", seed=23):
    """Log prices with regime-switching drifts (persistent trends) and Gaussian noise.

    Each asset's drift is redrawn on average every 250 days from N(0, (0.04 sigma)^2) per day, i.e.
    trends with an annualised Sharpe ratio of the order of 0.6: weak, but exploitable by trend following.
    """
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.06, 0.45, n_assets) / np.sqrt(252)
    drift = np.zeros(n_assets)
    log_p = np.zeros((n, n_assets))
    for t in range(1, n):
        switch = rng.random(n_assets) < 1.0 / 250.0
        drift = np.where(switch, rng.normal(0.0, 0.04, n_assets) * vols, drift)
        log_p[t] = log_p[t - 1] + drift + vols * rng.standard_normal(n_assets)
    frame = pd.DataFrame(100.0 * np.exp(log_p), index=pd.bdate_range(start, periods=n),
                         columns=[f"asset_{i + 1}" for i in range(n_assets)])
    frame.attrs["source"] = f"synthetic trending prices (seed {seed}), not market data"
    return frame


def daily_bars(n=6500, start="2000-01-03", seed=41, level=100.0, tick_size=0.01, annual_vol=0.18, steps_per_day=26,
               trend_sharpe=0.0, gap_fraction=0.25):
    """Daily OHLCV bars from a simulated intraday path: each day is `steps_per_day` lognormal steps whose drift is
    redrawn on average every 250 days (an annualised Sharpe ratio of `trend_sharpe` for the trend component; 0
    gives a driftless random walk), with an overnight gap carrying `gap_fraction` of the daily variance. Prices are
    rounded to the tick grid; volume is lognormal noise. Not market data."""
    rng = np.random.default_rng(seed)
    daily_sd = annual_vol / np.sqrt(252.0)
    gap_sd = daily_sd * np.sqrt(gap_fraction)
    step_sd = daily_sd * np.sqrt((1.0 - gap_fraction) / steps_per_day)
    # Random numbers day by day (a uniform for the change of trend, a normal for the new trend if any, one for the gap
    # and one per step), then the path in one pass.
    drift, z = np.zeros(n), np.empty((n, 1 + steps_per_day))
    current = 0.0
    for t in range(n):
        if rng.random() < 1.0 / 250.0:
            current = trend_sharpe * daily_sd / np.sqrt(252.0) * rng.standard_normal()       # daily drift of the trend
        drift[t] = current
        rng.standard_normal(out=z[t])
    moves = z * np.r_[gap_sd, np.full(steps_per_day, step_sd)] + drift[:, None] / steps_per_day
    log_p = np.log(level) + np.cumsum(moves).reshape(n, -1)
    return _bars(log_p[:, 0], log_p[:, 1:], tick_size, np.round(np.exp(rng.normal(10.0, 0.4, n))),
                 pd.bdate_range(start, periods=n), f"synthetic daily bars (seed {seed}), not market data")


def intraday_bars(n_days=750, start="2018-01-02", seed=43, level=4000.0, tick_size=0.25, annual_vol=0.18,
                  bar_minutes=5, session_start="09:30", session_end="16:00", opening_drift_persistence=0.0,
                  steps_per_bar=10):
    """Intraday OHLCV bars of a regular session, stamped at the bar's close as NinjaTrader does (09:35 ... 16:00 for
    5-minute bars of a 09:30-16:00 session). Each bar is `steps_per_bar` lognormal sub-steps (the coarser the steps,
    the larger the jumps through stop prices that bar-level fills ignore); the first bar of the day carries an
    overnight gap. With `opening_drift_persistence` > 0 the rest of the day drifts in the direction of the first bar
    by that fraction of the first bar's move (a synthetic intraday momentum used to check the power of the tests;
    0 gives a martingale). Not market data."""
    rng = np.random.default_rng(seed)
    start_t, end_t = pd.Timestamp(session_start), pd.Timestamp(session_end)
    bars_per_day = int((end_t - start_t) / pd.Timedelta(minutes=bar_minutes))
    steps = int(steps_per_bar)
    step_sd = annual_vol / np.sqrt(252.0 * bars_per_day * steps) * np.sqrt(0.8)
    gap_sd = annual_vol / np.sqrt(252.0) * np.sqrt(0.2)
    z = rng.standard_normal((n_days, 1 + bars_per_day * steps))            # per day: the overnight gap, then the steps
    moves = z * np.r_[gap_sd, np.full(bars_per_day * steps, step_sd)]
    first_move = moves[:, 1:1 + steps].sum(axis=1, keepdims=True)
    moves[:, 1 + steps:] += opening_drift_persistence * first_move / (max(bars_per_day - 1, 1) * steps)
    log_p = np.log(level) + np.cumsum(moves).reshape(n_days, -1)
    opens = log_p[:, :-1:steps].ravel()                                      # each bar opens at the previous close
    ends = start_t - start_t.normalize() + pd.to_timedelta(bar_minutes * np.arange(1, bars_per_day + 1), unit="min")
    stamps = np.add.outer(pd.bdate_range(start, periods=n_days).to_numpy(), ends.to_numpy()).ravel()
    return _bars(opens, log_p[:, 1:].reshape(-1, steps), tick_size, np.round(np.exp(rng.normal(7.0, 0.5, opens.size))),
                 pd.DatetimeIndex(stamps), f"synthetic {bar_minutes}-minute bars (seed {seed}), not market data")

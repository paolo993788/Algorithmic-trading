"""Random stand-ins for the official data, with the same functions. They are not market data.

They serve the tests and the offline mode of the notebooks (BACKTEST_ENGINE_DATA_MODE=synthetic).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..bars import simulation
from .currencies import G10
from .multi_asset import ASSET_CLASS

BARS_SEED = 20260929

# --------------------------------------------------------------------------- random prices


def cointegrated_pair(
    n=6000,
    alpha=2.0,
    beta=0.95,
    half_life=15.0,
    sigma_x=1.2,
    sigma_s=1.0,
    start="2000-01-03",
    seed=17,
) -> pd.DataFrame:
    """Random walk x around 60 and y = alpha + beta x + s, with an AR(1) spread s."""
    rng = np.random.default_rng(seed)
    phi = 0.5 ** (1.0 / half_life)
    x = 60.0 + np.cumsum(sigma_x * rng.standard_normal(n))
    x = np.abs(x - 20.0) + 20.0  # keep prices away from zero
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + sigma_s * rng.standard_normal()
    index = pd.bdate_range(start, periods=n)
    frame = pd.DataFrame({"y": alpha + beta * x + s, "x": x}, index=index)
    frame.attrs["source"] = f"synthetic cointegrated pair (seed {seed}), not market data"
    return frame


def trending_prices(n=6500, n_assets=9, start="1999-01-04", seed=23) -> pd.DataFrame:
    """Prices with persistent trends and Gaussian noise.

    The drift of each asset is redrawn on average every 250 days from N(0, (0.04 sigma)^2) per day:
    trends with an annual Sharpe ratio of the order of 0.6, weak but exploitable by trend following.
    """
    rng = np.random.default_rng(seed)
    vols = np.linspace(0.06, 0.45, n_assets) / np.sqrt(252)
    drift = np.zeros(n_assets)
    log_p = np.zeros((n, n_assets))
    for t in range(1, n):
        switch = rng.random(n_assets) < 1.0 / 250.0
        drift = np.where(switch, rng.normal(0.0, 0.04, n_assets) * vols, drift)
        log_p[t] = log_p[t - 1] + drift + vols * rng.standard_normal(n_assets)
    index = pd.bdate_range(start, periods=n)
    columns = [f"asset_{i + 1}" for i in range(n_assets)]
    frame = pd.DataFrame(100.0 * np.exp(log_p), index=index, columns=columns)
    frame.attrs["source"] = f"synthetic trending prices (seed {seed}), not market data"
    return frame


# --------------------------------------------------------------------------- stand-ins


def momentum_universe(start="1999-01-04", end="2025-12-31") -> pd.DataFrame:
    """Eight markets with persistent trends."""
    return trending_prices(n=7000, n_assets=8, start=start).loc[:end]


def wti_brent(start="1988-01-01", end="2025-12-31") -> pd.DataFrame:
    """Two cointegrated prices with the names of the crude oils."""
    pair = cointegrated_pair(n=9500, start="1988-01-04").set_axis(["WTI", "Brent"], axis=1)
    return pair.loc[start:end]


def index_closes(start="1971-02-05", end="2025-12-31") -> dict:
    """The closes of the simulated daily bars."""
    return {"synthetic index": daily_bars()["close"].loc[start:end]}


def vix() -> pd.Series:
    """Random levels around 20."""
    index = pd.date_range("1999-01-01", "2025-12-31", freq="ME")
    values = 20 + 5 * np.random.default_rng(20240517).standard_normal(len(index))
    return pd.Series(values, index=index).clip(lower=9)


def fx_panel(currencies=G10, start="1999-01-01", end="2025-12-31") -> dict:
    """Exchange rates and interest rates with a carry premium and mild momentum."""
    rng = np.random.default_rng(17)
    idx = pd.date_range(start, end, freq="ME")
    n, k = len(idx), len(currencies)
    level = rng.uniform(0.5, 5.0, k + 1)
    rates = np.empty((n, k + 1))
    rates[0] = level
    for t in range(1, n):
        rates[t] = level + 0.98 * (rates[t - 1] - level) + 0.15 * rng.standard_normal(k + 1)
    spread = (rates[:, 1:] - rates[:, :1]) / 1200
    shocks = 0.025 * rng.standard_normal((n, k)) + 0.01 * rng.standard_normal((n, 1))
    changes = np.zeros((n, k))
    for t in range(1, n):  # half of the carry is lost to depreciation
        changes[t] = -0.5 * spread[t - 1] + 0.1 * changes[t - 1] + shocks[t]
    columns = list(currencies)
    spot = pd.DataFrame(np.exp(np.cumsum(changes, axis=0)), index=idx, columns=columns)

    days = pd.bdate_range(idx[0] - pd.offsets.MonthBegin(1), idx[-1])
    noise = 0.006 * rng.standard_normal((len(days), k))
    noise *= 1 + (rng.random((len(days), 1)) < 0.05) * 3  # days of larger moves
    daily = pd.DataFrame(np.exp(np.cumsum(noise, axis=0)), index=days, columns=columns)
    scale = spot / daily.resample("ME").last()  # the last day of each month is on the spot rate
    return {
        "spot": spot,
        "rates": pd.DataFrame(rates, index=idx, columns=["EUR", *columns]),
        "daily_spot": daily * scale.reindex(days, method="bfill"),
        "source": "simulated currency panel (seed 17), not market data",
    }


def multi_asset_returns(start="1999-01-04", end="2025-12-31") -> pd.DataFrame:
    """Returns with realistic volatilities and correlations and Sharpe ratios of at most 0.3."""
    vol = np.array([0.015, 0.07, 0.13, 0.22, 0.20, 0.09, 0.08, 0.10, 0.10, 0.07, 0.11])
    vol = vol / np.sqrt(252)
    sharpe = np.array([0.1, 0.3, 0.3, 0.3, 0.2, 0.05, 0.05, 0.0, 0.05, 0.05, 0.05])
    classes = np.array(list(ASSET_CLASS.values()))
    corr = np.zeros((11, 11))
    for name, rho in (("rates", 0.8), ("equity", 0.5), ("currency", 0.35)):
        corr[np.ix_(classes == name, classes == name)] = rho
    corr[np.ix_(classes == "rates", classes == "equity")] = -0.2
    corr[np.ix_(classes == "equity", classes == "rates")] = -0.2
    np.fill_diagonal(corr, 1.0)
    mean, cov = sharpe * vol / np.sqrt(252), corr * np.outer(vol, vol)
    index = pd.bdate_range("1999-01-05", periods=6800)
    draws = np.random.default_rng(31).multivariate_normal(mean, cov, size=len(index))
    frame = pd.DataFrame(draws, index=index, columns=list(ASSET_CLASS)).loc[start:end]
    frame.attrs["source"] = "synthetic multi-asset excess returns (seed 31), not market data"
    return frame


def daily_bars() -> pd.DataFrame:
    """Daily bars of an index around 4,000 points, with weak trends."""
    bars = simulation.daily_bars(seed=BARS_SEED, level=4000.0, tick_size=0.25, trend_sharpe=0.6)
    bars.attrs["source"] += ": a random walk with trends whose Sharpe ratio is 0.6"
    return bars


def intraday_bars() -> pd.DataFrame:
    """5-minute bars of 750 sessions of the same index, without intraday momentum."""
    bars = simulation.intraday_bars(seed=BARS_SEED + 1)
    bars.attrs["source"] += ": a martingale with overnight gaps"
    return bars

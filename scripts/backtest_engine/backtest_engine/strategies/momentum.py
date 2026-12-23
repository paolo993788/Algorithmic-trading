"""Time-series momentum with volatility targeting (Moskowitz, Ooi and Pedersen, 2012).

Each asset is held long or short according to the sign of its return over the look-back period, with
a leverage that brings its volatility to `target_vol`, up to `max_leverage`; the portfolio is the
average over the assets with a signal. Volatility is an exponentially weighted estimate with centre
of mass `com`, in days. Costs are per unit of turnover. The engine is in `cpp/momentum.hpp`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import require_cpp
from ..evaluation.metrics import monthly_extremes, performance_summary


def _table(out: dict, prices: pd.DataFrame) -> pd.DataFrame:
    """Returns, turnover and gross leverage by day, with the weights held in `attrs`."""
    columns = {name: out[name] for name in ("returns", "turnover", "gross")}
    table = pd.DataFrame(columns, index=prices.index)
    weights = pd.DataFrame(out["weights"], index=prices.index, columns=prices.columns)
    table.attrs["weights"] = weights
    return table


def backtest(
    prices: pd.DataFrame,
    lookback=252,
    com=60.0,
    target_vol=0.40,
    max_leverage=10.0,
    cost=0.0,
    lag=1,
    periods_per_year=252.0,
) -> pd.DataFrame:
    """Portfolio returns, turnover and gross leverage of one rule; the weights are in `attrs`."""
    options = (target_vol, max_leverage, cost, lag, periods_per_year)
    values = prices.to_numpy(dtype=float)
    return _table(require_cpp().tsmom_backtest(values, lookback, com, *options, True), prices)


def grid(
    prices: pd.DataFrame,
    lookbacks,
    coms,
    target_vol=0.40,
    max_leverage=10.0,
    cost=0.0,
    lag=1,
    periods_per_year=252.0,
    n_threads=0,
) -> tuple:
    """Daily returns of every pair of look-back and centre of mass, and the table of the rules."""
    options = (target_vol, max_leverage, cost, lag, periods_per_year)
    values, lookbacks = prices.to_numpy(dtype=float), [int(v) for v in lookbacks]
    coms = np.asarray(coms, dtype=float)
    out = require_cpp().tsmom_grid(values, lookbacks, coms, *options, n_threads)
    rules = pd.DataFrame(out["config"], columns=["lookback", "com"]).astype({"lookback": int})
    rules.index = [f"L={int(lookback)} com={com:g}" for lookback, com in out["config"]]
    return pd.DataFrame(out["returns"], index=prices.index, columns=rules.index), rules


def ensemble(
    prices: pd.DataFrame,
    lookbacks=(21, 63, 126, 252),
    com=60.0,
    target_vol=0.40,
    max_leverage=5.0,
    cost=0.0,
    lag=1,
    periods_per_year=252.0,
    portfolio_target_vol=0.0,
    portfolio_com=60.0,
    max_scale=3.0,
) -> pd.DataFrame:
    """Average of the signals of several horizons.

    With a `portfolio_target_vol` the whole portfolio is scaled to that volatility, by at most
    `max_scale`; its volatility is estimated with centre of mass `portfolio_com`.
    """
    options = (target_vol, max_leverage, cost, lag, periods_per_year)
    target = (portfolio_target_vol, portfolio_com, max_scale)
    values, lookbacks = prices.to_numpy(dtype=float), [int(v) for v in lookbacks]
    out = require_cpp().tsmom_ensemble_backtest(values, lookbacks, com, *options, *target, True)
    return _table(out, prices)


def statistics(table: pd.DataFrame) -> dict:
    """Performance of a backtest, stability of its volatility and turnover in a year."""
    summary = performance_summary(table["returns"])
    volatility = (table["returns"].rolling(126).std() * np.sqrt(252)).dropna()
    shown = ("annual mean", "annual volatility", "Sharpe", "max drawdown")
    return {
        **{name: summary[name] for name in shown},
        "max drawdown / volatility": summary["max drawdown"] / summary["annual volatility"],
        "worst month": monthly_extremes(table["returns"])["worst month"],
        "skewness": summary["skewness"],
        "6-month vol, 10%-90% range": volatility.quantile(0.9) - volatility.quantile(0.1),
        "annual turnover": table["turnover"].mean() * 252,
    }

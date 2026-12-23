"""Two studies of the notebook: rules on index closes, and fills at the price of a stop order."""

from __future__ import annotations

import itertools

import pandas as pd

from ..evaluation.metrics import performance_summary
from ..evaluation.snooping import SnoopingTest
from . import engine, plans, sessions, simulation
from .instruments import Instrument

SHOWN = ["annual mean", "annual volatility", "Sharpe", "max drawdown"]


def by_period(rule: pd.DataFrame, periods: dict, least: int = 300) -> pd.DataFrame:
    """Days in the market and performance of a rule in every period with more than `least` days.

    `rule` comes from `engine.index_returns`; the periods are given by their first and last days.
    """
    rows = {}
    for name, (start, end) in periods.items():
        part = rule.loc[start:end]
        if len(part) > least:
            summary = performance_summary(part["returns"])
            rows[name] = {"days in market": part["held"].mean(), **{k: summary[k] for k in SHOWN}}
    return pd.DataFrame(rows).T


def grid_evidence(returns: pd.DataFrame, rule: str, split: str, seed: int) -> pd.Series:
    """Is any configuration better than doing nothing, in the full sample and from `split`?

    `rule` is the configuration fixed in advance.
    """
    test, late = (SnoopingTest(part, seed=seed) for part in (returns, returns.loc[split:]))
    table, best = test.romano_wolf(), test.naive()
    evidence = {
        "configurations": returns.shape[1],
        "best (full sample)": best["best"],
        "naive p of the best": best["p"],
        "SPA p (consistent), full sample": test.spa()["p_consistent"],
        f"SPA p (consistent), from {split}": late.spa()["p_consistent"],
        "Romano-Wolf rejections at 5%, full sample": int(table["reject"].sum()),
        f"Romano-Wolf rejections at 5%, from {split}": int(late.romano_wolf()["reject"].sum()),
        f"adjusted p of the a-priori rule ({rule})": table.loc[rule, "p_adjusted"],
    }
    return pd.Series(evidence, name="value")


def fill_optimism(
    steps_per_bar, slippage_ticks, n_runs: int, inst: Instrument, risk_per_trade: float
) -> pd.DataFrame:
    """Result of the opening range breakout on prices without trends, where it has no skill.

    A stop order filled at its price ignores the jump of the market through it, so the rule earns
    the more, the coarser the path inside each bar. The table has the mean over `n_runs` simulations
    of 300 sessions, before commissions, by steps inside a bar and slippage.
    """
    rows = []
    for steps, seed in itertools.product(steps_per_bar, range(1000, 1000 + n_runs)):
        bars = simulation.intraday_bars(n_days=300, seed=seed, steps_per_bar=steps)
        session = sessions.session_ids(bars.index)
        plan = plans.opening_range_breakout(bars, inst, session, risk_per_trade=risk_per_trade)
        for ticks in slippage_ticks:
            free = inst.with_(slippage_ticks=ticks, commission=0.0)
            result = engine.run(bars, plan, free, session)
            statistics = engine.trade_statistics(result)
            stopped = (result.trades["exit_reason"] == "stop").mean()
            sharpe, profit = statistics["annual Sharpe (daily P&L)"], statistics["net profit"]
            rows.append((steps, ticks, sharpe, profit, stopped))
    keys = ["steps per bar", "slippage (ticks)"]
    runs = pd.DataFrame(rows, columns=[*keys, "Sharpe", "profit", "stopped"]).groupby(keys)
    return pd.DataFrame({
        "mean Sharpe": runs["Sharpe"].mean(),
        "s.e.": runs["Sharpe"].sem(),
        "mean net profit": runs["profit"].mean(),
        "share stopped": runs["stopped"].mean(),
    })

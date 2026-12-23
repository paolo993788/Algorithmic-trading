"""Studies of the notebook on bar strategies."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.bars import engine, plans, sessions, simulation, studies
from backtest_engine.bars.instruments import INSTRUMENTS
from backtest_engine.evaluation.metrics import sharpe_ratio
from backtest_engine.evaluation.snooping import SnoopingTest


def test_periods_without_enough_days_are_left_out():
    days = pd.bdate_range("2000-01-03", periods=500)
    returns = np.random.default_rng(1).normal(0, 0.01, 500)
    rule = pd.DataFrame({"returns": returns, "held": np.arange(500) % 4 == 0}, index=days)
    periods = {"all": (None, None), "2000": ("2000", "2000"), "2001": ("2001", None)}
    table = studies.by_period(rule, periods, least=250)
    assert table.index.tolist() == ["all", "2000"]  # 240 days in 2001
    year = rule.loc["2000"]
    assert table.loc["2000", "days in market"] == year["held"].mean()
    assert table.loc["2000", "Sharpe"] == pytest.approx(sharpe_ratio(year["returns"]))


def test_evidence_on_a_grid():
    days = pd.bdate_range("1999-01-01", periods=900)
    returns = np.random.default_rng(2).normal([0.0, 0.002, 0.0], 0.01, (900, 3))
    returns = pd.DataFrame(returns, index=days, columns=["a", "b", "c"])
    evidence = studies.grid_evidence(returns, "a", "2001", seed=5)
    test, late = SnoopingTest(returns, seed=5), SnoopingTest(returns.loc["2001":], seed=5)
    assert evidence["configurations"] == 3 and evidence["best (full sample)"] == "b"
    assert evidence["naive p of the best"] == test.naive()["p"]
    assert evidence["SPA p (consistent), full sample"] == test.spa()["p_consistent"]
    assert evidence["SPA p (consistent), from 2001"] == late.spa()["p_consistent"]
    assert evidence["Romano-Wolf rejections at 5%, full sample"] == 1
    table = test.romano_wolf()
    assert evidence["adjusted p of the a-priori rule (a)"] == table.loc["a", "p_adjusted"]


def test_fill_optimism_averages_the_runs():
    inst = INSTRUMENTS["MES"].with_(exit_on_session_close=True)
    table = studies.fill_optimism((10, 20), (0.0, 1.0), 2, inst, risk_per_trade=1000.0)
    assert table.index.names == ["steps per bar", "slippage (ticks)"] and len(table) == 4
    sharpes, stopped = [], []
    for seed in (1000, 1001):
        bars = simulation.intraday_bars(n_days=300, seed=seed, steps_per_bar=20)
        session = sessions.session_ids(bars.index)
        plan = plans.opening_range_breakout(bars, inst, session, risk_per_trade=1000.0)
        result = engine.run(bars, plan, inst.with_(commission=0.0, slippage_ticks=1.0), session)
        sharpes.append(engine.trade_statistics(result)["annual Sharpe (daily P&L)"])
        stopped.append((result.trades["exit_reason"] == "stop").mean())
    row = table.loc[(20, 1.0)]
    assert row["mean Sharpe"] == pytest.approx(np.mean(sharpes))
    assert row["s.e."] == pytest.approx(np.std(sharpes, ddof=1) / 2**0.5)
    assert row["share stopped"] == pytest.approx(np.mean(stopped))
    profit = table["mean net profit"]
    assert profit[(10, 1.0)] < profit[(10, 0.0)] and profit[(20, 1.0)] < profit[(20, 0.0)]

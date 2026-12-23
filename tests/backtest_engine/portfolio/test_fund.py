"""The fund of the case study: budgets of the sleeves, controls and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.data import synthetic
from backtest_engine.portfolio import controls
from backtest_engine.portfolio.fund import Fund


@pytest.fixture(scope="module")
def pair():
    prices = synthetic.wti_brent(start="2004-01-01", end="2016-12-31")
    return prices["WTI"], prices["Brent"]


def test_sleeves_have_the_volatility_of_their_budget(pair):
    fund = Fund(volatility=0.05)
    trend = fund.trend(synthetic.momentum_universe()).iloc[600:]
    assert trend.std() * np.sqrt(252) == pytest.approx(0.05, rel=0.2)
    sleeve = fund.relative_value(*pair).loc["2010":]
    held = sleeve["invested"].shift(1, fill_value=False)  # a position earns from the day after
    invested = sleeve.loc[held, "returns"]
    assert invested.std() * np.sqrt(252) == pytest.approx(0.05, rel=0.2)
    assert 0 < sleeve["invested"].mean() < 1


def test_relative_value_uses_only_the_past(pair):
    y, x = pair
    base = Fund().relative_value(y, x)
    shocked = y.copy()
    shocked.loc["2015":] *= 1.5
    changed = Fund().relative_value(shocked, x)
    pd.testing.assert_frame_equal(base.loc[:"2014"], changed.loc[:"2014"])


def test_controls_of_the_fund():
    days = pd.bdate_range("2012-01-02", periods=900)
    sleeves = np.random.default_rng(3).normal(0, 0.02, (900, 2))  # 45% a year together
    sleeves = pd.DataFrame(sleeves, index=days, columns=["trend", "relative value"])
    fund = Fund()
    capped = fund.capped(sleeves)
    assert capped.iloc[200:].std() * np.sqrt(252) == pytest.approx(0.10, rel=0.1)
    quiet = fund.capped(sleeves / 100)  # the cap never raises the exposure
    np.testing.assert_allclose(quiet.iloc[20:], sleeves.sum(axis=1).iloc[20:] / 100)
    controlled = fund.controlled(capped, window=fund.drawdown_window)
    assert controlled.index[0] == pd.Timestamp("2013-01-01")
    levels = ((0.10, 0.5), (0.20, 0.25))
    expected = controls.drawdown_control(capped.loc["2013":], levels, 252)
    pd.testing.assert_frame_equal(controlled, expected)
    assert not fund.controlled(capped).equals(controlled)

"""Performance statistics and the bootstrap of the Sharpe ratio."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest_engine import require_cpp
from backtest_engine.evaluation import metrics

core = require_cpp()


def test_max_drawdown():
    assert metrics.max_drawdown([0, 5, 3, 8, 2, 4]) == pytest.approx(6.0)


def test_performance_summary_known_values():
    s = metrics.performance_summary(pd.Series(np.tile([0.001, 0.001, -0.002, 0.004], 50)))
    r = np.tile([0.001, 0.001, -0.002, 0.004], 50)
    assert s["observations"] == 200 and s["hit rate"] == pytest.approx(0.75)
    assert s["annual mean"] == pytest.approx(0.252)
    assert s["annual volatility"] == pytest.approx(r.std(ddof=1) * math.sqrt(252))
    assert s["Sharpe"] == pytest.approx(metrics.sharpe_ratio(r))
    downside = math.sqrt(0.25 * 0.002**2 * 252)
    assert s["Sortino"] == pytest.approx(0.252 / downside)
    assert s["max drawdown"] == pytest.approx(0.002) and s["Calmar"] == pytest.approx(126.0)


@pytest.mark.parametrize(
    ("returns", "additive", "expected"),
    [
        ([-0.20, 0.10], False, 0.20),
        ([-2.0, 1.0], True, 2.0),
    ],
)
def test_performance_summary_counts_drawdown_from_initial_capital(returns, additive, expected):
    result = metrics.performance_summary(pd.Series(returns), additive=additive)
    assert result["max drawdown"] == pytest.approx(expected)


def test_bootstrap_sharpe_distribution():
    rng = np.random.default_rng(3)
    r = 0.0005 + 0.01 * rng.standard_normal(2520)
    boot = metrics.bootstrap_sharpe(r, mean_block=10, n_boot=4000, seed=5)
    sr = metrics.sharpe_ratio(r)
    # For i.i.d. returns the annualised Sharpe estimate has s.d. about sqrt((1 + SR_d^2 / 2) * 252 /
    # n) (Lo, 2002).
    sr_d = sr / np.sqrt(252)
    sd_theory = np.sqrt((1 + sr_d**2 / 2) * 252 / r.size)
    assert boot.std() == pytest.approx(sd_theory, rel=0.1)
    assert boot.mean() == pytest.approx(sr, abs=0.1)


def test_bootstrap_reproducible_across_threads():
    r = np.random.default_rng(4).standard_normal(500)
    a = core.stationary_bootstrap_sharpe(r, 5.0, 200, 9, 252.0, 1)
    b = core.stationary_bootstrap_sharpe(r, 5.0, 200, 9, 252.0, 4)
    np.testing.assert_array_equal(a, b)


def test_interval_of_the_sharpe_ratio_leaves_out_the_tails():
    r = np.random.default_rng(1).normal(0.0005, 0.01, 1000)
    draws = metrics.bootstrap_sharpe(r, mean_block=5, n_boot=2000, seed=3)
    low, high = metrics.sharpe_interval(r, mean_block=5, seed=3, n_boot=2000, level=0.90)
    assert np.mean(draws < low) == pytest.approx(0.05, abs=0.001)
    assert np.mean(draws > high) == pytest.approx(0.05, abs=0.001)
    assert low < metrics.sharpe_ratio(r) < high


def test_sharpe_ratio_of_constant_and_incomplete_returns():
    assert metrics.sharpe_ratio([0.0, 0.0, 0.0]) == 0.0
    assert math.isnan(metrics.sharpe_ratio([0.01, np.nan, 0.02]))  # a gap does not pass as zero


def test_sharpe_ratios_before_and_after_a_day():
    days = pd.bdate_range("2020-01-01", periods=6)
    returns = pd.DataFrame({"a": [np.nan, 0.01, 0.03, 0.02, -0.01, 0.05], "b": 0.0}, index=days)
    table = metrics.sharpe_by_period(returns, days[2], periods_per_year=12)
    assert table.loc["a", "Sharpe in sample"] == pytest.approx(
        metrics.sharpe_ratio([0.01, 0.03], 12)
    )
    after = metrics.sharpe_ratio([0.02, -0.01, 0.05], 12)
    assert table.loc["a", "Sharpe out of sample"] == pytest.approx(after)
    assert table.loc["a", "Sharpe full"] == pytest.approx(
        metrics.sharpe_ratio(returns["a"][1:], 12)
    )
    assert (table.loc["b"] == 0).all()


def test_monthly_summary_and_extremes():
    months = pd.date_range("2020-01-31", periods=4, freq="ME")
    r = pd.Series([0.02, -0.05, 0.01, 0.03], index=months)
    s = metrics.monthly_summary(r, lags=0)
    assert s["mean (% p.a.)"] == pytest.approx(3.0) and s["worst month (%)"] == pytest.approx(-5.0)
    assert s["volatility (% p.a.)"] == pytest.approx(100 * math.sqrt(12) * r.std())
    assert s["Sharpe"] == pytest.approx(math.sqrt(12) * r.mean() / r.std())
    assert s["NW t (mean)"] == pytest.approx(r.mean() / (r.std(ddof=0) / 2))
    assert s["max drawdown (%)"] == pytest.approx(100 * (math.exp(-0.05) - 1)) and s["months"] == 4
    days = pd.date_range("2020-01-30", periods=4)  # two days in January and two in February
    extremes = metrics.monthly_extremes(pd.Series([0.1, -0.2, 0.1, 0.1], index=days))
    assert extremes["worst month"] == pytest.approx(1.1 * 0.8 - 1)
    assert extremes["positive months"] == 0.5


def test_summaries_by_period_include_both_ends():
    days = pd.date_range("2020-01-01", periods=5)
    returns = pd.DataFrame({"a": range(5), "b": 1.0}, index=days)
    periods = {"all": (None, None), "middle": ("2020-01-02", "2020-01-04")}
    table = metrics.by_period(returns, periods, lambda r: {"sum": r.sum(), "days": len(r)})
    assert table.loc[("middle", "a")].tolist() == [6, 3]
    assert table.loc[("all", "b")].tolist() == [5, 5]
    assert table.index.names == ["period", "strategy"]

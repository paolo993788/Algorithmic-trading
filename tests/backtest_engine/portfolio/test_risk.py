"""Contributions to risk, value at risk, expected shortfall and stress tests."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from backtest_engine.portfolio import risk


def test_euler_decomposition_of_volatility_and_expected_shortfall(random_cov):
    cov = random_cov(5, seed=6)
    w = np.array([0.3, -0.1, 0.4, 0.2, 0.2])
    assert risk.risk_contributions(w, cov).sum() == pytest.approx(np.sqrt(w @ cov @ w), rel=1e-12)
    scenarios = np.random.default_rng(7).multivariate_normal(np.zeros(5), cov, size=40_000)
    comp, es = risk.expected_shortfall_contributions(w, scenarios, 0.975)
    assert comp.sum() == pytest.approx(es, rel=1e-12)
    sigma = np.sqrt(w @ cov @ w)
    assert es == pytest.approx(sigma * 2.3378, rel=0.03)  # normal ES at 97.5%: phi(1.96)/0.025
    np.testing.assert_allclose(
        comp / es, risk.risk_contributions(w, cov) / sigma, atol=0.03
    )  # Gaussian: same shares


def test_average_share_of_the_groups(random_cov):
    dates, names = pd.date_range("2020-01-31", periods=3, freq="ME"), ["a", "b", "c"]
    weights = [[0.5, 0.3, 0.2], [0.0, 0.0, 0.0], [0.1, 0.1, 0.8]]  # only cash at the second date
    targets = pd.DataFrame(weights, index=dates, columns=names)
    model = {date: random_cov(3, seed) for seed, date in enumerate(dates)}
    groups = pd.Series({"a": "rates", "b": "rates", "c": "equity"})
    shares = risk.share_by_group(targets, model, groups)
    parts = [risk.risk_contributions(targets.loc[d], model[d]) for d in dates[[0, 2]]]
    equity = np.mean([p[2] / p.sum() for p in parts])
    assert shares["equity"] == pytest.approx(100 * equity) and shares.sum() == pytest.approx(100)


def test_diversification_ratio():
    cov = np.diag([0.04, 0.09])
    assert risk.diversification_ratio([1.0, 0.0], cov) == pytest.approx(1.0)
    expected = 0.25 / np.sqrt(0.25 * 0.04 + 0.25 * 0.09)
    assert risk.diversification_ratio([0.5, 0.5], cov) == pytest.approx(expected)


def test_var_es_known_values():
    grid = pd.Series(np.linspace(-0.05, 0.05, 1001))  # uniform returns from -5% to 5%
    res = risk.var_es(grid, level=0.99)
    assert res["VaR historical"] == pytest.approx(0.049, abs=1e-12)
    assert res["ES historical"] == pytest.approx(0.0495, abs=1e-12)
    rng = np.random.default_rng(6)
    sample = rng.normal(0.0, 0.01, 400_000)
    res = risk.var_es(sample, level=0.99)
    assert res["VaR normal"] == pytest.approx(0.01 * stats.norm.ppf(0.99), rel=0.01)
    assert res["ES normal"] == pytest.approx(
        0.01 * stats.norm.pdf(stats.norm.ppf(0.99)) / 0.01, rel=0.01
    )
    # Historical and normal agree on normal data (tail-quantile sampling error below 1% with 400,000
    # draws).
    assert res["VaR historical"] == pytest.approx(res["VaR normal"], rel=0.01)
    assert res["ES historical"] == pytest.approx(res["ES normal"], rel=0.015)
    ten = risk.var_es(sample[:100_000], level=0.99, horizon=10)
    assert ten["VaR historical"] == pytest.approx(ten["VaR normal"], rel=0.05)


def test_multi_day_var_uses_overlapping_compounded_returns():
    r = np.random.default_rng(9).normal(0.0, 0.02, 400)
    compounded = np.array([np.prod(1.0 + r[t : t + 5]) - 1.0 for t in range(396)])
    res = risk.var_es(
        np.r_[r[:200], np.nan, r[200:]], level=0.95, horizon=5
    )  # a missing day is dropped
    assert res["observations"] == 396
    assert res["VaR historical"] == pytest.approx(-np.quantile(compounded, 0.05), rel=1e-12)


def test_rolling_var_uses_past_window_and_traffic_light():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.standard_normal(600) * 0.01)
    var = risk.rolling_historical_var(r, level=0.99, window=250)
    assert var.iloc[:250].isna().all()
    assert var.iloc[400] == pytest.approx(-np.quantile(r.iloc[150:400], 0.01), rel=1e-12)
    zones = [risk.basel_traffic_light(k) for k in (0, 4, 5, 9, 10)]
    assert zones == ["green", "green", "yellow", "yellow", "red"]


def test_exceptions_by_year():
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    returns = pd.Series(0.0, index=days)
    returns.loc["2019-06-03":"2019-06-07"] = -0.03  # five days
    returns.iloc[-1] = -0.02  # equal to the forecast: not an exception
    table = risk.exceptions_by_year(returns, pd.Series(0.02, index=days))
    assert table["exceptions"].tolist() == [5, 0] and table["days"].tolist() == [261, 262]
    assert table["zone"].tolist() == ["green", "green"]  # 5 of 261 days are 4 in 250
    returns.loc["2019-07-01":"2019-07-08"] = -0.05
    assert risk.exceptions_by_year(returns, pd.Series(0.02, index=days))["zone"].iloc[0] == "red"


def test_stress_table():
    idx = pd.date_range("2020-01-01", periods=4)
    returns = pd.DataFrame({"s": [0.1, -0.2, 0.05, 0.0]}, index=idx)
    windows = {
        "all": ("2020-01-01", "2020-01-04"),
        "tail": ("2020-01-03", "2020-01-04"),
        "loss": ("2020-01-02", "2020-01-03"),  # it starts with the fall
    }
    table = risk.stress_table(returns, windows)
    assert table.loc[("all", "s"), "return"] == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert table.loc[("all", "s"), "max drawdown"] == pytest.approx(0.2)
    assert table.loc[("tail", "s"), "max drawdown"] == pytest.approx(0.0)
    assert table.loc[("loss", "s"), "max drawdown"] == pytest.approx(0.2)

"""Time-series momentum: reference implementation, known values, volatility and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import require_cpp
from backtest_engine.data import synthetic
from backtest_engine.reference import strategies as reference
from backtest_engine.strategies import momentum

core = require_cpp()


@pytest.fixture(scope="module")
def prices():
    frame = synthetic.trending_prices(n=1500, n_assets=4, seed=4)
    frame.iloc[:200, 1] = np.nan  # an asset that starts later
    frame.iloc[700:705, 2] = np.nan  # a short gap
    return frame


@pytest.mark.parametrize("lag", [0, 1, 2])
def test_matches_reference(prices, lag):
    cpp = core.tsmom_backtest(prices.to_numpy(), 63, 20.0, 0.4, 3.0, 0.0005, lag, 252.0, True)
    ref = reference.momentum_backtest(prices.to_numpy(), [63], 20.0, 0.4, 3.0, 0.0005, lag, 252.0)
    np.testing.assert_allclose(cpp["returns"], ref["returns"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(cpp["turnover"], ref["turnover"], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(cpp["weights"], ref["weights"], rtol=1e-12, atol=1e-15)


def test_constant_growth_asset():
    # A constant daily return g: variance g^2, signal +1, leverage target / (g sqrt(252)).
    g, n = 0.001, 400
    p = 100 * (1 + g) ** np.arange(n)
    out = core.tsmom_backtest(p[:, None], 50, 10.0, 0.4, 100.0, 0.0, 1, 252.0, True)
    leverage = 0.4 / (g * np.sqrt(252))
    assert out["weights"][-1, 0] == pytest.approx(leverage, rel=1e-12)
    assert out["returns"][-1] == pytest.approx(leverage * g, rel=1e-10)


def test_leverage_cap():
    p = 100 * (1.0001) ** np.arange(300)
    out = core.tsmom_backtest(p[:, None], 20, 10.0, 0.4, 2.0, 0.0, 0, 252.0, True)
    assert out["weights"][-1, 0] == pytest.approx(2.0)


def test_no_look_ahead(prices):
    base = momentum.backtest(prices, lookback=63, com=20.0, lag=1)
    shocked_prices = prices.copy()
    shocked_prices.iloc[1000:] *= 1.5
    shocked = momentum.backtest(shocked_prices, lookback=63, com=20.0, lag=1)
    # The returns before day 1000 and the weights decided up to day 999 are unchanged.
    pd.testing.assert_series_equal(base["returns"].iloc[:1000], shocked["returns"].iloc[:1000])
    pd.testing.assert_frame_equal(
        base.attrs["weights"].iloc[:1001], shocked.attrs["weights"].iloc[:1001]
    )


def test_grid_matches_single_runs(prices):
    returns, configs = momentum.grid(prices, [21, 126], [10.0, 40.0], cost=0.0002)
    assert list(configs["lookback"]) == [21, 21, 126, 126]
    single = momentum.backtest(prices, lookback=126, com=40.0, cost=0.0002)
    np.testing.assert_allclose(
        returns["L=126 com=40"].to_numpy(), single["returns"].to_numpy(), rtol=1e-12, atol=1e-15
    )


def test_non_positive_prices_are_treated_as_missing():
    p = np.array([[10.0], [11.0], [-5.0], [12.0], [12.5]])
    out = core.tsmom_backtest(p, 1, 1.0, 0.4, 1.0, 0.0, 0, 252.0, True)
    ref = reference.momentum_backtest(p, [1], 1.0, 0.4, 1.0, 0.0, 0, 252.0)
    np.testing.assert_allclose(out["returns"], ref["returns"])
    assert np.all(np.isfinite(out["returns"]))
    assert np.all(np.abs(out["returns"]) < 0.1)  # and not -150% or +340% around the negative price


@pytest.mark.parametrize("portfolio_target", [0.0, 0.10])
def test_ensemble_matches_reference(prices, portfolio_target):
    rule, target = (20.0, 0.4, 3.0, 0.0005, 1, 252.0), (portfolio_target, 30.0, 3.0)
    args = (prices.to_numpy(), [21, 63, 126], *rule, *target)
    cpp = core.tsmom_ensemble_backtest(*args, True)
    ref = reference.momentum_backtest(*args)
    np.testing.assert_allclose(cpp["returns"], ref["returns"], rtol=1e-11, atol=1e-15)
    np.testing.assert_allclose(cpp["weights"], ref["weights"], rtol=1e-11, atol=1e-15)


def test_single_horizon_ensemble_equals_plain_momentum(prices):
    plain = core.tsmom_backtest(prices.to_numpy(), 63, 20.0, 0.4, 3.0, 0.0005, 1, 252.0, False)
    ens = core.tsmom_ensemble_backtest(
        prices.to_numpy(), [63], 20.0, 0.4, 3.0, 0.0005, 1, 252.0, 0.0, 60.0, 3.0, False
    )
    np.testing.assert_allclose(ens["returns"], plain["returns"], rtol=1e-12, atol=1e-15)


def test_portfolio_volatility_target_is_met_and_causal():
    frame = synthetic.trending_prices(n=5000, n_assets=6, seed=8)
    out = momentum.ensemble(frame, portfolio_target_vol=0.10, portfolio_com=30.0)
    realised = out["returns"].iloc[1000:].std() * np.sqrt(252)
    assert realised == pytest.approx(0.10, rel=0.2)  # EWMA targeting is approximate
    shocked = frame.copy()
    shocked.iloc[3000:] *= 1.3
    out2 = momentum.ensemble(shocked, portfolio_target_vol=0.10, portfolio_com=30.0)
    pd.testing.assert_series_equal(out["returns"].iloc[:3000], out2["returns"].iloc[:3000])


def test_statistics_of_a_backtest(prices):
    table = momentum.backtest(prices, lookback=63, com=20.0, max_leverage=3.0, cost=0.0005).iloc[
        200:
    ]
    statistics, r = momentum.statistics(table), table["returns"]
    assert statistics["annual mean"] == pytest.approx(252 * r.mean())
    assert statistics["annual turnover"] == pytest.approx(252 * table["turnover"].mean())
    months = (1 + r).groupby([r.index.year, r.index.month]).prod() - 1
    assert statistics["worst month"] == pytest.approx(months.min())
    ratio = statistics["max drawdown"] / statistics["annual volatility"]
    assert statistics["max drawdown / volatility"] == pytest.approx(ratio)
    volatility = r.rolling(126).std().dropna() * np.sqrt(252)
    spread = np.quantile(volatility, 0.9) - np.quantile(volatility, 0.1)
    assert statistics["6-month vol, 10%-90% range"] == pytest.approx(spread)

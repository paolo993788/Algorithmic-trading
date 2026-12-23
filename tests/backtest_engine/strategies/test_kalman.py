"""Kalman filter: reference implementation, limiting cases, likelihood and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import require_cpp
from backtest_engine.data import synthetic
from backtest_engine.reference import strategies as reference
from backtest_engine.strategies import kalman

core = require_cpp()


@pytest.fixture(scope="module")
def pair():
    return synthetic.cointegrated_pair(n=1500, seed=3)


def test_matches_reference(pair):
    y, x = pair["y"].to_numpy().copy(), pair["x"].to_numpy()
    y[100] = np.nan  # missing observation: prediction only
    cpp = core.kalman_regression(y, x, 1e-4, 1.0)
    ref = reference.kalman_regression(y, x, 1e-4, 1.0)
    for key in ("alpha_pred", "beta_pred", "alpha_filt", "beta_filt", "error", "error_var"):
        np.testing.assert_allclose(cpp[key], ref[key], rtol=1e-9, atol=1e-10, equal_nan=True)
    assert cpp["loglik"] == pytest.approx(ref["loglik"], rel=1e-10)


def test_static_limit_is_ordinary_least_squares(pair):
    # With (almost) no state noise and a diffuse prior the filter is recursive least squares.
    y, x = pair["y"].to_numpy(), pair["x"].to_numpy()
    k = core.kalman_regression(y, x, 1e-15, 1.0, 1e10)
    beta_ols = np.polyfit(x, y, 1)
    assert k["beta_filt"][-1] == pytest.approx(beta_ols[0], rel=1e-6)
    assert k["alpha_filt"][-1] == pytest.approx(beta_ols[1], rel=1e-5)


def test_signal_uses_only_past_and_current_prices(pair):
    base = kalman.regression(pair["y"], pair["x"], 1e-4, 1.0)
    shocked_y = pair["y"].copy()
    shocked_y.iloc[1000:] += 50.0
    shocked = kalman.regression(shocked_y, pair["x"], 1e-4, 1.0)
    pd.testing.assert_frame_equal(base.iloc[:1000], shocked.iloc[:1000])


def test_mle_is_a_local_maximum(pair):
    fit = kalman.fit(pair["y"], pair["x"], burn_in=20)
    assert fit["success"]
    y, x, delta, obs_var = pair["y"], pair["x"], fit["delta"], fit["obs_var"]
    best = kalman.regression(y, x, delta, obs_var, burn_in=20).attrs["loglik"]
    assert best == pytest.approx(fit["loglik"], rel=1e-10)  # round-off of the diffuse start
    for d_scale, v_scale in ((1.1, 1.0), (0.9, 1.0), (1.0, 1.1), (1.0, 0.9)):
        other = kalman.regression(y, x, delta * d_scale, obs_var * v_scale, burn_in=20)
        assert other.attrs["loglik"] <= best + 1e-9


def test_signal_is_the_forecast_error_in_standard_deviations(pair):
    table = kalman.regression(pair["y"], pair["x"], 1e-4, 1.0)
    forecast = table["alpha_pred"] + table["beta_pred"] * pair["x"]
    np.testing.assert_allclose(table["error"], pair["y"] - forecast, atol=1e-10)
    np.testing.assert_allclose(table["z"], table["error"] / np.sqrt(table["error_var"]))


def test_likelihood_gradient_and_information(pair):
    y, x = pair["y"].to_numpy().copy(), pair["x"].to_numpy()
    y[300] = np.nan
    point, h = np.array([np.log(3e-4), np.log(0.8)]), 1e-4

    def loglik(p):
        q = np.exp(p[0])
        return core.kalman_regression(y, x, q / (1.0 + q), np.exp(p[1]), 1e4, 20)["loglik"]

    value, gradient, information = core.kalman_likelihood(y, x, *point, 1e4, 20)
    assert value == pytest.approx(loglik(point), rel=1e-10)
    steps = h * np.eye(2)
    np.testing.assert_allclose(
        gradient, [(loglik(point + s) - loglik(point - s)) / (2 * h) for s in steps], rtol=1e-5
    )
    # The expected information is the curvature of the log-likelihood up to sampling noise (about
    # 1,500 observations).
    curvature = -(loglik(point + steps[1]) - 2.0 * value + loglik(point - steps[1])) / h**2
    assert information[1, 1] == pytest.approx(curvature, rel=0.25)
    assert information[0, 1] == information[1, 0] and np.linalg.eigvalsh(information).min() > 0.0


@pytest.mark.parametrize("gap", [False, True])
def test_mle_is_the_best_of_a_grid(pair, gap):
    y, x = pair["y"].copy(), pair["x"]
    if gap:
        y.iloc[500:520] = np.nan
    fit = kalman.fit(y, x, burn_in=20)
    grid = [
        core.kalman_regression(y.to_numpy(), x.to_numpy(), delta, obs_var, 1e4, 20)["loglik"]
        for delta in np.geomspace(1e-9, 0.1, 25)
        for obs_var in np.geomspace(1e-3, 1e2, 21)
    ]
    assert fit["success"] and fit["loglik"] >= max(grid)


def test_mle_with_noiseless_prices():
    # The coefficients are random walks and y has no observation noise: its variance is driven to a
    # negligible value.
    rng = np.random.default_rng(8)
    x = pd.Series(50.0 + np.cumsum(rng.normal(0.0, 1.0, 1200)))
    beta = 1.0 + np.cumsum(rng.normal(0.0, 0.01, 1200))
    fit = kalman.fit(beta * x + np.cumsum(rng.normal(0.0, 0.01, 1200)), x, burn_in=20)
    assert fit["success"] and fit["obs_var"] < 1e-3
    assert fit["delta"] == pytest.approx(1e-4, rel=0.15)  # state variance 0.01^2; s.e. about 4%


def test_walk_forward_signals_use_only_past_years():
    pair = synthetic.cointegrated_pair(n=3000, start="2000-01-03", seed=21)
    sig, params = kalman.walk_forward(pair["y"], pair["x"], first_year=2008)
    assert list(params.index) == list(range(2008, int(pair.index.max().year) + 1))
    shocked_y = pair["y"].copy()
    shocked_y.loc["2010-01-01":] += 40.0
    sig2, params2 = kalman.walk_forward(shocked_y, pair["x"], first_year=2008)
    before = sig.index < "2010-01-01"
    pd.testing.assert_frame_equal(sig.loc[before], sig2.loc[before])
    pd.testing.assert_frame_equal(params.loc[:2009], params2.loc[:2009])


def test_adaptive_zscore_is_causal_and_close_to_unit_variance():
    pair = synthetic.cointegrated_pair(n=4000, seed=22)
    sig = kalman.regression(pair["y"], pair["x"], 1e-5, 0.3)
    z = kalman.adaptive_zscore(sig)
    assert z.iloc[200:].std() == pytest.approx(1.0, rel=0.1)
    shocked = sig.copy()
    shocked.iloc[3000:, shocked.columns.get_loc("error")] *= 5
    z2 = kalman.adaptive_zscore(shocked)
    pd.testing.assert_series_equal(z.iloc[:3000], z2.iloc[:3000])
    assert z2.iloc[3000] == pytest.approx(
        5 * z.iloc[3000], rel=1e-12
    )  # same scale, estimated before day 3000


def test_walk_forward_uses_the_estimates_of_each_year(pair):
    y, x = pair["y"], pair["x"]
    signals, estimates = kalman.walk_forward(y, x, first_year=2003, burn_in=20)
    assert signals.index.equals(pair.index) and list(estimates.index) == [2003, 2004, 2005]
    for year, days in ((2003, y.index.year <= 2003), (2005, y.index.year == 2005)):
        past = y.index.year < year
        fit = kalman.fit(y[past], x[past], burn_in=20)
        assert estimates.loc[year, ["delta", "obs_var"]].tolist() == [fit["delta"], fit["obs_var"]]
        expected = kalman.regression(y, x, fit["delta"], fit["obs_var"])
        pd.testing.assert_frame_equal(signals[days], expected[days])

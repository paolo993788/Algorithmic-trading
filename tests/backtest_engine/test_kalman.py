"""Kalman filter: C++ vs Python reference, recursive least squares limit and absence of look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import reference, require_cpp, strategies, synthetic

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
    base = strategies.kalman_hedge(pair["y"], pair["x"], 1e-4, 1.0)
    shocked_y = pair["y"].copy()
    shocked_y.iloc[1000:] += 50.0
    shocked = strategies.kalman_hedge(shocked_y, pair["x"], 1e-4, 1.0)
    pd.testing.assert_frame_equal(base.iloc[:1000], shocked.iloc[:1000])


def test_mle_is_a_local_maximum(pair):
    fit = strategies.fit_kalman_mle(pair["y"], pair["x"], burn_in=20)
    assert fit["success"]
    best = core.kalman_regression(pair["y"].to_numpy(), pair["x"].to_numpy(), fit["delta"], fit["obs_var"], 1e4, 20)["loglik"]
    assert best == pytest.approx(fit["loglik"], rel=1e-10)          # round-off of the diffuse start (variance 1e4)
    for d_scale, v_scale in ((1.1, 1.0), (0.9, 1.0), (1.0, 1.1), (1.0, 0.9)):
        other = core.kalman_regression(pair["y"].to_numpy(), pair["x"].to_numpy(), fit["delta"] * d_scale,
                                       fit["obs_var"] * v_scale, 1e4, 20)["loglik"]
        assert other <= best + 1e-9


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
    np.testing.assert_allclose(gradient, [(loglik(point + s) - loglik(point - s)) / (2 * h) for s in steps], rtol=1e-5)
    # The expected information is the curvature of the log-likelihood up to sampling noise (about 1,500 observations).
    curvature = -(loglik(point + steps[1]) - 2.0 * value + loglik(point - steps[1])) / h**2
    assert information[1, 1] == pytest.approx(curvature, rel=0.25)
    assert information[0, 1] == information[1, 0] and np.linalg.eigvalsh(information).min() > 0.0


@pytest.mark.parametrize("gap", [False, True])
def test_mle_is_the_best_of_a_grid(pair, gap):
    y, x = pair["y"].copy(), pair["x"]
    if gap:
        y.iloc[500:520] = np.nan
    fit = strategies.fit_kalman_mle(y, x, burn_in=20)
    grid = [core.kalman_regression(y.to_numpy(), x.to_numpy(), delta, obs_var, 1e4, 20)["loglik"]
            for delta in np.geomspace(1e-9, 0.1, 25) for obs_var in np.geomspace(1e-3, 1e2, 21)]
    assert fit["success"] and fit["loglik"] >= max(grid)


def test_mle_with_noiseless_prices():
    # The coefficients are random walks and y has no observation noise: its variance is driven to a negligible value.
    rng = np.random.default_rng(8)
    x = pd.Series(50.0 + np.cumsum(rng.normal(0.0, 1.0, 1200)))
    beta = 1.0 + np.cumsum(rng.normal(0.0, 0.01, 1200))
    fit = strategies.fit_kalman_mle(beta * x + np.cumsum(rng.normal(0.0, 0.01, 1200)), x, burn_in=20)
    assert fit["success"] and fit["obs_var"] < 1e-3
    assert fit["delta"] == pytest.approx(1e-4, rel=0.15)                 # state variance 0.01^2; s.e. about 4%

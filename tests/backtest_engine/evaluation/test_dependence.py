"""Statistics of dependent returns: long-run variances, regressions, blocks of the bootstrap."""

import math

import numpy as np
import pytest

from backtest_engine import require_cpp
from backtest_engine.evaluation import dependence

core = require_cpp()


def ar1(n, rho, rng, k=1):
    e = rng.standard_normal((n, k))
    x = np.empty_like(e)
    x[0] = e[0] / math.sqrt(1 - rho**2)
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x[:, 0] if k == 1 else x


def test_autocovariances_match_their_definition():
    x = ar1(60, 0.4, np.random.default_rng(1), k=2)
    e = x - x.mean(axis=0)
    expected = [(e[lag:] * e[: 60 - lag]).sum(axis=0) / 60 for lag in range(60)]
    np.testing.assert_allclose(dependence.autocovariances(x), expected, atol=1e-14)
    np.testing.assert_allclose(
        dependence.autocovariances(x[:, 0]), np.array(expected)[:, 0], atol=1e-14
    )


def test_long_run_variance_of_an_ar1():
    x = ar1(200_000, 0.5, np.random.default_rng(2))
    assert dependence.newey_west_variance(x, lags=60) == pytest.approx(1 / (1 - 0.5) ** 2, rel=0.03)
    short = x[:250]
    gamma = dependence.autocovariances(short)
    lags = int(4 * 2.5 ** (2 / 9))  # the default of Newey and West (1994)
    expected = gamma[0] + 2 * sum((1 - k / (lags + 1)) * gamma[k] for k in range(1, lags + 1))
    assert dependence.newey_west_variance(short) == pytest.approx(expected)


def test_newey_west_matches_white_without_lags_and_ols_coefficients():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(500)
    y = 0.3 + 0.5 * x + rng.standard_normal(500)
    res = dependence.newey_west_regression(y, x, lags=0)
    Z = np.column_stack([np.ones(500), x])
    beta = np.linalg.lstsq(Z, y, rcond=None)[0]
    u = y - Z @ beta
    ZZi = np.linalg.inv(Z.T @ Z)
    white = np.sqrt(np.diag(ZZi @ (Z * u[:, None] ** 2).T @ Z @ ZZi))
    np.testing.assert_allclose(res["coef"], beta, rtol=1e-12)
    np.testing.assert_allclose(res["se"], white, rtol=1e-12)
    mean_only = dependence.newey_west_regression(y, lags=0)
    assert mean_only["se"][0] == pytest.approx(y.std() / math.sqrt(500), rel=1e-12)
    assert dependence.newey_west_regression(y, lags=6)["coef"][0] == pytest.approx(y.mean())


def test_newey_west_errors_of_the_mean_agree_with_the_long_run_variance():
    y = ar1(400, 0.6, np.random.default_rng(3))
    fit = dependence.newey_west_regression(y, lags=8)
    expected = math.sqrt(dependence.newey_west_variance(y, 8) / 400)
    assert fit["se"][0] == pytest.approx(expected) and fit["t"][0] == pytest.approx(
        y.mean() / expected
    )
    x = np.random.default_rng(4).standard_normal(400)
    fit = dependence.newey_west_regression(y, x)
    residuals = y - np.column_stack([np.ones(400), x]) @ fit["coef"]
    assert fit["r2"] == pytest.approx(1 - residuals.var() / y.var()) and fit["n"] == 400


def test_bootstrap_means_match_their_indices_and_ignore_thread_count():
    x = np.random.default_rng(1).standard_normal((700, 4))
    means = core.stationary_bootstrap_means(x, 6.0, 50, 11, 1)
    np.testing.assert_array_equal(means, core.stationary_bootstrap_means(x, 6.0, 50, 11, 4))
    for b in (0, 17, 49):
        idx = core.stationary_bootstrap_indices(700, 6.0, 11, b, 700)
        np.testing.assert_allclose(means[b], x[idx].mean(axis=0), rtol=0, atol=1e-15)
    # Block structure: a new block starts with probability 1 / mean_block (plus 1/n for a restart at
    # i + 1).
    idx = core.stationary_bootstrap_indices(10_000, 8.0, 3, 0, 400_000)
    starts = np.mean(idx[1:] != (idx[:-1] + 1) % 10_000)
    assert starts == pytest.approx(1 / 8.0, rel=0.02)
    assert np.bincount(idx % 10, minlength=10).min() / idx.size > 0.098  # uniform positions


def test_bootstrap_variance_formula_matches_simulation():
    x = ar1(4000, 0.5, np.random.default_rng(2), k=3)
    for block in (1.0, 5.0, 25.0):
        draws = core.stationary_bootstrap_means(np.ascontiguousarray(x), block, 20_000, 5, 0)
        simulated = np.var(np.sqrt(4000) * draws, axis=0)
        np.testing.assert_allclose(
            simulated, dependence.stationary_bootstrap_variance(x, block), rtol=0.05
        )
    # With blocks of one observation it is the ordinary bootstrap.
    iid = np.random.default_rng(3).standard_normal(1000)
    assert dependence.stationary_bootstrap_variance(iid, 1.0) == pytest.approx(iid.var())


def test_optimal_block_length_on_ar1():
    """An AR(1) has the closed form b = (2 rho / (1 - rho^2))^(2/3) T^(1/3)."""
    rng = np.random.default_rng(4)
    for rho in (0.5, 0.8):
        x = ar1(20_000, rho, rng)
        theory = (2 * rho / (1 - rho**2)) ** (2 / 3) * 20_000 ** (1 / 3)
        assert dependence.optimal_block_length(x) == pytest.approx(theory, rel=0.25)
    assert dependence.optimal_block_length(rng.standard_normal(20_000)) < 3


def test_block_length_of_short_and_constant_series():
    assert dependence.optimal_block_length(np.ones(50)) == 1.0
    with pytest.raises(ValueError, match="at least 10"):
        dependence.optimal_block_length(np.arange(5.0))

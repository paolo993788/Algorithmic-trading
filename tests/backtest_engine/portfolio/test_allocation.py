"""Allocation rules: closed forms, optimality conditions and special cases."""

import numpy as np
import pytest

from backtest_engine.portfolio import allocation, covariance, risk


def test_minimum_variance_closed_form_and_long_only_kkt(random_cov):
    cov = random_cov(8)
    w = allocation.minimum_variance(cov, long_only=False, max_weight=np.inf)
    ref = np.linalg.solve(cov, np.ones(8))
    np.testing.assert_allclose(w, ref / ref.sum(), rtol=1e-12)
    # A covariance whose unconstrained solution shorts assets: check the KKT conditions of the
    # long-only QP.
    vol = np.array([0.20, 0.18, 0.10, 0.25, 0.15])
    corr = np.full((5, 5), 0.3)
    corr[0, 1] = corr[1, 0] = 0.95  # a near-duplicate with higher volatility
    np.fill_diagonal(corr, 1.0)
    cov2 = corr * np.outer(vol, vol)
    assert np.any(allocation.minimum_variance(cov2, long_only=False, max_weight=np.inf) < 0)
    w2 = allocation.minimum_variance(cov2)
    grad = 2 * cov2 @ w2
    active = w2 > 1e-8
    assert np.all(w2 >= 0) and w2.sum() == pytest.approx(1.0)
    assert np.ptp(grad[active]) < 1e-6 * np.abs(grad).max()  # equal marginal variance where held
    assert np.all(
        grad[~active] >= grad[active].mean() - 1e-8
    )  # no gain from adding excluded assets


def test_equal_risk_contribution_and_risk_budgets(random_cov):
    cov = random_cov(10, seed=2)
    w = allocation.risk_budget(cov)
    rc = risk.risk_contributions(w, cov)
    assert np.ptp(rc) < 1e-10 * rc.mean() and rc.sum() == pytest.approx(np.sqrt(w @ cov @ w))
    budgets = np.arange(1, 11, dtype=float)
    wb = allocation.risk_budget(cov, budgets)
    rcb = risk.risk_contributions(wb, cov)
    np.testing.assert_allclose(rcb / rcb.sum(), budgets / budgets.sum(), rtol=1e-9)
    # Special cases: two assets, and uncorrelated assets, give inverse-volatility weights.
    two = np.array([[0.04, 0.012], [0.012, 0.01]])
    np.testing.assert_allclose(
        allocation.risk_budget(two), allocation.inverse_volatility(two), rtol=1e-10
    )
    diag = np.diag([0.01, 0.04, 0.09, 0.16])
    np.testing.assert_allclose(
        allocation.risk_budget(diag), allocation.inverse_volatility(diag), rtol=1e-10
    )
    # Daily scale, 15:1 volatilities and a 0.95-correlated pair (like 10- and 30-year Treasuries):
    # the solver works on the correlation matrix, so its accuracy does not depend on the units of
    # the covariance.
    vol_d = np.array([0.0010, 0.0050, 0.0095, 0.0150, 0.0060, 0.0070])
    corr = np.full((6, 6), 0.2)
    corr[1, 2] = corr[2, 1] = 0.95
    np.fill_diagonal(corr, 1.0)
    daily = corr * np.outer(vol_d, vol_d)
    rcd = risk.risk_contributions(allocation.risk_budget(daily), daily)
    assert np.ptp(rcd) < 1e-10 * rcd.mean()
    np.testing.assert_allclose(
        allocation.risk_budget(daily * 1e6), allocation.risk_budget(daily), rtol=1e-10
    )
    # Maillard, Roncalli and Teiletche (2010): sigma(min variance) <= sigma(ERC) <= sigma(1/N).
    vol = lambda x: np.sqrt(x @ cov @ x)  # noqa: E731
    assert vol(allocation.minimum_variance(cov)) <= vol(w) <= vol(allocation.equal_weight(10))


def test_maximum_diversification(random_cov):
    diag = np.diag([0.01, 0.04, 0.09])
    np.testing.assert_allclose(
        allocation.maximum_diversification(diag), allocation.inverse_volatility(diag), rtol=1e-10
    )
    cov = random_cov(8, seed=3)
    w = allocation.maximum_diversification(cov)
    dr = risk.diversification_ratio(w, cov)
    for other in (
        allocation.equal_weight(8),
        allocation.inverse_volatility(cov),
        allocation.risk_budget(cov),
        allocation.minimum_variance(cov),
    ):
        assert dr >= risk.diversification_ratio(other, cov) - 1e-10
    capped = allocation.maximum_diversification(cov, max_weight=0.2)
    assert capped.max() <= 0.2 + 1e-9 and capped.sum() == pytest.approx(1.0)


def test_mean_variance_and_bayes_stein(random_cov):
    cov = random_cov(6, seed=4)
    mu = np.array([0.02, 0.05, 0.03, 0.04, 0.01, 0.06])
    w = allocation.mean_variance(mu, cov, risk_aversion=5.0, long_only=False, max_weight=np.inf)
    grad = mu - 5.0 * cov @ w
    assert (
        w.sum() == pytest.approx(1.0) and np.ptp(grad) < 1e-12
    )  # equal marginal utility (budget multiplier)
    np.testing.assert_allclose(
        allocation.mean_variance(mu, cov, 1e9, long_only=False, max_weight=np.inf),
        allocation.minimum_variance(cov, long_only=False, max_weight=np.inf),
        atol=1e-8,
    )
    long_only = allocation.mean_variance(mu * 20, cov, risk_aversion=1.0)
    assert np.all(long_only >= 0) and long_only.sum() == pytest.approx(1.0)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((250, 6)) * 0.01 + 0.0002
    means, phi = allocation.bayes_stein_means(x)
    assert 0.0 < phi <= 1.0 and np.ptp(means) < np.ptp(x.mean(axis=0))
    same = x - x.mean(axis=0) + 0.001  # identical sample means: full shrinkage
    assert allocation.bayes_stein_means(same)[1] == pytest.approx(1.0)
    dispersed = rng.standard_normal((20_000, 6)) * 0.01 + np.linspace(-0.002, 0.002, 6)
    assert allocation.bayes_stein_means(dispersed)[1] < 0.05  # strong evidence: little shrinkage


def test_maximum_sharpe(random_cov):
    cov = random_cov(6, seed=8)
    sd = np.sqrt(np.diag(cov))
    positive = 0.4 * sd + 0.02 * np.arange(6) * sd
    w = allocation.maximum_sharpe(positive, cov, long_only=False, max_weight=np.inf)
    ref = np.linalg.solve(cov, positive)
    np.testing.assert_allclose(w, ref / ref.sum(), rtol=1e-12)
    np.testing.assert_allclose(
        allocation.maximum_sharpe(positive * 7.0, cov * 3.0, long_only=False, max_weight=np.inf),
        w,
        rtol=1e-12,
    )  # scale invariance
    # Long only with some negative means: KKT conditions of max S(w) = mu'w / sigma_p over w >= 0.
    # At the optimum dS/dw_i = (mu_i - S (Sigma w)_i / sigma_p) / sigma_p is zero (up to the budget
    # multiplier) where w_i > 0 and not larger where w_i = 0; with S homogeneous of degree zero the
    # multiplier is zero.
    mu = np.array([0.05, -0.01, 0.03, 0.02, -0.02, 0.04]) * sd / 0.2
    w = allocation.maximum_sharpe(mu, cov)
    sigma = np.sqrt(w @ cov @ w)
    grad = mu - (mu @ w) / sigma * (cov @ w) / sigma
    held = w > 1e-9
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.0) and not held.all()
    assert np.abs(grad[held]).max() < 1e-6 * np.abs(mu).max()
    assert np.all(grad[~held] <= 1e-6 * np.abs(mu).max())
    sharpe = lambda x: (mu @ x) / np.sqrt(x @ cov @ x)  # noqa: E731
    draws = np.random.default_rng(9).dirichlet(np.full(6, 0.3), size=50_000)
    assert sharpe(w) >= max(sharpe(d) for d in draws) - 1e-9
    capped = allocation.maximum_sharpe(mu, cov, max_weight=0.3)
    assert capped.max() <= 0.3 + 1e-9 and sharpe(capped) <= sharpe(w) + 1e-12
    assert not allocation.maximum_sharpe(-np.abs(mu), cov).any()  # no positive premium: hold cash
    with pytest.raises(ValueError):
        allocation.maximum_sharpe(-positive, cov, long_only=False, max_weight=np.inf)


def test_cap_on_an_unconstrained_solution_without_short_positions():
    cov = np.diag([1.0, 4.0, 9.0])  # minimum variance: 36, 9 and 4 parts of 49
    expected = [0.5, 0.5 * 9.0 / 13.0, 0.5 * 4.0 / 13.0]
    np.testing.assert_allclose(
        allocation.minimum_variance(cov, max_weight=0.5), expected, atol=1e-12
    )
    np.testing.assert_allclose(
        allocation.mean_variance(np.zeros(3), cov, 3.0, max_weight=0.5), expected, atol=1e-12
    )


def test_special_cases_of_the_maximum_ratio_problem(random_cov):
    cov = random_cov(6, seed=12)
    sd = np.sqrt(np.diag(cov))
    # Equal expected returns give minimum variance; expected returns proportional to volatility
    # maximum diversification.
    for cap in (1.0, 0.25):
        np.testing.assert_allclose(
            allocation.maximum_sharpe(np.full(6, 0.03), cov, max_weight=cap),
            allocation.minimum_variance(cov, max_weight=cap),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            allocation.maximum_sharpe(0.3 * sd, cov, max_weight=cap),
            allocation.maximum_diversification(cov, max_weight=cap),
            atol=1e-12,
        )
    np.testing.assert_allclose(
        allocation.minimum_variance(cov, max_weight=1.0 / 6.0), np.full(6, 1.0 / 6.0), atol=1e-12
    )
    for rule in (allocation.minimum_variance, allocation.maximum_diversification):
        with pytest.raises(ValueError):
            rule(cov, max_weight=0.1)  # six assets at 10% cannot add up to 100%
    with pytest.raises(ValueError):
        allocation.mean_variance(sd, cov, 5.0, max_weight=0.1)


def test_bayes_stein_formula(random_cov):
    x = np.random.default_rng(15).multivariate_normal(np.arange(4) * 0.01, random_cov(4), size=100)
    mu, inverse = x.mean(axis=0), np.linalg.inv(np.cov(x, rowvar=False))
    one = np.ones(4)
    mu_0 = one @ inverse @ mu / (one @ inverse @ one)
    phi = 6 / (6 + 100 * (mu - mu_0) @ inverse @ (mu - mu_0))
    means, intensity = allocation.bayes_stein_means(x)
    assert intensity == pytest.approx(phi)
    np.testing.assert_allclose(means, (1 - phi) * mu + phi * mu_0)


def test_rules_of_the_comparison():
    window = np.random.default_rng(16).normal(0.0005, 0.01, (300, 5)) * [1, 2, 3, 4, 5]
    weights = {name: rule(window, np.zeros(5)) for name, rule in allocation.RULES.items()}
    for w in weights.values():
        assert w.sum() == pytest.approx(1.0) and w.min() >= 0
    sample, shrunk = covariance.sample_covariance(window), covariance.ledoit_wolf(window)[0]
    means = window.mean(axis=0)
    expected = {
        "1/N": np.full(5, 0.2),
        "Inverse vol": allocation.inverse_volatility(sample),
        "ERC (LW)": allocation.risk_budget(shrunk),
        "Min-var (sample)": allocation.minimum_variance(sample),
        "Min-var (LW)": allocation.minimum_variance(shrunk),
        "Max div (LW)": allocation.maximum_diversification(shrunk),
        "Max Sharpe (sample)": allocation.maximum_sharpe(means, sample),
        "Max Sharpe (Bayes-Stein, LW)": allocation.maximum_sharpe(
            allocation.bayes_stein_means(window, shrunk)[0], shrunk
        ),
    }
    assert list(weights) == list(expected)
    for name, w in expected.items():
        np.testing.assert_array_equal(weights[name], w)

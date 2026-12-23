"""Quadratic programmes: every set of active bounds and the optimality conditions."""

import itertools

import numpy as np
import pytest

from backtest_engine.portfolio import allocation, optimizer


def best_by_enumeration(q, c, lower, upper):
    """The w that minimises w'Qw / 2 - c'w within the bounds, over every set of active ones."""
    n, best = len(c), None
    for state in itertools.product((0, 1, 2), repeat=n):
        free = np.array(state) == 1
        w = np.where(np.array(state) == 0, lower, upper).astype(float)
        k = free.sum()
        if k:
            kkt = np.block([
                [q[np.ix_(free, free)], np.ones((k, 1))],
                [np.ones((1, k)), np.zeros((1, 1))],
            ])
            rhs = np.r_[(c - q[:, ~free] @ w[~free])[free], 1.0 - w[~free].sum()]
            w[free] = np.linalg.solve(kkt, rhs)[:k]
        if abs(w.sum() - 1.0) < 1e-10 and w.min() > lower - 1e-10 and w.max() < upper + 1e-10:
            value = 0.5 * w @ q @ w - c @ w
            best = min(best, (value, tuple(w))) if best else (value, tuple(w))
    return np.array(best[1])


@pytest.mark.parametrize(
    "long_only, cap", [(True, 1.0), (True, 0.4), (True, 0.26), (False, 1.0), (False, 0.5)]
)
def test_constrained_rules_match_the_enumeration_of_active_sets(long_only, cap):
    rng = np.random.default_rng(10)
    lower = 0.0 if long_only else -cap
    binding = 0
    for seed in range(12):
        n = 4
        factor = rng.standard_normal((n, 2))
        corr = factor @ factor.T + 0.05 * np.eye(n)  # strongly correlated assets
        sd = np.sqrt(np.diag(corr))
        vol = 0.01 * np.exp(rng.normal(0.0, 0.7, n))
        cov = corr / np.outer(sd, sd) * np.outer(vol, vol)
        mu = rng.normal(0.02, 0.05, n) * vol
        w = allocation.minimum_variance(cov, long_only, cap)
        np.testing.assert_allclose(w, best_by_enumeration(cov, np.zeros(n), lower, cap), atol=1e-9)
        binding += np.any(np.isclose(w, lower)) or np.any(np.isclose(w, cap))
        w = allocation.mean_variance(mu, cov, 3.0, long_only, cap)
        np.testing.assert_allclose(w, best_by_enumeration(3.0 * cov, mu, lower, cap), atol=1e-9)
        # The portfolio with the largest ratio m'w / sigma(w) also solves the mean-variance problem
        # whose risk aversion is m'w / sigma(w)^2.
        for m, w in (
            (vol, allocation.maximum_diversification(cov, long_only, cap)),
            (mu, allocation.maximum_sharpe(mu, cov, long_only, cap)),
        ):
            if w.any():
                gamma = (m @ w) / (w @ cov @ w)
                np.testing.assert_allclose(
                    w, best_by_enumeration(gamma * cov, m, lower, cap), atol=1e-9
                )
            else:  # cash: no portfolio earns a premium
                assert m @ best_by_enumeration(1e-12 * np.eye(n), m, lower, cap) <= 1e-15
        assert w.min() >= lower - 1e-12 and w.max() <= cap + 1e-12
    assert binding >= 4


@pytest.mark.parametrize("n", [8, 20, 40])
def test_mean_variance_satisfies_the_optimality_conditions(n):
    # Equal marginal utility for the assets between the bounds, lower at the lower bound and higher
    # at the cap: these conditions are sufficient for a convex problem, whatever the number of
    # assets.
    rng = np.random.default_rng(n)
    binding = 0
    for trial in range(12):
        factor = rng.standard_normal((n, 3))
        cov = 1e-4 * (factor @ factor.T + np.diag(rng.uniform(0.05, 1.0, n)))
        mu = rng.normal(2e-4, 6e-4, n)
        long_only, cap, gamma = (
            trial % 2 == 0,
            rng.uniform(1.5, 4.0) / n,
            10.0 ** rng.uniform(0.0, 2.0),
        )
        lower = 0.0 if long_only else -cap
        w = allocation.mean_variance(mu, cov, gamma, long_only, cap)
        utility = mu - gamma * cov @ w
        at_lower, at_cap = w < lower + 1e-9, w > cap - 1e-9
        free = ~(at_lower | at_cap)
        level, tolerance = utility[free].mean(), 1e-9 * np.abs(utility).max()
        assert (
            w.sum() == pytest.approx(1.0, abs=1e-10)
            and w.min() > lower - 1e-10
            and w.max() < cap + 1e-10
        )
        assert np.abs(utility[free] - level).max() < tolerance
        assert (utility[at_lower] < level + tolerance).all() and (
            utility[at_cap] > level - tolerance
        ).all()
        binding += at_lower.any() and at_cap.any()
    assert binding >= 6


def test_bounds_must_allow_a_full_investment():
    assert optimizer.bounds(5, True, 0.2) == (0.0, 0.2)
    assert optimizer.bounds(5, True, 3.0) == (0.0, 1.0)
    assert optimizer.bounds(5, False, 3.0) == (-3.0, 3.0)
    with pytest.raises(ValueError, match="below 1 / N"):
        optimizer.bounds(5, True, 0.19)

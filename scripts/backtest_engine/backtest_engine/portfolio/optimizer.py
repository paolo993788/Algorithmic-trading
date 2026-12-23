"""Quadratic programmes of the allocation rules, with bounds on the weights.

Two problems, solved by finite active-set methods, exact up to round-off:

- the best utility, max c'w - w' Sigma w / 2;
- the largest ratio, max m'w / sqrt(w' Sigma w);

both with sum(w) = 1 and every weight within its bounds.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize


def bounds(n: int, long_only: bool, max_weight: float) -> tuple[float, float]:
    """Smallest and largest weight, after checking that they allow a fully invested portfolio."""
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError("max_weight is below 1 / N: no fully invested portfolio satisfies it")
    return (0.0, min(max_weight, 1.0)) if long_only else (-max_weight, max_weight)


def best_utility(cov, c, lower: float, upper: float, w) -> tuple[np.ndarray, np.ndarray]:
    """The w that maximises c'w - w' Sigma w / 2, from admissible weights, and the free assets.

    Some assets are held at a bound and the others move towards the best portfolio without bounds,
    until one of them meets a bound and is held there. At the best portfolio for a set of held
    assets, the asset that gains most from leaving its bound is released. The weights are admissible
    at every step and the objective never falls, so the method ends after finitely many steps.
    """
    w = np.array(w, dtype=float)
    free = (w > lower) & (w < upper)
    for _ in range(100 * w.size):
        utility = c - cov @ w  # marginal: at the optimum it is equal for all the free assets
        if free.any():
            right = np.column_stack([utility[free], np.ones(free.sum())])
            a, one = np.linalg.solve(cov[np.ix_(free, free)], right).T
            level = (a.sum() - (1.0 - w.sum())) / one.sum()
            move = a - level * one
            room = np.where(move > 0.0, upper - w[free], lower - w[free])
            never = np.full(move.size, np.inf)
            steps = np.divide(room, move, out=never, where=move != 0.0)
            first = int(np.argmin(steps))
            w[free] += min(steps[first], 1.0) * move
            if steps[first] < 1.0:
                i = np.flatnonzero(free)[first]
                w[i], free[i] = upper if move[first] > 0.0 else lower, False
                continue
            utility = c - cov @ w
        low, high = ~free & (w <= lower), ~free & (w > lower)  # assets held at each bound
        best = np.argmax(np.where(low, utility, -np.inf))  # would gain most by rising
        worst = np.argmin(np.where(high, utility, np.inf))  # would gain most by falling
        rise = utility[best] if low.any() else -np.inf
        fall = utility[worst] if high.any() else np.inf
        tolerance = 1e-14 * w.size * np.max(np.abs(c) + np.abs(cov) @ np.abs(w))
        if not free.any():  # a sale must pay for a purchase
            if rise - fall <= tolerance:
                return w, free
            free[[best, worst]] = True
        elif max(rise - level, level - fall) <= tolerance:
            return w, free
        else:
            free[best if rise - level >= level - fall else worst] = True
    raise RuntimeError("the active-set method did not converge")  # pragma: no cover


def largest_ratio(m, cov, long_only: bool, max_weight: float) -> np.ndarray:
    """Weights that maximise m'w / sqrt(w' Sigma w), or zeros if no portfolio has m'w > 0.

    The weights are between 0 and `max_weight` or, if short positions are allowed, between
    -`max_weight` and `max_weight`. Without binding bounds w is proportional to Sigma^{-1} m.
    """
    n = m.size
    lower, upper = bounds(n, long_only, max_weight)
    closed = np.linalg.solve(cov, m)
    if closed.sum() > 0.0:
        w = closed / closed.sum()
        if w.min() >= lower and w.max() <= upper:
            return w
    elif np.isinf(lower):
        raise ValueError("1' Sigma^-1 m <= 0: the unconstrained tangency portfolio is not defined")
    # Largest m'w: the assets with the largest m are at the cap.
    w = np.empty(n)
    spare = 1.0 - n * lower - (upper - lower) * np.arange(n)
    w[np.argsort(-m, kind="stable")] = lower + np.clip(spare, 0.0, upper - lower)
    if m @ w <= 0.0:
        return np.zeros(n)
    if long_only:
        z = _largest_ratio_long_only(m, cov)
        if z.max() <= upper:
            return z
    return _largest_ratio_on_frontier(m, cov, lower, upper, w)


def _largest_ratio_long_only(m, cov) -> np.ndarray:
    """Weights w >= 0 with the largest ratio, without a cap, by non-negative least squares.

    The ratio does not depend on the scale of w: it is maximised over the directions z = D w >= 0,
    with D the volatilities. With the correlation matrix C and s proportional to D^{-1} m, for
    z = a u with s'u > 0
        min_a  a^2 u'Cu + (a s'u - 1)^2  =  f(u) / (1 + f(u)),    f(u) = u'Cu / (s'u)^2,
    increases with f, so the z that minimises z'Cz + (s'z - 1)^2 has the direction of the largest
    ratio.
    """
    sd = np.sqrt(np.diag(cov))
    s = m / sd / (m / sd).max()
    root = np.linalg.cholesky(cov / np.outer(sd, sd)).T
    z = optimize.nnls(np.vstack([root, s]), np.append(np.zeros(m.size), 1.0))[0] / sd
    return z / z.sum()


def _largest_ratio_on_frontier(m, cov, lower: float, upper: float, w) -> np.ndarray:
    """Point of the mean-variance frontier with the largest ratio, from admissible weights.

    w(x), which maximises x m'w - w' Sigma w / 2, has the largest ratio when x m'w = w' Sigma w. The
    left-hand side is smaller below that risk tolerance x and larger above it. While the same assets
    are at their bounds w(x) = a + b x and the condition is linear in x, so that Newton's method,
    kept within a bracket, reaches the solution in a few steps.
    """
    x, low, high = (w @ cov @ w) / (m @ w), 0.0, np.inf
    for _ in range(200):
        w, free = best_utility(cov, x * m, lower, upper, w)
        slope = 0.0  # m'b = b' Sigma b
        if free.any():
            right = np.column_stack([m[free], np.ones(free.sum())])
            a, one = np.linalg.solve(cov[np.ix_(free, free)], right).T
            slope = m[free] @ (a - one * (a.sum() / one.sum()))
        variance, mean = w @ cov @ w - slope * x * x, m @ w - slope * x  # of the portfolio a
        low, high = (x, high) if mean * x < variance else (low, x)
        new = variance / mean if mean > 0.0 else np.inf
        if abs(new - x) <= 1e-9 * x:
            return w
        x = new if low < new < high else 2.0 * x if np.isinf(high) else 0.5 * (low + high)
    raise RuntimeError("the search along the frontier did not converge")  # pragma: no cover

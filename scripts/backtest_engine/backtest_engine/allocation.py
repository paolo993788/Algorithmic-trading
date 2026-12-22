"""Portfolio construction rules and risk decomposition.

Every rule maps estimates (a covariance matrix Sigma and, for mean-variance, expected returns mu) to weights w that
sum to one (fully invested, long only unless stated). They differ in how much they trust the estimates:

* equal weight, w_i = 1/N: no estimates at all (DeMiguel, Garlappi and Uppal, 2009, show how hard it is to beat);
* inverse volatility, w_i proportional to 1/sigma_i: variances only;
* equal risk contribution (ERC, "risk parity"; Maillard, Roncalli and Teiletche, 2010): every asset contributes
  the same share of portfolio risk, RC_i = w_i (Sigma w)_i / sqrt(w' Sigma w) = sigma_p / N; more generally risk
  budgets b_i. The weights solve the strictly convex problem (Spinu, 2013)
      min_y  1/2 y' Sigma y - sum_i b_i ln y_i,   y > 0,      w = y / sum(y),
  whose first-order condition (Sigma y)_i = b_i / y_i makes y_i (Sigma y)_i proportional to b_i; the solution is
  unique and found by damped Newton steps;
* minimum variance, min w' Sigma w: the covariance only (Sigma^{-1} 1 / 1' Sigma^{-1} 1 without constraints);
* maximum diversification (Choueifaty and Coignard, 2008), max (w' sigma) / sqrt(w' Sigma w): minimum variance on
  the correlation matrix, rescaled by 1/sigma;
* mean-variance, max mu' w - (gamma/2) w' Sigma w: means and covariance. An investor who can lever or de-lever
  (futures, or a volatility target) holds the maximum-Sharpe (tangency) portfolio, max mu' w / sqrt(w' Sigma w),
  whatever the risk aversion: w proportional to Sigma^{-1} mu without constraints. Sample means are so noisy (Chopra
  and Ziemba, 1993) that they are usually shrunk, here with the Bayes-Stein estimator of Jorion (1986): towards the
  mean of the minimum-variance portfolio with intensity
      phi = (N + 2) / ((N + 2) + T (mu_hat - mu_0 1)' Sigma^{-1} (mu_hat - mu_0 1)).

Minimum variance, maximum diversification and maximum Sharpe are one problem, max m' w / sqrt(w' Sigma w), with m = 1,
m = sigma and m = mu: they are the best portfolios of investors who believe that expected excess returns are all equal,
proportional to volatilities, or equal to the estimates. With binding constraints this problem and the mean-variance
one are quadratic programmes, solved here by finite active-set methods (exact up to round-off).

Risk decomposition (Euler): for a risk measure R(w) homogeneous of degree one, R(w) = sum_i w_i dR/dw_i. For
volatility the components are w_i (Sigma w)_i / sigma_p; for expected shortfall at level alpha they are
-E[w_i r_i | portfolio loss at least VaR], estimated from scenarios (historical or simulated). Components sum
exactly to the total.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def inverse_volatility(cov) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    return inv / inv.sum()


def risk_budget(cov, budgets=None, tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    """Long-only weights whose risk contributions are proportional to `budgets` (equal by default).

    Risk budgeting is scale-equivariant: if z solves the problem for the correlation matrix C, then y_i = z_i /
    sigma_i solves it for Sigma = D C D. Newton's method runs on C, where the unknowns are of order one; on a daily
    covariance they are of order 1/sigma_i (hundreds) and round-off stalls the iteration near 1e-10. Convergence:
    max_i |z_i (C z)_i - b_i| < tol max_i b_i.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    b = np.full(n, 1.0 / n) if budgets is None else np.asarray(budgets, dtype=float) / np.sum(budgets)
    if np.any(b <= 0):
        raise ValueError("risk budgets must be positive")
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    z = b / np.sqrt(b @ corr @ b)                     # inverse-volatility start (on the correlation scale)

    def objective(v):
        return 0.5 * v @ corr @ v - b @ np.log(v)

    for _ in range(max_iter):
        grad = corr @ z - b / z
        if np.max(np.abs(grad * z)) < tol * b.max():
            break
        step = np.linalg.solve(corr + np.diag(b / z**2), grad)
        decrement = grad @ step                       # squared Newton decrement: twice the predicted decrease
        t = 1.0
        while np.any(z - t * step <= 0):              # stay in the domain y > 0
            t *= 0.5
        # Damped phase: backtrack on the objective. Close to the optimum the predicted decrease falls below what
        # double precision resolves in the objective (about 1e-16 of its size), so pure Newton steps are taken; there
        # Newton converges quadratically (Boyd and Vandenberghe, 2004, section 9.5).
        if decrement > 1e-10:
            while objective(z - t * step) > objective(z) - 0.25 * t * decrement:
                t *= 0.5
                if t < 1e-12:  # pragma: no cover - a descent direction always admits a sufficient decrease
                    raise RuntimeError("risk budgeting: line search failed")
        z = z - t * step
    else:  # pragma: no cover - Newton on a strictly convex problem converges in a few iterations
        raise RuntimeError("risk budgeting did not converge")
    y = z / sd
    return y / y.sum()


def _bounds(n: int, long_only: bool, max_weight: float) -> tuple[float, float]:
    """Smallest and largest weight, after checking that a fully invested portfolio can satisfy the cap."""
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError("max_weight is below 1 / N: no fully invested portfolio satisfies it")
    return (0.0, min(max_weight, 1.0)) if long_only else (-max_weight, max_weight)


def _best_bounded(cov, c, lower: float, upper: float, w) -> tuple[np.ndarray, np.ndarray]:
    """The w that maximises c'w - w' Sigma w / 2 with sum(w) = 1 and lower <= w <= upper, from admissible weights w.

    Active-set method: some assets are held at a bound and the others move towards the best portfolio without bounds
    until one of them meets a bound and is held there. At the best portfolio for a set of held assets, the asset that
    gains most from leaving its bound is released. The weights are admissible at every step and the objective never
    falls, so the method ends after finitely many steps. Returns the weights and the mask of the assets not held.
    """
    w = np.array(w, dtype=float)
    free = (w > lower) & (w < upper)
    for _ in range(100 * w.size):
        utility = c - cov @ w                                    # marginal: equal for all free assets at the optimum
        if free.any():
            a, one = np.linalg.solve(cov[np.ix_(free, free)], np.column_stack([utility[free], np.ones(free.sum())])).T
            level = (a.sum() - (1.0 - w.sum())) / one.sum()
            move = a - level * one
            room = np.where(move > 0.0, upper - w[free], lower - w[free])
            steps = np.divide(room, move, out=np.full(move.size, np.inf), where=move != 0.0)
            first = int(np.argmin(steps))
            w[free] += min(steps[first], 1.0) * move
            if steps[first] < 1.0:
                i = np.flatnonzero(free)[first]
                w[i], free[i] = upper if move[first] > 0.0 else lower, False
                continue
            utility = c - cov @ w
        low, high = ~free & (w <= lower), ~free & (w > lower)
        best = np.argmax(np.where(low, utility, -np.inf))        # held at the lower bound, would gain most by rising
        worst = np.argmin(np.where(high, utility, np.inf))       # held at the upper bound, would gain most by falling
        rise = utility[best] if low.any() else -np.inf
        fall = utility[worst] if high.any() else np.inf
        tolerance = 1e-14 * w.size * np.max(np.abs(c) + np.abs(cov) @ np.abs(w))
        if not free.any():                                       # a sale must pay for a purchase
            if rise - fall <= tolerance:
                return w, free
            free[[best, worst]] = True
        elif max(rise - level, level - fall) <= tolerance:
            return w, free
        else:
            free[best if rise - level >= level - fall else worst] = True
    raise RuntimeError("the active-set method did not converge")  # pragma: no cover - finite in exact arithmetic


def _maximum_ratio(m, cov, long_only: bool, max_weight: float) -> np.ndarray:
    """Weights that sum to one and maximise m'w / sqrt(w' Sigma w), with 0 <= w <= max_weight (long only) or
    |w| <= max_weight; all zero if no such portfolio has m'w > 0.

    Without binding constraints w is proportional to Sigma^{-1} m. Long only, the ratio, which does not depend on the
    scale of w, is maximised over the directions z = D w >= 0 (D the volatilities) by non-negative least squares: with
    the correlation matrix C and s proportional to D^{-1} m, for z = a u with s'u > 0
        min_a  a^2 u'Cu + (a s'u - 1)^2  =  f(u) / (1 + f(u)),      f(u) = u'Cu / (s'u)^2,
    increases with f, so the z that minimises z'Cz + (s'z - 1)^2 has the direction of the largest ratio.

    With other bounds the solution is a point of the mean-variance frontier: w(x), which maximises
    x m'w - w' Sigma w / 2, has the largest ratio when x m'w = w' Sigma w. The left-hand side is smaller below that risk
    tolerance x and larger above it. While the same assets are at their bounds w(x) = a + b x and the condition is
    linear in x, so that Newton's method, kept within a bracket, reaches the solution in a few steps.
    """
    n = m.size
    lower, upper = _bounds(n, long_only, max_weight)
    closed = np.linalg.solve(cov, m)
    if closed.sum() > 0.0:
        w = closed / closed.sum()
        if w.min() >= lower and w.max() <= upper:
            return w
    elif np.isinf(lower):
        raise ValueError("1' Sigma^-1 m <= 0: the unconstrained tangency portfolio is not defined")
    order = np.argsort(-m, kind="stable")                        # largest m'w: the assets with the largest m at the cap
    w = np.empty(n)
    w[order] = lower + np.clip(1.0 - n * lower - (upper - lower) * np.arange(n), 0.0, upper - lower)
    if m @ w <= 0.0:
        return np.zeros(n)
    if long_only:
        sd = np.sqrt(np.diag(cov))
        s = m / sd / (m / sd).max()
        root = np.linalg.cholesky(cov / np.outer(sd, sd)).T
        z = optimize.nnls(np.vstack([root, s]), np.append(np.zeros(n), 1.0))[0] / sd
        if z.max() <= upper * z.sum():
            return z / z.sum()
    x, low, high = (w @ cov @ w) / (m @ w), 0.0, np.inf
    for _ in range(200):
        w, free = _best_bounded(cov, x * m, lower, upper, w)
        a, one = np.linalg.solve(cov[np.ix_(free, free)], np.column_stack([m[free], np.ones(free.sum())])).T
        slope = m[free] @ (a - one * (a.sum() / one.sum())) if free.any() else 0.0           # m'b = b' Sigma b
        variance, mean = w @ cov @ w - slope * x * x, m @ w - slope * x                      # of the portfolio a
        low, high = (x, high) if mean * x < variance else (low, x)
        new = variance / mean if mean > 0.0 else np.inf
        if abs(new - x) <= 1e-9 * x:
            return w
        x = new if low < new < high else 2.0 * x if np.isinf(high) else 0.5 * (low + high)
    raise RuntimeError("the search along the frontier did not converge")  # pragma: no cover


def minimum_variance(cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Fully invested minimum-variance weights."""
    cov = np.asarray(cov, dtype=float)
    return _maximum_ratio(np.ones(cov.shape[0]), cov, long_only, max_weight)


def maximum_diversification(cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Weights maximising the diversification ratio (w' sigma) / sqrt(w' Sigma w)."""
    cov = np.asarray(cov, dtype=float)
    return _maximum_ratio(np.sqrt(np.diag(cov)), cov, long_only, max_weight)


def maximum_sharpe(mu, cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Tangency weights maximising mu' w / sqrt(w' Sigma w), summing to one.

    If no admissible portfolio has a positive expected excess return the optimum is cash and the weights are all zero.
    Without constraints the tangency portfolio exists only when 1' Sigma^{-1} mu > 0 (otherwise Sigma^{-1} mu is the
    optimal *short* position and normalising it to sum to one flips its sign); a ValueError is raised then.
    """
    return _maximum_ratio(np.asarray(mu, dtype=float), np.asarray(cov, dtype=float), long_only, max_weight)


def mean_variance(mu, cov, risk_aversion: float, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Fully invested weights maximising mu' w - (gamma / 2) w' Sigma w."""
    mu, cov = np.asarray(mu, dtype=float), np.asarray(cov, dtype=float)
    n = mu.size
    lower, upper = _bounds(n, long_only, max_weight)
    inv_one = np.linalg.solve(cov, np.ones(n))
    inv_mu = np.linalg.solve(cov, mu)
    eta = (inv_mu.sum() - risk_aversion) / inv_one.sum()          # multiplier of the budget constraint
    closed = (inv_mu - eta * inv_one) / risk_aversion
    if closed.min() >= lower and closed.max() <= upper:
        return closed
    return _best_bounded(cov, mu / risk_aversion, lower, upper, np.full(n, 1.0 / n))[0]


def bayes_stein_means(x, cov=None) -> tuple[np.ndarray, float]:
    """Jorion (1986) shrinkage of sample means towards the minimum-variance portfolio's mean; returns (means, phi)."""
    x = np.asarray(x, dtype=float)
    t, n = x.shape
    mu_hat = x.mean(axis=0)
    cov = np.cov(x, rowvar=False) if cov is None else np.asarray(cov, dtype=float)
    w0 = np.linalg.solve(cov, np.ones(n))
    w0 /= w0.sum()
    mu0 = w0 @ mu_hat
    gap = mu_hat - mu0
    quad = gap @ np.linalg.solve(cov, gap)
    phi = (n + 2.0) / ((n + 2.0) + t * quad) if quad > 0 else 1.0
    return (1.0 - phi) * mu_hat + phi * mu0, float(phi)


# --------------------------------------------------------------------------- risk decomposition


def risk_contributions(weights, cov) -> np.ndarray:
    """Euler contributions to portfolio volatility, w_i (Sigma w)_i / sigma_p (they sum to sigma_p)."""
    w, cov = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    sigma = np.sqrt(w @ cov @ w)
    return w * (cov @ w) / sigma


def expected_shortfall_contributions(weights, scenarios, alpha: float = 0.975) -> tuple[np.ndarray, float]:
    """Euler contributions to expected shortfall from return scenarios (rows): components and total ES.

    ES_alpha = -mean of portfolio returns in the worst (1 - alpha) share of scenarios; component i is -mean of
    w_i r_i over the same scenarios, so the components sum to ES exactly (Tasche, 2000).
    """
    w, r = np.asarray(weights, dtype=float), np.asarray(scenarios, dtype=float)
    port = r @ w
    k = max(1, int(np.ceil((1.0 - alpha) * port.size)))
    tail = np.argsort(port)[:k]
    components = -(r[tail] * w).mean(axis=0)
    return components, float(-port[tail].mean())


def diversification_ratio(weights, cov) -> float:
    w, cov = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return float(w @ np.sqrt(np.diag(cov)) / np.sqrt(w @ cov @ w))

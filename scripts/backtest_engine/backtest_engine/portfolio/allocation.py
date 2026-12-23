"""Allocation rules: from estimates of risk and return to portfolio weights.

Every rule maps estimates (a covariance matrix Sigma and, for mean-variance, expected returns mu) to
weights w that sum to one, long only unless stated. They differ in how much they trust the
estimates:

- equal weight, w_i = 1/N: no estimates at all (DeMiguel, Garlappi and Uppal, 2009, show how hard it
  is to beat);
- inverse volatility, w_i proportional to 1/sigma_i: variances only;
- equal risk contribution (ERC, "risk parity"; Maillard, Roncalli and Teiletche, 2010): every asset
  contributes the same share of portfolio risk, w_i (Sigma w)_i / sigma_p = sigma_p / N, or in
  general a risk budget b_i. The weights solve the strictly convex problem (Spinu, 2013)
      min_y  1/2 y' Sigma y - sum_i b_i ln y_i,   y > 0,   w = y / sum(y),
  whose first-order condition (Sigma y)_i = b_i / y_i makes y_i (Sigma y)_i proportional to b_i; the
  solution is unique and found by damped Newton steps;
- minimum variance, min w' Sigma w: the covariance only;
- maximum diversification (Choueifaty and Coignard, 2008), max (w' sigma) / sqrt(w' Sigma w):
  minimum variance on the correlation matrix, rescaled by 1/sigma;
- mean-variance, max mu' w - (gamma/2) w' Sigma w: means and covariance. An investor who can lever
  or de-lever (futures, or a volatility target) holds the maximum-Sharpe (tangency) portfolio, max
  mu' w / sqrt(w' Sigma w), whatever the risk aversion. Sample means are so noisy (Chopra and
  Ziemba, 1993) that they are usually shrunk, here with the Bayes-Stein estimator of Jorion (1986):
  towards the mean mu_0 of the minimum-variance portfolio, with intensity
      phi = (N + 2) / ((N + 2) + T (mu_hat - mu_0 1)' Sigma^{-1} (mu_hat - mu_0 1)).

Minimum variance, maximum diversification and maximum Sharpe are one problem,
max m' w / sqrt(w' Sigma w), with m = 1, m = sigma and m = mu: they are the best portfolios of
investors who believe that expected excess returns are all equal, proportional to volatilities, or
equal to the estimates. With binding bounds it is solved in `optimizer`.

`RULES` has the eight rules compared in the notebook, as functions of a window of returns and of the
weights held, which none of them uses.
"""

from __future__ import annotations

import numpy as np

from .covariance import ledoit_wolf, sample_covariance
from .optimizer import best_utility, bounds, largest_ratio


def equal_weight(n: int) -> np.ndarray:
    """The same weight for each asset."""
    return np.full(n, 1.0 / n)


def inverse_volatility(cov) -> np.ndarray:
    """Weights proportional to the inverse of the volatilities."""
    inv = 1.0 / np.sqrt(np.diag(np.asarray(cov, dtype=float)))
    return inv / inv.sum()


def risk_budget(cov, budgets=None, tol: float = 1e-12, max_iter: int = 200) -> np.ndarray:
    """Long-only weights whose risk contributions are proportional to `budgets`, by default equal.

    If z solves the problem for the correlation matrix C, then y_i = z_i / sigma_i solves it for
    Sigma = D C D. Newton's method runs on C, where the unknowns are of order one: on a daily
    covariance they are of order 1/sigma_i (hundreds) and round-off stalls the iteration near 1e-10.
    Convergence: max_i |z_i (C z)_i - b_i| < tol max_i b_i.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    b = np.ones(n) if budgets is None else np.asarray(budgets, dtype=float)
    b = b / b.sum()
    if np.any(b <= 0):
        raise ValueError("risk budgets must be positive")
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    z = b / np.sqrt(b @ corr @ b)  # inverse volatility, on the scale of the correlations

    def objective(v):
        return 0.5 * v @ corr @ v - b @ np.log(v)

    for _ in range(max_iter):
        grad = corr @ z - b / z
        if np.max(np.abs(grad * z)) < tol * b.max():
            break
        step = np.linalg.solve(corr + np.diag(b / z**2), grad)
        decrement = grad @ step  # squared Newton decrement: twice the predicted decrease
        t = 1.0
        while np.any(z - t * step <= 0):  # stay in the domain z > 0
            t *= 0.5
        # Damped phase: backtrack on the objective. Close to the optimum the predicted decrease
        # falls below what double precision resolves in the objective (about 1e-16 of its size), so
        # pure Newton steps are taken; there Newton converges quadratically (Boyd and Vandenberghe,
        # 2004, section 9.5).
        if decrement > 1e-10:
            while objective(z - t * step) > objective(z) - 0.25 * t * decrement:
                t *= 0.5
                if t < 1e-12:  # pragma: no cover - a descent direction admits a decrease
                    raise RuntimeError("risk budgeting: line search failed")
        z = z - t * step
    else:  # pragma: no cover - the problem is strictly convex
        raise RuntimeError("risk budgeting did not converge")
    y = z / sd
    return y / y.sum()


def minimum_variance(cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Fully invested minimum-variance weights."""
    cov = np.asarray(cov, dtype=float)
    return largest_ratio(np.ones(cov.shape[0]), cov, long_only, max_weight)


def maximum_diversification(cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Weights maximising the diversification ratio (w' sigma) / sqrt(w' Sigma w)."""
    cov = np.asarray(cov, dtype=float)
    return largest_ratio(np.sqrt(np.diag(cov)), cov, long_only, max_weight)


def maximum_sharpe(mu, cov, long_only: bool = True, max_weight: float = 1.0) -> np.ndarray:
    """Tangency weights maximising mu' w / sqrt(w' Sigma w), summing to one.

    If no admissible portfolio has a positive expected excess return the optimum is cash and the
    weights are all zero. Without constraints the tangency portfolio exists only when 1' Sigma^{-1}
    mu > 0: otherwise Sigma^{-1} mu is the optimal *short* position, normalising it to sum to one
    flips its sign, and a ValueError is raised.
    """
    mu, cov = np.asarray(mu, dtype=float), np.asarray(cov, dtype=float)
    return largest_ratio(mu, cov, long_only, max_weight)


def mean_variance(
    mu, cov, risk_aversion: float, long_only: bool = True, max_weight: float = 1.0
) -> np.ndarray:
    """Fully invested weights maximising mu' w - (gamma / 2) w' Sigma w."""
    mu, cov = np.asarray(mu, dtype=float), np.asarray(cov, dtype=float)
    n = mu.size
    lower, upper = bounds(n, long_only, max_weight)
    inv_one = np.linalg.solve(cov, np.ones(n))
    inv_mu = np.linalg.solve(cov, mu)
    eta = (inv_mu.sum() - risk_aversion) / inv_one.sum()  # multiplier of the budget
    closed = (inv_mu - eta * inv_one) / risk_aversion
    if closed.min() >= lower and closed.max() <= upper:
        return closed
    return best_utility(cov, mu / risk_aversion, lower, upper, equal_weight(n))[0]


def bayes_stein_means(x, cov=None) -> tuple[np.ndarray, float]:
    """Sample means shrunk towards that of the minimum-variance portfolio, and the intensity phi."""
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


# --------------------------------------------------------------------------- rules compared


def _shrunk(window) -> np.ndarray:
    return ledoit_wolf(window)[0]


def _bayes_stein(window, held) -> np.ndarray:
    """Maximum Sharpe ratio with shrunk means and covariance."""
    cov = _shrunk(window)
    return maximum_sharpe(bayes_stein_means(window, cov)[0], cov)


RULES = {
    "1/N": lambda window, held: equal_weight(window.shape[1]),
    "Inverse vol": lambda window, held: inverse_volatility(sample_covariance(window)),
    "ERC (LW)": lambda window, held: risk_budget(_shrunk(window)),
    "Min-var (sample)": lambda window, held: minimum_variance(sample_covariance(window)),
    "Min-var (LW)": lambda window, held: minimum_variance(_shrunk(window)),
    "Max div (LW)": lambda window, held: maximum_diversification(_shrunk(window)),
    "Max Sharpe (sample)": lambda window, held: maximum_sharpe(
        window.mean(axis=0), sample_covariance(window)
    ),
    "Max Sharpe (Bayes-Stein, LW)": _bayes_stein,
}

"""Covariance matrices for portfolio construction: sample, exponential weights and shrinkage.

Why not the sample covariance? With N assets and T observations the sample covariance S has N(N+1)/2
free parameters estimated from T N numbers. When N/T is not small, the largest eigenvalues of S are
biased upwards and the smallest downwards; an optimiser that inverts S then loads on the directions
whose risk is most underestimated (Michaud's "error maximisation"). Shrinkage pulls S towards a
structured target F,
    Sigma_hat = delta F + (1 - delta) S,
with the intensity delta that minimises the expected Frobenius loss E||Sigma_hat - Sigma||^2 (Ledoit
and Wolf, 2003, 2004a, 2004b).

Targets and intensities, with x_t the demeaned observations and S = sum_t x_t x_t' / T:

- Scaled identity (Ledoit and Wolf, 2004a): F = m I, m = tr(S) / N, delta = b^2 / d^2 and
      d^2 = ||S - m I||^2 / N,   b^2 = min(d^2, sum_t ||x_t x_t' - S||^2 / (N T^2)),
  with ||A||^2 = sum_ij A_ij^2. This is the estimator of scikit-learn's `LedoitWolf`.
- Constant correlation (Ledoit and Wolf, 2004b, "Honey, I shrunk the sample covariance matrix"): F
  keeps the sample variances and replaces every correlation by the average r_bar,
  f_ij = r_bar sqrt(s_ii s_jj). With
      pi = sum_ij (1/T) sum_t (x_it x_jt - s_ij)^2,
      rho = sum_i pi_ii + sum_{i != j} (r_bar / 2) [ sqrt(s_jj / s_ii) theta_ii,ij
                                                     + sqrt(s_ii / s_jj) theta_jj,ij ],
      theta_kk,ij = (1/T) sum_t (x_kt^2 - s_kk)(x_it x_jt - s_ij),
      gamma = ||F - S||^2,
  the optimal intensity is delta = max(0, min(1, (pi - rho) / (gamma T))).

EWMA (RiskMetrics): Sigma_t = sum_s w_s x_s x_s' with weights proportional to lambda^(t-s),
lambda = 2^(-1/halflife), normalised to one; it adapts faster to volatility regimes and uses fewer
effective observations.
"""

from __future__ import annotations

import numpy as np


def _demeaned(x) -> np.ndarray:
    """Returns minus their means, after checking them."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("need a (T x N) array with T >= 2")
    if not np.isfinite(x).all():
        raise ValueError("returns must be finite")
    return x - x.mean(axis=0)


def sample_covariance(x, ddof: int = 1) -> np.ndarray:
    """Sample covariance matrix, with divisor T - ddof."""
    xc = _demeaned(x)
    return xc.T @ xc / (xc.shape[0] - ddof)


def ewma_covariance(x, halflife: float) -> np.ndarray:
    """Exponentially weighted covariance at the last observation, around the weighted means."""
    x = np.asarray(x, dtype=float)
    lam = 0.5 ** (1.0 / halflife)
    w = lam ** np.arange(x.shape[0] - 1, -1, -1)
    w /= w.sum()
    xc = x - w @ x
    return (xc * w[:, None]).T @ xc


def ledoit_wolf(x, target: str = "constant_correlation") -> tuple[np.ndarray, float]:
    """Shrinkage covariance (divisor T) and the shrinkage intensity delta in [0, 1]."""
    if target not in ("identity", "constant_correlation"):
        raise ValueError("target must be 'identity' or 'constant_correlation'")
    xc = _demeaned(x)
    s = xc.T @ xc / len(xc)
    f, delta = (_to_identity if target == "identity" else _to_constant_correlation)(xc, s)
    return delta * f + (1.0 - delta) * s, float(delta)


def _to_identity(xc: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float]:
    """The target m I and its intensity."""
    t, n = xc.shape
    f = np.trace(s) / n * np.eye(n)
    d2 = np.sum((s - f) ** 2) / n
    if d2 <= 0.0:
        return f, 0.0
    x2 = xc**2
    b2 = np.sum(x2.T @ x2 / t - s**2) / (n * t)
    return f, min(b2, d2) / d2


def _to_constant_correlation(xc: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, float]:
    """The target with the average correlation, and its intensity."""
    t, n = xc.shape
    var = np.diag(s)
    sd = np.sqrt(var)
    r_bar = ((s / np.outer(sd, sd)).sum() - n) / (n * (n - 1))
    f = r_bar * np.outer(sd, sd)
    np.fill_diagonal(f, var)
    gamma = np.sum((f - s) ** 2)
    if gamma <= 0.0:
        return f, 0.0
    y2 = xc**2
    pi = (y2.T @ y2) / t - s**2  # pi[i, j] = (1/T) sum_t (x_it x_jt - s_ij)^2
    theta = (y2 * xc).T @ xc / t - var[:, None] * s  # theta[k, j] = theta_kk,kj
    ratio = np.outer(1.0 / sd, sd)  # ratio[i, j] = sqrt(s_jj / s_ii)
    rho = r_bar / 2.0 * (ratio * theta + ratio.T * theta.T)
    np.fill_diagonal(rho, 0.0)
    return f, max(0.0, min(1.0, (pi.sum() - (np.trace(pi) + rho.sum())) / gamma / t))


def to_correlation(cov) -> np.ndarray:
    """Correlation matrix of a covariance matrix."""
    sd = np.sqrt(np.diag(cov))
    return np.asarray(cov) / np.outer(sd, sd)

"""Statistics of returns that are not independent over time.

Autocovariances, long-run variances with Bartlett weights (Newey and West, 1987, 1994), and the
block length and variance of the stationary bootstrap (Politis and Romano, 1994).
"""

from __future__ import annotations

import math

import numpy as np


def autocovariances(x: np.ndarray) -> np.ndarray:
    """Sample autocovariances gamma_0, ..., gamma_{T-1} of each column, with divisor T, by FFT."""
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    x = x[:, None] if squeeze else x
    n = x.shape[0]
    e = x - x.mean(axis=0)
    nfft = 1 << int(math.ceil(math.log2(2 * n)))
    f = np.fft.rfft(e, n=nfft, axis=0)
    acov = np.fft.irfft(f * np.conj(f), n=nfft, axis=0)[:n] / n
    return acov[:, 0] if squeeze else acov


# --------------------------------------------------------------------------- Newey-West


def newey_west_variance(x, lags: int | None = None) -> float:
    """Long-run variance, by default with the floor(4 (T/100)^(2/9)) lags of Newey-West (1994)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    lags = int(4 * (n / 100.0) ** (2.0 / 9.0)) if lags is None else int(lags)
    acov = autocovariances(x)
    weights = 1.0 - np.arange(1, lags + 1) / (lags + 1.0)
    return float(acov[0] + 2.0 * np.sum(weights * acov[1 : lags + 1]))


def bartlett_sum(scores: np.ndarray, lags: int) -> np.ndarray:
    """Sum of the cross products of the rows up to `lags` periods apart, with Bartlett weights."""
    total = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        total = total + (1.0 - lag / (lags + 1.0)) * (cross + cross.T)
    return total


def newey_west_regression(y, X=None, lags=6) -> dict:
    """Least squares with a constant and Newey-West errors; without X, the mean of y."""
    y = np.asarray(y, dtype=float)
    n = y.size
    Z = np.ones((n, 1)) if X is None else np.column_stack([np.ones(n), np.asarray(X, dtype=float)])
    beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    residuals = y - Z @ beta
    bread = np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(bread @ bartlett_sum(Z * residuals[:, None], lags) @ bread))
    r2 = 0.0 if X is None else 1.0 - residuals.var() / y.var()
    return {"coef": beta, "se": se, "t": beta / se, "r2": float(r2), "n": n}


# --------------------------------------------------------------------------- stationary bootstrap


def _flat_top(s: np.ndarray) -> np.ndarray:
    """Lag window equal to 1 up to 1/2, then falling to 0 at 1."""
    a = np.abs(s)
    return np.where(a <= 0.5, 1.0, np.where(a <= 1.0, 2.0 * (1.0 - a), 0.0))


def optimal_block_length(x) -> float:
    """Mean block length chosen by the rule of Politis and White (2004).

    With the correction of Patton, Politis and White (2009) it is b = (2 G^2 / D)^{1/3} T^{1/3},
    where G = sum_k lambda(k/M) |k| gamma_k, D = 2 (sum_k lambda(k/M) gamma_k)^2 and lambda is the
    flat-top lag window. The bandwidth is M = 2 m_hat, where m_hat is the smallest lag after which
    K_T = max(5, sqrt(log10 T)) autocorrelations are all insignificant (|rho| < 2 sqrt(log10 T /
    T)). The length is between 1 and min(3 sqrt(T), T / 3).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 10:
        raise ValueError("need at least 10 observations")
    e = x - x.mean()
    kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    m_max = int(math.ceil(math.sqrt(n))) + kn
    gamma = np.array([e[k:] @ e[: n - k] / n for k in range(m_max + kn + 1)])
    if gamma[0] <= 0.0:
        return 1.0
    rho = gamma / gamma[0]
    threshold = 2.0 * math.sqrt(math.log10(n) / n)
    small = np.abs(rho) < threshold
    m_hat = next((m for m in range(m_max + 1) if small[m + 1 : m + kn + 1].all()), m_max)
    M = min(2 * max(m_hat, 1), m_max)
    k = np.arange(1, M + 1)
    lam = _flat_top(k / M)
    G = 2.0 * np.sum(lam * k * gamma[k])
    g0 = gamma[0] + 2.0 * np.sum(lam * gamma[k])
    if g0 <= 0.0 or G == 0.0:
        return 1.0
    b = (2.0 * G**2 / (2.0 * g0**2)) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(min(max(b, 1.0), math.ceil(min(3.0 * math.sqrt(n), n / 3.0))))


def stationary_bootstrap_variance(x, mean_block: float) -> np.ndarray:
    """Variance of sqrt(T) times the bootstrap mean of each column (Politis and Romano, 1994)."""
    acov = autocovariances(np.asarray(x, dtype=float))
    n = acov.shape[0]
    q = 1.0 / mean_block
    i = np.arange(1, n)
    kappa = (1.0 - i / n) * (1.0 - q) ** i + (i / n) * (1.0 - q) ** (n - i)
    kappa = kappa if acov.ndim == 1 else kappa[:, None]
    return acov[0] + 2.0 * np.sum(kappa * acov[1:], axis=0)

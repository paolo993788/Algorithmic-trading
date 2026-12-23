"""What the search among many configurations does to the best Sharpe ratio.

- Probabilistic Sharpe ratio (Bailey and Lopez de Prado, 2012): probability that the true Sharpe
  ratio exceeds a benchmark, given sample length, skewness and kurtosis.
- Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014): the same probability with the benchmark
  set to the expected maximum Sharpe ratio of N independent trials without skill.
- Effective number of trials: independent trials equivalent to N correlated ones.
- Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu, 2017): how often the
  best configuration of one half of the sample is in the worse half of the ranking in the other.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .. import require_cpp

EULER_GAMMA = 0.5772156649015329


# --------------------------------------------------------------------------- Sharpe after a search


def probabilistic_sharpe_ratio(returns, benchmark=0.0) -> float:
    """Probability that the true Sharpe ratio exceeds a benchmark, both per period."""
    r = np.asarray(returns, dtype=float)
    n = r.size
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r)
    kurtosis = stats.kurtosis(r, fisher=False)
    scale = math.sqrt(max(1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - benchmark) * math.sqrt(n - 1) / scale))


def expected_max_normal(n: float) -> float:
    """Approximate mean of the largest of n independent N(0, 1) draws.

    (1 - gamma) z(1 - 1/n) + gamma z(1 - 1/(n e)), with Euler's gamma, the formula behind the
    deflated Sharpe ratio; it is interpolated linearly down to 0 between n = 2 and n = 1.
    """
    if n < 2.0:
        return max(n - 1.0, 0.0) * expected_max_normal(2.0)
    z1, z2 = stats.norm.ppf(1.0 - 1.0 / n), stats.norm.ppf(1.0 - 1.0 / (n * math.e))
    return float((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def expected_max_sharpe(sharpe_variance: float, n_trials: float) -> float:
    """Expected best of `n_trials` independent Sharpe ratios of mean zero, per period."""
    return math.sqrt(sharpe_variance) * expected_max_normal(n_trials)


def deflated_sharpe_ratio(returns, trial_sharpes, n_trials: float | None = None) -> dict:
    """Deflated Sharpe ratio of the best strategy, given the ratios per period of all the trials.

    The benchmark is the expected maximum of `n_trials` independent trials with the dispersion of
    the observed ratios. By default every trial counts. Correlated trials, such as neighbouring
    configurations of a grid, are fewer independent draws, and `n_trials` can be an effective
    number: report both, since the effective number is an estimate.
    """
    trial_sharpes = np.asarray(trial_sharpes, dtype=float)
    n = trial_sharpes.size if n_trials is None else float(n_trials)
    benchmark = expected_max_sharpe(trial_sharpes.var(ddof=1), n)
    return {
        "dsr": probabilistic_sharpe_ratio(returns, benchmark),
        "benchmark_sharpe": benchmark,
        "n_trials": n,
    }


# --------------------------------------------------------------------------- effective trials


def trials_for_expected_max(m: float) -> float:
    """Number of independent N(0, 1) trials whose largest draw has mean m."""
    if m <= 0.0:
        return 1.0

    def gap(log_n):
        return expected_max_normal(math.exp(log_n)) - m

    return float(math.exp(optimize.brentq(gap, 0.0, 60.0)))


def correlation_factor(returns) -> np.ndarray:
    """A matrix F such that F F' is the correlation matrix of the columns."""
    values, vectors = np.linalg.eigh(np.corrcoef(np.asarray(returns, dtype=float), rowvar=False))
    return vectors * np.sqrt(np.clip(values, 0.0, None))


def effective_number_of_trials(
    returns, method: str = "max", n_sims: int = 20_000, seed: int = 0
) -> float:
    """Number of independent trials equivalent to K correlated ones.

    - "max": the independent N(0, 1) trials whose expected maximum equals that of K normals with the
      sample correlation matrix of the trials, simulated with `n_sims` draws. This is what the
      deflated Sharpe ratio needs, since its benchmark is an expected maximum. It equals K for
      uncorrelated trials, 1 for identical ones and m for m independent groups of identical trials,
      up to the accuracy of the formula of the expected maximum for small numbers.
    - "participation": (sum lambda)^2 / sum lambda^2 of the eigenvalues of the correlation matrix, a
      measure of the dimension of the variance. It is much smaller when one factor dominates (a
      trend grid is mostly one bet) and understates the room for selection among the other
      dimensions: it is shown for comparison only.

    Both are estimates: report them next to the raw count, never instead of it.
    """
    x = np.asarray(returns, dtype=float)
    x = x[:, x.std(axis=0) > 0.0]
    k = x.shape[1]
    if k < 2:
        return float(k)
    factor = correlation_factor(x)
    if method == "participation":
        eigenvalues = np.sum(factor**2, axis=0)
        return float(eigenvalues.sum() ** 2 / np.sum(eigenvalues**2))
    if method != "max":
        raise ValueError("method must be 'max' or 'participation'")
    draws = np.random.default_rng(seed).standard_normal((n_sims, k)) @ factor.T
    return trials_for_expected_max(float(draws.max(axis=1).mean()))


# --------------------------------------------------------------------------- overfitting


def probability_of_backtest_overfitting(returns: pd.DataFrame, blocks=16, n_threads=0) -> dict:
    """Combinatorially symmetric cross-validation of the choice of the best column.

    The sample is cut into `blocks`: every half of them chooses the configuration with the highest
    Sharpe ratio and the other half ranks it. `pbo` is the share of the splits in which it falls in
    the worse half; `logit`, `is_sharpe` and `oos_sharpe` describe every split.
    """
    return require_cpp().cscv(returns.to_numpy(dtype=float), blocks, n_threads)

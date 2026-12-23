"""Tests of the best of many strategies: Reality Check, SPA test and Romano-Wolf stepdown.

Setting
-------
K strategies, for example every configuration of a parameter grid, are evaluated on the same T
periods. d_{t,k} = r_{t,k} - b_t is the performance of strategy k relative to a benchmark b (zero by
default) and dbar_k its mean. "Is the best strategy genuinely better than the benchmark, given that
K were tried?" is the composite null hypothesis
    H0: max_k E[d_k] <= 0.
A t-test on the best dbar_k ignores the search: under H0 the largest of K noisy estimates is biased
upwards and the naive test rejects far more often than its nominal size (`naive` below; see the
tests).

Bootstrap
---------
The rows of d are resampled with the stationary bootstrap (Politis and Romano, 1994) jointly across
strategies, so their correlation is kept; dbar*_{b,k} are the resampled means (C++ engine, B
replicates). The mean block length is chosen by the rule of Politis and White (2004).

White's Reality Check (2000)
    V = max_k sqrt(T) dbar_k,   V*_b = max_k sqrt(T) (dbar*_{b,k} - dbar_k),   p = #{V*_b >= V} / B.
Centring every strategy at zero is the least favourable configuration of H0: strategies that are
clearly worse than the benchmark still enter max_k in the bootstrap, so the test loses power as poor
strategies are added.

Hansen's test of superior predictive ability (2005) studentises and recentres:
    T_SPA = max(0, max_k sqrt(T) dbar_k / omega_k),
    T*_b  = max(0, max_k sqrt(T) (dbar*_{b,k} - g(dbar_k)) / omega_k),   p = #{T*_b >= T_SPA} / B,
where omega_k^2 is the variance of sqrt(T) dbar_k and g sets the mean of each strategy under H0:
    g_u(x) = x           every strategy at the boundary (upper p-value, studentised Reality Check);
    g_l(x) = max(x, 0)   every strategy as bad as estimated (lower p-value);
    g_c(x) = x if x > -(omega_k / sqrt(T)) sqrt(2 log log T), else 0   consistent p-value: only the
                         strategies significantly worse than the benchmark keep their negative mean.
With q = 1 / mean block length and gamma_i the sample autocovariances,
    omega_k^2 = gamma_0 + 2 sum_{i=1}^{T-1} kappa(T, i) gamma_i,
    kappa(T, i) = (1 - i/T) (1 - q)^i + (i/T) (1 - q)^{T-i}
is the expected variance of the stationary bootstrap mean (Politis and Romano, 1994; Hansen, 2005),
computed exactly, without simulation noise, by FFT.

Romano-Wolf stepdown (2005): which strategies beat the benchmark when the family-wise error rate,
the probability of at least one false discovery, is controlled at alpha. With t_k = sqrt(T) dbar_k /
omega_k sorted in decreasing order t_(1) >= ... >= t_(K) and t*_{b,k} = sqrt(T) (dbar*_{b,k} -
dbar_k) / omega_k, the adjusted p-value of the j-th hypothesis is the running maximum over i <= j of
#{max_{l >= i} t*_{b,(l)} >= t_(i)} / B (Romano and Wolf, 2016). Using the joint distribution makes
the procedure less conservative than Bonferroni-Holm when strategies are correlated, as the
configurations of a grid are.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .. import require_cpp
from .dependence import optimal_block_length, stationary_bootstrap_variance
from .metrics import sharpe_by_period
from .overfitting import (
    correlation_factor,
    deflated_sharpe_ratio,
    probability_of_backtest_overfitting,
    trials_for_expected_max,
)


class SnoopingTest:
    """Reality Check, SPA test and Romano-Wolf stepdown on one set of joint bootstrap draws.

    `returns` has one column of returns or profits for each strategy, and `benchmark` is subtracted
    from every column. By default `mean_block` is the median length of Politis and White over the
    strategies. Replicate b uses the C++ random stream (seed, b): results do not depend on
    `n_threads`.
    """

    def __init__(
        self,
        returns,
        benchmark=None,
        mean_block: float | None = None,
        n_boot: int = 5000,
        seed: int = 0,
        n_threads: int = 0,
    ):
        frame = pd.DataFrame(returns)
        d = frame.to_numpy(dtype=float)
        if benchmark is not None:
            d = d - np.asarray(benchmark, dtype=float).reshape(-1, 1)
        if d.ndim != 2 or d.shape[0] < 20:
            raise ValueError("need a (T x K) matrix with at least 20 periods")
        if not np.isfinite(d).all():
            raise ValueError("returns must be finite (drop or fill missing periods first)")
        keep = d.std(axis=0) > 0.0
        if not keep.any():
            raise ValueError("every strategy is constant")
        self.names = list(frame.columns[keep])
        self.dropped = list(frame.columns[~keep])  # constant, because they never traded
        d = np.ascontiguousarray(d[:, keep])
        self.n_obs, self.n_strategies = d.shape
        if mean_block is None:
            mean_block = np.median([optimal_block_length(column) for column in d.T])
        self.mean_block, self.n_boot, self.seed = float(mean_block), int(n_boot), int(seed)
        self.dbar = d.mean(axis=0)
        self.omega = np.sqrt(stationary_bootstrap_variance(d, self.mean_block))
        self.t = math.sqrt(self.n_obs) * self.dbar / self.omega
        self.draws = require_cpp().stationary_bootstrap_means(
            d, self.mean_block, self.n_boot, self.seed, n_threads
        )

    def _centred(self) -> np.ndarray:
        """Draws of sqrt(T) times the means (B x K), with mean zero for every strategy."""
        return math.sqrt(self.n_obs) * (self.draws - self.dbar)

    def naive(self) -> dict:
        """One-sided p-value of the best t-statistic as if it had been the only strategy tried."""
        best = int(np.argmax(self.t))
        t = float(self.t[best])
        return {"best": self.names[best], "t": t, "p": float(stats.norm.sf(t))}

    def reality_check(self) -> dict:
        """White's statistic and p-value."""
        V = math.sqrt(self.n_obs) * self.dbar.max()
        V_star = self._centred().max(axis=1)
        return {"statistic": float(V), "p": float(np.mean(V_star >= V))}

    def null_max_t(self, recentring: str = "consistent") -> np.ndarray:
        """Bootstrap draws T*_b of the SPA statistic under the null.

        `recentring` is "upper", "consistent" or "lower" (g_u, g_c and g_l above). The upper one
        gives the null of the first step of the Romano-Wolf procedure as well.
        """
        root_t = math.sqrt(self.n_obs)
        if recentring == "upper":
            g = self.dbar
        elif recentring == "consistent":
            threshold = -(self.omega / root_t) * math.sqrt(2.0 * math.log(math.log(self.n_obs)))
            g = np.where(self.dbar > threshold, self.dbar, 0.0)
        elif recentring == "lower":
            g = np.maximum(self.dbar, 0.0)
        else:
            raise ValueError("recentring must be 'upper', 'consistent' or 'lower'")
        return np.maximum(0.0, (root_t * (self.draws - g) / self.omega).max(axis=1))

    def spa(self) -> dict:
        """Hansen's statistic and its three p-values."""
        T_spa = max(0.0, float(self.t.max()))
        out = {"statistic": T_spa}
        for name in ("upper", "consistent", "lower"):
            out[f"p_{name}"] = float(np.mean(self.null_max_t(name) >= T_spa))
        return out

    def romano_wolf(self, alpha: float = 0.05) -> pd.DataFrame:
        """Strategies from the best, with their p-values and the rejections at the level `alpha`."""
        order = np.argsort(-self.t)
        t_sorted = self.t[order]
        t_star = (self._centred() / self.omega)[:, order]
        tail_max = np.maximum.accumulate(t_star[:, ::-1], axis=1)[:, ::-1]  # over l >= i, by draw
        adjusted = np.maximum.accumulate((tail_max >= t_sorted).mean(axis=0))
        columns = {
            "mean": self.dbar[order],
            "t": t_sorted,
            "p_adjusted": adjusted,
            "p_single": stats.norm.sf(t_sorted),
            "reject": adjusted <= alpha,
        }
        names = pd.Index([self.names[i] for i in order], name="strategy")
        return pd.DataFrame(columns, index=names)

    def effective_trials(self) -> float:
        """Independent N(0, 1) trials whose expected maximum is the mean over the draws of max_k t*.

        Unlike `overfitting.effective_number_of_trials` it keeps autocorrelation and fat tails.
        """
        return trials_for_expected_max(float((self._centred() / self.omega).max(axis=1).mean()))

    def summary(self, alpha: float = 0.05) -> dict:
        """The best strategy, the p-values of all the tests and the number of rejections."""
        naive, spa, table = self.naive(), self.spa(), self.romano_wolf(alpha)
        bonferroni = table["p_single"] <= alpha / self.n_strategies
        return {
            "strategies": self.n_strategies,
            "periods": self.n_obs,
            "mean block": self.mean_block,
            "best": naive["best"],
            "best t": naive["t"],
            "naive p": naive["p"],
            "Reality Check p": self.reality_check()["p"],
            "SPA p (consistent)": spa["p_consistent"],
            "SPA p (lower)": spa["p_lower"],
            "SPA p (upper)": spa["p_upper"],
            f"Romano-Wolf rejections ({alpha:.0%})": int(table["reject"].sum()),
            f"Bonferroni rejections ({alpha:.0%})": int(bonferroni.sum()),
        }


def size_without_skill(
    returns: pd.DataFrame, n_simulations: int, seed: int, alpha=0.05, n_obs=1000, n_boot=299
) -> pd.Series:
    """How often each test finds skill in normal returns of mean zero with the same correlations."""
    factor = correlation_factor(returns)
    found = []
    for s in range(n_simulations):
        draws = np.random.default_rng(seed + s).standard_normal((n_obs, len(factor)))
        test = SnoopingTest(draws @ factor.T, mean_block=1.0, n_boot=n_boot, seed=s)
        found.append({
            "naive": test.naive()["p"] < alpha,
            "Reality Check": test.reality_check()["p"] < alpha,
            "SPA (consistent)": test.spa()["p_consistent"] < alpha,
            "Romano-Wolf (any rejection)": test.romano_wolf(alpha)["reject"].any(),
        })
    return pd.DataFrame(found).mean()


def search_report(returns: pd.DataFrame, end_of_sample, seed: int) -> pd.Series:
    """The best configuration up to `end_of_sample`, and what is left of it after the search."""
    sharpe = sharpe_by_period(returns, end_of_sample)
    before, after = sharpe["Sharpe in sample"], sharpe["Sharpe out of sample"]
    best, inside = before.idxmax(), returns.index <= end_of_sample
    early, positive = returns[inside], sharpe["Sharpe full"] > 0
    deflated = deflated_sharpe_ratio(early[best], early.mean() / early.std())
    test, late = (SnoopingTest(part, seed=seed) for part in (returns, returns[~inside]))
    report = {
        "in-sample winner": best,
        "Sharpe in sample": before[best],
        "Sharpe out of sample": after[best],
        "median out-of-sample Sharpe of the grid": after.median(),
        "share of configurations with positive full-sample Sharpe": positive.mean(),
        "PBO (CSCV, 16 blocks)": probability_of_backtest_overfitting(returns)["pbo"],
        "deflated Sharpe ratio of the winner": deflated["dsr"],
        "effective number of trials (bootstrap)": test.effective_trials(),
        "SPA p (consistent), full sample": test.spa()["p_consistent"],
        "SPA p (consistent), out of sample": late.spa()["p_consistent"],
        "Romano-Wolf rejections at 5%, full sample": int(test.romano_wolf()["reject"].sum()),
    }
    return pd.Series(report, name="value")

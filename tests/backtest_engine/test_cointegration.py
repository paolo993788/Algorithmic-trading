"""ADF and Engle-Granger tests; cross-checked against statsmodels when it is installed."""

import numpy as np
import pytest

from backtest_engine import cointegration as ci
from backtest_engine import synthetic


def test_random_walk_is_not_rejected_and_ar1_is():
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.standard_normal(2000))
    ar = np.zeros(2000)
    for t in range(1, 2000):
        ar[t] = 0.9 * ar[t - 1] + rng.standard_normal()
    assert ci.adf_test(walk)["statistic"] > ci.adf_test(walk)["critical_values"]["5%"]
    assert ci.adf_test(ar)["statistic"] < ci.adf_test(ar)["critical_values"]["1%"]


def test_half_life_of_ar1():
    rng = np.random.default_rng(1)
    phi = 0.5 ** (1 / 10)
    s = np.zeros(50000)
    for t in range(1, s.size):
        s[t] = phi * s[t - 1] + rng.standard_normal()
    assert ci.half_life(s) == pytest.approx(10.0, rel=0.05)


def test_engle_granger_detects_cointegration():
    pair = synthetic.cointegrated_pair(n=3000, beta=0.95, seed=2)
    out = ci.engle_granger(pair["y"], pair["x"])
    assert out["reject_5%"]
    assert out["beta"] == pytest.approx(0.95, abs=0.02)


@pytest.mark.filterwarnings("ignore::FutureWarning")
def test_matches_statsmodels():
    stattools = pytest.importorskip("statsmodels.tsa.stattools")
    adfvalues = pytest.importorskip("statsmodels.tsa.adfvalues")
    rng = np.random.default_rng(3)
    series = np.cumsum(rng.standard_normal(800)) + 0.3 * rng.standard_normal(800)
    ours = ci.adf_test(series)
    theirs = stattools.adfuller(series, autolag="AIC", regression="c")
    assert ours["statistic"] == pytest.approx(theirs[0], rel=1e-10)
    assert ours["lags"] == theirs[2]
    pair = synthetic.cointegrated_pair(n=1200, seed=4)
    eg = ci.engle_granger(pair["y"], pair["x"])
    coint = stattools.coint(pair["y"], pair["x"], trend="c", autolag="aic")
    assert eg["statistic"] == pytest.approx(coint[0], rel=1e-10)
    np.testing.assert_allclose(list(ci.mackinnon_critical_values(500, 2).values()),
                               adfvalues.mackinnoncrit(N=2, regression="c", nobs=500), rtol=1e-12)


def adf_by_separate_regressions(y, max_lag, regression):
    """Lag with the smallest AIC on the common sample, statistic and number of observations, one regression per lag."""
    dy = np.diff(y)

    def fit(lags, first):
        X = np.column_stack([y[first:-1]] + [dy[first - i:dy.size - i] for i in range(1, lags + 1)]
                            + ([np.ones(dy.size - first)] if regression == "c" else []))
        beta, *_ = np.linalg.lstsq(X, dy[first:], rcond=None)
        resid = dy[first:] - X @ beta
        return X, beta, resid @ resid

    aic = []
    for p in range(max_lag + 1):
        X, _, ssr = fit(p, max_lag)
        aic.append(len(X) * np.log(ssr / len(X)) + 2.0 * X.shape[1])
    best = int(np.argmin(aic))
    X, beta, ssr = fit(best, best)
    return best, beta[0] / np.sqrt(ssr / (len(X) - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0]), len(X)


@pytest.mark.parametrize("regression", ["c", "n"])
@pytest.mark.parametrize("n, max_lag", [(400, 8), (45, 9)])
def test_lag_selection_and_statistic_match_separate_regressions(regression, n, max_lag):
    rng = np.random.default_rng(6)
    chosen = set()
    for _ in range(40):
        e = rng.standard_normal(n)
        y = np.cumsum(e + 0.6 * np.r_[0.0, e[:-1]] - 0.3 * np.r_[0.0, 0.0, e[:-2]])
        lags, statistic, n_obs = adf_by_separate_regressions(y, max_lag, regression)
        out = ci.adf_test(y, max_lag=max_lag, regression=regression)
        assert out["lags"] == lags and out["n_obs"] == n_obs
        assert out["statistic"] == pytest.approx(statistic, rel=1e-8)
        chosen.add(lags)
    assert len(chosen) >= 3
    assert ci.adf_test(y, max_lag=3, regression=regression, autolag=False)["lags"] == 3


def test_adf_does_not_depend_on_level_and_scale():
    # With a constant the statistic is invariant to a + b y; the level is a million times the daily change.
    y = np.cumsum(np.random.default_rng(7).standard_normal(300))
    base, moved = ci.adf_test(y), ci.adf_test(100.0 + 1e-4 * y)
    assert moved["lags"] == base["lags"]
    assert moved["statistic"] == pytest.approx(base["statistic"], rel=1e-8)

"""Unit-root and cointegration tests in NumPy.

- Augmented Dickey-Fuller test with the number of lags chosen by AIC (Said and Dickey, 1984), as in
  `adfuller` of statsmodels: the lag is chosen on a common sample and the regression is estimated
  again on all the observations available for that lag. The candidate regressions are nested, so one
  QR factorisation gives the residual sum of squares of all of them.
- Engle-Granger two-step cointegration test (Engle and Granger, 1987): ADF without deterministic
  terms on the residuals of the regression of y on a constant and x, compared with the critical
  values of MacKinnon (2010).
- Half-life of the mean reversion of an AR(1) or Ornstein-Uhlenbeck spread.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# MacKinnon (2010), "Critical values for cointegration tests", Queen's Economics Department Working
# Paper 1227, Table 2 (constant term): response surfaces tau(T) = b0 + b1/T + b2/T^2 + b3/T^3 at the
# 1%, 5% and 10% levels. N is the number of variables (1 = ADF test, 2 = Engle-Granger with two
# series).
MACKINNON_2010_CONSTANT = {
    1: {
        "1%": (-3.43035, -6.5393, -16.786, -79.433),
        "5%": (-2.86154, -2.8903, -4.234, -40.040),
        "10%": (-2.56677, -1.5384, -2.809, 0.0),
    },
    2: {
        "1%": (-3.89644, -10.9519, -33.527, 0.0),
        "5%": (-3.33613, -6.1101, -6.823, 0.0),
        "10%": (-3.04445, -4.2412, -2.720, 0.0),
    },
}


def mackinnon_critical_values(n_obs: int, n_variables: int = 1) -> dict:
    """Finite-sample critical values (constant term) at 1%, 5% and 10%."""
    return {
        level: b0 + b1 / n_obs + b2 / n_obs**2 + b3 / n_obs**3
        for level, (b0, b1, b2, b3) in MACKINNON_2010_CONSTANT[n_variables].items()
    }


def ols(y, X):
    """OLS coefficients and residuals."""
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta, y - X @ beta


def _adf_factor(y, dy, lags, first, constant, level_last):
    """R factor of the QR decomposition of the regressors and target of an ADF regression.

    The target is dy_t for t >= `first`; the regressors are y_{t-1}, `lags` lagged differences and,
    if `constant`, an intercept. The last column of the factor holds the coordinates of the target
    in the orthonormal basis built from the regressors in order: the squares from row k down add up
    to the residual sum of squares of the regression on the first k regressors.
    """
    level = [y[first:-1]]
    lagged = [dy[first - i : dy.size - i] for i in range(1, lags + 1)]
    intercept = [np.ones(dy.size - first)] if constant else []
    columns = intercept + (lagged + level if level_last else level + lagged)
    return np.linalg.qr(np.column_stack(columns + [dy[first:]]), mode="r")


def adf_test(series, max_lag=None, regression="c", autolag=True):
    """Augmented Dickey-Fuller test of a unit root.

    Returns the t-statistic of the lagged level, the lag used, the number of observations and, with
    a constant (regression "c"), the critical values of MacKinnon.
    """
    y = np.asarray(series, dtype=float)
    if regression not in ("c", "n"):
        raise ValueError("regression must be 'c' (constant) or 'n' (none)")
    constant = regression == "c"
    n = y.size
    if max_lag is None:
        max_lag = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
        max_lag = max(min(n // 2 - int(constant) - 1, max_lag), 0)
    dy = np.diff(y)
    lags = max_lag
    if autolag and max_lag > 0:
        # Common sample: every candidate lag loses the first max_lag + 1 observations.
        coordinates = _adf_factor(y, dy, max_lag, max_lag, constant, level_last=False)[:, -1]
        ssr = np.cumsum(coordinates[::-1] ** 2)[::-1]
        k = np.arange(int(constant) + 1, int(constant) + max_lag + 2)  # numbers of regressors
        n_common = dy.size - max_lag
        lags = int(np.argmin(n_common * np.log(ssr[k] / n_common) + 2.0 * k))
    # With the level as the last regressor its t-statistic is its coordinate over the residual
    # standard error.
    factor = _adf_factor(y, dy, lags, lags, constant, level_last=True)
    k = factor.shape[1] - 1
    n_obs = dy.size - lags
    t = factor[k - 1, k] * np.sign(factor[k - 1, k - 1]) / abs(factor[k, k]) * math.sqrt(n_obs - k)
    out = {"statistic": float(t), "lags": lags, "n_obs": n_obs}
    if constant:
        out["critical_values"] = mackinnon_critical_values(n_obs, 1)
    return out


def engle_granger(y, x, max_lag=None):
    """Engle-Granger test: H0 = no cointegration between y and x."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones(y.size), x])
    (alpha, beta), resid = ols(y, X)
    adf = adf_test(resid, max_lag=max_lag, regression="n")
    crit = mackinnon_critical_values(adf["n_obs"], 2)
    return {
        "statistic": adf["statistic"],
        "lags": adf["lags"],
        "alpha": float(alpha),
        "beta": float(beta),
        "critical_values": crit,
        "reject_5%": adf["statistic"] < crit["5%"],
        "residuals": resid,
    }


def half_life(spread):
    """Observations in which a gap of an AR(1) spread halves: -ln 2 / ln(1 + b).

    b is the slope of ds_t = a + b s_{t-1} + e_t; without mean reversion the result is infinite.
    """
    s = np.asarray(spread, dtype=float)
    (_, b), _ = ols(np.diff(s), np.column_stack([np.ones(s.size - 1), s[:-1]]))
    return float(-math.log(2.0) / math.log1p(b)) if -1.0 < b < 0.0 else float("inf")


def rolling_engle_granger(
    y: pd.Series, x: pd.Series, window: int, step: int, max_lag: int
) -> pd.DataFrame:
    """Engle-Granger statistic, critical value and half-life over windows moved by `step` days."""
    ends = range(window, len(y) + 1, step)
    rows = []
    for end in ends:
        test = engle_granger(y.iloc[end - window : end], x.iloc[end - window : end], max_lag)
        critical = test["critical_values"]["5%"]
        rows.append((test["statistic"], critical, half_life(test["residuals"])))
    columns = ["statistic", "critical 5%", "half-life"]
    return pd.DataFrame(rows, index=y.index[[end - 1 for end in ends]], columns=columns)

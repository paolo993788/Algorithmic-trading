"""Hedge ratio that changes over time: Kalman-filter regression of one price on another.

y_t = alpha_t + beta_t x_t + e_t, where alpha and beta are random walks. `delta` measures how fast
they move (the variance of their daily steps is delta / (1 - delta)) and `obs_var` is the variance
of e_t. The forecast error of each day, divided by its standard deviation, is the signal `z` of the
pairs trades. The filter is in `cpp/kalman.hpp`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import require_cpp


def regression(
    y: pd.Series, x: pd.Series, delta: float, obs_var: float, init_var=1e4, burn_in=0
) -> pd.DataFrame:
    """Coefficients before and after each observation, forecast error, its variance and `z`.

    The log-likelihood, without the first `burn_in` observations, is in `attrs`.
    """
    prices = (y.to_numpy(dtype=float), x.to_numpy(dtype=float))
    out = require_cpp().kalman_regression(*prices, delta, obs_var, init_var, burn_in)
    names = ("alpha_pred", "beta_pred", "alpha_filt", "beta_filt", "error", "error_var")
    table = pd.DataFrame({name: out[name] for name in names}, index=y.index)
    table["z"] = table["error"] / np.sqrt(table["error_var"])
    table.attrs["loglik"] = out["loglik"]
    return table


def _maximise(evaluate, start, tol=1e-12, max_step=3.0, max_iterations=200):
    """Largest value found by BFGS, as (parameters, value, whether the search converged).

    `evaluate` returns value, gradient and information matrix. The inverse information at the start
    replaces the usual identity as first metric, so that the first step has the right size in every
    direction. Steps are at most `max_step` long in each parameter and are halved until the value
    increases enough (Armijo condition). The search stops when the predicted gain is below
    `tol` max(1, |value|).
    """
    p = np.asarray(start, dtype=float)
    value, gradient, information = evaluate(p)
    metric = np.linalg.pinv(information, hermitian=True)
    for _ in range(max_iterations):
        step = metric @ gradient
        if 0.5 * gradient @ step <= tol * max(1.0, abs(value)):
            return p, value, True
        step *= min(1.0, max_step / np.abs(step).max())
        for _ in range(40):
            new_value, new_gradient, new_information = evaluate(p + step)
            if new_value > value + 1e-4 * gradient @ step:
                break
            step = 0.5 * step
        else:
            return p, value, False
        change = gradient - new_gradient
        curvature = change @ step
        if curvature > 0.0:
            projection = np.eye(len(p)) - np.outer(step, change) / curvature
            metric = projection @ metric @ projection.T + np.outer(step, step) / curvature
        else:
            metric = np.linalg.pinv(new_information, hermitian=True)
        p, value, gradient = p + step, new_value, new_gradient
    return p, value, False


def fit(y: pd.Series, x: pd.Series, burn_in=20, init_var=1e4) -> dict:
    """Maximum-likelihood estimates of `delta` and `obs_var`.

    The search runs over the logit of delta and the log of obs_var, with the exact gradient of the
    filter, from delta = 1e-4 and the variance of the daily changes of y. A parameter whose best
    value is zero is driven to a negligible positive number.
    """
    core = require_cpp()
    prices = (y.to_numpy(dtype=float), x.to_numpy(dtype=float))
    start = np.log([1e-4 / (1.0 - 1e-4), np.nanvar(np.diff(prices[0]))])
    p, loglik, converged = _maximise(
        lambda p: core.kalman_likelihood(*prices, p[0], p[1], init_var, burn_in), start
    )
    return {
        "delta": float(1.0 / (1.0 + np.exp(-p[0]))),
        "obs_var": float(np.exp(p[1])),
        "loglik": float(loglik),
        "success": converged,
    }


def walk_forward(
    y: pd.Series, x: pd.Series, first_year: int, burn_in=60, init_var=1e4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signals whose parameters are estimated every January on all earlier data, and the estimates.

    The signals of the years before `first_year` use its estimates.
    """
    years = y.index.year
    parts, estimates = [], {}
    for year in range(first_year, years.max() + 1):
        past = years < year
        estimates[year] = found = fit(y[past], x[past], burn_in, init_var)
        signal = regression(y, x, found["delta"], found["obs_var"], init_var)
        parts.append(signal[years <= year] if year == first_year else signal[years == year])
    return pd.concat(parts), pd.DataFrame(estimates).T


def adaptive_zscore(signal: pd.DataFrame, halflife=60.0, min_periods=20) -> pd.Series:
    """Forecast error divided by the volatility of the past ones, known on the day before.

    It keeps z close to unit variance when the variance forecast by the model drifts away from the
    realised one, a common symptom of parameters estimated on an old sample.
    """
    squared = signal["error"] ** 2
    variance = squared.ewm(halflife=halflife, min_periods=min_periods).mean().shift(1)
    return (signal["error"] / np.sqrt(variance)).rename("z_adaptive")

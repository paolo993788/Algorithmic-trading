"""Pandas-friendly wrappers around the C++ strategy engines.

Timing convention used throughout: a signal computed at the close of day t
uses prices up to and including t; with ``lag = 1`` the corresponding trade
is executed at the close of t + 1 and earns returns from t + 2 onwards.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import require_cpp


# --------------------------------------------------------------------------- Kalman filter


def kalman_hedge(y: pd.Series, x: pd.Series, delta: float, obs_var: float, init_var=1e4, burn_in=0) -> pd.DataFrame:
    """Kalman-filter regression of y on x; adds the standardised forecast error z."""
    core = require_cpp()
    out = core.kalman_regression(y.to_numpy(dtype=float), x.to_numpy(dtype=float), delta, obs_var, init_var, burn_in)
    frame = pd.DataFrame({k: out[k] for k in ("alpha_pred", "beta_pred", "alpha_filt", "beta_filt", "error", "error_var")},
                         index=y.index)
    frame["z"] = frame["error"] / np.sqrt(frame["error_var"])
    frame.attrs["loglik"] = out["loglik"]
    return frame


def _maximise(evaluate, start, tol=1e-12, max_step=3.0, max_iterations=200):
    """BFGS ascent on `evaluate(p) -> (value, gradient, information)`: (p, value, converged).

    The inverse information at the start replaces the usual identity as first metric, so that the first step is already
    of the right size in every direction. Steps are at most `max_step` long in each parameter and are halved until
    the value increases enough (Armijo condition). The search stops when the predicted gain is below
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


def fit_kalman_mle(y: pd.Series, x: pd.Series, burn_in=20, init_var=1e4):
    """Maximum-likelihood estimates of (delta, obs_var) from the prediction-error decomposition.

    The search runs over (logit delta, ln obs_var) with the exact gradient of the filter, from delta = 1e-4 and the
    variance of the daily changes of y. A parameter whose best value is zero is driven to a negligible positive number.
    """
    core = require_cpp()
    yv, xv = y.to_numpy(dtype=float), x.to_numpy(dtype=float)
    start = np.log([1e-4 / (1.0 - 1e-4), np.nanvar(np.diff(yv))])
    p, loglik, converged = _maximise(lambda p: core.kalman_likelihood(yv, xv, p[0], p[1], init_var, burn_in), start)
    return {"delta": float(1.0 / (1.0 + np.exp(-p[0]))), "obs_var": float(np.exp(p[1])), "loglik": float(loglik),
            "success": converged}


# --------------------------------------------------------------------------- pairs trading


def pairs_backtest(y: pd.Series, x: pd.Series, signal: pd.DataFrame, entry=2.0, exit=0.5, stop=4.0,
                   cost_per_unit=0.0, lag=1, start=0) -> pd.DataFrame:
    """Backtest on a signal frame with columns `z` and `beta_filt` (as returned by `kalman_hedge`)."""
    core = require_cpp()
    out = core.pairs_backtest(y.to_numpy(dtype=float), x.to_numpy(dtype=float), signal["z"].to_numpy(dtype=float),
                              signal["beta_filt"].to_numpy(dtype=float), entry, exit, stop, cost_per_unit, lag, start)
    frame = pd.DataFrame({"pnl": out["pnl"], "units_y": out["units_y"], "units_x": out["units_x"]}, index=y.index)
    frame.attrs.update(n_trades=out["n_trades"], n_stops=out["n_stops"])
    return frame


def pairs_grid(y: pd.Series, x: pd.Series, deltas, obs_var, entries, exits, stop=4.0, cost_per_unit=0.0, lag=1,
               start=0, n_threads=0):
    """Daily P&L of every (delta, entry, exit) configuration: (P&L frame, configuration table)."""
    core = require_cpp()
    out = core.pairs_grid(y.to_numpy(dtype=float), x.to_numpy(dtype=float), np.asarray(deltas, dtype=float), obs_var,
                          np.asarray(entries, dtype=float), np.asarray(exits, dtype=float), stop, cost_per_unit, lag,
                          start, n_threads)
    configs = pd.DataFrame(out["config"], columns=["delta", "entry", "exit"])
    configs["n_trades"] = out["n_trades"]
    configs.index = [f"d={d:.3g} in={e:g} out={o:g}" for d, e, o in out["config"]]
    return pd.DataFrame(out["pnl"], index=y.index, columns=configs.index), configs


# --------------------------------------------------------------------------- time-series momentum


def tsmom_backtest(prices: pd.DataFrame, lookback=252, com=60.0, target_vol=0.40, max_leverage=10.0, cost=0.0,
                   lag=1, periods_per_year=252.0) -> pd.DataFrame:
    """Portfolio returns, turnover, gross leverage and held weights (weights in `attrs`)."""
    core = require_cpp()
    out = core.tsmom_backtest(prices.to_numpy(dtype=float), lookback, com, target_vol, max_leverage, cost, lag,
                              periods_per_year, True)
    frame = pd.DataFrame({"returns": out["returns"], "turnover": out["turnover"], "gross": out["gross"]}, index=prices.index)
    frame.attrs["weights"] = pd.DataFrame(out["weights"], index=prices.index, columns=prices.columns)
    return frame


def tsmom_grid(prices: pd.DataFrame, lookbacks, coms, target_vol=0.40, max_leverage=10.0, cost=0.0, lag=1,
               periods_per_year=252.0, n_threads=0):
    """Daily returns of every (lookback, com) configuration: (returns frame, configuration table)."""
    core = require_cpp()
    out = core.tsmom_grid(prices.to_numpy(dtype=float), [int(v) for v in lookbacks], np.asarray(coms, dtype=float),
                          target_vol, max_leverage, cost, lag, periods_per_year, n_threads)
    configs = pd.DataFrame(out["config"], columns=["lookback", "com"]).astype({"lookback": int})
    configs.index = [f"L={int(l)} com={c:g}" for l, c in out["config"]]
    return pd.DataFrame(out["returns"], index=prices.index, columns=configs.index), configs


# --------------------------------------------------------------------------- overfitting


def probability_of_backtest_overfitting(returns: pd.DataFrame, S=16, n_threads=0) -> dict:
    """CSCV of Bailey, Borwein, Lopez de Prado and Zhu (2017) on a (time x configuration) frame."""
    core = require_cpp()
    return core.cscv(returns.to_numpy(dtype=float), S, n_threads)


# --------------------------------------------------------------------------- robust variants


def adaptive_zscore(signal: pd.DataFrame, halflife=60.0, min_periods=20) -> pd.Series:
    """Forecast error standardised by an EWMA of past squared errors (information up to t - 1).

    It keeps z close to unit variance when the model's own forecast variance drifts away
    from the realised one (a common symptom of hyperparameters estimated on an old sample).
    """
    e = signal["error"]
    variance = (e**2).ewm(halflife=halflife, min_periods=min_periods).mean().shift(1)
    return (e / np.sqrt(variance)).rename("z_adaptive")


def walk_forward_kalman(y: pd.Series, x: pd.Series, first_year: int, last_year=None, burn_in=60, init_var=1e4):
    """Kalman signals re-estimated every calendar year on all data before it (expanding window).

    For each year Y the hyperparameters (delta, obs_var) are estimated by maximum likelihood
    on data up to 31 December of Y - 1; the filter is then run with them and only the
    signals of year Y are kept. Returns the stitched signal frame and the yearly estimates.
    """
    last_year = int(y.index.max().year) if last_year is None else last_year
    years = y.index.year
    first_fit = fit_kalman_mle(y[years < first_year], x[years < first_year], burn_in, init_var)
    stitched = kalman_hedge(y, x, first_fit["delta"], first_fit["obs_var"], init_var)
    params = {}
    for year in range(first_year, last_year + 1):
        train = years < year
        fit = first_fit if year == first_year else fit_kalman_mle(y[train], x[train], burn_in, init_var)
        params[year] = fit
        signal = kalman_hedge(y, x, fit["delta"], fit["obs_var"], init_var)
        mask = years == year
        stitched.loc[mask] = signal.loc[mask].to_numpy()
    return stitched, pd.DataFrame(params).T


def tsmom_ensemble(prices: pd.DataFrame, lookbacks=(21, 63, 126, 252), com=60.0, target_vol=0.40, max_leverage=5.0,
                   cost=0.0, lag=1, periods_per_year=252.0, portfolio_target_vol=0.0, portfolio_com=60.0, max_scale=3.0):
    """Momentum averaged over several horizons, optionally scaled to a portfolio volatility target."""
    core = require_cpp()
    out = core.tsmom_ensemble_backtest(prices.to_numpy(dtype=float), [int(v) for v in lookbacks], com, target_vol,
                                       max_leverage, cost, lag, periods_per_year, portfolio_target_vol, portfolio_com,
                                       max_scale, True)
    frame = pd.DataFrame({"returns": out["returns"], "turnover": out["turnover"], "gross": out["gross"]}, index=prices.index)
    frame.attrs["weights"] = pd.DataFrame(out["weights"], index=prices.index, columns=prices.columns)
    return frame

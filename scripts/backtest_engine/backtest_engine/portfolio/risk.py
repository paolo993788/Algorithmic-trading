"""Risk of a portfolio: contributions of the assets, value at risk, shortfall, stress tests.

A risk measure R(w) homogeneous of degree one is the sum of the contributions w_i dR/dw_i (Euler).
For volatility they are w_i (Sigma w)_i / sigma_p; for expected shortfall they are the mean losses
of each position on the days beyond the value at risk.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------- risk contributions


def risk_contributions(weights, cov) -> np.ndarray:
    """Contributions to portfolio volatility, which they sum to."""
    w, cov = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return w * (cov @ w) / np.sqrt(w @ cov @ w)


def share_by_group(targets: pd.DataFrame, covariances: dict, groups: pd.Series) -> pd.Series:
    """Average share, in percent, of each group of assets in the volatility of a portfolio.

    `targets` has the weights by date and `covariances` the matrix of each date; the dates on which
    the portfolio holds only cash are left out.
    """
    shares = {}
    for date, weights in targets.iterrows():
        if weights.any():
            parts = risk_contributions(weights, covariances[date])
            shares[date] = pd.Series(parts / parts.sum(), targets.columns).groupby(groups).sum()
    return pd.DataFrame(shares).mean(axis=1) * 100


def expected_shortfall_contributions(
    weights, scenarios, alpha: float = 0.975
) -> tuple[np.ndarray, float]:
    """Contributions to expected shortfall from scenarios of returns (rows), and their sum.

    The expected shortfall is the mean loss of the portfolio in the worst (1 - alpha) share of the
    scenarios, and the contribution of an asset is its mean loss in the same ones (Tasche, 2000).
    """
    w, r = np.asarray(weights, dtype=float), np.asarray(scenarios, dtype=float)
    port = r @ w
    k = max(1, int(np.ceil((1.0 - alpha) * port.size)))
    tail = np.argsort(port)[:k]
    components = -(r[tail] * w).mean(axis=0)
    return components, float(-port[tail].mean())


def diversification_ratio(weights, cov) -> float:
    """Weighted average of the volatilities over the volatility of the portfolio."""
    w, cov = np.asarray(weights, dtype=float), np.asarray(cov, dtype=float)
    return float(w @ np.sqrt(np.diag(cov)) / np.sqrt(w @ cov @ w))


# --------------------------------------------------------------------------- portfolio losses


def var_es(returns, level=0.99, horizon=1) -> dict:
    """Value at risk and expected shortfall over `horizon` days, as positive fractions.

    Historical figures use overlapping compounded returns: VaR is the empirical quantile with linear
    interpolation and ES the mean loss beyond it. Normal figures use the mean and the standard
    deviation of the daily returns, scaled by h and sqrt(h).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    losses = -r
    if horizon > 1:
        windows = np.lib.stride_tricks.sliding_window_view(1.0 + r, horizon)
        losses = 1.0 - windows.prod(axis=1)
    var = float(np.quantile(losses, level))
    mu, sd = r.mean() * horizon, r.std(ddof=1) * math.sqrt(horizon)
    z = stats.norm.ppf(level)
    return {
        "VaR historical": var,
        "ES historical": float(losses[losses >= var].mean()),
        "VaR normal": -(mu - z * sd),
        "ES normal": -(mu - sd * stats.norm.pdf(z) / (1.0 - level)),
        "observations": losses.size,
    }


def rolling_historical_var(returns: pd.Series, level=0.99, window=250) -> pd.Series:
    """One-day historical VaR forecast for day t from the `window` returns up to t - 1."""
    return (-returns.rolling(window).quantile(1.0 - level).shift(1)).rename("VaR")


def basel_traffic_light(n_exceptions: int) -> str:
    """Zone of a 99% one-day VaR by its exceptions in 250 days (Basel Committee, 1996)."""
    return "green" if n_exceptions <= 4 else "yellow" if n_exceptions <= 9 else "red"


def exceptions_by_year(returns: pd.Series, var: pd.Series) -> pd.DataFrame:
    """Days on which the loss exceeded the forecast VaR, by year, with the Basel zone."""
    exceeded = returns < -var
    table = exceeded.groupby(exceeded.index.year).agg(["sum", "size"])
    table.columns = ["exceptions", "days"]
    in_250_days = (table["exceptions"] * 250 / table["days"]).astype(int)
    return table.assign(zone=in_250_days.map(basel_traffic_light))


def stress_table(returns: pd.DataFrame, windows: dict) -> pd.DataFrame:
    """Compounded return and maximum drawdown of each column over named windows."""
    rows = {}
    for name, (start, end) in windows.items():
        block = returns.loc[start:end].fillna(0.0)
        wealth = (1.0 + block).cumprod()
        drawdown = 1.0 - wealth / wealth.cummax().clip(lower=1.0)
        for column in returns:
            total, worst = wealth[column].iloc[-1] - 1.0, drawdown[column].max()
            rows[(name, column)] = {"return": total, "max drawdown": worst}
    return pd.DataFrame(rows).T.rename_axis(["window", "strategy"])

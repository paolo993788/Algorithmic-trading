"""Currency styles for a euro investor: carry, momentum and value (long-term reversal).

The excess return of a long position in currency c funded in euros, from the end of month t-1 to the
end of month t, is (log, per month)
    rx_{c,t} = ln(1 + i_{c,t-1}/1200) - ln(1 + i_{EUR,t-1}/1200) + ln S_{c,t} - ln S_{c,t-1},
where S is the price of the currency in euros and i the 3-month interest rate. By covered interest
parity this approximates the return of a one-month forward bought at t-1; average 3-month rates
instead of end-of-month 1-month forward points add measurement error but no look-ahead.

Signals are computed with information up to the end of month t, traded at the end of month t and
held over month t + 1:

- carry: interest-rate differential i_{c,t} - i_{EUR,t} (Lustig, Roussanov and Verdelhan, 2011);
- momentum: cumulative excess return over `lookback` months, optionally skipping the most recent one
  (Menkhoff, Sarno, Schmeling and Schrimpf, 2012; Asness, Moskowitz and Pedersen, 2013);
- value (proxy): minus the log change of the spot rate from its average 4.5-5.5 years earlier.
  Asness et al. use the change in the *real* exchange rate; the OECD price indices on FRED end
  before 2025, so this is a nominal long-term reversal signal, a weaker measure of value (Menkhoff
  et al., 2017).

Portfolios are euro-neutral: long the `n` currencies with the highest signal and short the `n`
lowest, with equal weights (1/n each side) or weights proportional to the demeaned rank.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..evaluation.dependence import bartlett_sum, newey_west_regression

MOMENTUM = ((3, 0), (6, 0), (12, 0), (3, 1), (6, 1), (12, 1))  # months of look-back and skipped


def excess_returns(spot: pd.DataFrame, rates: pd.DataFrame, base="EUR") -> pd.DataFrame:
    """Monthly log excess returns of long positions funded in the base currency."""
    carry = np.log1p(rates[spot.columns] / 1200).sub(np.log1p(rates[base] / 1200), axis=0)
    return (carry.shift(1) + np.log(spot).diff()).iloc[1:]


# --------------------------------------------------------------------------- signals


def carry_signal(rates: pd.DataFrame, currencies, base="EUR") -> pd.DataFrame:
    """Interest-rate differential, percent a year."""
    return rates[list(currencies)].sub(rates[base], axis=0)


def momentum_signal(rx: pd.DataFrame, lookback=12, skip=1) -> pd.DataFrame:
    """Cumulative excess return over the months from t-lookback+1-skip to t-skip."""
    return rx.rolling(lookback, min_periods=lookback).sum().shift(skip)


def value_signal(spot: pd.DataFrame, horizon=60, window=12) -> pd.DataFrame:
    """Log of the average spot rate around `horizon` months ago over that of today."""
    average = np.log(spot).rolling(window + 1, min_periods=window + 1).mean()
    return average.shift(horizon - window // 2) - np.log(spot)


def styles(panel: dict, rx: pd.DataFrame) -> dict:
    """The three signals fixed in advance: carry, 12-month momentum without the last one, value."""
    return {
        "carry": carry_signal(panel["rates"], rx.columns),
        "momentum": momentum_signal(rx, 12, 1),
        "value": value_signal(panel["spot"], 60),
    }


# --------------------------------------------------------------------------- portfolios


def cross_sectional_weights(signal: pd.DataFrame, n=3, scheme="equal") -> pd.DataFrame:
    """Euro-neutral weights by month, one unit long and one short.

    "equal" buys the n highest signals and sells the n lowest; "rank" gives each currency the
    distance of its rank from the mean one. Months with fewer than 2 n signals have no weights.
    """
    values = signal.to_numpy(dtype=float)
    known = np.isfinite(values)
    values = np.where(known, values, np.nan)
    count = known.sum(axis=1, keepdims=True)
    if scheme == "equal":
        order = np.argsort(values, axis=1, kind="stable")  # missing signals last
        position = np.argsort(order, axis=1)
        highest = (position >= count - n) & (position < count)
        w = (highest.astype(float) - (position < n)) / n
    elif scheme == "rank":
        ranks = pd.DataFrame(values).rank(axis=1).to_numpy()
        w = np.where(known, ranks - (count + 1.0) / 2.0, 0.0)
        w = w / np.maximum(np.abs(w).sum(axis=1, keepdims=True) / 2.0, 1e-300)
    else:
        raise ValueError("scheme must be 'equal' or 'rank'")
    w = np.where(count < 2 * n, np.nan, w)
    return pd.DataFrame(w, index=signal.index, columns=signal.columns)


def portfolio_returns(weights: pd.DataFrame, rx: pd.DataFrame, cost_bp=3.0) -> pd.DataFrame:
    """Monthly returns, gross and net of costs, and turnover of the positions held.

    Positions set at the end of month t are held over month t+1. The cost, in basis points per unit
    of turnover, is charged at each rebalancing, the first one included.
    """
    w = weights.reindex(rx.index.union(weights.index)).ffill()
    held = w.shift(1).reindex(rx.index)
    gross = (held * rx).sum(axis=1, min_count=1)
    filled = w.fillna(0.0)
    turnover = filled.diff().fillna(filled).abs().sum(axis=1).shift(1).reindex(rx.index)
    columns = {"gross": gross, "net": gross - cost_bp / 1e4 * turnover, "turnover": turnover}
    return pd.DataFrame(columns)[held.notna().any(axis=1)]


def level_factor(rx: pd.DataFrame) -> pd.Series:
    """Average excess return of all the currencies against the euro."""
    return rx.mean(axis=1).rename("level (all currencies vs EUR)")


def grid(
    panel: dict,
    rx: pd.DataFrame,
    cost_bp=3.0,
    ns=(2, 3, 4),
    schemes=("equal", "rank"),
    momentum=MOMENTUM,
    value_horizons=(36, 60),
) -> pd.DataFrame:
    """Net monthly returns of every configuration tried, for the study of overfitting."""
    signals = {"carry": carry_signal(panel["rates"], rx.columns)}
    signals |= {
        f"momentum {months}-{skip}": momentum_signal(rx, months, skip) for months, skip in momentum
    }
    signals |= {
        f"value {months}m": value_signal(panel["spot"], months) for months in value_horizons
    }
    returns = {
        f"{name} n={n} {scheme}": portfolio_returns(
            cross_sectional_weights(signal, n, scheme), rx, cost_bp
        )["net"]
        for n in ns
        for scheme in schemes
        for name, signal in signals.items()
    }
    return pd.DataFrame(returns)


# --------------------------------------------------------------------------- exposure to risk


def realised_variance(weights: pd.DataFrame, daily_spot: pd.DataFrame) -> pd.Series:
    """Realised variance of the spot part of a portfolio, known at the end of each month.

    The weights set at the end of month t-1 are applied to the daily log changes of the spot rates
    in month t; the results are squared and summed.
    """
    r = np.log(daily_spot).diff().iloc[1:]
    month = r.index.to_period("M").to_timestamp("M")
    held = weights.shift(1).reindex(month).to_numpy()
    portfolio = pd.Series(np.nansum(held * r.to_numpy(), axis=1), index=r.index)
    return (portfolio**2).groupby(month).sum().rename("realised variance")


def volatility_managed(
    returns: pd.Series, variance: pd.Series, target=0.10, max_leverage=3.0
) -> pd.Series:
    """Returns scaled by the target over the realised variance (Moreira and Muir, 2017).

    The exposure of a month depends on the annual variance realised in the month before.
    """
    rv = variance.reindex(returns.index).shift(1) * 12
    scale = (target**2 / rv).clip(upper=max_leverage)
    return (returns * scale).rename(returns.name)


def volatility_scaled(returns, window=36, target=0.10, max_leverage=3.0):
    """Returns scaled to an annual volatility with that of the `window` months before."""
    vol = returns.rolling(window, min_periods=window).std().shift(1) * math.sqrt(12)
    scale = (target / vol).clip(upper=max_leverage)
    return returns * scale


# --------------------------------------------------------------------------- interest rate parity


def uip_regressions(spot: pd.DataFrame, rates: pd.DataFrame, base="EUR", lags=6) -> pd.DataFrame:
    """Fama (1984) regressions of the change in the exchange rate on the interest differential.

    ln S_{t+1} - ln S_t = alpha + beta (i_base,t - i_c,t)/1200 + e_{t+1}, by currency and pooled
    (common slope, one intercept for each currency). Uncovered interest parity implies beta = 1; the
    forward premium puzzle is beta < 1, often negative: high-rate currencies do not depreciate
    enough to offset their carry.
    """
    changes = np.log(spot).diff().shift(-1)
    premium = -carry_signal(rates, spot.columns, base) / 1200.0
    rows, demeaned = {}, []
    for c in spot.columns:
        ok = changes[c].notna() & premium[c].notna()
        y, x = changes[c][ok], premium[c][ok]
        fit = newey_west_regression(y.to_numpy(), x.to_numpy(), lags)
        rows[c] = _slope_row(fit["coef"][1], fit["se"][1], fit["r2"], fit["n"])
        demeaned.append(pd.DataFrame({"y": y - y.mean(), "x": x - x.mean()}))
    pooled = pd.concat(demeaned)
    y, x = pooled["y"].to_numpy(), pooled["x"].to_numpy()
    beta = float(x @ y / (x @ x))
    residuals = y - beta * x
    # Errors clustered by month, for the correlation across currencies, with Newey-West lags.
    scores = pd.Series(x * residuals, index=pooled.index).groupby(level=0).sum().to_numpy()
    se = math.sqrt(bartlett_sum(scores[:, None], lags).item()) / (x @ x)
    r2 = float(1.0 - residuals.var() / y.var())
    rows["pooled (currency intercepts)"] = _slope_row(beta, se, r2, len(y))
    return pd.DataFrame(rows).T


def _slope_row(beta: float, se: float, r2: float, months: int) -> dict:
    t = (beta - 1) / se
    return {"beta": beta, "NW s.e.": se, "t (beta = 1)": t, "R2": r2, "months": months}

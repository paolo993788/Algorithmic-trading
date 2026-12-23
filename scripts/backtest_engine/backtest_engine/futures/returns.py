"""Tradable returns, continuous series, roll yield and carry.

Timing
------
Prices are daily settlements at the close of day t. The contract held after the close of t, c(t),
comes from the expiry calendar only (see `rolls`). The position held after the close of t - 1 earns
    price change   dF_t = F_t^{c(t-1)} - F_{t-1}^{c(t-1)}   (currency per unit of the underlying),
    excess return  r_t  = dF_t / F_{t-1}^{c(t-1)}           (undefined, NaN, when F_{t-1} <= 0).
A futures position needs margin but no investment, so r_t is an excess return: a fully
collateralised position earns r_t plus the interest on the collateral. On a roll date s the old
contract is sold and the new one bought at the settlement prices of s; the roll ratio is rho_s =
F_s^{new} / F_s^{old} and the roll gap g_s = F_s^{new} - F_s^{old}.

Continuous series
-----------------
- Unadjusted (spliced): P_t = F_t^{c(t)}. Its changes contain the roll gaps, which no position ever
  earned; signals and returns computed on it are wrong in the presence of a term structure.
- Difference-adjusted (back-adjusted, "Panama"): A_t = P_t + sum_{rolls s > t} g_s. Then A_t -
  A_{t-1} = dF_t exactly: the right series for the profit of a contract. It can turn negative and
  does not preserve percentage returns.
- Ratio-adjusted: R_t = P_t * prod_{rolls s > t} rho_s. Then R_t / R_{t-1} - 1 = r_t exactly: the
  right series for returns and for signals built on returns (momentum, volatility).

Both adjusted series are anchored at the end by default: the latest segment equals market prices. An
end-anchored series is rewritten at every new roll, so its *level* at a past date was not known at
that date; `anchor="start"` keeps history unchanged as data are appended (point in time). Ratios and
differences are unaffected by the anchor.

Return decomposition
--------------------
Taking logs of the ratio-adjusted identity, for every day
    ln(1 + r_t) = ln(P_t / P_{t-1}) - ln rho_t   (rho_t = 1 when no roll occurs at t),
so the cumulative log excess return equals the log change of the unadjusted series (price move) plus
the realised roll yield -sum ln rho_s, positive when the curve is in backwardation (the new contract
is cheaper) and negative in contango (Erb and Harvey, 2006; Gorton and Rouwenhorst, 2006).

The carry of a commodity (Koijen, Moskowitz, Pedersen and Vrugt, 2018) is the return of the futures
if the spot price does not change. With the two nearest contracts it is measured by the annual log
slope
    carry_t = (ln F_t^{near} - ln F_t^{far}) / (T^{far} - T^{near}),   T = delivery month in years,
positive in backwardation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .rolls import nearby_contracts


def held_prices(prices: pd.DataFrame, codes: pd.Series, lag_rows: int = 0) -> np.ndarray:
    """Price at row t - lag_rows of the contract codes[t], NaN when missing."""
    column = pd.Index(prices.columns).get_indexer(codes.where(codes.notna(), "\x00"))
    rows = np.arange(len(prices)) - lag_rows
    ok = (column >= 0) & (rows >= 0)
    out = np.full(len(prices), np.nan)
    values = prices.to_numpy(dtype=float)
    out[ok] = values[rows[ok], column[ok]]
    return out


def _ratio(a, b, valid):
    """a / b where `valid`, NaN elsewhere."""
    return np.divide(a, b, out=np.full(len(a), np.nan), where=valid)


def held_contract_returns(prices: pd.DataFrame, held: pd.Series) -> pd.DataFrame:
    """Daily results of holding, from each close to the next, the contract of the earlier close.

    - `contract`: held after the close of t, and `level`: its price (the unadjusted series);
    - `price_change`: dF_t per unit, and `excess_return`: r_t, NaN when the previous price is not
      positive;
    - `rolled`: whether the contract changed at t, with the `roll_gap` (new minus old price) and the
      `roll_ratio` (new over old price), which are 0 and 1 on the other days.
    """
    held = held.reindex(prices.index)
    previous = held.shift(1)
    now = held_prices(prices, previous)  # of the contract held since the day before
    before = held_prices(prices, previous, lag_rows=1)
    level = held_prices(prices, held)
    rolled = (held.notna() & previous.notna() & (held != previous)).to_numpy()
    columns = {
        "contract": held,
        "price_change": now - before,
        "excess_return": _ratio(now - before, before, before > 0.0),
        "rolled": rolled,
        "roll_gap": np.where(rolled, level - now, 0.0),
        "roll_ratio": np.where(rolled, _ratio(level, now, now != 0.0), 1.0),
        "level": level,
    }
    return pd.DataFrame(columns, index=prices.index)


def continuous_price(
    prices: pd.DataFrame, held: pd.Series, method: str = "ratio", anchor: str = "end"
) -> pd.Series:
    """Continuous price of a rolled position: `method` "none", "difference" or "ratio"."""
    if method not in ("none", "difference", "ratio"):
        raise ValueError("method must be 'none', 'difference' or 'ratio'")
    if anchor not in ("end", "start"):
        raise ValueError("anchor must be 'end' or 'start'")
    table = held_contract_returns(prices, held)
    level = table["level"]
    if method == "none":
        return level.rename("unadjusted")
    if method == "difference":
        return (level + _adjustment(table["roll_gap"], anchor)).rename("difference_adjusted")
    ratios = table["roll_ratio"]
    if (ratios[table["rolled"]] <= 0.0).any() or ratios.isna().any():
        raise ValueError("ratio adjustment needs positive prices of both contracts at every roll")
    return (level * np.exp(_adjustment(np.log(ratios), anchor))).rename("ratio_adjusted")


def _adjustment(gaps: pd.Series, anchor: str) -> pd.Series:
    """Sum of the gaps of the later rolls; minus the earlier ones with the anchor at the start."""
    if anchor == "start":
        return -gaps.cumsum()
    return gaps[::-1].cumsum()[::-1].shift(-1, fill_value=0.0)


def return_decomposition(prices: pd.DataFrame, held: pd.Series) -> pd.DataFrame:
    """Daily log excess return as the sum of the move of the unadjusted price and the roll yield.

    It needs positive prices.
    """
    table = held_contract_returns(prices, held)
    columns = {
        "log_return": np.log1p(table["excess_return"]),
        "price_move": np.log(table["level"]).diff(),
        "roll_yield": -np.log(table["roll_ratio"]),
    }
    return pd.DataFrame(columns)


def carry(prices: pd.DataFrame, calendar: pd.DataFrame, near: int = 1, far: int = 2) -> pd.Series:
    """Annual log slope between two nearby contracts; positive in backwardation."""
    if not 1 <= near < far:
        raise ValueError("need 1 <= near < far")
    months = (calendar["year"] * 12 + calendar["month"]).astype(float)
    codes = [nearby_contracts(prices.index, calendar, k) for k in (near, far)]
    price_near, price_far = (held_prices(prices, c) for c in codes)
    delivery_near, delivery_far = (months.reindex(c.to_numpy()).to_numpy() for c in codes)
    positive = (price_near > 0) & (price_far > 0)
    logs = [np.log(np.where(positive, price, np.nan)) for price in (price_near, price_far)]
    years = (delivery_far - delivery_near) / 12.0
    return pd.Series((logs[0] - logs[1]) / years, index=prices.index, name="carry")

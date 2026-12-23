"""Prices of currencies, energy, Treasuries and stock indices used by the studies.

- Exchange rates: ECB euro reference rates, inverted into euros for one unit of foreign currency.
- Energy: spot prices of WTI (Cushing) and Brent (Europe) crude oil, US dollars a barrel, and of
  natural gas at Henry Hub, US dollars per million Btu (EIA via FRED).
- Treasuries: total return of a 10-year bond from the constant-maturity yields of the Federal
  Reserve (H.15).
- Stock indices (closes, without dividends) and VIX, from FRED.

These are spot prices and indices, not the prices of contracts that a fund could trade: see
`backtest_engine.futures`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import ecb, fred

INDICES = {"NASDAQCOM": "Nasdaq Composite", "SP500": "S&P 500"}


def treasury_total_return_index(yields_percent: pd.Series, maturity: float = 10.0) -> pd.Series:
    """Approximate total return index of a constant-maturity par Treasury bond.

    Each day the bond bought at par with coupon y_{t-1} (semi-annual) is repriced at the new yield
    y_t with the same maturity, and the coupon accrues over the elapsed calendar days:
        R_t = P(y_t; c = y_{t-1}, M) - 1 + y_{t-1} * days / 365.
    Ageing of the bond within the day is ignored, a standard approximation for constant-maturity
    yield series.
    """
    y = yields_percent.dropna() / 100.0
    coupon = y.shift(1)
    discount = (1.0 + y / 2.0) ** (-2.0 * maturity)
    annuity = np.where(y.abs() > 1e-12, coupon / y * (1.0 - discount), coupon * maturity)
    days = y.index.to_series().diff().dt.days
    returns = pd.Series(annuity + discount - 1.0, index=y.index) + coupon * days / 365.0
    index = (1.0 + returns.fillna(0.0)).cumprod()
    index.name = f"UST{maturity:g}Y total return index"
    return index


def momentum_universe(start="1999-01-04", end="2025-12-31") -> pd.DataFrame:
    """Eight markets: four currencies in euros, WTI, Brent, Henry Hub and the 10-year Treasury.

    Non-positive prices are treated as missing, and gaps are filled with the last price for at most
    five days.
    """
    quotes = ecb.fx_rates(("USD", "GBP", "JPY", "CHF"), start, end)
    energy = fred.series(["DCOILWTICO", "DCOILBRENTEU", "DHHNGSP"], start, end)
    energy = energy.set_axis(["WTI", "Brent", "Henry Hub"], axis=1)
    treasury = treasury_total_return_index(fred.series(["DGS10"], start, end)["DGS10"])
    columns = [
        (1.0 / quotes).add_suffix(" (in EUR)"),
        energy.where(energy > 0),
        treasury.rename("UST 10Y TR"),
    ]
    universe = pd.concat(columns, axis=1, sort=True).ffill(limit=5)
    universe.attrs["source"] = (
        "ECB euro reference rates; EIA spot prices and Federal Reserve H.15 yields via FRED"
    )
    return universe


def wti_brent(start="1988-01-01", end="2025-12-31") -> pd.DataFrame:
    """Spot prices of WTI and Brent on their common trading days, US dollars a barrel."""
    energy = fred.series(["DCOILWTICO", "DCOILBRENTEU"], start, end)
    return energy.dropna().set_axis(["WTI", "Brent"], axis=1)


def index_closes(start="1971-02-05", end="2025-12-31") -> dict:
    """Daily closes of the Nasdaq Composite and of the S&P 500, each on its own trading days."""
    closes = fred.series(INDICES, start, end)
    return {name: closes[series].dropna() for series, name in INDICES.items()}


def vix() -> pd.Series:
    """VIX index of the implied volatility of the S&P 500, at the end of each month."""
    return fred.series(["VIXCLS"])["VIXCLS"].resample("ME").last()

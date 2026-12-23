"""Daily excess returns of eleven assets for a US-dollar investor, from official public series.

Returns cover the calendar interval between consecutive US business days, in excess of the 3-month
Treasury bill (FRED DTB3, discount basis, accrued as y days / 360 from the rate of the day before).

- US Treasuries of 2, 10 and 30 years: total returns of constant-maturity par bonds from the yields
  of the Federal Reserve (H.15; FRED DGS2, DGS10, DGS30).
- US equities: Nasdaq Composite (NASDAQCOM). Japanese equities: Nikkei 225 (NIKKEI225) in US dollars
  at the H.10 rate (DEXJPUS). They are price indices: dividends, about 1-2% a year, are missing,
  which understates equity returns and favours equity-light allocations when means are compared.
- Currencies against the dollar (H.10 noon rates): the excess return of a long forward position,
  approximated by the spot return plus the interest differential (i_foreign - i_USD) days / 360. The
  3-month interbank rates (OECD) are monthly averages, and the one of the previous month is used
  because it was known at the time. The Swiss rate starts in July 1999, so the universe starts in
  August 1999.

The calendar is that of the 10-year yield (US business days). Series that do not trade on one of
these days (holidays in Tokyo, days without an H.10 rate) are carried forward for at most five days,
so that their move shows up on the next available day; Tokyo also closes before New York, which
lowers the measured same-day correlations with US assets. These are research proxies for futures and
forwards, not the returns of contracts that can be traded.
"""

from __future__ import annotations

import pandas as pd

from . import fred
from .markets import treasury_total_return_index

ASSET_CLASS = {
    "UST 2Y": "rates",
    "UST 10Y": "rates",
    "UST 30Y": "rates",
    "Nasdaq": "equity",
    "Nikkei (USD)": "equity",
    "EUR": "currency",
    "GBP": "currency",
    "JPY": "currency",
    "CHF": "currency",
    "CAD": "currency",
    "AUD": "currency",
}
# Assumed one-way costs, basis points of the notional traded (not measured): of the order of half
# the bid-ask spread of the most liquid futures and forwards, plus a small impact.
ASSUMED_COST_BP = {
    "UST 2Y": 0.5,
    "UST 10Y": 1.0,
    "UST 30Y": 1.5,
    "Nasdaq": 2.0,
    "Nikkei (USD)": 2.0,
    **dict.fromkeys(("EUR", "GBP", "JPY", "CHF", "CAD", "AUD"), 1.0),
}
TREASURIES = {"UST 2Y": ("DGS2", 2.0), "UST 10Y": ("DGS10", 10.0), "UST 30Y": ("DGS30", 30.0)}
DOLLARS_PER_UNIT = {"EUR": "DEXUSEU", "GBP": "DEXUSUK", "AUD": "DEXUSAL"}
UNITS_PER_DOLLAR = {"JPY": "DEXJPUS", "CHF": "DEXSZUS", "CAD": "DEXCAUS"}


def multi_asset_returns(start="1999-01-04", end="2025-12-31") -> pd.DataFrame:
    """Daily excess returns of the assets; the rows are US business days."""
    quotes = [*DOLLARS_PER_UNIT.values(), *UNITS_PER_DOLLAR.values()]
    names = [name for name, _ in TREASURIES.values()] + ["DTB3", "NASDAQCOM", "NIKKEI225"]
    raw = fred.series(names + quotes, start="1998-06-01", end=end)
    calendar = raw["DGS10"].dropna().index
    raw = raw.reindex(calendar).ffill(limit=5)
    days = pd.Series(calendar, index=calendar).diff().dt.days
    bill = raw["DTB3"].shift(1) / 100.0 * days / 360.0

    funded = {
        asset: treasury_total_return_index(raw[name], m).reindex(calendar)
        for asset, (name, m) in TREASURIES.items()
    }
    funded["Nasdaq"] = raw["NASDAQCOM"]
    funded["Nikkei (USD)"] = raw["NIKKEI225"] / raw["DEXJPUS"]
    excess = {asset: price.pct_change() - bill for asset, price in funded.items()}

    forwards = {c: raw[name] for c, name in DOLLARS_PER_UNIT.items()}
    forwards |= {c: 1.0 / raw[name] for c, name in UNITS_PER_DOLLAR.items()}
    rates = fred.interbank_rates(["USD", *forwards])
    known = rates.set_axis(rates.index.to_period("M")).shift(1)  # average of the last month
    known = known.reindex(calendar.to_period("M")).set_axis(calendar)
    for currency, price in forwards.items():
        spread = (known[currency] - known["USD"]) / 100.0
        excess[currency] = price.pct_change() + spread * days / 360.0

    table = pd.DataFrame(excess)[list(ASSET_CLASS)].loc[start:end].dropna()
    table.attrs["source"] = (
        "Federal Reserve H.15 (Treasury yields, T-bill) and H.10 (exchange rates), Nasdaq "
        "Composite, Nikkei 225, OECD 3-month interbank rates; all via FRED"
    )
    return table

"""Series of FRED, the database of the Federal Reserve Bank of St. Louis.

They are downloaded as CSV from https://fred.stlouisfed.org without an API key. The series of the
U.S. Energy Information Administration (EIA) and of the Board of Governors of the Federal Reserve
System are in the public domain; see the terms of use of FRED for the others.
"""

from __future__ import annotations

import io

import pandas as pd

from .cache import cache_dir, download

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

DESCRIPTIONS = {
    "DCOILWTICO": "WTI crude oil spot price, Cushing, USD per barrel (EIA via FRED)",
    "DCOILBRENTEU": "Brent crude oil spot price, Europe, USD per barrel (EIA via FRED)",
    "DHOILNYH": "No. 2 heating oil spot price, New York Harbor, USD per gallon (EIA via FRED)",
    "DHHNGSP": "Henry Hub natural gas spot price, USD per MMBtu (EIA via FRED)",
    "DGS10": "10-year Treasury constant-maturity yield, percent (Federal Reserve H.15 via FRED)",
}

# 3-month interbank rates, percent a year, monthly averages (OECD Main Economic Indicators).
INTERBANK = {
    "EUR": "IR3TIB01EZM156N",
    "USD": "IR3TIB01USM156N",
    "JPY": "IR3TIB01JPM156N",
    "GBP": "IR3TIB01GBM156N",
    "CHF": "IR3TIB01CHM156N",
    "SEK": "IR3TIB01SEM156N",
    "NOK": "IR3TIB01NOM156N",
    "CAD": "IR3TIB01CAM156N",
    "AUD": "IR3TIB01AUM156N",
    "NZD": "IR3TIB01NZM156N",
}
JAPAN_CALL_MONEY = "IRSTCI01JPM156N"  # before April 2002, when the interbank rate of Japan starts


def parse_csv(text: str) -> pd.Series:
    """A series from fredgraph.csv: dates, then values, where "." or a blank is a missing one."""
    frame = pd.read_csv(io.StringIO(text), na_values=[".", ""])
    dates, name = frame.columns[:2]
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy()
    index = pd.DatetimeIndex(pd.to_datetime(frame[dates]), name="date")
    return pd.Series(values, index=index, name=name).dropna().sort_index()


def series(names, start=None, end=None, refresh=False) -> pd.DataFrame:
    """Series by date, one column each, with the missing days as NaN."""
    columns = {}
    for name in names:
        path = cache_dir("fred") / f"{name}.csv"
        if refresh or not path.exists():
            download(FRED_URL.format(series=name), path)
        columns[name] = parse_csv(path.read_text(encoding="utf-8"))
    frame = pd.DataFrame(columns).loc[start:end]
    frame.attrs["source"] = "; ".join(DESCRIPTIONS.get(n, f"{n} (FRED)") for n in names)
    return frame


def interbank_rates(currencies) -> pd.DataFrame:
    """3-month interbank rates at the end of each month, percent a year, one column a currency."""
    names = [INTERBANK[c] for c in currencies]
    monthly = series([*names, JAPAN_CALL_MONEY]).resample("ME").last()
    rates = monthly[names].set_axis(list(currencies), axis=1)
    if "JPY" in rates:
        rates["JPY"] = rates["JPY"].fillna(monthly[JAPAN_CALL_MONEY])
    return rates

"""European Central Bank: reference exchange rates of the euro.

Units of foreign currency for one euro, since 4 January 1999:
https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip. Reuse is permitted with
acknowledgement of the source.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from .cache import cache_dir, download

FX_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"


def parse_fx_csv(text: str) -> pd.DataFrame:
    """Rates by day and currency from eurofxref-hist.csv, where "N/A" marks a missing value."""
    options = {"na_values": ["N/A"], "index_col": "Date", "parse_dates": ["Date"]}
    frame = pd.read_csv(io.StringIO(text), **options)
    frame = frame.loc[:, [c for c in frame.columns if c and not c.startswith("Unnamed")]]
    return frame.sort_index().astype(float)


def fx_rates(currencies, start=None, end=None, refresh=False) -> pd.DataFrame:
    """Reference rates of the chosen currencies, in units for one euro."""
    path = cache_dir("ecb") / "eurofxref-hist.zip"
    if refresh or not path.exists():
        download(FX_URL, path)
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        frame = parse_fx_csv(archive.read(name).decode("utf-8"))
    return frame.loc[start:end, list(currencies)].dropna(how="all")

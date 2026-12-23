"""U.S. Energy Information Administration: settlement prices of energy futures traded on NYMEX.

The series "Contract 1" to "Contract 4" are the prices of the four nearest contracts. They are
settlements of the exchange (CME Group): they are cached in `data/raw/eia/`, which Git ignores, and
the repository never redistributes them. The download needs a free API key, registered at
https://www.eia.gov/opendata/, in the environment variable EIA_API_KEY; the key is never saved.

The route and the identifiers follow the documentation of the API v2. The parser is tested on that
format, but the download has not been tried yet, because the environment in which the package was
written does not reach api.eia.gov: check the first one.
"""

from __future__ import annotations

import json
import os
import urllib.parse

import pandas as pd

from .cache import cache_dir, fetch, record_vintage

EIA_URL = "https://api.eia.gov/v2/{route}/data/"
PAGE = 5000  # records in a request

# Route and identifiers of the four nearest contracts, by root of the contract.
FUTURES = {
    "CL": ("petroleum/pri/fut", [f"RCLC{k}" for k in range(1, 5)]),
    "HO": ("petroleum/pri/fut", [f"EER_EPD2F_PE{k}_Y35NY_DPG" for k in range(1, 5)]),
    "RB": ("petroleum/pri/fut", [f"EER_EPMRR_PE{k}_Y35NY_DPG" for k in range(1, 5)]),
    "NG": ("natural-gas/pri/fut", [f"RNGC{k}" for k in range(1, 5)]),
}


def parse_json(text: str | bytes) -> pd.Series:
    """A series from a response of the API v2: records with a period and a value."""
    records = json.loads(text)["response"]["data"]
    frame = pd.DataFrame.from_records(records, columns=["period", "value"])
    index = pd.DatetimeIndex(pd.to_datetime(frame["period"]), name="date")
    values = pd.to_numeric(frame["value"], errors="coerce").to_numpy()
    series = pd.Series(values, index=index, name="value").dropna().sort_index()
    return series[~series.index.duplicated(keep="last")]


def _download(route: str, series: str, api_key: str, path) -> None:
    """Save all the pages of a series in one file."""
    query = {
        "api_key": api_key,
        "frequency": "daily",
        "data[0]": "value",
        "facets[series][]": series,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "length": PAGE,
    }
    records, complete = [], False
    while not complete:
        parameters = urllib.parse.urlencode(query | {"offset": len(records)})
        url = f"{EIA_URL.format(route=route)}?{parameters}"
        page = json.loads(fetch(url))["response"]["data"]
        records += page
        complete = len(page) < PAGE
    path.write_text(json.dumps({"response": {"data": records}}), encoding="utf-8")
    record_vintage(path, url)


def nearby_prices(root: str, api_key: str | None = None, refresh=False) -> pd.DataFrame:
    """Prices of the four nearest contracts by date, in the columns 1 to 4."""
    route, names = FUTURES[root]
    api_key = api_key or os.environ.get("EIA_API_KEY")
    columns = {}
    for k, name in enumerate(names, start=1):
        path = cache_dir("eia") / f"{name}.json"
        if refresh or not path.exists():
            if not api_key:
                raise RuntimeError("set EIA_API_KEY to download the prices of the EIA")
            _download(route, name, api_key, path)
        columns[k] = parse_json(path.read_text(encoding="utf-8"))
    panel = pd.DataFrame(columns)
    panel.attrs["source"] = (
        f"EIA, NYMEX futures settlement prices, contracts 1-4 ({', '.join(names)}); prices "
        "originate from CME Group"
    )
    return panel

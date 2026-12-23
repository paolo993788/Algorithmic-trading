"""Download the official data used by the notebooks, or list the files in the cache.

python -m backtest_engine.data              # download or refresh every series
python -m backtest_engine.data --manifest   # list the files with their vintages
"""

from __future__ import annotations

import argparse

from . import currencies, ecb, fred, markets, multi_asset
from .cache import cache_dir, manifest

SERIES = [
    "DCOILWTICO",
    "DCOILBRENTEU",
    "DHHNGSP",
    "VIXCLS",
    *markets.INDICES,
    "NIKKEI225",
    "DTB3",
    *(name for name, _ in multi_asset.TREASURIES.values()),
    *multi_asset.DOLLARS_PER_UNIT.values(),
    *multi_asset.UNITS_PER_DOLLAR.values(),
    *fred.INTERBANK.values(),
    fred.JAPAN_CALL_MONEY,
]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download the official data of the notebooks.")
    parser.add_argument("--manifest", action="store_true", help="only list the cached files")
    if parser.parse_args(argv).manifest:
        print(manifest().to_string(index=False))
        return
    tables = {
        "FRED series": fred.series(SERIES, refresh=True),
        "ECB reference rates": ecb.fx_rates(currencies.G10, refresh=True),
    }
    for name, table in tables.items():
        first, last = table.index[0], table.index[-1]
        print(f"{table.shape[1]} {name}: from {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    print(f"cached in {cache_dir('fred').parent}")


if __name__ == "__main__":
    main()

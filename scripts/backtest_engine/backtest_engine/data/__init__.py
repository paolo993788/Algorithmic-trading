"""Data of the studies, by source and by use.

- `fred`, `ecb`, `eia`: loaders of the official sources;
- `markets`: currencies, energy, Treasuries and stock indices;
- `currencies`: exchange rates and interest rates of the currency styles;
- `multi_asset`: excess returns of eleven assets for portfolio construction;
- `platform`: price bars exported from the trading platform;
- `synthetic`: random stand-ins with the same functions, for the tests and the offline mode;
- `cache`: folders of the downloaded files and records of their vintages.
"""

from . import synthetic
from .cache import cache_dir, manifest, repository_root
from .currencies import fx_panel
from .markets import index_closes, momentum_universe, vix, wti_brent
from .multi_asset import multi_asset_returns
from .platform import daily_bars, intraday_bars

__all__ = [
    "cache_dir",
    "daily_bars",
    "fx_panel",
    "index_closes",
    "intraday_bars",
    "manifest",
    "momentum_universe",
    "multi_asset_returns",
    "repository_root",
    "synthetic",
    "vix",
    "wti_brent",
]

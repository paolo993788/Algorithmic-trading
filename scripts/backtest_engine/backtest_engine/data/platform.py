"""Price bars exported from NinjaTrader or, without an export, simulated ones.

The exports go to `data/ninjatrader/`, which Git ignores, as `daily.Last.txt` and
`intraday.Last.txt`; `backtest_engine.ninjatrader.files` describes their format.
"""

from __future__ import annotations

import pandas as pd

from ..bars.sessions import restrict_to_session
from ..ninjatrader.files import read_bars
from . import synthetic
from .cache import repository_root


def _export(name: str):
    return repository_root() / "data" / "ninjatrader" / f"{name}.Last.txt"


def daily_bars() -> pd.DataFrame:
    """Daily bars."""
    path = _export("daily")
    return read_bars(path) if path.exists() else synthetic.daily_bars()


def intraday_bars() -> pd.DataFrame:
    """Intraday bars of the regular session, from 09:30 to 16:00."""
    path = _export("intraday")
    if not path.exists():
        return synthetic.intraday_bars()
    bars = read_bars(path)
    return restrict_to_session(bars, "09:30", "16:00")

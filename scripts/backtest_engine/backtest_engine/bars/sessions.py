"""Checks of price bars, trading sessions and bars built from closes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .instruments import round_to_tick

PRICES = ["open", "high", "low", "close"]


def check_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """The bars themselves, after checking their columns, their order and their prices."""
    missing = [c for c in PRICES if c not in bars.columns]
    if missing:
        raise ValueError(f"bars need the columns open, high, low, close; missing {missing}")
    if not bars.index.is_monotonic_increasing:
        raise ValueError("bars must be sorted by time")
    prices = bars[PRICES].to_numpy(dtype=float)
    if not np.isfinite(prices).all():
        raise ValueError("bar prices must be finite (drop or fill missing bars first)")
    opens, high, low, close = prices.T
    if (low > np.minimum(opens, close)).any() or (high < np.maximum(opens, close)).any():
        raise ValueError("each bar needs low <= min(open, close) and high >= max(open, close)")
    return bars


def _dates_and_times(index) -> tuple[pd.DatetimeIndex, pd.TimedeltaIndex]:
    """Calendar date and wall-clock time of day of each time stamp."""
    wall = pd.DatetimeIndex(index).tz_localize(None)
    dates = wall.normalize()
    return dates, wall - dates


def _time_of_day(text: str) -> pd.Timedelta:
    stamp = pd.Timestamp(text)
    return stamp - stamp.normalize()


def session_ids(index: pd.DatetimeIndex, session_start: str | None = None) -> np.ndarray:
    """Number of the session of each bar, which is its calendar date.

    Bars are stamped at their close, as in NinjaTrader. With `session_start`, for example "18:00"
    for CME Globex, the bars stamped after that time belong to the session of the next day.
    """
    dates, times = _dates_and_times(index)
    if session_start is not None:
        dates = dates + pd.to_timedelta((times > _time_of_day(session_start)).astype(int), unit="D")
    return pd.factorize(dates, sort=True)[0].astype(np.int64)


def restrict_to_session(bars: pd.DataFrame, start="09:30", end="16:00") -> pd.DataFrame:
    """Intraday bars of a regular session: those that close after `start` and up to `end`."""
    times = _dates_and_times(bars.index)[1]
    return bars.loc[(times > _time_of_day(start)) & (times <= _time_of_day(end))]


def first_bar_of_session(session: np.ndarray) -> np.ndarray:
    """Whether each bar is the first one of its session."""
    s = np.asarray(session)
    first = np.ones(s.size, dtype=bool)
    first[1:] = s[1:] != s[:-1]
    return first


def bars_from_closes(close: pd.Series, tick_size: float = 0.01) -> pd.DataFrame:
    """Bars from a series of closes: each opens at the previous close.

    They are meant for rules that trade at the closes only. Stops and targets inside these bars
    would fill unrealistically.
    """
    close = close.dropna()
    c = round_to_tick(close.to_numpy(dtype=float), tick_size)
    o = np.r_[c[0], c[:-1]]
    columns = {"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}
    frame = pd.DataFrame({**columns, "volume": 0.0}, index=close.index)
    frame.attrs["source"] = f"bars built from closes ({close.name}); opens equal previous closes"
    return frame

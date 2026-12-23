"""Nearby contracts and roll schedules.

The contract held after the close of a day is decided from the expiry calendar only, known years in
advance, and never from prices, so a roll schedule cannot look ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .contracts import us_exchange_holidays


def _kth_contract(dates, thresholds, codes, k: int, strict: bool) -> pd.Series:
    """The k-th contract whose threshold is on or after each date, or after it if `strict`."""
    if k < 1:
        raise ValueError("k must be at least 1")
    days, thresholds = (
        pd.DatetimeIndex(v).values.astype("datetime64[D]") for v in (dates, thresholds)
    )
    first = np.searchsorted(thresholds, days, side="right" if strict else "left")
    position = first + k - 1
    valid = position < len(codes)
    out = np.full(days.size, None, dtype=object)
    out[valid] = np.asarray(codes, dtype=object)[position[valid]]
    return pd.Series(out, index=pd.DatetimeIndex(dates), name="contract")


def nearby_contracts(dates, calendar: pd.DataFrame, k: int = 1) -> pd.Series:
    """Code of the k-th nearby contract on each date, the last trade date included."""
    return _kth_contract(dates, calendar["last_trade"], calendar.index, k, strict=False)


def roll_dates(calendar: pd.DataFrame, days_before: int = 5, holidays=None) -> pd.Series:
    """Date on which each contract is sold, `days_before` business days before the last trade."""
    if days_before < 0:
        raise ValueError("days_before must be non-negative")
    if holidays is None:
        years = calendar["last_trade"].dt.year
        holidays = us_exchange_holidays(int(years.min()) - 1, int(years.max()))
    last = calendar["last_trade"].values.astype("datetime64[D]")
    dates = np.busday_offset(last, -days_before, roll="backward", holidays=holidays)
    return pd.Series(pd.DatetimeIndex(dates), index=calendar.index, name="roll_date")


def roll_schedule(
    dates, calendar: pd.DataFrame, nearby: int = 1, days_before: int = 5, holidays=None
) -> pd.Series:
    """Contract held after the close of each date by a position in the `nearby`-th contract.

    Every contract is sold at the close of its roll date. With days_before = 0 the expiring contract
    is held to its final settlement.
    """
    thresholds = roll_dates(calendar, days_before, holidays)
    return _kth_contract(dates, thresholds, calendar.index, nearby, strict=True)

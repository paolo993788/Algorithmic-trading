"""Contract specifications, holidays of the exchange and expiry calendars.

An expiry calendar is a table indexed by contract code with the columns `year`, `month`, `delivery`
and `last_trade`, ordered by last trade date. Specifications and expiry rules: CME Group contract
specifications of the NYMEX contracts CL, HO, RB and NG.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

MONTH_CODES = "FGHJKMNQUVXZ"  # from January to December


# --------------------------------------------------------------------------- specifications


@dataclass(frozen=True)
class ContractSpec:
    """Specification of a futures contract."""

    root: str
    name: str
    multiplier: float  # units of the underlying in a contract
    unit: str
    tick: float  # smallest change of the price, in US dollars per unit
    expiry_rule: str  # see `last_trade_date`

    @property
    def tick_value(self) -> float:
        """US dollars for one tick of one contract."""
        return self.tick * self.multiplier


SPECS = {
    "CL": ContractSpec(
        "CL", "Light sweet crude oil (WTI), Cushing", 1_000.0, "barrels", 0.01, "before the 25th"
    ),
    "HO": ContractSpec(
        "HO", "NY Harbor ULSD (heating oil)", 42_000.0, "gallons", 0.0001, "last business day"
    ),
    "RB": ContractSpec(
        "RB", "RBOB gasoline, NY Harbor", 42_000.0, "gallons", 0.0001, "last business day"
    ),
    "NG": ContractSpec(
        "NG", "Henry Hub natural gas", 10_000.0, "MMBtu", 0.001, "third-last business day"
    ),
}


def contract_code(root: str, year: int, month: int) -> str:
    """Code of a contract, for example CLK2020 for May 2020."""
    return f"{root}{MONTH_CODES[month - 1]}{year}"


# --------------------------------------------------------------------------- exchange calendar


def easter_sunday(year: int) -> date:
    """Easter Sunday of the Gregorian calendar (Meeus, "Astronomical Algorithms")."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    n = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * n) // 451
    month, day = divmod(h + n - 7 * m + 114, 31)
    return date(year, month, day + 1)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th Monday (weekday 0), Tuesday (1) and so on of a month."""
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """The last Monday (weekday 0), Tuesday (1) and so on of a month."""
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    """Saturday holidays are observed on Friday, Sunday holidays on Monday."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def us_exchange_holidays(first_year: int, last_year: int, extra=()) -> np.ndarray:
    """Full-day holidays of the US exchanges (NYSE rules).

    New Year's Day (not observed on the preceding Friday when it falls on a Saturday), Martin Luther
    King Jr. Day (from 1998), Washington's Birthday, Good Friday, Memorial Day, Juneteenth (from
    2022), Independence Day, Labor Day, Thanksgiving and Christmas. The CME energy settlements
    follow these days; unscheduled closures, for example those of 11-14 September 2001, must be
    passed in `extra`. Differences between this approximation and the exchange show up as misaligned
    rolls, which `panels.roll_alignment` detects on real prices.
    """
    days = []
    for y in range(first_year, last_year + 1):
        new_year = date(y, 1, 1)
        if new_year.weekday() != 5:
            days.append(_observed(new_year))
        if y >= 1998:
            days.append(_nth_weekday(y, 1, 0, 3))
        good_friday = easter_sunday(y) - timedelta(days=2)
        days += [_nth_weekday(y, 2, 0, 3), good_friday, _last_weekday(y, 5, 0)]
        if y >= 2022:
            days.append(_observed(date(y, 6, 19)))
        days += [_observed(date(y, 7, 4)), _nth_weekday(y, 9, 0, 1)]
        days += [_nth_weekday(y, 11, 3, 4), _observed(date(y, 12, 25))]
    days += [pd.Timestamp(d).date() for d in extra]
    return np.array(sorted(set(days)), dtype="datetime64[D]")


def trading_days(start, end, holidays=None) -> pd.DatetimeIndex:
    """Business days of the exchange from `start` to `end`, included."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if holidays is None:
        holidays = us_exchange_holidays(start.year - 1, end.year + 1)
    days = pd.date_range(start.normalize(), end.normalize())
    return days[np.is_busday(days.values.astype("datetime64[D]"), holidays=holidays)]


def last_trade_date(root: str, year: int, month: int, holidays=None) -> pd.Timestamp:
    """Last trade date of the contract for delivery in a month, from the rule of the exchange.

    - CL: three business days before the 25th day of the month before delivery or, if that is not a
      business day, before the last business day preceding it.
    - HO, RB: last business day of the month before delivery.
    - NG: third-last business day of the month before delivery.
    """
    rule = SPECS[root].expiry_rule
    if holidays is None:
        holidays = us_exchange_holidays(year - 1, year)
    if rule == "before the 25th":
        prior_year, prior_month = (year - 1, 12) if month == 1 else (year, month - 1)
        day, offset, roll = date(prior_year, prior_month, 25), -3, "backward"
    else:
        day, roll = date(year, month, 1), "forward"
        offset = {"last business day": -1, "third-last business day": -3}[rule]
    return pd.Timestamp(np.busday_offset(day, offset, roll=roll, holidays=holidays))


def expiry_calendar(
    root: str, first_year: int, last_year: int, months=range(1, 13), holidays=None
) -> pd.DataFrame:
    """Contracts for delivery from January of `first_year` to December of `last_year`."""
    if holidays is None:
        holidays = us_exchange_holidays(first_year - 1, last_year)
    rows = {
        contract_code(root, year, month): {
            "year": year,
            "month": month,
            "delivery": pd.Timestamp(year, month, 1),
            "last_trade": last_trade_date(root, year, month, holidays),
        }
        for year in range(first_year, last_year + 1)
        for month in months
    }
    calendar = pd.DataFrame.from_dict(rows, orient="index").rename_axis("contract")
    calendar = calendar.sort_values("last_trade")
    if calendar["last_trade"].duplicated().any():
        raise ValueError("last trade dates must be different across contracts")
    return calendar

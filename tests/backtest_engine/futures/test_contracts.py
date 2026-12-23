"""Exchange calendar and last trade dates, against the published ones."""

import datetime as dt

import pandas as pd
import pytest

from backtest_engine.futures import contracts


def test_published_last_trade_dates():
    # WTI May 2020 expired on 21 April 2020, the day after it settled at -37.63; the June 2020
    # contract on 19 May 2020, one day earlier than the plain rule gives because 25 May 2020 was
    # Memorial Day.
    assert contracts.last_trade_date("CL", 2020, 5) == pd.Timestamp("2020-04-21")
    assert contracts.last_trade_date("CL", 2020, 6) == pd.Timestamp("2020-05-19")
    assert contracts.last_trade_date("CL", 2020, 2) == pd.Timestamp(
        "2020-01-21"
    )  # 25 Jan 2020 was a Saturday
    # Rule arithmetic for the other roots (May 2020 delivery).
    assert contracts.last_trade_date("NG", 2020, 5) == pd.Timestamp(
        "2020-04-28"
    )  # third-last business day of April
    assert contracts.last_trade_date("HO", 2020, 5) == pd.Timestamp(
        "2020-04-30"
    )  # last business day of April
    assert contracts.last_trade_date("RB", 2020, 5) == pd.Timestamp("2020-04-30")
    assert contracts.last_trade_date("CL", 2021, 1) == pd.Timestamp(
        "2020-12-21"
    )  # contract month January: prior year
    assert contracts.contract_code("CL", 2020, 5) == "CLK2020" and contracts.SPECS[
        "CL"
    ].tick_value == pytest.approx(10.0)


def test_exchange_holidays():
    h = set(pd.DatetimeIndex(contracts.us_exchange_holidays(2020, 2025)).date)
    assert (
        contracts.easter_sunday(2024) == pd.Timestamp("2024-03-31").date()
        and contracts.easter_sunday(2025) == pd.Timestamp("2025-04-20").date()
    )
    assert (
        pd.Timestamp("2020-04-10").date() in h and pd.Timestamp("2024-03-29").date() in h
    )  # Good Friday
    assert (
        pd.Timestamp("2022-06-20").date() in h and pd.Timestamp("2021-06-18").date() not in h
    )  # Juneteenth from 2022 (observed)
    assert pd.Timestamp("2020-07-03").date() in h  # 4 July 2020 was a Saturday
    assert pd.Timestamp("2021-12-31").date() not in h  # New Year 2022 on a Saturday
    assert (
        pd.Timestamp("2020-11-26").date() in h and pd.Timestamp("2020-05-25").date() in h
    )  # Thanksgiving, Memorial Day
    days = contracts.trading_days("2020-12-23", "2021-01-05")
    assert (
        pd.Timestamp("2020-12-25") not in days
        and pd.Timestamp("2021-01-01") not in days
        and len(days) == 8
    )


def test_calendar_is_ordered_by_last_trade_date():
    calendar = contracts.expiry_calendar("NG", 2020, 2021, months=(1, 6, 12))
    codes = ["NGF2020", "NGM2020", "NGZ2020", "NGF2021", "NGM2021", "NGZ2021"]
    assert calendar.index.tolist() == codes and calendar.index.name == "contract"
    assert calendar.loc["NGZ2020", "delivery"] == pd.Timestamp("2020-12-01")
    assert calendar["last_trade"].is_monotonic_increasing
    assert calendar.loc["NGF2020", "last_trade"] == contracts.last_trade_date("NG", 2020, 1)


def test_closures_that_are_not_in_the_calendar():
    closed = ["2001-09-11", "2001-09-12", "2001-09-13", "2001-09-14"]
    holidays = contracts.us_exchange_holidays(2001, 2001, extra=closed)
    days = contracts.trading_days("2001-09-10", "2001-09-17", holidays)
    assert days.tolist() == [pd.Timestamp("2001-09-10"), pd.Timestamp("2001-09-17")]
    assert dt.date(1997, 1, 20) not in contracts.us_exchange_holidays(1997, 1997).tolist()
    assert dt.date(1998, 1, 19) in contracts.us_exchange_holidays(1998, 1998).tolist()


def test_holidays_change_the_last_trade_date():
    closed = contracts.us_exchange_holidays(2020, 2020, extra=["2020-04-30"])
    assert contracts.last_trade_date("HO", 2020, 5, closed) == pd.Timestamp("2020-04-29")
    with pytest.raises(KeyError):
        contracts.last_trade_date("XX", 2020, 5)

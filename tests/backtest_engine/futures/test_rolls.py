"""Nearby contracts and roll schedules around a known expiry."""

import pandas as pd
import pytest

from backtest_engine.futures import contracts, rolls


def test_nearby_contracts_and_roll_schedule():
    cal = contracts.expiry_calendar("CL", 2020, 2021)
    ltd = cal.loc["CLK2020", "last_trade"]  # 2020-04-21
    dates = contracts.trading_days("2020-04-14", "2020-04-24")
    front = rolls.nearby_contracts(dates, cal, 1)
    assert (
        front[ltd] == "CLK2020" and front[pd.Timestamp("2020-04-22")] == "CLM2020"
    )  # expiring contract kept on its LTD
    assert rolls.nearby_contracts(dates, cal, 2)[ltd] == "CLM2020"
    held = rolls.roll_schedule(dates, cal, nearby=1, days_before=3)  # roll at the close of 16 April
    assert (
        held[pd.Timestamp("2020-04-15")] == "CLK2020"
        and held[pd.Timestamp("2020-04-16")] == "CLM2020"
    )
    out = rolls.roll_dates(cal, days_before=3)
    assert out["CLK2020"] == pd.Timestamp("2020-04-16")
    held2 = rolls.roll_schedule(dates, cal, nearby=2, days_before=3)
    assert (
        held2[pd.Timestamp("2020-04-15")] == "CLM2020"
        and held2[pd.Timestamp("2020-04-16")] == "CLN2020"
    )
    assert (
        rolls.roll_schedule(dates, cal, nearby=1, days_before=0)[ltd] == "CLM2020"
    )  # out at the final settlement


def test_dates_after_the_last_contract_have_none():
    calendar = contracts.expiry_calendar("CL", 2020, 2020)
    last = calendar["last_trade"].iloc[-1]
    codes = rolls.nearby_contracts([last, last + pd.Timedelta(days=1)], calendar, 1)
    assert codes.iloc[0] == "CLZ2020" and pd.isna(codes.iloc[1])
    with pytest.raises(ValueError):
        rolls.nearby_contracts([last], calendar, 0)
    with pytest.raises(ValueError):
        rolls.roll_dates(calendar, days_before=-1)

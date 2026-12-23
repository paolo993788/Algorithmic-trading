"""Checks of the bars, sessions by the wall clock and bars built from closes."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.bars import sessions


def test_check_bars():
    good = pd.DataFrame(
        {"open": [10.0, 11.0], "high": [12.0, 11.0], "low": [9.0, 10.0], "close": [11.0, 10.0]},
        index=pd.bdate_range("2024-01-01", periods=2),
    )
    assert sessions.check_bars(good) is good
    wrong = [("high", 10.5), ("low", 10.5), ("open", 12.5), ("close", 8.5), ("open", np.nan)]
    for column, value in wrong:
        bad = good.copy()
        bad.loc[bad.index[0], column] = value
        with pytest.raises(ValueError):
            sessions.check_bars(bad)
    for bad in (good.iloc[::-1], good.drop(columns="low")):
        with pytest.raises(ValueError):
            sessions.check_bars(bad)


def test_session_ids_and_rth_filter():
    idx = pd.DatetimeIndex([
        "2024-01-02 09:35",
        "2024-01-02 16:00",
        "2024-01-02 18:00",
        "2024-01-02 18:05",
        "2024-01-03 09:35",
        "2024-01-03 16:00",
    ])  # 18:00: last bar of the old session
    np.testing.assert_array_equal(sessions.session_ids(idx), [0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(
        sessions.session_ids(idx, session_start="18:00"), [0, 0, 0, 1, 1, 1]
    )
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    kept = sessions.restrict_to_session(bars, "09:30", "16:00")
    assert list(kept.index.strftime("%H:%M")) == ["09:35", "16:00", "09:35", "16:00"]
    first = sessions.first_bar_of_session(np.array([0, 0, 1, 1, 2]))
    assert first.tolist() == [True, False, True, False, True]


def test_sessions_follow_the_wall_clock_in_a_time_zone():
    # The clocks change on 10 March 2024: 18:05 is one hour earlier in elapsed time since midnight.
    idx = pd.DatetimeIndex([
        "2024-03-08 17:55",
        "2024-03-08 18:05",
        "2024-03-10 17:55",
        "2024-03-10 18:05",
        "2024-03-11 09:30",
        "2024-03-11 09:35",
    ])
    local = idx.tz_localize("America/New_York")
    for stamps in (idx, local):
        np.testing.assert_array_equal(
            sessions.session_ids(stamps, session_start="18:00"), [0, 1, 2, 3, 3, 3]
        )
        bars = pd.DataFrame({"close": 1.0}, index=stamps)
        assert list(sessions.restrict_to_session(bars, "09:30", "17:55").index) == list(
            stamps[[0, 2, 5]]
        )


def test_bars_from_closes_open_at_the_close_before():
    days = pd.bdate_range("2020-01-01", periods=5)
    closes = pd.Series([100.0, 101.004, np.nan, 99.5, 102.0], index=days, name="x")
    bars = sessions.bars_from_closes(closes)
    assert bars.index.equals(days[[0, 1, 3, 4]])
    np.testing.assert_allclose(bars["close"], [100.0, 101.0, 99.5, 102.0])
    np.testing.assert_allclose(bars["open"], [100.0, 100.0, 101.0, 99.5])
    np.testing.assert_allclose(bars["high"], [100.0, 101.0, 101.0, 102.0])
    np.testing.assert_allclose(bars["low"], [100.0, 100.0, 99.5, 99.5])
    assert sessions.check_bars(bars) is bars

"""Files of the platform: bars, numbers, dates and trade lists."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.bars import engine, plans, simulation
from backtest_engine.bars.instruments import INSTRUMENTS
from backtest_engine.bars.sessions import PRICES
from backtest_engine.ninjatrader import files


def test_export_round_trip_daily_and_minute(tmp_path):
    daily = simulation.daily_bars(n=30, seed=2)
    path = files.write_bars(daily, tmp_path / "SYN.Last.txt")
    text = path.read_text().splitlines()
    assert text[0].count(";") == 5 and len(text[0].split(";")[0]) == 8  # yyyyMMdd;o;h;l;c;v
    back = files.read_bars(path)
    pd.testing.assert_frame_equal(back[PRICES], daily[PRICES], check_freq=False)
    intraday = simulation.intraday_bars(n_days=2, seed=2)
    path = files.write_bars(intraday, tmp_path / "ES 03-24.Last.txt")
    line = path.read_text().splitlines()[0]
    assert line.startswith("20180102 093500;")  # stamped at the bar's close
    back = files.read_bars(path)
    pd.testing.assert_frame_equal(back[PRICES], intraday[PRICES], check_freq=False)
    # Duplicated stamps keep the last line; ticks and malformed lines are rejected.
    path.write_text(line + "\n\n" + line.replace(";0", ";0") + "1\n")  # a larger volume
    assert len(files.read_bars(path)) == 1
    assert files.read_bars(path)["volume"].iloc[0] > intraday["volume"].iloc[0]
    (tmp_path / "bad.txt").write_text("20180102 093500 0000000;1;2;3;4\n")
    with pytest.raises(ValueError):
        files.read_bars(tmp_path / "bad.txt")


def test_prices_above_ten_thousand_keep_their_ticks(tmp_path):
    bars = simulation.daily_bars(n=20, level=18_450.0, tick_size=0.25)
    back = files.read_bars(files.write_bars(bars, tmp_path / "NQ.txt"))
    np.testing.assert_array_equal(back[PRICES], bars[PRICES])


def test_time_zone_and_malformed_stamps(tmp_path):
    path = tmp_path / "bars.txt"
    path.write_text("20240102 093500;1;2;0.5;1.5;10\n", encoding="utf-8-sig")
    bars = files.read_bars(path, tz="America/New_York")
    assert bars.index[0] == pd.Timestamp("2024-01-02 09:35", tz="America/New_York")
    assert bars["volume"].tolist() == [10.0] and "bars.txt" in bars.attrs["source"]
    path.write_text("2024-01-02;1;2;0.5;1.5;10\n")
    with pytest.raises(ValueError, match=":1: unrecognised time stamp"):
        files.read_bars(path)


def test_money_parsing():
    assert files._parse_money("$1,234.50") == 1234.5
    assert files._parse_money("($329.10)") == -329.1
    assert files._parse_money("-329,10 €") == -329.1
    assert files._parse_money("1.234,50") == 1234.5
    assert files._parse_money("2") == 2.0
    assert files._parse_money("1,234") == 1234.0  # thousands, not decimals
    assert np.isnan(files._parse_money(""))


@pytest.mark.parametrize(
    "text, day_first",
    [
        ("02/03/2024 09:35:00 AM", False),
        ("03/02/2024 09:35:00", True),
        ("2024-02-03 09:35:00", True),
    ],
)
def test_regional_dates(text, day_first):
    assert files._parse_times(pd.Series([text]), day_first)[0] == pd.Timestamp("2024-02-03 09:35")


def test_trade_list_round_trip(tmp_path):
    bars, inst = simulation.daily_bars(n=400, seed=3), INSTRUMENTS["ES"]
    trades = engine.run(bars, plans.donchian_breakout(bars, inst), inst).trades
    path = files.write_trades(trades, tmp_path / "trades.csv", inst, "BtDonchianBreakout")
    back = files.read_trades(path)
    assert set(back["side"]) == {1, -1} and back["strategy"].unique() == ["BtDonchianBreakout"]
    same = ["side", "qty", "entry_time", "exit_time", "bars"]
    pd.testing.assert_frame_equal(back[same], trades[same], check_dtype=False)
    for name in ("entry_price", "exit_price", "pnl", "commission"):
        np.testing.assert_allclose(back[name], trades[name], atol=0.005)
    np.testing.assert_allclose(back["mae"], trades["mae"] * inst.point_value, atol=0.005)


def test_trades_are_sorted_and_unknown_sides_are_zero(tmp_path):
    path = tmp_path / "trades.csv"
    path.write_text(
        "Trade-#;Market pos.;Qty;Entry price;Exit price;Entry time;Exit time;Profit;Commission\n"
        "7;Short;2;10,5;9,5;05/01/2024 10:00:00;05/01/2024 11:00:00;90,00;10\n"
        "3;Flat;1;10,5;9,5;04/01/2024 10:00:00;04/01/2024 11:00:00;-1,00;0\n"
    )
    trades = files.read_trades(path, day_first=True)
    assert trades.index.tolist() == [3, 7] and trades["side"].tolist() == [0, -1]
    assert trades["entry_price"].tolist() == [10.5, 10.5] and "bars" not in trades
    assert trades["entry_time"].iloc[1] == pd.Timestamp("2024-01-05 10:00")

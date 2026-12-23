"""Order plans: prices on the right side of the market, signals, timing and no look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.bars import engine, indicators, plans, sessions, simulation
from backtest_engine.bars.instruments import INSTRUMENTS, round_to_tick


@pytest.fixture(scope="module")
def daily():
    return simulation.daily_bars(n=1500, seed=11)


def make_plans(bars, inst):
    session = sessions.session_ids(bars.index)
    return {
        "donchian": plans.donchian_breakout(
            bars, inst, entry_period=20, exit_period=10, risk_per_trade=1000.0
        ),
        "rsi2": plans.rsi2(bars, short=True),
        "tom": plans.turn_of_month(bars),
        "orb": plans.opening_range_breakout(bars, inst, session),
    }


def test_plans_have_no_look_ahead(daily):
    inst = INSTRUMENTS["ES"]
    shocked = daily.copy()
    shocked.iloc[1000:, :4] *= 1.3
    base, after = make_plans(daily, inst), make_plans(shocked, inst)
    for name in base:
        pd.testing.assert_frame_equal(
            base[name].iloc[:1000], after[name].iloc[:1000], check_dtype=False
        )
        r0, r1 = engine.run(daily, base[name], inst), engine.run(shocked, after[name], inst)
        pd.testing.assert_series_equal(r0.pnl.iloc[:1000], r1.pnl.iloc[:1000])


def test_donchian_orders_are_on_the_right_side_and_ticks(daily):
    inst = INSTRUMENTS["ES"]
    plan = plans.donchian_breakout(
        daily, inst, entry_period=20, exit_period=10, atr_period=20, stop_atr=2.0
    )
    active = plan["long_type"] != 0
    assert active.sum() == len(daily) - 20  # warm-up of max(entry, atr) bars
    assert (plan.loc[active, "long_price"] > daily.loc[active, "close"]).all()
    assert (plan.loc[active, "short_price"] < daily.loc[active, "close"]).all()
    assert (plan.loc[active, "long_stop"] < daily.loc[active, "close"]).all()
    assert (plan.loc[active, "short_stop"] > daily.loc[active, "close"]).all()
    for col in ("long_price", "short_price", "long_stop", "short_stop", "long_stop_offset"):
        np.testing.assert_allclose(np.round(plan[col] / 0.25) * 0.25, plan[col], atol=1e-9)
    assert (plan["long_stop_offset"] >= 0.25).all()
    res = engine.run(daily, plan, inst)
    assert set(res.trades["exit_reason"]) <= {"stop", "reversal", "end of data"}
    # The loss at the ATR stop never exceeds the offset plus the slippage, unless the exit bar
    # opened beyond the stop, in which case the exit is at that open (with slippage).
    stopped = res.trades[res.trades["exit_reason"] == "stop"]
    loss_points = stopped["side"] * (stopped["entry_price"] - stopped["exit_price"])
    offsets = plan["long_stop_offset"].to_numpy()[stopped["entry_bar"].to_numpy() - 1]
    gapped_open = daily["open"].to_numpy()[stopped["exit_bar"].to_numpy()] - stopped["side"] * 0.25
    within = loss_points <= offsets + 0.25 + 1e-9
    assert (within | np.isclose(stopped["exit_price"], gapped_open)).all()
    assert (~within).sum() > 0  # gaps through the stop do happen on these bars


def test_donchian_profits_on_strong_trends_and_reverses():
    trending = simulation.daily_bars(n=3000, seed=7, trend_sharpe=3.0, annual_vol=0.15)
    inst = INSTRUMENTS["index"]
    plan = plans.donchian_breakout(trending, inst, entry_period=20, exit_period=40)
    res = engine.run(trending, plan, inst)
    assert engine.trade_statistics(res)["annual Sharpe (daily P&L)"] > 1.0
    assert (
        res.trades["exit_reason"] == "reversal"
    ).sum() > 0  # an exit channel wider than the entry channel reverses


def test_rsi2_rules(daily):
    inst = INSTRUMENTS["index"]
    plan = plans.rsi2(daily, rsi_period=2, entry_level=10.0, exit_ma=5, trend_ma=200)
    c = daily["close"].to_numpy()
    rsi, trend, fast = indicators.rsi(c, 2), indicators.sma(c, 200), indicators.sma(c, 5)
    expect_entry = (c > trend) & (rsi < 10.0)
    expect_entry[:200] = False
    np.testing.assert_array_equal(plan["long_type"].to_numpy() == 1, expect_entry)
    expect_exit = c > fast
    expect_exit[:200] = False
    np.testing.assert_array_equal(plan["long_exit"].to_numpy() == 1, expect_exit)
    res = engine.run(daily, plan, inst)
    assert (res.trades["exit_reason"] != "stop").all() and len(res.trades) > 5
    # Every entry fill is at the open of the bar after a signal bar, and the position is never
    # short.
    assert (res.position >= 0).all()
    assert all(plan["long_type"].iloc[b - 1] == 1 for b in res.trades["entry_bar"])


def test_donchian_levels_come_from_the_channels(daily):
    inst = INSTRUMENTS["ES"]
    plan = plans.donchian_breakout(daily, inst, entry_period=30, exit_period=10, stop_atr=1.5)
    t, tick = 400, 0.25
    entry, trail = daily.iloc[t - 29 : t + 1], daily.iloc[t - 9 : t + 1]
    close = round_to_tick(daily["close"].iloc[t], tick)
    row = plan.iloc[t]
    assert row["long_price"] == round_to_tick(entry["high"].max(), tick) + tick
    assert row["short_price"] == round_to_tick(entry["low"].min(), tick) - tick
    assert row["long_stop"] == min(round_to_tick(trail["low"].min(), tick), close - tick)
    assert row["short_stop"] == max(round_to_tick(trail["high"].max(), tick), close + tick)
    atr = indicators.atr(daily["high"], daily["low"], daily["close"], 20)[t]
    assert row["long_stop_offset"] == row["short_stop_offset"] == round_to_tick(1.5 * atr, tick)


def test_contracts_keep_the_loss_at_the_stop_within_the_risk(daily):
    inst = INSTRUMENTS["ES"]
    plan = plans.donchian_breakout(daily, inst, risk_per_trade=200.0)
    loss = plan["long_stop_offset"] * inst.point_value
    contracts = plan["long_qty"]
    assert (contracts == plan["short_qty"]).all() and contracts.min() == 1 and contracts.max() > 1
    several = contracts > 1
    assert (contracts * loss)[several].max() <= 200.0
    assert ((contracts + 1) * loss).min() > 200.0  # one more contract would lose more
    assert (plans.donchian_breakout(daily, inst, qty=3)["long_qty"] == 3).all()


def test_rsi2_short_side_is_the_mirror_image(daily):
    plan = plans.rsi2(daily, entry_level=15.0, qty=2, short=True)
    close = daily["close"].to_numpy()
    rsi, trend, fast = (indicators.rsi(close, 2), *(indicators.sma(close, n) for n in (200, 5)))
    ready = np.arange(len(close)) >= 200
    np.testing.assert_array_equal(plan["short_type"], ready & (close < trend) & (rsi > 85.0))
    np.testing.assert_array_equal(plan["short_exit"], ready & (close < fast))
    assert (plan[["long_qty", "short_qty"]] == 2).all(axis=None)
    assert (plans.rsi2(daily)[["short_type", "short_exit"]] == 0).all(axis=None)


def test_next_weekday():
    days = pd.date_range("2024-05-31", periods=4)  # Friday to Monday
    assert list(plans.next_weekday(days).strftime("%d")) == ["03", "03", "03", "04"]
    assert list(plans.next_weekday(days, 6).strftime("%d")) == ["10", "10", "10", "11"]
    assert plans.next_weekday(days, 0).equals(days)


@pytest.mark.parametrize("days_before, days_after", [(0, 1), (1, 3), (4, 2)])
def test_turn_of_month_plan_matches_a_daily_count(daily, days_before, days_after):
    bars = daily[np.random.default_rng(12).random(len(daily)) > 0.05]  # holidays
    plan = plans.turn_of_month(bars, days_before, days_after)
    count = 0
    for t, day in enumerate(bars.index):
        count = count + 1 if t and day.month == bars.index[t - 1].month else 1
        later = [
            d for d in pd.date_range(day + pd.Timedelta(days=1), periods=20) if d.weekday() < 5
        ]
        left = sum(d.month == day.month for d in later)  # weekdays left in the month
        enter = left == days_before or (count == 1 and days_before > 0)
        assert plan["long_exit"].iloc[t] == (count == days_after)
        assert plan["long_type"].iloc[t] == (enter and count != days_after)


def test_turn_of_month_calendar(daily):
    inst = INSTRUMENTS["index"]
    plan = plans.turn_of_month(daily, days_before=1, days_after=3)
    res = engine.run(daily, plan, inst)
    trades = res.trades[res.trades["exit_reason"] == "market exit"]
    # Entries fill at the open of the last weekday of a month (or, after a holiday, the second bar
    # of the new month); exits at the open of the fourth trading day of the next month.
    for _, tr in trades.iterrows():
        entry, exit_ = tr["entry_time"], tr["exit_time"]
        last_weekday = plans.next_weekday([entry]).month[0] != entry.month
        second_bar = (
            entry.day <= 4
            and daily.index.get_loc(entry) > 0
            and daily.index[daily.index.get_loc(entry) - 1].month == entry.month
        )
        assert last_weekday or second_bar
        month_bars = daily.index[
            (daily.index.year == exit_.year) & (daily.index.month == exit_.month)
        ]
        assert month_bars[3] == exit_
    assert len(trades) >= 60  # about one per month over 1,500 business days


def test_opening_range_breakout_rules_power_and_fill_optimism():
    inst = INSTRUMENTS["ES"].with_(exit_on_session_close=True, commission=0.0, slippage_ticks=0.0)
    sharpes = {}
    for persistence in (0.0, 1.5):
        bars = simulation.intraday_bars(n_days=400, seed=5, opening_drift_persistence=persistence)
        session = sessions.session_ids(bars.index)
        plan = plans.opening_range_breakout(bars, inst, session, r_multiple=10.0)
        res = engine.run(bars, plan, inst, session)
        assert set(res.trades["exit_reason"]) <= {"stop", "target", "session close"}
        # One trade per session at most, entered at the open of the second bar and never carried
        # overnight.
        assert res.trades["entry_bar"].map(lambda b: session[b]).is_unique
        assert (
            sessions.first_bar_of_session(session)[res.trades["entry_bar"].to_numpy() - 1]
        ).all()
        assert (session[res.trades["entry_bar"]] == session[res.trades["exit_bar"]]).all()
        assert (res.position.groupby(session).last() == 0).all()
        sharpes[persistence] = engine.trade_statistics(res)["annual Sharpe (daily P&L)"]
    # Power: a synthetic intraday momentum is picked up.
    assert sharpes[1.5] > sharpes[0.0] + 1.0
    # Stops sit at the first bar's extreme and the target at the R multiple of the close-to-stop
    # distance.
    first = bars[sessions.first_bar_of_session(session)]
    up = first[first["close"] > first["open"]]
    rows = plan.loc[up.index]
    np.testing.assert_allclose(rows["long_stop"], up["low"])
    np.testing.assert_allclose(
        rows["long_target"], round_to_tick(up["close"] + 10 * (up["close"] - up["low"]), 0.25)
    )
    # Fill optimism: on a martingale, filling stop orders at the stop price (the platform's Standard
    # resolution) ignores the jump through the stop, so the null result improves as the simulated
    # path gets coarser and worsens with slippage. The notebook quantifies it; here the direction is
    # checked on one seed.
    null = {}
    for steps in (10, 50):
        bars = simulation.intraday_bars(n_days=300, seed=8, steps_per_bar=steps)
        session = sessions.session_ids(bars.index)
        plan = plans.opening_range_breakout(bars, inst, session, r_multiple=10.0)
        for slip in (0.0, 2.0):
            res = engine.run(bars, plan, inst.with_(slippage_ticks=slip), session)
            null[(steps, slip)] = engine.trade_statistics(res)["net profit"]
    assert null[(10, 2.0)] < null[(10, 0.0)] and null[(50, 2.0)] < null[(50, 0.0)]
    assert null[(50, 0.0)] < null[(10, 0.0)]


def test_opening_range_skips_narrow_and_unchanged_bars():
    stamps = pd.DatetimeIndex([f"2024-01-0{d} {h}" for d in (2, 3, 4) for h in ("09:35", "09:40")])
    first = [(100, 101, 99, 100.5), (100, 101, 99, 100), (100, 100.25, 100, 100.25)]
    rows = [
        row for bar in first for row in (bar, (100, 101, 99, 100))
    ]  # three sessions of two bars
    bars = pd.DataFrame(rows, columns=sessions.PRICES, index=stamps, dtype=float)
    session = sessions.session_ids(stamps)
    plan = plans.opening_range_breakout(bars, INSTRUMENTS["ES"], session, 2.0, min_range_ticks=2)
    assert plan["long_type"].tolist() == [1, 0, 0, 0, 0, 0] and (plan["short_type"] == 0).all()
    assert plan["long_stop"].tolist()[:2] == [99.0, 99.0]  # kept until the session ends
    assert (
        plan["long_target"].tolist()[:2] == [103.5, 103.5]
        and plan["long_stop"].iloc[2:].isna().all()
    )
    with pytest.raises(ValueError, match="session"):
        plans.opening_range_breakout(bars, INSTRUMENTS["ES"], session[:-1])

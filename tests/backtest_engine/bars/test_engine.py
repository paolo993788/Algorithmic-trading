"""Bar engine: fill rules computed by hand, reference implementation and accounting."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import require_cpp
from backtest_engine.bars import engine, plans, sessions
from backtest_engine.bars.instruments import Instrument
from backtest_engine.reference.bars import bar_backtest

core = require_cpp()

INDEX = Instrument("index", point_value=1.0, tick_size=0.01)


def frame(rows, start="2020-01-01"):
    """Bars from (open, high, low, close) rows."""
    idx = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def plan_with(bars, **columns):
    """An empty plan with some columns filled."""
    plan = plans.empty_plan(bars.index)
    for col, values in columns.items():
        plan[col] = values
    return plan


def random_bars(n, seed):
    """Arrays of open, high, low and close."""
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    o = c.copy()
    o[1:] = c[:-1] + rng.normal(0, 0.5, n - 1)
    h = np.maximum(o, c) + np.abs(rng.normal(0, 0.8, n))
    low = np.minimum(o, c) - np.abs(rng.normal(0, 0.8, n))
    return tuple(np.round(v, 2) for v in (o, h, low, c))


def random_plan(n, seed, c):
    """Random orders of every type around the closes."""
    rng = np.random.default_rng(seed)
    p = {}
    for side, sgn in (("long", 1), ("short", -1)):
        p[f"{side}_type"] = rng.choice([0, 0, 1, 2, 3], n).astype(np.int32)
        p[f"{side}_price"] = np.round(c + rng.normal(0, 1.5, n), 2)
        p[f"{side}_qty"] = rng.integers(1, 3, n).astype(np.int32)
        p[f"{side}_stop"] = np.where(
            rng.random(n) < 0.7, np.round(c - sgn * np.abs(rng.normal(1, 1, n)), 2), np.nan
        )
        p[f"{side}_target"] = np.where(
            rng.random(n) < 0.7, np.round(c + sgn * np.abs(rng.normal(1, 1, n)), 2), np.nan
        )
        p[f"{side}_stop_offset"] = np.where(
            rng.random(n) < 0.5, np.round(np.abs(rng.normal(1.5, 0.5, n)), 2), np.nan
        )
        p[f"{side}_exit"] = (rng.random(n) < 0.15).astype(np.uint8)
    return p


def random_frame(n, seed):
    """The same random bars as a table."""
    return pd.DataFrame(
        dict(zip(sessions.PRICES, random_bars(n, seed))),
        index=pd.bdate_range("2010-01-01", periods=n),
    )


# --------------------------------------------------------------------------- reference


@pytest.mark.parametrize("limit_on_touch", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_reference_on_random_plans(seed, limit_on_touch):
    n = 1500
    prices = random_bars(n, seed)
    session = (np.arange(n) // 7).astype(np.int64)
    plan = random_plan(n, 100 + seed, prices[-1])
    inst = {
        "point_value": 50.0,
        "tick_size": 0.01,
        "commission": 2.05,
        "slippage_ticks": 1.0,
        "limit_on_touch": limit_on_touch,
        "exit_on_session_close": True,
    }
    cpp = core.bar_backtest(*prices, session, plan, inst)
    ref = bar_backtest(*prices, session, plan, inst)
    np.testing.assert_allclose(cpp["pnl"], ref["pnl"], rtol=1e-12, atol=1e-9)
    assert (cpp["position"] == ref["position"]).all()
    assert len(cpp["trades"]["pnl"]) == len(ref["trades"]) > 300
    columns = "entry_bar exit_bar side qty entry_price exit_price pnl mae mfe exit_reason".split()
    for key in columns:
        np.testing.assert_allclose(
            cpp["trades"][key], [t[key] for t in ref["trades"]], rtol=1e-12, atol=1e-9, err_msg=key
        )
    assert cpp["n_fills"] == ref["n_fills"]
    # Every exit reason occurs (stop, target, market exit, session close, reversal).
    assert set(np.unique(cpp["trades"]["exit_reason"])) >= {1, 2, 3, 4, 5}
    # Accounting: the sum of trade P&L equals the sum of bar P&L once everything is closed.
    assert cpp["trades"]["pnl"].sum() == pytest.approx(cpp["pnl"].sum(), abs=1e-6)


# --------------------------------------------------------------------------- fills by hand


def test_market_entry_and_exit_with_slippage_and_commission():
    bars = frame([
        (100, 101, 99, 100),
        (100.5, 102, 100, 101.5),
        (101, 103, 100.5, 102),
        (102, 102.5, 101, 101.5),
    ])
    plan = plan_with(bars, long_type=[1, 0, 0, 0], long_exit=[0, 0, 1, 0])
    inst = Instrument("ES", point_value=50.0, tick_size=0.25, commission=2.0, slippage_ticks=1.0)
    res = engine.run(bars, plan, inst)
    tr = res.trades
    assert len(tr) == 1
    assert tr.loc[1, "entry_price"] == 100.75  # next open + 1 tick
    assert tr.loc[1, "exit_price"] == 101.75  # open of the bar after the exit decision, - 1 tick
    assert (
        tr.loc[1, "entry_bar"] == 1
        and tr.loc[1, "exit_bar"] == 3
        and tr.loc[1, "exit_reason"] == "market exit"
    )
    assert tr.loc[1, "pnl"] == pytest.approx(50.0 * (101.75 - 100.75) - 4.0)
    # Per-bar P&L: mark to market on closes, with the fills and the commissions on their bars.
    np.testing.assert_allclose(
        res.pnl.to_numpy(),
        [0.0, 50 * (101.5 - 100.75) - 2.0, 50 * (102 - 101.5), 50 * (101.75 - 102) - 2.0],
    )
    assert list(res.position) == [0, 1, 1, 0]


def test_stop_entry_fills_at_stop_price_or_at_a_gapped_open():
    bars = frame([(100, 101, 99, 100), (100, 102, 99.5, 101), (103, 104, 102.5, 103.5)])
    plan = plan_with(bars, long_type=[2, 0, 0], long_price=[101.5, np.nan, np.nan])
    res = engine.run(bars, plan, INDEX)
    assert res.trades.loc[1, "entry_price"] == 101.5 and res.trades.loc[1, "entry_bar"] == 1
    plan = plan_with(bars, long_type=[0, 2, 0], long_price=[np.nan, 102.0, np.nan])
    res = engine.run(bars, plan, INDEX)
    assert res.trades.loc[1, "entry_price"] == 103.0  # opened beyond the stop: filled at the open
    # A stop the bar never reaches is not filled, and the order expires with the bar.
    plan = plan_with(bars, long_type=[2, 0, 0], long_price=[102.5, np.nan, np.nan])
    assert len(engine.run(bars, plan, INDEX).trades) == 0


def test_limit_entry_needs_a_trade_through_unless_on_touch():
    bars = frame([(100, 101, 99, 100), (100, 101, 99.0, 100.5), (101, 102, 100.5, 101.5)])
    plan = plan_with(
        bars, long_type=[3, 0, 0], long_price=[99.0, np.nan, np.nan]
    )  # the low touches 99.0 exactly
    assert len(engine.run(bars, plan, INDEX).trades) == 0
    res = engine.run(bars, plan, INDEX.with_(limit_on_touch=True))
    assert res.trades.loc[1, "entry_price"] == 99.0
    plan = plan_with(bars, long_type=[3, 0, 0], long_price=[99.5, np.nan, np.nan])  # traded through
    assert engine.run(bars, plan, INDEX).trades.loc[1, "entry_price"] == 99.5
    plan = plan_with(
        bars, long_type=[3, 0, 0], long_price=[100.5, np.nan, np.nan]
    )  # opens below the limit
    assert engine.run(bars, plan, INDEX).trades.loc[1, "entry_price"] == 100.0


def test_intrabar_path_decides_between_stop_and_target():
    # Bar 1 opens at 100 with high 103 and low 97: both a stop at 98 and a target at 102 are
    # reached.
    high_first = frame([
        (100, 101, 99, 100),
        (100, 103, 97, 100),
        (100, 101, 99, 100),
    ])  # open closer to the high
    high_first.loc[high_first.index[1], "open"] = 101.0  # H - O = 2 < O - L = 4
    low_first = high_first.copy()
    low_first.loc[low_first.index[1], "open"] = 99.0  # H - O = 4 > O - L = 2
    plan = plan_with(
        high_first,
        long_type=[1, 0, 0],
        long_stop=[98.0, np.nan, np.nan],
        long_target=[102.0, np.nan, np.nan],
    )
    assert engine.run(high_first, plan, INDEX).trades.loc[1, "exit_reason"] == "target"
    assert engine.run(high_first, plan, INDEX).trades.loc[1, "exit_price"] == 102.0
    assert engine.run(low_first, plan, INDEX).trades.loc[1, "exit_reason"] == "stop"
    assert engine.run(low_first, plan, INDEX).trades.loc[1, "exit_price"] == 98.0
    # A target at the bar's high is only touched, so it fills only with limit_on_touch.
    plan = plan_with(high_first, long_type=[1, 0, 0], long_target=[103.0, np.nan, np.nan])
    assert engine.run(high_first, plan, INDEX).trades.loc[1, "exit_reason"] == "end of data"
    assert (
        engine.run(high_first, plan, INDEX.with_(limit_on_touch=True)).trades.loc[1, "exit_reason"]
        == "target"
    )


def test_protective_stop_gap_and_entry_bar_rule():
    bars = frame([(100, 101, 99, 100), (100, 101, 99, 100), (96, 97, 95, 96), (96, 97, 95, 96)])
    # Held position: the bar opens below the stop -> filled at the open (with slippage).
    plan = plan_with(bars, long_type=[1, 0, 0, 0], long_stop=[np.nan, 98.0, 98.0, np.nan])
    res = engine.run(bars, plan, INDEX.with_(slippage_ticks=2.0))
    assert res.trades.loc[1, "exit_price"] == 96.0 - 0.02 and res.trades.loc[1, "exit_bar"] == 2
    # On the entry bar an offset stop takes precedence over a price stop; afterwards the tighter of
    # the two applies.
    bars = frame([
        (100, 101, 99, 100),
        (100, 101, 98.5, 100),
        (100, 101, 99.2, 100),
        (100, 101, 99.8, 100),
    ])
    plan = plan_with(
        bars,
        long_type=[1, 0, 0, 0],
        long_stop_offset=[1.0, np.nan, np.nan, np.nan],
        long_stop=[99.5, 99.5, 99.5, np.nan],
    )
    res = engine.run(bars, plan, INDEX)
    assert (
        res.trades.loc[1, "exit_bar"] == 1 and res.trades.loc[1, "exit_price"] == 99.0
    )  # 100 - 1, not 99.5
    plan = plan_with(
        bars,
        long_type=[1, 0, 0, 0],
        long_stop_offset=[1.0, np.nan, np.nan, np.nan],
        long_stop=[np.nan, 99.5, 99.5, np.nan],
    )
    bars.loc[bars.index[1], "low"] = 99.5
    res = engine.run(bars, plan, INDEX)
    assert (
        res.trades.loc[1, "exit_bar"] == 2 and res.trades.loc[1, "exit_price"] == 99.5
    )  # tighter price stop


def test_session_close_exit_reversal_and_one_entry_per_direction():
    bars = frame([(100, 101, 99, 100)] * 6)
    session = np.array([0, 0, 0, 1, 1, 1])
    plan = plan_with(bars, long_type=[1, 0, 0, 0, 0, 0])
    res = engine.run(bars, plan, INDEX.with_(exit_on_session_close=True), session)
    assert (
        res.trades.loc[1, "exit_bar"] == 2 and res.trades.loc[1, "exit_reason"] == "session close"
    )
    assert res.trades.loc[1, "exit_price"] == 100.0
    # A short entry while long reverses at one fill; a second long entry while long is ignored.
    plan = plan_with(
        bars,
        long_type=[1, 1, 0, 0, 0, 0],
        long_qty=[1, 3, 1, 1, 1, 1],
        short_type=[0, 0, 1, 0, 0, 0],
        short_qty=[1, 1, 2, 1, 1, 1],
    )
    res = engine.run(bars, plan, INDEX)
    assert list(res.position) == [0, 1, 1, -2, -2, 0]
    assert list(res.trades["exit_reason"]) == ["reversal", "end of data"]
    assert res.trades.loc[1, "exit_price"] == res.trades.loc[2, "entry_price"] == 100.0


# --------------------------------------------------------------------------- accounting


def test_pnl_identity_and_trade_sums():
    n = 800
    bars = random_frame(n, 5)
    plan = pd.DataFrame(random_plan(n, 9, bars["close"].to_numpy()), index=bars.index)
    inst = Instrument("x", point_value=20.0, tick_size=0.01, commission=1.5, slippage_ticks=1.0)
    res = engine.run(bars, plan, inst)
    assert res.trades["pnl"].sum() == pytest.approx(res.pnl.sum(), abs=1e-6)
    assert res.trades["commission"].sum() == pytest.approx(1.5 * 2 * res.trades["qty"].sum())
    stats = engine.trade_statistics(res)
    assert stats["net profit"] == pytest.approx(res.pnl.sum(), abs=1e-6)
    assert stats["trades"] == len(res.trades)
    assert stats["gross profit"] + stats["gross loss"] == pytest.approx(
        stats["net profit"], abs=1e-6
    )
    # MAE and MFE are never smaller than the realised loss or gain of the trade.
    realised = res.trades["side"] * (res.trades["exit_price"] - res.trades["entry_price"])
    assert (res.trades["mfe"] >= realised - 1e-12).all() and (
        res.trades["mae"] >= -realised - 1e-12
    ).all()


def test_run_many_equals_single_runs_and_threads():
    n = 600
    bars = random_frame(n, 2)
    close = bars["close"].to_numpy()
    tried = {
        f"plan {s}": pd.DataFrame(random_plan(n, s, close), index=bars.index) for s in range(5)
    }
    inst = Instrument("x", point_value=2.0, tick_size=0.01, commission=0.5, slippage_ticks=1.0)
    pnl1, trades1 = engine.run_many(bars, tried, inst, n_threads=1)
    pnl4, trades4 = engine.run_many(bars, tried, inst, n_threads=4)
    pd.testing.assert_frame_equal(pnl1, pnl4)
    pd.testing.assert_series_equal(trades1, trades4)
    for name, plan in tried.items():
        single = engine.run(bars, plan, inst)
        np.testing.assert_array_equal(pnl1[name], single.pnl)
        assert trades1[name] == len(single.trades)


def test_trade_list_and_statistics_of_a_known_case():
    bars = frame([
        (100, 101, 99, 100),
        (100, 106, 98, 105),
        (105, 107, 104, 106),
        (106, 106, 90, 91),
    ])
    bars = pd.concat([bars, frame([(91, 92, 90, 91)], start=bars.index[-1] + pd.Timedelta(days=1))])
    plan = plan_with(bars, long_type=[1, 0, 1, 0, 0], long_exit=[0, 1, 0, 1, 0])
    result = engine.run(bars, plan, INDEX.with_(commission=0.5))
    trades = result.trades
    # Bought at 100 and 106, sold at 105 and 91, with one point of commission each.
    assert trades.index.name == "trade" and trades.index.tolist() == [1, 2]
    assert trades["entry_time"].tolist() == [bars.index[1], bars.index[3]]
    assert trades["exit_time"].tolist() == [bars.index[2], bars.index[4]]
    assert trades["bars"].tolist() == [1, 1] and trades["pnl"].tolist() == [4.0, -16.0]
    s = engine.trade_statistics(result)
    assert (s["profit factor"], s["win rate"], s["average trade"]) == (0.25, 0.5, -6.0)
    assert (s["average win"], s["average loss"], s["largest loss"]) == (4.0, -16.0, -16.0)
    assert (s["commissions"], s["max drawdown"], s["days"]) == (2.0, 16.5, 5)
    assert (s["average MAE (points)"], s["average MFE (points)"]) == (9.0, 3.0)
    daily = result.pnl
    assert s["annual Sharpe (daily P&L)"] == pytest.approx(daily.mean() / daily.std() * 252**0.5)


def test_statistics_without_trades():
    bars = frame([(100, 101, 99, 100)] * 3)
    s = engine.trade_statistics(engine.run(bars, plans.empty_plan(bars.index), INDEX))
    assert s["trades"] == 0 and s["net profit"] == s["commissions"] == s["largest loss"] == 0.0
    assert all(np.isnan(s[name]) for name in ("win rate", "average trade", "profit factor"))


def test_intraday_profit_by_day():
    stamps = pd.DatetimeIndex(["2024-01-02 09:35", "2024-01-02 09:40", "2024-01-03 09:35"])
    prices = [(100, 100, 100, 100), (100, 102, 100, 102), (102, 105, 102, 105)]
    bars = pd.DataFrame(prices, columns=sessions.PRICES, index=stamps, dtype=float)
    result = engine.run(bars, plan_with(bars, long_type=[1, 0, 0]), INDEX)
    assert result.daily_pnl().tolist() == [2.0, 3.0]


def test_returns_of_a_rule_on_an_index():
    closes = pd.Series([100.0, 110.0, 121.0, 108.9], index=pd.bdate_range("2020-01-01", periods=4))
    bars = sessions.bars_from_closes(closes)
    plan = plan_with(bars, long_type=[1, 0, 0, 0], long_exit=[0, 1, 0, 0])
    table = engine.index_returns(bars, plan, cost_bp=50.0)
    # Bought at the close of the first day and sold at that of the second one, 0.5% each time.
    assert table["held"].tolist() == [False, False, True, False]
    np.testing.assert_allclose(table["returns"], [0.0, 0.10 - 0.005, 0.0 - 0.005, 0.0], atol=1e-12)


def test_input_validation():
    bars = frame([(100, 101, 99, 100), (100, 99, 99, 100)])  # high below the open
    with pytest.raises(ValueError):
        engine.run(bars, plans.empty_plan(bars.index), INDEX)
    bars = frame([(100, 101, 99, 100), (100, 101, 99, 100)])
    plan = plan_with(bars, long_type=[2, 0])  # stop entry without a price
    with pytest.raises(ValueError):
        engine.run(bars, plan, INDEX)
    with pytest.raises(ValueError):
        engine.run(
            bars, plans.empty_plan(bars.index), INDEX.with_(slippage_ticks=1.0, tick_size=0.0)
        )

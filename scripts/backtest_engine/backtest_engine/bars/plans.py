"""Order plans of four strategies: channel breakout, RSI(2), opening range and turn of the month.

A plan is a table with one row for each bar, on which the orders for the next bar are decided. Its
columns are listed in `PLAN_COLUMNS`, seven for the long side and seven for the short one:

- `type`: 0 none, 1 market, 2 stop, 3 limit; `price`: of the stop or limit order; `qty`: contracts;
- `stop` and `target`: protective levels decided at each bar (SetStopLoss with a price);
- `stop_offset`: distance of the stop from the fill, fixed at entry (SetStopLoss in ticks). It
  applies on the bar of the entry when given; afterwards the tighter of the two stops applies;
- `exit`: 1 to close the position at the next open.

`backtest_engine.ninjatrader` renders the same rules as NinjaScript strategies: the indicators have
the platform's definitions, every price is on the tick grid and the protective levels are on the
correct side of the market.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators
from .instruments import Instrument, round_to_tick
from .sessions import PRICES, check_bars, first_bar_of_session

NONE, MARKET, STOP, LIMIT = range(4)  # types of order
COLUMN_TYPES = {
    "type": np.int32,
    "price": float,
    "qty": np.int32,
    "stop": float,
    "target": float,
    "stop_offset": float,
    "exit": np.uint8,
}
PLAN_COLUMNS = [f"{side}_{column}" for side in ("long", "short") for column in COLUMN_TYPES]


def empty_plan(index) -> pd.DataFrame:
    """A plan without orders, of one contract on each side."""
    plan = pd.DataFrame(index=index)
    for column in PLAN_COLUMNS:
        kind = COLUMN_TYPES[column.split("_", 1)[1]]
        default = np.nan if kind is float else 1 if column.endswith("_qty") else 0
        plan[column] = np.full(len(index), default, dtype=kind)
    return plan


def _orders(active, kind: int) -> np.ndarray:
    """Type of the orders, on the bars where they are active."""
    return np.where(active, kind, NONE).astype(np.int32)


def _contracts(risk_per_trade, stop_distance, point_value, qty):
    """Contracts of each trade: `qty`, or as many as lose at most `risk_per_trade` at the stop.

    There is always at least one contract.
    """
    if risk_per_trade is None:
        return np.full(np.shape(stop_distance), int(qty), dtype=np.int32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.floor(risk_per_trade / (np.asarray(stop_distance, dtype=float) * point_value))
    q = np.where(np.isfinite(q), np.maximum(q, 1.0), 1.0)
    return q.astype(np.int32)


def donchian_breakout(
    bars: pd.DataFrame,
    inst: Instrument,
    entry_period=20,
    exit_period=10,
    atr_period=20,
    stop_atr=2.0,
    qty=1,
    risk_per_trade=None,
) -> pd.DataFrame:
    """Channel breakout with an ATR stop (Turtle "system 1", Faith 2007; Clenow 2013).

    At the close of each bar: a buy stop one tick above the highest high of the last `entry_period`
    bars, the current one included, and a sell stop one tick below the lowest low. An entry is
    protected by a stop `stop_atr` ATRs from the fill (whole ticks, fixed at entry) and by a
    trailing stop at the lowest low (highest high) of the last `exit_period` bars, whichever is
    tighter; an opposite entry reverses the position. Orders start after max(entry_period,
    atr_period) bars (NinjaTrader's BarsRequiredToTrade).
    """
    check_bars(bars)
    high, low, close = (bars[k].to_numpy(dtype=float) for k in ("high", "low", "close"))
    tick, last = inst.tick_size, round_to_tick(close, inst.tick_size)
    atr = indicators.atr(high, low, close, atr_period)
    offset = np.maximum(np.floor(np.abs(stop_atr * atr / tick) + 0.5 + 1e-9), 1.0) * tick
    top, bottom = (
        round_to_tick(levels, tick)
        for levels in (indicators.highest(high, entry_period), indicators.lowest(low, entry_period))
    )
    trail_long = round_to_tick(indicators.lowest(low, exit_period), tick)
    trail_short = round_to_tick(indicators.highest(high, exit_period), tick)
    ready = np.arange(len(bars)) >= max(entry_period, atr_period)
    plan = empty_plan(bars.index)
    plan["long_type"] = plan["short_type"] = _orders(ready, STOP)
    plan["long_price"], plan["short_price"] = top + tick, bottom - tick
    plan["long_stop"] = np.minimum(trail_long, last - tick)
    plan["short_stop"] = np.maximum(trail_short, last + tick)
    plan["long_stop_offset"] = plan["short_stop_offset"] = offset
    plan["long_qty"] = plan["short_qty"] = _contracts(risk_per_trade, offset, inst.point_value, qty)
    return plan


def rsi2(
    bars: pd.DataFrame, rsi_period=2, entry_level=10.0, exit_ma=5, trend_ma=200, qty=1, short=False
) -> pd.DataFrame:
    """RSI(2) mean reversion (Connors and Alvarez, 2009).

    Buy at the next open when the close is above its `trend_ma`-bar average and the RSI is below
    `entry_level`; sell at the next open once the close is above its `exit_ma`-bar average. With
    `short`, also the mirror image: sell below the trend average when the RSI is above
    100 - `entry_level`, and cover when the close is below the exit average. Orders start after
    `trend_ma` bars.
    """
    check_bars(bars)
    close = bars["close"].to_numpy(dtype=float)
    rsi = indicators.rsi(close, rsi_period)
    trend, fast = indicators.sma(close, trend_ma), indicators.sma(close, exit_ma)
    ready = np.arange(len(bars)) >= max(trend_ma, exit_ma, rsi_period)
    plan = empty_plan(bars.index)
    plan["long_type"] = _orders(ready & (close > trend) & (rsi < entry_level), MARKET)
    plan["long_exit"] = (ready & (close > fast)).astype(np.uint8)
    if short:
        plan["short_type"] = _orders(ready & (close < trend) & (rsi > 100.0 - entry_level), MARKET)
        plan["short_exit"] = (ready & (close < fast)).astype(np.uint8)
    plan["long_qty"] = plan["short_qty"] = np.full(len(bars), qty, dtype=np.int32)
    return plan


def opening_range_breakout(
    bars: pd.DataFrame,
    inst: Instrument,
    session,
    r_multiple=10.0,
    qty=1,
    risk_per_trade=None,
    min_range_ticks=1,
) -> pd.DataFrame:
    """Opening range breakout on intraday bars (Zarattini and Aziz, 2023).

    At the close of the first bar of each session: if it closed above its open, buy at the next
    open, with a stop at the low of that bar and a target `r_multiple` times (close - low) above the
    close; if it closed below its open, the mirror image. Sessions whose first bar has a range below
    `min_range_ticks` or an unchanged close are skipped. The position is closed at the last close of
    the session: the instrument must set `exit_on_session_close`.
    """
    check_bars(bars)
    opens, high, low, close = (bars[k].to_numpy(dtype=float) for k in PRICES)
    session = np.asarray(session)
    if session.size != len(bars):
        raise ValueError("session must have one identifier per bar")
    tick = inst.tick_size
    wide = first_bar_of_session(session) & (high - low >= min_range_ticks * tick - 1e-12)
    plan = empty_plan(bars.index)
    for side, entered, extreme in (
        ("long", wide & (close > opens), low),
        ("short", wide & (close < opens), high),
    ):
        stop = round_to_tick(extreme, tick)
        target = round_to_tick(close + r_multiple * (close - extreme), tick)
        distance = close - stop if side == "long" else stop - close
        plan[f"{side}_type"] = _orders(entered, MARKET)
        plan[f"{side}_qty"] = _contracts(risk_per_trade, distance, inst.point_value, qty)
        for level, values in (("stop", stop), ("target", target)):  # kept until the session ends
            decided = pd.Series(np.where(entered, values, np.nan), index=bars.index)
            plan[f"{side}_{level}"] = decided.groupby(session).ffill().to_numpy()
    return plan


def next_weekday(dates, count: int = 1) -> pd.DatetimeIndex:
    """The `count`-th weekday (Monday to Friday) after each date, or the dates if it is zero."""
    days = pd.DatetimeIndex(dates).tz_localize(None).normalize()
    if count == 0:
        return days
    days = days.to_numpy().astype("datetime64[D]")
    return pd.DatetimeIndex(np.busday_offset(days, count, roll="backward"))


def turn_of_month(bars: pd.DataFrame, days_before=1, days_after=3, qty=1) -> pd.DataFrame:
    """Seasonality of the turn of the month, long only.

    Lakonishok and Smidt (1988) and McConnell and Xu (2008). Buy at the open of the `days_before`-th
    weekday before the end of the month and sell at the open after the `days_after`-th trading day
    of the new month. The entry is decided at the close before by counting weekdays, so holidays are
    ignored: when the last weekdays of a month are holidays the entry can be missed, and the
    position is opened at the second bar of the new month.
    """
    check_bars(bars)
    idx = pd.DatetimeIndex(bars.index)
    month = idx.year * 12 + idx.month
    first = np.flatnonzero(first_bar_of_session(month))
    bar_of_month = np.arange(len(idx)) - np.repeat(first, np.diff(np.append(first, len(idx)))) + 1
    ahead = next_weekday(idx, days_before)
    enter = (ahead.month == idx.month) & (next_weekday(ahead).month != idx.month)
    if days_before > 0:
        enter |= bar_of_month == 1  # the entry was missed
    leave = bar_of_month == days_after
    plan = empty_plan(bars.index)
    plan["long_type"] = _orders(enter & ~leave, MARKET)
    plan["long_exit"] = leave.astype(np.uint8)
    plan["long_qty"] = np.full(len(bars), qty, dtype=np.int32)
    return plan

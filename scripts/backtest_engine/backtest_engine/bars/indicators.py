"""Indicators with the exact definitions of NinjaTrader 8, warm-up included."""

from __future__ import annotations

from itertools import accumulate

import numpy as np
import pandas as pd


def _rolling(x, period: int):
    """Windows of the last min(t + 1, period) values, the current one included."""
    return pd.Series(np.asarray(x, dtype=float)).rolling(period, min_periods=1)


def sma(x, period: int) -> np.ndarray:
    """Simple moving average (SMA)."""
    return _rolling(x, period).mean().to_numpy()


def highest(x, period: int) -> np.ndarray:
    """Highest value (MAX)."""
    return _rolling(x, period).max().to_numpy()


def lowest(x, period: int) -> np.ndarray:
    """Lowest value (MIN)."""
    return _rolling(x, period).min().to_numpy()


def _wilder(x, period: int, start: float) -> np.ndarray:
    """Moving average of Wilder: a[t] = ((period - 1) a[t-1] + x[t]) / period, after `start`."""
    averages = accumulate(
        x.tolist(), lambda a, v: (a * (period - 1) + v) / period, initial=float(start)
    )
    return np.array(list(averages))


def rsi(close, period: int) -> np.ndarray:
    """Relative strength index (RSI, the `Default` plot).

    It is 50 until period - 1 bars exist. Then the average moves up and down are smoothed as Wilder
    does, from their simple averages over the first `period` bars, in which the move of bar 0 counts
    as zero. It is 100 when the average move down is zero.
    """
    c = np.asarray(close, dtype=float)
    out = np.full(c.size, 50.0)
    if c.size < period:
        return out
    move = np.diff(c, prepend=c[:1])
    gains, losses = np.maximum(move, 0.0), np.maximum(-move, 0.0)
    up, down = (_wilder(x[period:], period, x[:period].mean()) for x in (gains, losses))
    with np.errstate(divide="ignore", invalid="ignore"):
        out[period - 1 :] = np.where(down == 0.0, 100.0, 100.0 - 100.0 / (1.0 + up / down))
    return out


def atr(high, low, close, period: int) -> np.ndarray:
    """Average true range (ATR): the mean of the bars so far, then Wilder's average."""
    high, low, close = (np.asarray(v, dtype=float) for v in (high, low, close))
    true_range = high - low
    gaps = np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1]))
    true_range[1:] = np.maximum(true_range[1:], gaps)
    out = true_range.copy()
    first = max(period - 1, 1)
    for t in range(1, min(first, out.size)):
        out[t] = (t * out[t - 1] + true_range[t]) / (t + 1)
    if out.size > first:
        out[first - 1 :] = _wilder(true_range[first:], period, out[first - 1])
    return out

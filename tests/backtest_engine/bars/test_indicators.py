"""Indicators of NinjaTrader, against their definitions bar by bar."""

import numpy as np
import pytest

from backtest_engine.bars import indicators


def test_indicators_match_their_definitions():
    rng = np.random.default_rng(3)
    c = 100 + np.cumsum(rng.normal(0, 1, 400))
    h, low = c + np.abs(rng.normal(0, 1, 400)), c - np.abs(rng.normal(0, 1, 400))
    # SMA: running mean during the warm-up, plain rolling mean afterwards.
    sma = indicators.sma(c, 20)
    np.testing.assert_allclose(sma[:20], np.cumsum(c[:20]) / np.arange(1, 21))
    np.testing.assert_allclose(sma[19:], np.convolve(c, np.ones(20) / 20, mode="valid"))
    # MAX includes the current bar; MIN likewise.
    assert (
        indicators.highest(c, 5)[10] == c[6:11].max()
        and indicators.lowest(c, 5)[10] == c[6:11].min()
    )
    # ATR: Wilder's recursion with an expanding average during the warm-up.
    atr = indicators.atr(h, low, c, 14)
    gaps = [h[1:] - low[1:], np.abs(h[1:] - c[:-1]), np.abs(low[1:] - c[:-1])]
    tr = np.r_[h[0] - low[0], np.maximum.reduce(gaps)]
    assert atr[0] == tr[0] and atr[1] == pytest.approx((atr[0] + tr[1]) / 2)
    assert atr[100] == pytest.approx((13 * atr[99] + tr[100]) / 14)
    # RSI: 50 before period - 1 bars, the seed at period - 1, Wilder smoothing after; textbook RSI
    # in the limit.
    rsi = indicators.rsi(c, 14)
    assert (rsi[:13] == 50).all()
    up, down = np.maximum(np.diff(c, prepend=c[0]), 0), np.maximum(-np.diff(c, prepend=c[0]), 0)
    seed_up, seed_down = up[:14].mean(), down[:14].mean()
    assert rsi[13] == pytest.approx(100 - 100 / (1 + seed_up / seed_down))
    au, ad = seed_up, seed_down
    for t in range(14, 400):
        au, ad = (13 * au + up[t]) / 14, (13 * ad + down[t]) / 14
    assert rsi[-1] == pytest.approx(100 - 100 / (1 + au / ad))
    assert indicators.rsi(np.arange(1.0, 30.0), 2)[-1] == 100.0  # only up moves


@pytest.mark.parametrize("period", [1, 2, 14])
@pytest.mark.parametrize("n", [1, 2, 13, 14, 15, 60])
def test_wilder_averages_bar_by_bar(period, n):
    rng = np.random.default_rng(n)
    c = 100 + np.cumsum(rng.normal(0, 1, n))
    h, low = c + rng.uniform(0, 1, n), c - rng.uniform(0, 1, n)
    atr, rsi = indicators.atr(h, low, c, period), indicators.rsi(c, period)
    average, moves, up, down = h[0] - low[0], [0.0], 0.0, 0.0
    for t in range(n):
        if t:
            moves.append(c[t] - c[t - 1])
            true_range = max(h[t] - low[t], abs(h[t] - c[t - 1]), abs(low[t] - c[t - 1]))
            m = min(t + 1, period)
            average = ((m - 1) * average + true_range) / m
        assert atr[t] == pytest.approx(average, rel=1e-13)
        if t + 1 < period:
            assert rsi[t] == 50.0
            continue
        if t + 1 == period:
            up, down = (sum(max(sign * v, 0.0) for v in moves) / period for sign in (1.0, -1.0))
        else:
            up, down = (
                ((period - 1) * a + max(sign * moves[t], 0.0)) / period
                for a, sign in ((up, 1.0), (down, -1.0))
            )
        assert rsi[t] == pytest.approx(
            100.0 - 100.0 / (1.0 + up / down) if down else 100.0, rel=1e-12
        )

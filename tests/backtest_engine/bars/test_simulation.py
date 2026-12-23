"""Simulated bars: consistent prices, sessions and volatility."""

import numpy as np
import pytest

from backtest_engine.bars import sessions, simulation


def test_daily_bars_are_consistent_and_reproducible():
    bars = simulation.daily_bars(n=4000, seed=1, annual_vol=0.2, tick_size=0.25, level=4000.0)
    sessions.check_bars(bars)
    assert len(bars) == 4000 and bars.equals(
        simulation.daily_bars(n=4000, seed=1, annual_vol=0.2, tick_size=0.25, level=4000.0)
    )
    assert np.allclose(bars[sessions.PRICES] % 0.25, 0.0)
    moves = np.log(bars["close"]).diff()
    assert moves.std() * np.sqrt(252) == pytest.approx(0.2, rel=0.05)
    gaps = np.log(bars["open"] / bars["close"].shift(1))
    assert gaps.var() / moves.var() == pytest.approx(0.25, rel=0.1)  # share of the overnight gap


def test_trends_raise_the_correlation_of_distant_returns():
    # The drift lasts 250 days on average: sums of 20 days are correlated only if it exists.
    def correlation(sharpe):
        bars = simulation.daily_bars(n=20_000, seed=2, trend_sharpe=sharpe)
        sums = np.log(bars["close"]).diff(20).iloc[20::20]
        return sums.autocorr(1)

    assert correlation(6.0) > 0.4 and abs(correlation(0.0)) < 0.1


def test_synthetic_intraday_bars_are_contiguous():
    bars = simulation.intraday_bars(n_days=250, seed=5, annual_vol=0.2)
    sessions.check_bars(bars)
    times = bars.index.strftime("%H:%M")
    assert len(bars) == 250 * 78 and times[0] == "09:35" and times[77] == "16:00"
    inside = times[1:] != "09:35"
    assert (bars["open"].to_numpy()[1:] == bars["close"].to_numpy()[:-1])[inside].all()
    assert np.allclose(bars[["open", "high", "low", "close"]] % 0.25, 0.0)
    close = np.log(bars["close"].to_numpy()[77::78])
    assert np.diff(close).std() * np.sqrt(252) == pytest.approx(0.2, rel=0.15)  # s.e. 4.5%

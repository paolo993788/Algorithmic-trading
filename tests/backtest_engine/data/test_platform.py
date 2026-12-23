"""Bars of the platform: the exports when they exist, simulated ones otherwise."""

import numpy as np
import pytest

from backtest_engine.bars import simulation
from backtest_engine.data import platform, synthetic
from backtest_engine.ninjatrader import files


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(platform, "repository_root", lambda: tmp_path)
    return tmp_path / "data" / "ninjatrader"


def test_simulated_bars_without_an_export(folder):
    assert platform.daily_bars().equals(synthetic.daily_bars())
    assert platform.intraday_bars().equals(synthetic.intraday_bars())


def test_exports_are_used_and_restricted_to_the_session(folder):
    daily = simulation.daily_bars(n=20)
    files.write_bars(daily, folder / "daily.Last.txt")
    np.testing.assert_allclose(platform.daily_bars()["close"], daily["close"])
    day = simulation.intraday_bars(n_days=1, session_start="08:00", session_end="17:00")
    files.write_bars(day, folder / "intraday.Last.txt")
    stamps = platform.intraday_bars().index.strftime("%H:%M")
    assert (stamps[0], stamps[-1], len(stamps)) == ("09:35", "16:00", 78)

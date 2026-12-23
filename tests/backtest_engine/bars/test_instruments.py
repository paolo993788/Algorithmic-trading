"""Contract specifications and the grid of prices."""

import numpy as np

from backtest_engine.bars.instruments import INSTRUMENTS, round_to_tick


def test_round_to_tick_half_away_from_zero():
    np.testing.assert_allclose(
        round_to_tick([100.125, 100.124, 100.126, -100.125, 0.375], 0.25),
        [100.25, 100.0, 100.25, -100.25, 0.5],
    )
    np.testing.assert_allclose(round_to_tick([1.005, 2.675], 0.01), [1.01, 2.68])


def test_prices_are_unchanged_without_a_tick():
    assert round_to_tick([1.234], 0.0).tolist() == [1.234]


def test_changed_copy_and_fields_for_the_engine():
    micro = INSTRUMENTS["MES"]
    free = micro.with_(commission=0.0)
    assert (free.commission, free.point_value) == (0.0, 5.0) and micro.commission == 0.62
    assert free.to_dict() == {
        "point_value": 5.0,
        "tick_size": 0.25,
        "commission": 0.0,
        "slippage_ticks": 1.0,
        "limit_on_touch": False,
        "exit_on_session_close": False,
    }

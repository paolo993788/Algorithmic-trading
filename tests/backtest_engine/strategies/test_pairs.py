"""Pairs trading: reference implementation, a case computed by hand, costs and no look-ahead."""

import numpy as np
import pytest

from backtest_engine import require_cpp
from backtest_engine.data import synthetic
from backtest_engine.reference import strategies as reference
from backtest_engine.strategies import kalman, pairs

core = require_cpp()


@pytest.mark.parametrize("lag", [0, 1, 3])
@pytest.mark.parametrize("stop", [0.0, 3.0])
def test_matches_reference(lag, stop):
    rng = np.random.default_rng(lag + 10 * int(stop))
    n = 3000
    y = 50 + np.cumsum(rng.standard_normal(n))
    x = 40 + np.cumsum(rng.standard_normal(n))
    z = np.convolve(rng.standard_normal(n + 9), np.ones(10) / np.sqrt(10), "valid") * 1.5
    z[:5] = np.nan
    hedge = 1.0 + 0.1 * rng.standard_normal(n)
    cpp = core.pairs_backtest(y, x, z, hedge, 2.0, 0.5, stop, 0.03, lag, 50)
    ref = reference.pairs_backtest(y, x, z, hedge, 2.0, 0.5, stop, 0.03, lag, 50)
    for key in ("pnl", "units_y", "units_x"):
        np.testing.assert_allclose(cpp[key], ref[key], rtol=1e-12, atol=1e-12)
    assert cpp["n_trades"] > 10
    assert np.all(cpp["units_y"][: 50 + lag] == 0.0)  # no position before the start plus the lag


def test_hand_computed_round_trip():
    y = np.array([10.0, 10.0, 11.0, 12.0, 12.5, 12.0])
    x = np.array([5.0, 5.0, 5.0, 6.0, 6.0, 6.0])
    z = np.array([0.0, -2.5, -1.0, 0.1, 0.0, 0.0])  # long spread at t=1, exit at t=3 (z >= -0.5)
    hedge = np.full(6, 2.0)
    out = core.pairs_backtest(y, x, z, hedge, 2.0, 0.5, 0.0, 0.1, 1, 0)
    # Executed with lag 1: +1 y and -2 x held after the close of t=2, closed at the close of t=4.
    np.testing.assert_array_equal(out["units_y"], [0, 0, 1, 1, 0, 0])
    np.testing.assert_array_equal(out["units_x"], [0, 0, -2, -2, 0, 0])
    expected = [0.0, 0.0, -0.1 * 3, (12 - 11) - 2 * (6 - 5), (12.5 - 12) - 0.1 * 3, 0.0]
    np.testing.assert_allclose(out["pnl"], expected)
    assert out["n_trades"] == 1


def test_stop_loss_rearms_when_z_returns_inside_the_entry_band():
    # Short at 2.5, stopped out at 4.5, re-armed at 1.0, short again at 2.5.
    z = np.array([0.0, 2.5, 4.5, 3.0, 1.0, 2.5, 0.0])
    n = z.size
    out = core.pairs_backtest(
        np.full(n, 10.0), np.full(n, 10.0), z, np.ones(n), 2.0, 0.0, 4.0, 0.0, 0, 0
    )
    np.testing.assert_array_equal(out["units_y"], [0, -1, 0, 0, 0, -1, 0])
    assert out["n_trades"] == 2 and out["n_stops"] == 1


def test_costs_are_charged_per_unit_traded():
    pair = synthetic.cointegrated_pair(n=2000, seed=9)
    sig = kalman.regression(pair["y"], pair["x"], 1e-5, 1.0)
    free = pairs.backtest(pair["y"], pair["x"], sig, cost_per_unit=0.0, start=50)
    costly = pairs.backtest(pair["y"], pair["x"], sig, cost_per_unit=0.05, start=50)
    traded = (free["units_y"].diff().abs() + free["units_x"].diff().abs()).sum()
    assert free["pnl"].sum() - costly["pnl"].sum() == pytest.approx(0.05 * traded, rel=1e-10)


def test_grid_matches_single_backtests():
    pair = synthetic.cointegrated_pair(n=1500, seed=5)
    options = {"stop": 4.0, "cost_per_unit": 0.01, "lag": 1, "start": 30}
    deltas, entries, exits = [1e-5, 1e-4], [1.5, 2.0], [0.0, 1.0, 1.5]
    pnl, configs = pairs.grid(pair["y"], pair["x"], deltas, 1.0, entries, exits, **options)
    assert len(configs) == 2 * 5  # exit >= entry is skipped (1.5 with entry 1.5)
    for name, row in configs.iloc[[0, 4, 9]].iterrows():
        sig = kalman.regression(pair["y"], pair["x"], row["delta"], 1.0)
        single = pairs.backtest(pair["y"], pair["x"], sig, row["entry"], row["exit"], **options)
        np.testing.assert_allclose(pnl[name], single["pnl"], rtol=1e-12, atol=1e-12)


def test_profitable_on_cointegrated_data_without_costs():
    pair = synthetic.cointegrated_pair(n=5000, seed=1)
    sig = kalman.regression(pair["y"], pair["x"], 1e-6, 1.0)
    out = pairs.backtest(pair["y"], pair["x"], sig, 1.5, 0.0, 0.0, 0.0, 1, 100)
    assert out["pnl"].sum() > 0


def test_no_look_ahead_in_positions_and_pnl():
    pair = synthetic.cointegrated_pair(n=2000, seed=12)
    sig = kalman.regression(pair["y"], pair["x"], 1e-4, 1.0)
    base = pairs.backtest(pair["y"], pair["x"], sig, 1.5, 0.5, 4.0, 0.02, 1, 50)
    shocked_y = pair["y"].copy()
    shocked_y.iloc[1500:] += 30.0
    shocked_sig = kalman.regression(shocked_y, pair["x"], 1e-4, 1.0)
    shocked = pairs.backtest(shocked_y, pair["x"], shocked_sig, 1.5, 0.5, 4.0, 0.02, 1, 50)
    # Positions held up to day 1500 were decided by day 1499, and the profit up to day 1499 uses the
    # prices up to that day.
    np.testing.assert_array_equal(base["units_y"].iloc[:1501], shocked["units_y"].iloc[:1501])
    np.testing.assert_array_equal(base["pnl"].iloc[:1500], shocked["pnl"].iloc[:1500])


def test_unit_risk_is_the_profit_of_a_spread_that_is_always_open():
    pair = synthetic.cointegrated_pair(n=300, seed=2)
    signal = kalman.regression(pair["y"], pair["x"], 1e-5, 1.0)
    risk = pairs.unit_risk(pair["y"], pair["x"], signal)
    hedge = signal["beta_filt"].iloc[99]  # known at the close of the day before
    expected = (pair["y"].iloc[100] - pair["y"].iloc[99]) - hedge * (
        pair["x"].iloc[100] - pair["x"].iloc[99]
    )
    assert risk.iloc[100] == pytest.approx(expected, rel=1e-12)

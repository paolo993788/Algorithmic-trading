"""Volatility targeting and drawdown control: past data only, and cases computed by hand."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.portfolio import controls


def test_volatility_targeting_meets_target_and_uses_past_data():
    rng = np.random.default_rng(3)
    pnl = pd.Series(rng.standard_normal(3000) * np.r_[np.ones(1500), 3 * np.ones(1500)])
    scaled = controls.volatility_targeted(pnl, target=0.10)
    # A threefold volatility jump is absorbed within a few half-lives; sampling error of the EWMA is
    # ~5%.
    assert scaled.iloc[2000:].std() * np.sqrt(252) == pytest.approx(0.10, rel=0.15)
    pnl2 = pnl.copy()
    pnl2.iloc[2500:] *= 10
    pd.testing.assert_series_equal(
        scaled.iloc[:2501],
        controls.volatility_targeted(pnl2, target=0.10).iloc[:2501] / np.r_[np.ones(2500), 10],
    )


def test_volatility_targeting_of_an_intermittent_strategy_uses_the_unit_risk():
    rng = np.random.default_rng(4)
    unit = pd.Series(rng.standard_normal(4000) * 0.5)
    invested = pd.Series(
        (np.arange(4000) // 250) % 2 == 1, dtype=float
    )  # invested half of the time
    scaled = controls.volatility_targeted(unit * invested, target=0.10, risk=unit)
    active = invested.astype(bool) & (np.arange(4000) > 500)
    assert scaled[active].std() * np.sqrt(252) == pytest.approx(0.10, rel=0.1)
    assert (scaled[~invested.astype(bool)] == 0).all()


def test_scale_is_capped_and_starts_when_the_volatility_is_known():
    r = pd.Series(np.random.default_rng(5).normal(0, 0.001, 200), name="fund")  # 1.6% a year
    scaled = controls.volatility_targeted(r, target=0.10, max_scale=2.0, min_periods=30)
    assert (scaled.iloc[:30] == 0).all() and scaled.name == "fund"
    np.testing.assert_allclose(scaled.iloc[30:], 2 * r.iloc[30:])
    volatility = controls.ewma_volatility(r, halflife=1e9, min_periods=30)
    assert volatility.iloc[100] == pytest.approx(
        np.sqrt(252 * (r.iloc[:100] ** 2).mean()), rel=1e-6
    )


def test_drawdown_control_hand_computed_and_inactive_without_drawdown():
    r = pd.Series([-0.06, -0.06, 0.10, 0.02])
    out = controls.drawdown_control(r, levels=((0.10, 0.5),))
    # After day 2 the drawdown is 1 - 0.94^2 = 11.64% > 10%: day 3 runs at half exposure; the +5%
    # day brings the drawdown back to 1 - 0.94^2 * 1.05 = 7.2% and full exposure is restored on day
    # 4.
    assert list(out["multiplier"]) == [1.0, 1.0, 0.5, 1.0]
    assert out["returns"].iloc[2] == pytest.approx(0.05)
    wealth = 0.94**2 * 1.05
    assert out["drawdown"].iloc[2] == pytest.approx(1 - wealth, rel=1e-12)
    # Two-day window: day 3 runs at half exposure (drawdown 11.64% from W0 = 1), so W3 = 0.94^2 *
    # 0.97; its drawdown is measured from max(W1, W2, W3) = W1 = 0.94, i.e. 1 - 0.94 * 0.97 = 8.82%
    # < 10%, and day 4 is back at full exposure.
    rolling = controls.drawdown_control(
        pd.Series([-0.06, -0.06, -0.06, 0.0]), levels=((0.10, 0.5),), window=2
    )
    assert list(rolling["multiplier"]) == [1.0, 1.0, 0.5, 1.0]
    assert rolling["drawdown"].iloc[2] == pytest.approx(1 - 0.94 * 0.97, rel=1e-12)
    all_time = controls.drawdown_control(
        pd.Series([-0.06, -0.06, -0.06, 0.0]), levels=((0.10, 0.5),)
    )
    assert (
        all_time["multiplier"].iloc[3] == 0.5
    )  # from the all-time peak W0 = 1 the drawdown is still 14.3%
    stuck = controls.drawdown_control(pd.Series(np.r_[-0.3, np.zeros(10)]), levels=((0.10, 0.5),))
    released = controls.drawdown_control(
        pd.Series(np.r_[-0.3, np.zeros(10)]), levels=((0.10, 0.5),), window=5
    )
    assert stuck["multiplier"].iloc[-1] == 0.5 and released["multiplier"].iloc[-1] == 1.0
    positive = pd.Series(np.full(100, 0.001))
    np.testing.assert_array_equal(controls.drawdown_control(positive)["returns"], positive)


@pytest.mark.parametrize("window", [None, 1, 20])
def test_drawdown_control_matches_its_definition(window):
    r = pd.Series(np.random.default_rng(8).standard_t(4, 1500) * 0.012)
    out = controls.drawdown_control(r, levels=((0.20, 0.25), (0.10, 0.5)), window=window)
    wealth = np.r_[1.0, np.cumprod(1.0 + out["returns"].to_numpy())]
    drawdown = 0.0
    for t in range(r.size):
        assert out["multiplier"].iloc[t] == (
            0.25 if drawdown >= 0.20 else 0.5 if drawdown >= 0.10 else 1.0
        )
        first = 0 if window is None else max(0, t + 1 - window)
        drawdown = 1.0 - wealth[t + 1] / wealth[first : t + 2].max()
        assert out["drawdown"].iloc[t] == pytest.approx(drawdown, abs=1e-12)
        drawdown = out["drawdown"].iloc[t]
    assert out["multiplier"].nunique() >= 2  # the rule is active in every case

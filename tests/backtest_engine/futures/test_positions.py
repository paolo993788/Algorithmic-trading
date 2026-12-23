"""Contracts held, profit and loss, size and margin."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.futures import positions, returns, rolls
from backtest_engine.futures import schwartz_smith as ss


def test_futures_pnl_equals_difference_adjusted_changes(simulated_panel):
    model = ss.SchwartzSmith(kappa=1.5, sigma_chi=0.3, sigma_xi=0.2, rho=0.3, mu_xi=0.0)
    panel, cal, dates = simulated_panel(model)
    held = rolls.roll_schedule(dates, cal, nearby=1, days_before=5)
    three = positions.contract_positions(held, 3)
    pnl = positions.profit_and_loss(panel, three, 1000.0, cost_per_contract=1.0)
    diff = returns.continuous_price(panel, held, "difference")
    np.testing.assert_allclose(
        pnl["gross_pnl"].iloc[1:], 3 * 1000.0 * diff.diff().iloc[1:], atol=1e-8
    )
    n_rolls = int(returns.held_contract_returns(panel, held)["rolled"].sum())
    assert pnl["contracts_traded"].sum() == 3 + 2 * 3 * n_rolls
    assert pnl["costs"].sum() == pytest.approx(pnl["contracts_traded"].sum())


def test_profit_of_a_roll_by_hand():
    dates = pd.bdate_range("2020-04-15", periods=4)
    prices = {"A": [20.0, 18.0, 19.0, np.nan], "B": [25.0, 25.5, 24.0, 26.0]}
    panel, held = pd.DataFrame(prices, index=dates), pd.Series(list("AABB"), index=dates)
    contracts = positions.contract_positions(held, [2, 2, 2, np.nan])
    assert contracts["A"].tolist() == [2, 2, 0, 0] and contracts["B"].tolist() == [0, 0, 2, 0]
    table = positions.profit_and_loss(panel, contracts, 1000.0, cost_per_contract=2.5)
    assert table["gross_pnl"].tolist() == [0.0, -4000.0, 2000.0, 4000.0]
    assert table["contracts_traded"].tolist() == [2, 0, 4, 2]  # open, hold, roll, close
    assert table["pnl"].tolist() == [-5.0, -4000.0, 1990.0, 3995.0]
    assert table["notional"].tolist() == [40_000.0, 36_000.0, 48_000.0, 0.0]


def test_a_position_without_a_price_is_refused():
    dates = pd.bdate_range("2020-04-15", periods=3)
    panel = pd.DataFrame({"A": [20.0, 18.0, np.nan]}, index=dates)
    held = pd.Series("A", index=dates)
    with pytest.raises(ValueError, match="on 1 dates, first 2020-04-17"):
        positions.profit_and_loss(panel, positions.contract_positions(held, 1), 1000.0)
    with pytest.raises(ValueError, match="no prices"):
        positions.profit_and_loss(panel, pd.DataFrame({"B": 1.0}, index=dates), 1000.0)


def test_size_and_margin():
    volatility, price = np.array([0.35, 0.0, 0.35]), np.array([60.0, 60.0, -60.0])
    n = positions.contracts_for_risk(1e6, 0.10, volatility, price, 1000.0)
    assert n.tolist() == [5.0, 0.0, 5.0]  # 100,000 / 21,000 = 4.76
    held = pd.DataFrame({"A": [5.0, -5.0], "B": [0.0, 1.0]})
    assert positions.margin_utilisation(held, 6000.0, 1e6).tolist() == [0.03, 0.036]

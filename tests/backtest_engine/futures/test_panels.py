"""Tables of futures prices: reading, conversion and checks."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.futures import contracts, panels, returns, rolls
from backtest_engine.futures import schwartz_smith as ss


def test_reading_prices_by_contract(tmp_path):
    path, header = tmp_path / "contracts.csv", "date,contract,settle\n"
    rows = "2020-04-21,CLM2020,11.57\n2020-04-20,CLK2020,-37.63\n2020-04-20,CLM2020,20.43\n"
    path.write_text(header + rows)
    panel = panels.read_csv(path)
    assert panel.index.tolist() == [pd.Timestamp("2020-04-20"), pd.Timestamp("2020-04-21")]
    assert panel["CLM2020"].tolist() == [20.43, 11.57] and np.isnan(panel["CLK2020"].iloc[1])
    path.write_text(header + rows + "2020-04-20,CLK2020,1\n")
    with pytest.raises(ValueError, match="duplicate .date, contract. rows"):
        panels.read_csv(path)
    path.write_text("date,code,settle\n")
    with pytest.raises(ValueError, match="columns"):
        panels.read_csv(path)


def nearby_panel(panel, cal, k_max=4):
    """Prices of the first `k_max` contracts by expiry."""
    codes = {k: rolls.nearby_contracts(panel.index, cal, k) for k in range(1, k_max + 1)}
    columns = {k: returns.held_prices(panel, code) for k, code in codes.items()}
    return pd.DataFrame(columns, index=panel.index)


def test_nearby_panel_round_trip_and_alignment_check(simulated_panel):
    # Persistent contango of about 2.5% a month (risk-neutral drift of 30% a year) against daily
    # moves of ~0.7%.
    model = ss.SchwartzSmith(kappa=3.0, sigma_chi=0.10, sigma_xi=0.05, rho=0.0, mu_xi=0.30)
    panel, cal, dates = simulated_panel(model, chi0=0.0)
    nb = nearby_panel(panel, cal)
    back = panels.from_nearby(nb, cal)
    pd.testing.assert_frame_equal(
        back, panel[back.columns].where(back.notna()), check_names=False, check_freq=False
    )
    good = panels.roll_alignment(nb, cal)
    shifted = cal.copy()
    shifted["last_trade"] = shifted["last_trade"] + pd.offsets.BDay(1)
    bad = panels.roll_alignment(nb, shifted)
    assert good.attrs["t_stat"] > 5 and bad.attrs["t_stat"] < -5
    assert good["calendar_consistent"].mean() > 0.9


def test_alignment_of_a_single_change():
    dates = pd.bdate_range("2020-04-20", periods=3)
    calendar = contracts.expiry_calendar("CL", 2020, 2020)  # May 2020 expires on 21 April
    nearby = pd.DataFrame({1: [20.0, 21.0, 25.2], 2: [24.0, 25.0, 30.3], 3: [29.0, 30.0, 33.0]})
    report = panels.roll_alignment(nearby.set_axis(dates), calendar)
    assert report.index.tolist() == [dates[2]] and report["expired"].tolist() == ["CLK2020"]
    row = report.iloc[0]
    switch, stay = np.log([25.2 / 25.0, 30.3 / 30.0]), np.log([25.2 / 21.0, 30.3 / 25.0])
    assert row["mean_abs_switch"] == pytest.approx(switch.mean())
    assert row["mean_abs_stay"] == pytest.approx(stay.mean()) and row["calendar_consistent"]
    assert report.attrs["advantage"] == pytest.approx(stay.mean() - switch.mean())


def test_problems_of_a_panel():
    calendar = contracts.expiry_calendar("CL", 2020, 2020)
    dates = contracts.trading_days("2020-04-16", "2020-04-24")
    prices = {  # illustrative
        "CLK2020": [19.87, 18.27, -37.63, 10.01, np.nan, 11.0, np.nan],
        "CLM2020": [25.5, 25.0, 20.43, 11.57, 13.78, 14.0, 16.9],
        "XXX": np.nan,
    }
    report = panels.validate(pd.DataFrame(prices, index=dates), calendar)
    day = pd.Timestamp
    assert report["unknown_contracts"] == ["XXX"] and not report["unsorted_or_duplicate_dates"]
    assert report["non_positive_prices"] == [("CLK2020", day("2020-04-20"))]
    assert report["prices_after_last_trade"] == [("CLK2020", day("2020-04-23"))]
    moves = [
        ("CLK2020", day("2020-04-21")),
        ("CLM2020", day("2020-04-21")),
    ]  # -57% for June, in logs
    assert report["large_moves"] == moves
    for wrong in (dates[::-1], dates[[0, 0, 1, 2, 3, 4, 5]]):
        report = panels.validate(pd.DataFrame({"CLM2020": 20.0}, index=wrong), calendar)
        assert report["unsorted_or_duplicate_dates"] == ["index"]

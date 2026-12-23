"""Tradable returns and continuous series: exact identities, timing and carry."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.futures import returns, rolls
from backtest_engine.futures import schwartz_smith as ss


def test_continuous_series_identities_and_anchors(simulated_panel):
    model = ss.SchwartzSmith(
        kappa=1.5, sigma_chi=0.3, sigma_xi=0.2, rho=0.3, mu_xi=0.0, lambda_chi=0.05, lambda_xi=0.05
    )
    panel, cal, dates = simulated_panel(model)
    held = rolls.roll_schedule(dates, cal, nearby=2, days_before=5)
    table = returns.held_contract_returns(panel, held)
    out = rolls.roll_dates(cal, days_before=5)
    assert table["rolled"].sum() == ((out > dates[0]) & (out <= dates[-1])).sum()
    assert table["excess_return"].iloc[1:].notna().all()
    for anchor in ("end", "start"):
        ratio = returns.continuous_price(panel, held, "ratio", anchor)
        diff = returns.continuous_price(panel, held, "difference", anchor)
        np.testing.assert_allclose(
            ratio.pct_change().iloc[1:], table["excess_return"].iloc[1:], atol=1e-13
        )
        np.testing.assert_allclose(diff.diff().iloc[1:], table["price_change"].iloc[1:], atol=1e-11)
    end, start = (
        returns.continuous_price(panel, held, "ratio", "end"),
        returns.continuous_price(panel, held, "ratio", "start"),
    )
    assert end.iloc[-1] == pytest.approx(table["level"].iloc[-1]) and start.iloc[
        0
    ] == pytest.approx(table["level"].iloc[0])
    unadjusted = returns.continuous_price(panel, held, "none")
    gaps = (unadjusted.pct_change() - table["excess_return"]).abs()
    assert (
        gaps[table["rolled"]].min() > 1e-4 and gaps[~table["rolled"]].iloc[1:].max() < 1e-13
    )  # jumps only at rolls


def test_point_in_time_property_of_the_anchor(simulated_panel):
    """New data change the history of a series anchored at the end, not at the start."""
    model = ss.SchwartzSmith(kappa=1.0, sigma_chi=0.25, sigma_xi=0.15, rho=0.0, mu_xi=0.0)
    panel, cal, dates = simulated_panel(model)
    held = rolls.roll_schedule(dates, cal, nearby=1, days_before=5)
    cut = dates[500]
    short = panel.loc[:cut]
    for anchor, same in (("start", True), ("end", False)):
        full_series = returns.continuous_price(panel, held, "ratio", anchor).loc[:cut]
        short_series = returns.continuous_price(short, held.loc[:cut], "ratio", anchor)
        assert np.allclose(full_series, short_series, rtol=1e-12) is same


def test_returns_use_only_past_prices(simulated_panel):
    model = ss.SchwartzSmith(kappa=1.2, sigma_chi=0.3, sigma_xi=0.2, rho=0.2, mu_xi=0.02)
    panel, cal, dates = simulated_panel(model)
    held = rolls.roll_schedule(dates, cal, nearby=2, days_before=5)
    shocked = panel.copy()
    shocked.iloc[600:] *= np.exp(np.random.default_rng(3).normal(0, 0.5, shocked.iloc[600:].shape))
    a, b = returns.held_contract_returns(panel, held), returns.held_contract_returns(shocked, held)
    pd.testing.assert_frame_equal(a.iloc[:600], b.iloc[:600])
    assert rolls.roll_schedule(dates, cal, nearby=2, days_before=5).equals(
        held
    )  # the schedule takes no prices


def test_return_decomposition_and_roll_yield_sign(simulated_panel):
    # Deterministic contango: chi below zero pulls the spot up over time, so later contracts are
    # dearer.
    model = ss.SchwartzSmith(kappa=2.0, sigma_chi=0.0, sigma_xi=0.0, rho=0.0, mu_xi=0.0)
    panel, cal, dates = simulated_panel(model, chi0=-0.3)
    held = rolls.roll_schedule(dates, cal, nearby=1, days_before=5)
    dec = returns.return_decomposition(panel, held).iloc[1:]
    np.testing.assert_allclose(dec["log_return"], dec["price_move"] + dec["roll_yield"], atol=1e-14)
    rolled = returns.held_contract_returns(panel, held)["rolled"].iloc[1:]
    assert (dec["roll_yield"][rolled] < 0).all() and (dec["roll_yield"][~rolled] == 0).all()
    assert (returns.carry(panel, cal) < 0).all()  # contango: negative carry


def test_futures_earn_nothing_without_risk_premia_even_if_spot_drifts(simulated_panel):
    """A futures position earns zero, although the spot price and the front-month series drift.

    With no uncertainty and no risk premium each futures price is constant through time.
    """
    model = ss.SchwartzSmith(kappa=1.0, sigma_chi=0.0, sigma_xi=0.0, rho=0.0, mu_xi=0.05)
    panel, cal, dates = simulated_panel(model, chi0=0.0)
    held = rolls.roll_schedule(dates, cal, nearby=1, days_before=5)
    table = returns.held_contract_returns(panel, held)
    np.testing.assert_allclose(table["excess_return"].iloc[1:], 0.0, atol=1e-13)
    chi, xi = model.simulate(ss.year_fractions(dates), 0.0, np.log(60.0))
    spot = np.exp(chi[0] + xi[0])
    assert np.log(spot[-1] / spot[0]) == pytest.approx(
        0.05 * (dates[-1] - dates[0]).days / 365.25
    )  # the spot drifted
    assert (
        abs(np.log(table["level"].iloc[-1] / table["level"].iloc[0])) > 0.05
    )  # and so did the spliced series


def test_carry_matches_the_model_slope(simulated_panel):
    model = ss.SchwartzSmith(kappa=1.5, sigma_chi=0.3, sigma_xi=0.2, rho=0.3, mu_xi=0.0)
    panel, cal, dates = simulated_panel(model)
    c = returns.carry(panel, cal, near=1, far=2)
    t = dates[300]
    codes = [rolls.nearby_contracts([t], cal, k).iloc[0] for k in (1, 2)]
    f1, f2 = panel.loc[t, codes[0]], panel.loc[t, codes[1]]
    assert c[t] == pytest.approx((np.log(f1) - np.log(f2)) * 12.0)  # consecutive months: 1/12 year
    assert returns.carry(panel, cal, near=1, far=3)[t] == pytest.approx(
        (np.log(f1) - np.log(panel.loc[t, rolls.nearby_contracts([t], cal, 3).iloc[0]])) * 6.0
    )


@pytest.fixture
def april_2020():
    """Illustrative prices around an expiry; only -37.63 is the actual settlement of 20 April."""
    dates = pd.bdate_range("2020-04-15", periods=6)
    prices = {
        "CLK2020": [19.87, 18.27, 18.0, -37.63, 10.01, np.nan],
        "CLM2020": [25.5, 25.0, 25.03, 20.43, 11.57, 13.78],
    }
    return pd.DataFrame(prices, index=dates)


def test_a_negative_price_has_no_return_the_day_after(april_2020):
    held = pd.Series(["CLK2020"] * 4 + ["CLM2020"] * 2, index=april_2020.index)
    table = returns.held_contract_returns(april_2020, held)
    assert table["price_change"].iloc[3] == pytest.approx(-55.63)
    assert table["excess_return"].iloc[3] == pytest.approx(-55.63 / 18.0)  # 309% of notional
    assert np.isnan(table["excess_return"].iloc[4])  # the base price is negative
    assert table["rolled"].tolist() == [False] * 4 + [True, False]
    assert table["roll_gap"].iloc[4] == pytest.approx(11.57 - 10.01)
    assert table["roll_ratio"].iloc[4] == pytest.approx(11.57 / 10.01)
    early = pd.Series(["CLK2020"] + ["CLM2020"] * 5, index=april_2020.index)  # sold before the fall
    safe = returns.held_contract_returns(april_2020, early)
    assert safe["excess_return"].iloc[2:].notna().all()


def test_ratio_adjustment_needs_positive_prices(april_2020):
    held = pd.Series(["CLK2020"] * 3 + ["CLM2020"] * 3, index=april_2020.index)
    with pytest.raises(ValueError, match="positive prices"):
        returns.continuous_price(april_2020, held, "ratio")
    adjusted = returns.continuous_price(april_2020, held, "difference")
    assert adjusted.diff().iloc[3] == pytest.approx(-55.63)
    assert np.isnan(returns.carry(april_2020, _calendar(), 1, 2).iloc[3])
    for wrong in ({"method": "mean"}, {"anchor": "middle"}):
        with pytest.raises(ValueError):
            returns.continuous_price(april_2020, held, **wrong)
    with pytest.raises(ValueError):
        returns.carry(april_2020, _calendar(), 2, 2)


def _calendar():
    dates = pd.to_datetime(["2020-04-21", "2020-05-19"])
    rows = {"year": 2020, "month": [5, 6], "last_trade": dates}
    return pd.DataFrame(rows, index=["CLK2020", "CLM2020"])

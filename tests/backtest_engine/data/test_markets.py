"""Markets of the momentum rules, crude oils, indices and total return of Treasuries."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.data import ecb, fred, markets


def test_treasury_index_with_constant_yield_accrues_coupon():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05"])
    tr = markets.treasury_total_return_index(pd.Series([4.0, 4.0, 4.0], index=idx))
    # Unchanged yield: the par bond stays at par and only the coupon accrues.
    assert tr.iloc[1] == pytest.approx(1 + 0.04 / 365)
    assert tr.iloc[2] == pytest.approx((1 + 0.04 / 365) * (1 + 0.04 * 3 / 365))


def test_treasury_index_falls_when_yields_rise():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
    tr = markets.treasury_total_return_index(pd.Series([4.0, 4.1], index=idx))
    # Duration of a 10-year par bond at 4% is about 8.2: a 10 bp rise costs about 0.82%.
    assert tr.iloc[1] - 1 == pytest.approx(-0.0082 + 0.04 / 365, abs=5e-4)


def test_momentum_universe_carries_prices_for_at_most_five_days(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=30)
    fx_rates = pd.DataFrame(
        np.linspace(1.0, 1.1, 30)[:, None] * [1.1, 0.9, 150.0, 0.95],
        index=days,
        columns=["USD", "GBP", "JPY", "CHF"],
    )
    energy = pd.DataFrame({"DCOILWTICO": 70.0, "DCOILBRENTEU": 75.0, "DHHNGSP": 3.0}, index=days)
    energy.iloc[10:18, 2] = np.nan  # eight days without a gas price
    energy.iloc[20, 0] = -37.0  # a negative price is a missing one
    yields = pd.DataFrame({"DGS10": 4.0}, index=days)
    monkeypatch.setattr(ecb, "fx_rates", lambda names, start, end: fx_rates[list(names)])
    monkeypatch.setattr(
        fred, "series", lambda names, start, end: (yields if "DGS10" in names else energy)[names]
    )
    universe = markets.momentum_universe("2024-01-01", "2024-12-31")
    currencies = ["USD (in EUR)", "GBP (in EUR)", "JPY (in EUR)", "CHF (in EUR)"]
    assert list(universe) == [*currencies, "WTI", "Brent", "Henry Hub", "UST 10Y TR"]
    np.testing.assert_allclose(universe["USD (in EUR)"], 1 / fx_rates["USD"])
    assert universe["Henry Hub"].isna().to_numpy().nonzero()[0].tolist() == [15, 16, 17]
    assert (universe["WTI"] == 70.0).all()


def test_treasury_index_of_a_zero_yield():
    days = pd.to_datetime(["2024-01-01", "2024-01-02"])
    index = markets.treasury_total_return_index(pd.Series([2.0, 0.0], index=days), maturity=10)
    assert index.iloc[1] == pytest.approx(1 + 0.2 + 0.02 / 365)  # twenty coupons of 1%


def test_pair_and_indices_keep_their_own_days(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=3)
    columns = ["DCOILWTICO", "DCOILBRENTEU", "NASDAQCOM", "SP500"]
    values = [[70, 75, 1, np.nan], [np.nan, 76, 2, 5], [72, 77, 3, 6]]
    table = pd.DataFrame(values, index=days, columns=columns, dtype=float)
    table.attrs["source"] = "FRED"
    monkeypatch.setattr(fred, "series", lambda names, start, end: table[list(names)])
    pair, closes = markets.wti_brent(), markets.index_closes()
    assert pair["WTI"].tolist() == [70, 72] and pair["Brent"].tolist() == [75, 77]
    assert pair.attrs["source"] == "FRED"
    assert [len(c) for c in closes.values()] == [3, 2]
    assert list(closes) == ["Nasdaq Composite", "S&P 500"]


def test_vix_at_the_end_of_the_month(monkeypatch):
    days = pd.to_datetime(["2024-01-30", "2024-01-31", "2024-02-28"])
    table = pd.DataFrame({"VIXCLS": [13.0, 14.0, 15.0]}, index=days)
    monkeypatch.setattr(fred, "series", lambda names: table[names])
    assert markets.vix().to_dict() == {
        pd.Timestamp("2024-01-31"): 14.0,
        pd.Timestamp("2024-02-29"): 15.0,
    }

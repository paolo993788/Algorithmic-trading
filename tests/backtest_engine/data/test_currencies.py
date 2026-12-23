"""Exchange and interest rates of the currency styles."""

import numpy as np
import pandas as pd

from backtest_engine.data import currencies, ecb, fred


def test_panel_at_the_end_of_each_month(monkeypatch):
    days = pd.bdate_range("2024-01-01", "2024-04-30")
    quotes = pd.DataFrame({"USD": np.linspace(1.0, 1.2, len(days))}, index=days)
    ends = pd.date_range("2023-12-31", periods=5, freq="ME")
    rates = pd.DataFrame({"EUR": [3.0, 3.5, np.nan, np.nan, 5.0], "USD": 6.0}, index=ends)
    monkeypatch.setattr(ecb, "fx_rates", lambda names, start, end: quotes[list(names)])
    monkeypatch.setattr(fred, "interbank_rates", lambda names: rates[names])
    panel = currencies.fx_panel(["USD"])
    assert panel["spot"].index.equals(ends[1:])
    assert panel["spot"].loc["2024-02-29", "USD"] == 1 / quotes.loc["2024-02-29", "USD"]
    assert panel["daily_spot"].equals(1 / quotes) and list(panel["rates"]) == ["EUR", "USD"]
    # The first missing month takes the value before, the second one stays missing.
    np.testing.assert_array_equal(panel["rates"]["EUR"], [3.5, 3.5, np.nan, 5.0])

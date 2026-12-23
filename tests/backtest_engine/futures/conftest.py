"""Prices of futures contracts simulated with the Schwartz-Smith model."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.futures import contracts, schwartz_smith


@pytest.fixture
def simulated_panel():
    """A function of a model that returns prices by contract, expiry calendar and dates."""

    def simulate(model, chi0=-0.2, start="2018-01-02", end="2021-12-31"):
        first, last = pd.Timestamp(start).year, pd.Timestamp(end).year + 2
        calendar = contracts.expiry_calendar("CL", first, last)
        dates = contracts.trading_days(start, end)
        steps = schwartz_smith.year_fractions(dates)
        chi, xi = model.simulate(steps, chi0, np.log(60.0), seed=1)
        panel = schwartz_smith.contract_panel(model, chi[0], xi[0], dates, calendar)
        return panel, calendar, dates

    return simulate

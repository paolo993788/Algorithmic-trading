"""Multi-asset universe: accruals and timing of the interest rates, plausibility of the simulated returns."""

import numpy as np
import pandas as pd

from backtest_engine import data, universes
from backtest_engine.fx_factors import JPY_FALLBACK, RATE_SERIES


def test_excess_returns_use_rates_known_at_the_time(monkeypatch):
    days = pd.bdate_range("2023-12-01", "2024-04-30")
    rng = np.random.default_rng(4)
    ids = ["DGS2", "DGS10", "DGS30", "DTB3", "NASDAQCOM", "NIKKEI225", *(s for s, _ in universes.FX_SERIES.values())]
    daily = pd.DataFrame(np.exp(0.01 * rng.standard_normal((len(days), len(ids))).cumsum(axis=0)), index=days, columns=ids)
    months = pd.date_range("2023-11-01", "2024-04-01", freq="MS")
    monthly = pd.DataFrame(rng.uniform(0, 5, (len(months), 8)), index=months,
                           columns=[RATE_SERIES[c] for c in ["USD", *universes.FX_SERIES]] + [JPY_FALLBACK])
    monkeypatch.setattr(data, "load_fred", lambda names, start, end: (daily if "DGS10" in names else monthly)[names].copy())
    excess = universes.load_multi_asset_excess_returns("2023-12-01", "2024-04-30")

    gap = days.to_series().diff().dt.days
    bill = daily["DTB3"].shift(1) / 100 * gap / 360                                 # accrues at the rate of the day before
    pd.testing.assert_series_equal(excess["Nasdaq"], (daily["NASDAQCOM"].pct_change() - bill).dropna(), check_names=False, check_freq=False)
    dollars = daily["NIKKEI225"] / daily["DEXJPUS"]
    pd.testing.assert_series_equal(excess["Nikkei (USD)"], (dollars.pct_change() - bill).dropna(), check_names=False, check_freq=False)
    for currency, price in (("EUR", daily["DEXUSEU"]), ("JPY", 1 / daily["DEXJPUS"])):
        spread = (monthly[RATE_SERIES[currency]] - monthly[RATE_SERIES["USD"]]) / 100
        known = np.array([spread[(day - pd.DateOffset(months=1)).replace(day=1)] for day in days])     # last month's average
        pd.testing.assert_series_equal(excess[currency], (price.pct_change() + known * gap / 360).dropna(), check_names=False, check_freq=False)


def test_simulated_returns_are_plausible():
    returns = universes.synthetic_multi_asset()
    sharpe = np.sqrt(252) * returns.mean() / returns.std()
    volatility = np.sqrt(252) * returns.std()
    assert list(returns) == list(universes.ASSET_CLASS)
    assert sharpe.abs().max() < 1.0                              # 27 years: standard error 0.19 around at most 0.3
    assert 0.01 < volatility.min() < 0.02 and 0.2 < volatility.max() < 0.25
    assert returns["UST 10Y"].corr(returns["Nasdaq"]) < -0.1 and returns["UST 10Y"].corr(returns["UST 30Y"]) > 0.7

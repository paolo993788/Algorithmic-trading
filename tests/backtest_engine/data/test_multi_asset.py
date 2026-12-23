"""Multi-asset returns: accruals, timing of the interest rates and costs."""

import numpy as np
import pandas as pd

from backtest_engine.data import fred, multi_asset

QUOTES = multi_asset.DOLLARS_PER_UNIT | multi_asset.UNITS_PER_DOLLAR


def test_excess_returns_use_rates_known_at_the_time(monkeypatch):
    days = pd.bdate_range("2023-12-01", "2024-04-30")
    rng = np.random.default_rng(4)
    ids = ["DGS2", "DGS10", "DGS30", "DTB3", "NASDAQCOM", "NIKKEI225", *QUOTES.values()]
    daily = pd.DataFrame(
        np.exp(0.01 * rng.standard_normal((len(days), len(ids))).cumsum(axis=0)),
        index=days,
        columns=ids,
    )
    months = pd.date_range("2023-11-01", "2024-04-01", freq="MS")
    monthly = pd.DataFrame(
        rng.uniform(0, 5, (len(months), 8)),
        index=months,
        columns=[fred.INTERBANK[c] for c in ["USD", *QUOTES]] + [fred.JAPAN_CALL_MONEY],
    )
    tables = {True: daily, False: monthly}
    monkeypatch.setattr(
        fred, "series", lambda names, start=None, end=None: tables["DGS10" in names][names].copy()
    )
    excess = multi_asset.multi_asset_returns("2023-12-01", "2024-04-30")

    gap = days.to_series().diff().dt.days
    bill = daily["DTB3"].shift(1) / 100 * gap / 360  # accrues at the rate of the day before
    pd.testing.assert_series_equal(
        excess["Nasdaq"],
        (daily["NASDAQCOM"].pct_change() - bill).dropna(),
        check_names=False,
        check_freq=False,
    )
    dollars = daily["NIKKEI225"] / daily["DEXJPUS"]
    pd.testing.assert_series_equal(
        excess["Nikkei (USD)"],
        (dollars.pct_change() - bill).dropna(),
        check_names=False,
        check_freq=False,
    )
    for currency, price in (("EUR", daily["DEXUSEU"]), ("JPY", 1 / daily["DEXJPUS"])):
        spread = (monthly[fred.INTERBANK[currency]] - monthly[fred.INTERBANK["USD"]]) / 100
        known = np.array([
            spread[(day - pd.DateOffset(months=1)).replace(day=1)] for day in days
        ])  # last month's average
        pd.testing.assert_series_equal(
            excess[currency],
            (price.pct_change() + known * gap / 360).dropna(),
            check_names=False,
            check_freq=False,
        )


def test_every_asset_has_a_class_and_a_cost():
    assert list(multi_asset.ASSUMED_COST_BP) == list(multi_asset.ASSET_CLASS)
    assert min(multi_asset.ASSUMED_COST_BP.values()) > 0

"""The synthetic data can replace the official ones: same functions, same arguments."""

import inspect

import numpy as np
import pytest

from backtest_engine import data
from backtest_engine.data.multi_asset import ASSET_CLASS

LOADERS = [name for name in data.__all__ if hasattr(data.synthetic, name) and name.islower()]


def test_every_loader_of_the_notebooks_has_a_stand_in():
    official = {name for name in data.__all__ if callable(getattr(data, name))}
    assert official - set(LOADERS) == {"cache_dir", "manifest", "repository_root"}


@pytest.mark.parametrize("name", LOADERS)
def test_a_stand_in_takes_the_same_arguments(name):
    official, synthetic = (
        {k: p.default for k, p in inspect.signature(getattr(module, name)).parameters.items()}
        for module in (data, data.synthetic)
    )
    assert official == synthetic


def test_prices_are_reproducible_and_within_the_dates():
    universe = data.synthetic.momentum_universe(end="2020-12-31")
    assert universe.shape[1] == 8 and str(universe.index[-1].date()) == "2020-12-31"
    assert (universe > 0).all(axis=None) and "not market data" in universe.attrs["source"]
    pair = data.synthetic.wti_brent("2001", "2005")
    assert list(pair) == ["WTI", "Brent"] and pair.index.year.unique().tolist() == [
        *range(2001, 2006)
    ]
    assert pair.equals(data.synthetic.wti_brent("2001", "2005"))
    assert data.synthetic.vix().min() >= 9


def test_currency_panel_agrees_with_its_daily_rates():
    panel = data.synthetic.fx_panel(["USD", "JPY"], "2010-01-01", "2012-12-31")
    assert list(panel["rates"]) == ["EUR", "USD", "JPY"] and len(panel["spot"]) == 36
    month_ends = panel["daily_spot"].resample("ME").last()
    np.testing.assert_allclose(month_ends, panel["spot"])


def test_simulated_returns_are_plausible():
    returns = data.synthetic.multi_asset_returns()
    sharpe = np.sqrt(252) * returns.mean() / returns.std()
    volatility = np.sqrt(252) * returns.std()
    assert list(returns) == list(ASSET_CLASS)
    assert sharpe.abs().max() < 1.0  # 27 years: standard error 0.19 around at most 0.3
    assert 0.01 < volatility.min() < 0.02 and 0.2 < volatility.max() < 0.25
    assert (
        returns["UST 10Y"].corr(returns["Nasdaq"]) < -0.1
        and returns["UST 10Y"].corr(returns["UST 30Y"]) > 0.7
    )

"""Breaks in the mean return and dependence on single episodes."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.evaluation import stability


def test_sup_wald_break_test():
    null = stability._sup_wald_null(0.15)
    # Andrews (1993), Table 1, one restriction, 15% trimming: 7.12 (10%), 8.68 (5%), 12.16 (1%).
    np.testing.assert_allclose(
        np.quantile(null, [0.90, 0.95, 0.99]), [7.12, 8.68, 12.16], rtol=0.04
    )
    rejections = [
        stability.sup_wald_break(np.random.default_rng(400 + s).standard_normal(500))["p"] < 0.05
        for s in range(100)
    ]
    assert np.mean(rejections) < 0.12
    x = pd.Series(
        np.random.default_rng(9).standard_normal(1000),
        index=pd.bdate_range("2010-01-01", periods=1000),
    )
    x.iloc[600:] += 0.35
    out = stability.sup_wald_break(x)
    assert out["p"] < 0.01 and abs(x.index.get_loc(out["break"]) - 599) < 60
    assert out["mean after"] - out["mean before"] == pytest.approx(0.35, abs=0.15)
    step = stability.sup_wald_break(np.r_[np.full(40, 1.0), np.full(60, -1.0)], lags=0)
    assert step["break"] == 39  # the last period with the first mean
    assert (step["mean before"], step["mean after"]) == (1.0, -1.0)


def test_episode_dependence():
    r = pd.Series([0.01] * 98 + [0.5, -0.2])
    table = stability.episode_dependence(r, n_removed=(0, 1), periods_per_year=1.0)
    assert table.loc[(0, "none"), "annual mean"] == pytest.approx(r.mean())
    assert table.loc[(1, "best removed"), "annual mean"] == pytest.approx((0.98 - 0.2) / 99)
    assert table.loc[(1, "worst removed"), "annual mean"] == pytest.approx((0.98 + 0.5) / 99)

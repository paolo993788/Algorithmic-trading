"""Currency styles: returns, signals, portfolios, timing and uncovered interest parity."""

import math

import numpy as np
import pandas as pd
import pytest

from backtest_engine.data import synthetic
from backtest_engine.strategies import currency_styles as fx

MONTHS = pd.date_range("2000-01-31", periods=6, freq="ME")


def test_excess_return_definition():
    spot = pd.DataFrame({"USD": [1.0, 1.1, 1.0], "JPY": [0.01, 0.01, 0.011]}, index=MONTHS[:3])
    rates = {"EUR": [3.0, 3.0, 9.0], "USD": [6.0, 1.0, 9.0], "JPY": [0.0, 0.0, 9.0]}
    rates = pd.DataFrame(rates, index=MONTHS[:3])  # the rates of a month are earned in the next one
    rx = fx.excess_returns(spot, rates)
    carry_usd = math.log(1 + 6 / 1200) - math.log(1 + 3 / 1200)
    assert rx.loc[MONTHS[1], "USD"] == pytest.approx(carry_usd + math.log(1.1))
    assert rx.loc[MONTHS[2], "JPY"] == pytest.approx(-math.log(1 + 3 / 1200) + math.log(1.1))
    assert len(rx) == 2


def test_cross_sectional_weights():
    signal = pd.DataFrame(
        [[5, 1, 3, 2, 4, 0], [np.nan, 1, 2, np.nan, np.nan, 3]],
        columns=list("abcdef"),
        index=MONTHS[:2],
    )
    w = fx.cross_sectional_weights(signal, n=2)
    assert list(w.iloc[0]) == [0.5, -0.5, 0.0, 0.0, 0.5, -0.5]
    assert w.iloc[1].isna().all()  # fewer than 2n valid signals: no position
    r = fx.cross_sectional_weights(signal.iloc[:1], n=2, scheme="rank").iloc[0]
    assert r.sum() == pytest.approx(0.0) and r.abs().sum() == pytest.approx(2.0)
    assert r["a"] == r.max() and r["f"] == r.min()


def test_cross_sectional_weights_with_ties_and_missing_values():
    rng = np.random.default_rng(3)
    values = np.round(rng.normal(size=(60, 7)), 1)
    values[rng.random((60, 7)) < 0.2] = np.nan
    signal = pd.DataFrame(values)
    equal, rank = (
        fx.cross_sectional_weights(signal, n=2),
        fx.cross_sectional_weights(signal, n=2, scheme="rank"),
    )
    for row, w, v in zip(values, equal.to_numpy(), rank.to_numpy()):
        ok = np.flatnonzero(~np.isnan(row))
        if ok.size < 4:
            assert np.isnan(w).all() and np.isnan(v).all()
            continue
        order = ok[np.argsort(row[ok], kind="stable")]  # ties: the first column is the lower one
        expected = np.zeros(7)
        expected[order[:2]], expected[order[-2:]] = -0.5, 0.5
        np.testing.assert_array_equal(w, expected)
        ranks = np.array([
            np.mean(row[ok] < x) + 0.5 * np.mean(row[ok] == x) for x in row[ok]
        ])  # ties share a rank
        assert (v[np.isnan(row)] == 0.0).all() and np.abs(v).sum() == pytest.approx(2.0)
        np.testing.assert_allclose(
            v[ok], 2.0 * (ranks - 0.5) / np.abs(ranks - 0.5).sum(), atol=1e-12
        )
    assert np.isnan(equal.to_numpy()).any() and (rank.sum(axis=1).abs() < 1e-12).all()
    assert (
        (fx.cross_sectional_weights(pd.DataFrame(np.ones((1, 6))), scheme="rank") == 0.0)
        .all()
        .all()
    )
    with pytest.raises(ValueError):
        fx.cross_sectional_weights(signal, scheme="value")


def test_signals_use_only_past_information():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2000-01-31", periods=120, freq="ME")
    rx = pd.DataFrame(rng.normal(0, 0.02, (120, 4)), index=idx, columns=list("abcd"))
    spot = np.exp(rx.cumsum())
    base_mom, base_val = fx.momentum_signal(rx, 12, 1), fx.value_signal(spot, 60)
    shocked_rx = rx.copy()
    shocked_rx.iloc[90:] += 0.5
    shocked_spot = np.exp(shocked_rx.cumsum())
    pd.testing.assert_frame_equal(
        fx.momentum_signal(shocked_rx, 12, 1).iloc[:90], base_mom.iloc[:90]
    )
    pd.testing.assert_frame_equal(fx.value_signal(shocked_spot, 60).iloc[:90], base_val.iloc[:90])
    # skipping the most recent month: a shock in month t does not enter the signal at t
    one = rx.copy()
    one.iloc[50] += 1.0
    assert np.allclose(fx.momentum_signal(one, 12, 1).iloc[50], base_mom.iloc[50])
    assert not np.allclose(
        fx.momentum_signal(one, 12, 0).iloc[50], fx.momentum_signal(rx, 12, 0).iloc[50]
    )
    val = fx.value_signal(spot, 60, window=12).iloc[100]
    expected = np.log(spot).iloc[100 - 66 : 100 - 53].mean() - np.log(spot).iloc[100]
    pd.testing.assert_series_equal(val, expected, check_names=False)


def test_portfolio_timing_and_costs():
    rx = pd.DataFrame(
        {"a": [0.01, 0.02, 0.03, 0.04], "b": [0.0, -0.01, 0.0, 0.01]}, index=MONTHS[1:5]
    )
    w = pd.DataFrame({"a": [1.0, 1.0, -1.0, -1.0], "b": [-1.0, -1.0, 1.0, 1.0]}, index=MONTHS[:4])
    out = fx.portfolio_returns(w, rx, cost_bp=10.0)
    # weights set at the end of month t earn the excess return of month t + 1
    np.testing.assert_allclose(out["gross"].to_numpy(), [0.01, 0.03, -0.03, -0.03])
    np.testing.assert_allclose(out["turnover"].to_numpy(), [2.0, 0.0, 4.0, 0.0])
    np.testing.assert_allclose(
        out["net"].to_numpy(), out["gross"].to_numpy() - 1e-3 * out["turnover"].to_numpy()
    )


def test_realised_variance_and_volatility_management_timing():
    days = pd.bdate_range("2000-01-03", "2000-03-31")
    rng = np.random.default_rng(3)
    daily = pd.DataFrame(
        np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), 2)), axis=0)),
        index=days,
        columns=["a", "b"],
    )
    months = pd.date_range("2000-01-31", periods=3, freq="ME")
    w = pd.DataFrame({"a": [1.0, 0.5, 0.5], "b": [-1.0, -0.5, -0.5]}, index=months)
    rv = fx.realised_variance(w, daily)
    r = np.log(daily).diff()
    feb = r.loc["2000-02"]
    assert rv.loc[months[1]] == pytest.approx(
        float(((feb["a"] - feb["b"]) ** 2).sum())
    )  # January weights in February
    ret = pd.Series([0.01, 0.02, 0.03], index=months, name="carry")
    vm = fx.volatility_managed(ret, rv, target=0.1, max_leverage=100)
    assert np.isnan(vm.iloc[0])
    assert vm.iloc[2] == pytest.approx(0.03 * 0.01 / (12 * rv.iloc[1]))


def test_volatility_scaling_uses_past_volatility_only():
    rng = np.random.default_rng(4)
    r = pd.DataFrame(
        {"x": rng.normal(0, 0.02, 100)}, index=pd.date_range("2000-01-31", periods=100, freq="ME")
    )
    shocked = r.copy()
    shocked.iloc[60:] *= 5
    a, b = fx.volatility_scaled(r, window=36), fx.volatility_scaled(shocked, window=36)
    # The scale at t uses the returns up to t - 1, and it has a limit.
    pd.testing.assert_frame_equal((a / r).iloc[:61], (b / shocked).iloc[:61])
    quiet = fx.volatility_scaled(r / 100, window=36, max_leverage=3.0)
    np.testing.assert_allclose(quiet.iloc[36:], 3.0 * r.iloc[36:] / 100)
    assert a.iloc[:36].isna().all().all()
    assert a.iloc[37, 0] == pytest.approx(
        r.iloc[37, 0] * 0.10 / (r.iloc[1:37, 0].std() * math.sqrt(12))
    )


def test_grid_and_styles_on_a_panel_with_a_carry_premium():
    panel = synthetic.fx_panel()
    rx = fx.excess_returns(panel["spot"], panel["rates"])
    styles, grid = fx.styles(panel, rx), fx.grid(panel, rx, cost_bp=2.0)
    styles["short momentum"] = fx.momentum_signal(rx, 3, 0)
    names = {"carry": "carry", "momentum": "momentum 12-1", "value": "value 60m"}
    names["short momentum"] = "momentum 3-0"
    for style, name in names.items():
        for n, scheme in ((3, "equal"), (2, "rank")):
            weights = fx.cross_sectional_weights(styles[style], n, scheme)
            net = fx.portfolio_returns(weights, rx, cost_bp=2.0)["net"]
            np.testing.assert_allclose(grid[f"{name} n={n} {scheme}"].dropna(), net.dropna())
    assert grid.shape[1] == 3 * 2 * (1 + 6 + 2) and grid["carry n=3 equal"].mean() > 0


def test_level_factor_is_the_mean_of_the_currencies():
    rx = pd.DataFrame({"a": [0.01, 0.03], "b": [0.03, -0.01]}, index=MONTHS[:2])
    assert fx.level_factor(rx).tolist() == pytest.approx([0.02, 0.01])


def test_uip_regression_recovers_beta_one_when_parity_holds():
    rng = np.random.default_rng(5)
    idx = pd.date_range("1990-01-31", periods=400, freq="ME")
    rates = pd.DataFrame(
        {
            "EUR": 3 + np.cumsum(rng.normal(0, 0.2, 400)),
            "A": 6 + np.cumsum(rng.normal(0, 0.2, 400)),
            "B": 1 + np.cumsum(rng.normal(0, 0.2, 400)),
        },
        index=idx,
    )
    ds = pd.DataFrame(index=idx, columns=["A", "B"], dtype=float)
    for c in ("A", "B"):
        fp = (rates["EUR"] - rates[c]) / 1200
        ds[c] = fp.shift(1) + rng.normal(
            0, 0.0005, 400
        )  # the currency depreciates by the differential
    spot = np.exp(ds.fillna(0.0).cumsum())
    table = fx.uip_regressions(spot, rates)
    assert table.loc["pooled (currency intercepts)", "beta"] == pytest.approx(1.0, abs=0.05)
    assert abs(table.loc["A", "t (beta = 1)"]) < 4


def test_pooled_parity_errors_are_clustered_by_month():
    rng = np.random.default_rng(6)
    months = pd.date_range("1990-01-31", periods=200, freq="ME")
    rates = pd.DataFrame(rng.uniform(0, 6, (200, 3)), index=months, columns=["EUR", "A", "B"])
    common = rng.normal(0, 0.02, 200)  # the same shock for both currencies
    spot = pd.DataFrame({c: np.exp(np.cumsum(common + rng.normal(0, 0.001, 200))) for c in "AB"})
    table = fx.uip_regressions(spot.set_axis(months), rates, lags=0)
    pooled = table.loc["pooled (currency intercepts)"]
    premium = (rates["EUR"].to_numpy()[:, None] - rates[["A", "B"]].to_numpy())[:-1] / 1200
    changes = np.diff(np.log(spot.to_numpy()), axis=0)
    x, y = premium - premium.mean(axis=0), changes - changes.mean(axis=0)
    beta = (x * y).sum() / (x**2).sum()
    scores = (x * (y - beta * x)).sum(axis=1)  # by month
    assert pooled["beta"] == pytest.approx(beta)
    assert pooled["NW s.e."] == pytest.approx(math.sqrt(scores @ scores) / (x**2).sum())
    r2 = 1 - ((y - beta * x) ** 2).sum() / (y**2).sum()
    assert pooled["R2"] == pytest.approx(r2) and pooled["months"] == 2 * 199

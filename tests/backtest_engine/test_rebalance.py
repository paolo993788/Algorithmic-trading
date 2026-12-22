"""Walk-forward rebalancing: timing (decision, lag, execution), drift, turnover and cost accounting, volatility
targeting and the absence of look-ahead."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import allocation as al
from backtest_engine import rebalance as rb


def returns(n=400, k=3, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0003, 0.01, (n, k)) * np.array([0.5, 1.0, 2.0][:k]), index=idx,
                        columns=list("abc")[:k])


def test_timing_lag_and_windows():
    r = returns()
    seen = []

    def allocator(window, current):
        seen.append(window[-1].copy())
        return al.equal_weight(window.shape[1])

    out = rb.walk_forward_allocation(r, allocator, lookback=60, lag=1)
    decisions = out["targets"].index
    assert all(d == d + pd.offsets.BMonthEnd(0) for d in decisions)       # last business day of each month
    assert decisions[-1] < r.index[-1] and r.index[-1].month == decisions[-1].month + 1   # incomplete month dropped
    assert r.index.get_loc(decisions[0]) + 1 >= 60
    np.testing.assert_allclose(seen[0], r.loc[decisions[0]].to_numpy())   # the window ends on the decision date
    first = r.index.get_loc(decisions[0])
    daily = out["daily"]
    assert (daily["gross"].iloc[:first + 2] == 0).all()                   # decide at d, trade at d+1, earn from d+2
    assert daily["gross"].iloc[first + 2] == pytest.approx(r.iloc[first + 2].mean())
    assert daily["turnover"].iloc[first + 1] == pytest.approx(1.0)        # from cash to fully invested


def test_drift_turnover_and_costs():
    r = returns(seed=1)
    out = rb.walk_forward_allocation(r, lambda w, c: np.array([0.2, 0.3, 0.5]), lookback=20, lag=0,
                                     cost=[1e-4, 2e-4, 3e-4])
    daily, held = out["daily"], out["weights"]
    np.testing.assert_allclose(daily["net"], daily["gross"] - daily["costs"])
    for t in range(1, len(r)):                                            # drift between trades
        if daily["turnover"].iloc[t] == 0 and held.iloc[t - 1].abs().sum() > 0:
            prev = held.iloc[t - 1].to_numpy()
            grown = prev * (1 + r.iloc[t].to_numpy())
            np.testing.assert_allclose(held.iloc[t].to_numpy(), grown / grown.sum(), rtol=1e-12)
    trades = daily.index[daily["turnover"] > 0]
    t = r.index.get_loc(trades[1])
    drifted = held.iloc[t - 1].to_numpy() * (1 + r.iloc[t].to_numpy())
    drifted /= drifted.sum()
    delta = np.abs(np.array([0.2, 0.3, 0.5]) - drifted)
    assert daily["turnover"].iloc[t] == pytest.approx(delta.sum())
    assert daily["costs"].iloc[t] == pytest.approx(delta @ [1e-4, 2e-4, 3e-4])
    # Identical assets never drift apart: after the first trade no turnover is needed.
    same = pd.DataFrame(np.repeat(r[["a"]].to_numpy(), 3, axis=1), index=r.index, columns=list("abc"))
    flat = rb.walk_forward_allocation(same, lambda w, c: al.equal_weight(3), lookback=20, lag=0)["daily"]
    assert np.count_nonzero(flat["turnover"].to_numpy() > 1e-12) == 1


def test_no_look_ahead():
    r = returns(seed=2)

    def minvar(window, current):
        return al.minimum_variance(np.cov(window, rowvar=False))

    base = rb.walk_forward_allocation(r, minvar, lookback=60, lag=1)
    cut = 250
    shocked = r.copy()
    shocked.iloc[cut:] *= 5.0
    out = rb.walk_forward_allocation(shocked, minvar, lookback=60, lag=1)
    before = base["targets"].index < r.index[cut]
    pd.testing.assert_frame_equal(base["targets"][before], out["targets"][before])
    pd.testing.assert_frame_equal(base["daily"].iloc[:cut], out["daily"].iloc[:cut])


def test_volatility_target_and_break_even():
    r = returns(seed=3)
    out = rb.walk_forward_allocation(r, lambda w, c: al.equal_weight(3), lookback=120, lag=1, target_vol=0.10,
                                     max_leverage=10.0)
    for d, target in out["targets"].iterrows():
        window = r.loc[:d].iloc[-120:].to_numpy()
        vol = np.sqrt(target.to_numpy() @ np.cov(window, rowvar=False) @ target.to_numpy() * 252)
        assert vol == pytest.approx(0.10, rel=1e-10)
    capped = rb.walk_forward_allocation(r, lambda w, c: al.equal_weight(3), lookback=120, lag=1, target_vol=0.10,
                                        max_leverage=1.2)
    assert capped["targets"].abs().sum(axis=1).max() <= 1.2 + 1e-12
    s = pd.DataFrame({"gross": [0.002, 0.002], "costs": [0.001, 0.001]})
    b = pd.DataFrame({"gross": [0.001, 0.001], "costs": [0.0005, 0.0005]})
    assert rb.break_even_multiplier(s, b) == pytest.approx(2.0)          # advantage 0.001 vs extra costs 0.0005
    assert rb.break_even_multiplier(s) == pytest.approx(2.0)
    assert np.isnan(rb.break_even_multiplier(b, s))


def test_volatility_target_with_one_asset():
    r = returns(k=1, seed=3)
    lookback = 120
    target_vol = 0.10
    out = rb.walk_forward_allocation(r, lambda window, current: np.array([1.0]), lookback=lookback,
                                     target_vol=target_vol, max_leverage=10.0)
    assert not out["targets"].empty
    for date, target in out["targets"].iterrows():
        window = r.loc[:date, "a"].iloc[-lookback:]
        annual_vol = window.std() * np.sqrt(252)
        assert target["a"] * annual_vol == pytest.approx(target_vol, rel=1e-10)


def day_by_day(r, allocator, lookback, lag, cost, target_vol, max_leverage):
    """The documented timing written as a plain daily recursion (reference)."""
    x = r.to_numpy()
    n_obs, n = x.shape
    decisions = {r.index.get_loc(d) for d in rb.rebalance_dates(r.index) if r.index.get_loc(d) + 1 >= lookback}
    w, pending = np.zeros(n), {}
    held, gross, costs = np.zeros((n_obs, n)), np.zeros(n_obs), np.zeros(n_obs)
    for t in range(n_obs):
        gross[t] = w @ x[t]
        w = w * (1.0 + x[t]) / (1.0 + gross[t])
        if t in decisions:
            window = x[t - lookback + 1:t + 1]
            target = allocator(window, w)
            if target_vol is not None:
                vol = np.sqrt(target @ np.cov(window, rowvar=False) @ target * 252.0)
                target = target * min(target_vol / vol, max_leverage)
            pending[t + lag] = target
        if t in pending:
            costs[t] = np.abs(pending[t] - w) @ cost
            w = pending[t]
        held[t] = w
    return held, gross, costs


@pytest.mark.parametrize("lag", [0, 1, 30])                                   # 30 days: decisions overlap
@pytest.mark.parametrize("target_vol", [None, 0.15])
def test_matches_the_daily_recursion(lag, target_vol):
    r = returns(n=500, seed=4)
    cost = np.array([1e-4, 5e-4, 2e-4])

    def allocator(window, current):                                          # long-short, depends on the drifted weights
        return np.sign(window.mean(axis=0)) * np.array([0.6, 0.5, 0.4]) + 0.25 * current

    out = rb.walk_forward_allocation(r, allocator, lookback=60, lag=lag, cost=cost, target_vol=target_vol, max_leverage=3.0)
    held, gross, costs = day_by_day(r, allocator, 60, lag, cost, target_vol, 3.0)
    np.testing.assert_allclose(out["weights"], held, atol=1e-13)
    np.testing.assert_allclose(out["daily"]["gross"], gross, atol=1e-15)
    np.testing.assert_allclose(out["daily"]["costs"], costs, atol=1e-16)
    np.testing.assert_allclose(out["daily"]["leverage"], np.abs(held).sum(axis=1), atol=1e-13)


def test_first_decision_needs_a_full_window():
    r = returns(n=120, seed=5)
    month_ends = r.index.get_indexer(rb.rebalance_dates(r.index))
    for lookback, first in ((month_ends[1] + 1, month_ends[1]), (month_ends[1] + 2, month_ends[2])):
        sizes = []
        out = rb.walk_forward_allocation(r, lambda x, w: sizes.append(len(x)) or np.full(3, 1.0 / 3.0), lookback=lookback)
        assert out["targets"].index[0] == r.index[first] and set(sizes) == {lookback}

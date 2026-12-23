"""Data-snooping tests by simulation: size without skill, power with skill, family-wise error."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from backtest_engine.evaluation import metrics, overfitting, snooping
from backtest_engine.evaluation.snooping import SnoopingTest


def test_naive_test_overrejects_while_reality_check_and_spa_keep_their_size():
    """The best of 20 strategies without skill looks significant if the search is ignored."""
    naive, rc, spa = [], [], []
    for s in range(150):
        R = np.random.default_rng(100 + s).standard_normal((400, 20))
        test = SnoopingTest(R, mean_block=1.0, n_boot=399, seed=s)
        naive.append(test.naive()["p"] < 0.05)
        rc.append(test.reality_check()["p"] < 0.05)
        spa.append(test.spa()["p_consistent"] < 0.05)
    assert np.mean(naive) > 0.45  # 1 - 0.95^20 = 0.64 in theory
    assert (
        np.mean(rc) < 0.10 and np.mean(spa) < 0.10
    )  # nominal 5%; binomial s.d. 1.8% with 150 samples


def test_spa_power_and_robustness_to_poor_strategies():
    rng = np.random.default_rng(7)
    detected = []
    for s in range(30):
        R = rng.standard_normal((500, 20))
        R[:, 3] += 0.2  # t about 4.5
        detected.append(
            SnoopingTest(R, mean_block=1.0, n_boot=499, seed=s).spa()["p_consistent"] < 0.05
        )
    assert np.mean(detected) > 0.9
    # Adding clearly worse, volatile strategies destroys the power of the Reality Check but not of
    # the SPA test.
    good = np.random.default_rng(8).standard_normal((500, 1)) + 0.15
    bad = 3.0 * np.random.default_rng(9).standard_normal((500, 50)) - 1.0
    alone = SnoopingTest(good, mean_block=1.0, n_boot=999, seed=1)
    crowd = SnoopingTest(np.hstack([good, bad]), mean_block=1.0, n_boot=999, seed=1)
    assert alone.reality_check()["p"] < 0.05 and crowd.reality_check()["p"] > 0.5
    spa = crowd.spa()
    assert spa["p_consistent"] < 0.05 and spa["p_lower"] <= spa["p_consistent"] <= spa["p_upper"]


def test_romano_wolf_controls_familywise_error_and_beats_bonferroni_under_correlation():
    def correlated(rng, n, k, rho, mean):
        common = rng.standard_normal((n, 1))
        return mean + math.sqrt(rho) * common + math.sqrt(1 - rho) * rng.standard_normal((n, k))

    false_discoveries = []
    for s in range(100):
        R = correlated(np.random.default_rng(200 + s), 400, 15, 0.5, 0.0)
        false_discoveries.append(
            SnoopingTest(R, mean_block=1.0, n_boot=399, seed=s).romano_wolf(0.05)["reject"].any()
        )
    assert np.mean(false_discoveries) < 0.10  # FWER at most about 5%
    # 20 strategies sharing 95% of their variance, each with a modest edge: Bonferroni treats them
    # as 20 independent chances, the stepdown sees that they are nearly one strategy.
    rw, bonferroni = [], []
    for s in range(10):
        R = correlated(np.random.default_rng(300 + s), 500, 20, 0.95, 0.09)
        table = SnoopingTest(R, mean_block=1.0, n_boot=999, seed=s).romano_wolf(0.05)
        rw.append(int(table["reject"].sum()))
        bonferroni.append(int((table["p_single"] <= 0.05 / 20).sum()))
        assert np.all(
            np.diff(table["p_adjusted"].to_numpy()) >= 0
        )  # adjusted p-values increase down the ranking
    assert all(a >= b for a, b in zip(rw, bonferroni)) and sum(rw) > 1.5 * sum(bonferroni)


def test_constant_strategies_are_dropped_and_names_kept():
    R = pd.DataFrame(np.random.default_rng(5).standard_normal((300, 3)), columns=["a", "b", "c"])
    R["never trades"] = 0.0
    test = SnoopingTest(R, n_boot=99, seed=0)
    assert test.names == ["a", "b", "c"] and test.dropped == ["never trades"]
    assert set(test.romano_wolf().index) == {"a", "b", "c"}
    with pytest.raises(ValueError):
        SnoopingTest(R.iloc[:10], n_boot=9)


def test_statistics_match_their_definitions():
    rng = np.random.default_rng(12)
    returns, benchmark = rng.normal(0.02, 1.0, (400, 6)), rng.standard_normal(400)
    test = SnoopingTest(returns, benchmark, mean_block=4.0, n_boot=500, seed=3)
    d = returns - benchmark[:, None]
    centred = 20.0 * (test.draws - d.mean(axis=0))
    np.testing.assert_allclose(test.t, 20.0 * d.mean(axis=0) / test.omega)
    best = 20.0 * d.mean(axis=0).max()
    out = test.reality_check()
    assert out["statistic"] == pytest.approx(best)
    assert out["p"] == np.mean(centred.max(axis=1) >= best)
    threshold = -test.omega / 20.0 * math.sqrt(2 * math.log(math.log(400)))
    means = d.mean(axis=0)
    for name, g in {
        "upper": means,
        "lower": np.maximum(means, 0),
        "consistent": np.where(means > threshold, means, 0),
    }.items():
        null = np.maximum(0, (20.0 * (test.draws - g) / test.omega).max(axis=1))
        np.testing.assert_allclose(test.null_max_t(name), null)
        assert test.spa()[f"p_{name}"] == np.mean(null >= test.t.max())
    with pytest.raises(ValueError, match="recentring"):
        test.null_max_t("middle")


def test_stepdown_removes_the_strategies_already_judged():
    returns = np.random.default_rng(13).normal([0.12, 0.05, 0.0], 1.0, (500, 3))
    test = SnoopingTest(pd.DataFrame(returns, columns=["a", "b", "c"]), mean_block=1.0, n_boot=800)
    table = test.romano_wolf(0.05)
    t_star = 500**0.5 * (test.draws - test.dbar) / test.omega
    order = [test.names.index(name) for name in table.index]
    raw = [np.mean(t_star[:, order[i:]].max(axis=1) >= table["t"].iloc[i]) for i in range(3)]
    np.testing.assert_allclose(table["p_adjusted"], np.maximum.accumulate(raw))
    np.testing.assert_allclose(table["p_single"], stats.norm.sf(table["t"]))
    assert table["reject"].tolist() == [p <= 0.05 for p in table["p_adjusted"]]
    summary = test.summary(0.05)
    assert summary["best"] == table.index[0] and summary["strategies"] == 3
    assert summary["Romano-Wolf rejections (5%)"] == table["reject"].sum()
    assert summary["Bonferroni rejections (5%)"] == (table["p_single"] <= 0.05 / 3).sum()


def test_default_block_is_the_median_of_the_strategies():
    from backtest_engine.evaluation.dependence import optimal_block_length

    rng = np.random.default_rng(14)
    returns = np.column_stack([
        np.convolve(rng.normal(size=640), np.ones(k), "valid")[:600] for k in (1, 5, 20)
    ])
    blocks = [optimal_block_length(column) for column in returns.T]
    assert SnoopingTest(returns, n_boot=9).mean_block == sorted(blocks)[1]


def test_size_study_keeps_the_correlations_of_the_grid():
    common = np.random.default_rng(15).standard_normal((300, 1))
    same = pd.DataFrame(np.repeat(common, 8, axis=1))
    different = pd.DataFrame(np.random.default_rng(16).standard_normal((300, 8)))
    alike, apart = (
        snooping.size_without_skill(r, 80, seed=1, n_obs=100, n_boot=99) for r in (same, different)
    )
    assert alike["naive"] < 0.15 < apart["naive"]  # one trial against eight: 5% and 34% in theory
    assert (apart.drop("naive") < 0.15).all()


def test_report_on_a_search():
    days = pd.bdate_range("2015-01-01", periods=600)
    returns = np.random.default_rng(17).normal(0, 0.01, (600, 5))
    returns[:300, 2] += 0.004  # skill that disappears
    returns[300:, 4] += 0.008  # and skill that was not there: the best of the whole sample
    returns = pd.DataFrame(returns, index=days, columns=list("abcde"))
    report = snooping.search_report(returns, days[299], seed=4)
    late = returns.iloc[300:]
    assert report["in-sample winner"] == "c"
    assert report["Sharpe in sample"] == pytest.approx(
        metrics.sharpe_ratio(returns["c"].iloc[:300])
    )
    after = [metrics.sharpe_ratio(late[c]) for c in late]
    assert report["Sharpe out of sample"] == pytest.approx(after[2])
    assert report["median out-of-sample Sharpe of the grid"] == pytest.approx(np.median(after))
    early = returns.iloc[:300]
    deflated = overfitting.deflated_sharpe_ratio(early["c"], early.mean() / early.std())
    assert report["deflated Sharpe ratio of the winner"] == pytest.approx(deflated["dsr"])
    spa = SnoopingTest(late, seed=4).spa()["p_consistent"]
    assert report["SPA p (consistent), out of sample"] == spa
    assert (
        report["SPA p (consistent), full sample"]
        == SnoopingTest(returns, seed=4).spa()["p_consistent"]
    )

"""Sharpe ratio after a search, effective number of trials and probability of overfitting."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine import require_cpp
from backtest_engine.evaluation import overfitting
from backtest_engine.evaluation.snooping import SnoopingTest
from backtest_engine.reference import strategies as reference

core = require_cpp()


def test_cscv_matches_reference():
    rng = np.random.default_rng(0)
    R = rng.standard_normal((803, 12)) * 0.01
    R[:, 3] = 0.0  # a configuration that never trades (zero Sharpe, ties)
    cpp = core.cscv(R, 8, 0)
    ref = reference.cscv(R, 8)
    assert cpp["n_combinations"] == 70
    np.testing.assert_allclose(np.sort(cpp["logit"]), np.sort(ref["logit"]), rtol=1e-12)
    assert cpp["pbo"] == pytest.approx(ref["pbo"])


def test_pbo_is_one_half_on_average_for_pure_noise():
    # Without skill the OOS rank of the IS winner is uniform, so E[PBO] = 0.5. A single
    # dataset gives a noisy estimate (s.d. about 0.17 here), so we average 40 datasets
    # (standard error about 0.027) and allow a band of 0.1.
    pbos = [
        core.cscv(np.random.default_rng(1000 + s).standard_normal((1600, 50)), 10, 0)["pbo"]
        for s in range(40)
    ]
    assert np.mean(pbos) == pytest.approx(0.5, abs=0.1)


def test_pbo_small_with_a_genuinely_better_strategy():
    rng = np.random.default_rng(2)
    R = rng.standard_normal((4000, 50)) * 0.01
    R[:, 7] += 0.004  # Sharpe about 6 per year: dominant in every subsample
    out = core.cscv(R, 16, 0)
    assert out["pbo"] < 0.05
    assert np.all(np.asarray(out["best"]) == 7)


def test_probability_of_overfitting_of_a_table():
    returns = pd.DataFrame(np.random.default_rng(4).standard_normal((400, 10)))
    out = overfitting.probability_of_backtest_overfitting(returns, blocks=8)
    assert out["pbo"] == reference.cscv(returns, 8)["pbo"] and out["n_combinations"] == 70


def test_psr_is_one_half_at_the_estimate():
    r = np.random.default_rng(0).standard_normal(1000) * 0.01 + 0.002
    sr = r.mean() / r.std(ddof=1)
    assert overfitting.probabilistic_sharpe_ratio(r, sr) == pytest.approx(0.5, abs=1e-12)
    assert overfitting.probabilistic_sharpe_ratio(r, 0.0) > 0.99


def test_expected_max_sharpe_matches_simulation():
    # Maximum of 1000 independent standard normals: E[max] = 3.241 by simulation.
    rng = np.random.default_rng(1)
    simulated = rng.standard_normal((20000, 1000)).max(axis=1).mean()
    assert overfitting.expected_max_sharpe(1.0, 1000) == pytest.approx(simulated, abs=0.05)


def test_deflated_sharpe_penalises_many_trials():
    r = np.random.default_rng(2).standard_normal(2500) * 0.01 + 0.0006
    few = overfitting.deflated_sharpe_ratio(r, np.random.default_rng(3).normal(0, 0.02, 5))
    many = overfitting.deflated_sharpe_ratio(r, np.random.default_rng(3).normal(0, 0.02, 1000))
    assert many["benchmark_sharpe"] > few["benchmark_sharpe"]
    assert many["dsr"] < few["dsr"]


def test_deflated_ratio_is_the_probability_of_beating_the_best_of_the_trials():
    r = np.random.default_rng(5).normal(0.0006, 0.01, 2500)
    trials = np.random.default_rng(6).normal(0.0, 0.02, 40)
    out = overfitting.deflated_sharpe_ratio(r, trials)
    benchmark = overfitting.expected_max_sharpe(trials.var(ddof=1), 40)
    assert out["benchmark_sharpe"] == benchmark and out["n_trials"] == 40
    assert out["dsr"] == overfitting.probabilistic_sharpe_ratio(r, benchmark)


def test_skewness_and_fat_tails_lower_the_probability():
    # With a positive ratio, negative skewness and kurtosis make the estimate less precise.
    normal = np.random.default_rng(7).normal(0.0, 1.0, 1000)
    crash = np.r_[normal[:990], np.full(10, -8.0)]
    normal, crash = (0.1 + (x - x.mean()) / x.std(ddof=1) for x in (normal, crash))
    likely, unsure = map(overfitting.probabilistic_sharpe_ratio, (normal, crash))
    assert 0.5 < unsure < likely


def test_expected_maximum_between_one_and_two_trials():
    two = overfitting.expected_max_normal(2.0)
    assert [overfitting.expected_max_normal(n) for n in (0.5, 1.0, 1.5)] == [0.0, 0.0, two / 2]
    assert overfitting.trials_for_expected_max(-0.1) == 1.0


def test_correlation_factor_reproduces_the_correlations():
    x = np.random.default_rng(8).standard_normal((300, 5)) @ np.random.default_rng(9).normal(
        size=(5, 5)
    )
    factor = overfitting.correlation_factor(x)
    np.testing.assert_allclose(factor @ factor.T, np.corrcoef(x, rowvar=False), atol=1e-12)


def test_effective_number_of_trials():
    rng = np.random.default_rng(6)
    base = rng.standard_normal((5000, 4))
    for method in ("max", "participation"):
        assert overfitting.effective_number_of_trials(
            np.repeat(base[:, :1], 10, axis=1), method
        ) == pytest.approx(1.0, abs=0.05)
    blocks = np.repeat(base, 5, axis=1)  # 4 independent groups of 5 identical trials
    assert overfitting.effective_number_of_trials(blocks, "participation") == pytest.approx(
        4.0, rel=0.01
    )
    assert overfitting.effective_number_of_trials(blocks, "max") == pytest.approx(4.0, rel=0.1)
    independent = rng.standard_normal((20_000, 30))
    assert overfitting.effective_number_of_trials(independent, "max") == pytest.approx(
        30.0, rel=0.1
    )
    assert overfitting.effective_number_of_trials(independent, "participation") == pytest.approx(
        30.0, rel=0.05
    )
    # The expected-maximum formula and its inverse. The formula approximates the exact expected
    # maximum of 30 standard normals, 2.043, to within 2%.
    assert overfitting.expected_max_normal(30) == pytest.approx(2.043, rel=0.02)
    assert overfitting.trials_for_expected_max(
        overfitting.expected_max_normal(57.0)
    ) == pytest.approx(57.0, rel=1e-8)
    # The bootstrap version agrees with the Gaussian one for i.i.d. data.
    test = SnoopingTest(independent[:2000, :12], mean_block=1.0, n_boot=4000, seed=2)
    assert test.effective_trials() == pytest.approx(12.0, rel=0.15)
    trials = rng.standard_normal((1000, 50)) * 0.01
    full = overfitting.deflated_sharpe_ratio(trials[:, 0], trials.mean(0) / trials.std(0))
    same = overfitting.deflated_sharpe_ratio(
        trials[:, 0], trials.mean(0) / trials.std(0), n_trials=50
    )
    fewer = overfitting.deflated_sharpe_ratio(
        trials[:, 0], trials.mean(0) / trials.std(0), n_trials=5
    )
    assert (
        same == full
        and fewer["benchmark_sharpe"] < full["benchmark_sharpe"]
        and fewer["dsr"] > full["dsr"]
    )


def test_effective_number_of_few_trials_and_wrong_method():
    x = np.random.default_rng(10).standard_normal((50, 3))
    x[:, 1:] = 0.0  # configurations that never trade do not count
    assert overfitting.effective_number_of_trials(x) == 1.0
    with pytest.raises(ValueError, match="participation"):
        overfitting.effective_number_of_trials(
            np.random.default_rng(1).normal(size=(50, 3)), "mean"
        )

"""Titles, marks and labels of the figures of the notebooks, on small examples."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from backtest_engine.bars import engine, plans, sessions
from backtest_engine.bars.instruments import Instrument
from backtest_engine.charts import bar_strategies_and_ninjatrader as bar_charts
from backtest_engine.charts import data_snooping_and_multiple_testing as snooping_charts
from backtest_engine.charts import fx_style_premia as fx_charts
from backtest_engine.charts import multi_asset_time_series_momentum as momentum_charts
from backtest_engine.charts import multi_strategy_investment_committee as committee_charts
from backtest_engine.charts import portfolio_construction_under_estimation_error as portfolio_charts
from backtest_engine.charts import wti_brent_kalman_pairs as pairs_charts
from backtest_engine.charts.style import notebook_style
from backtest_engine.evaluation.snooping import SnoopingTest
from backtest_engine.evaluation.stability import episode_dependence

DAYS = pd.bdate_range("2018-01-01", periods=600)


@pytest.fixture(autouse=True)
def _style():
    notebook_style()


def texts(fig):
    """Texts of the header of a figure, or of its only plot, without line breaks."""
    everything = fig.texts + [text for ax in fig.axes for text in (*ax.texts, ax.title)]
    return " | ".join(text.get_text().replace("\n", " ") for text in everything)


def rules_table(before, after, **columns):
    table = pd.DataFrame({"Sharpe in sample": before, "Sharpe out of sample": after, **columns})
    return table.set_axis([f"rule {k}" for k in range(len(table))])


# --------------------------------------------------------------------------- momentum


@pytest.mark.parametrize("sharpe, title", [
    ([-0.2, -0.1, 0.3, -0.4], "Every look-back up to 20 days loses money after costs"),
    ([0.2, -0.1, 0.3, 0.4], "75% of the 4 rules have a positive Sharpe ratio after costs"),
])  # fmt: skip
def test_grid_names_the_short_lookbacks_that_lose(sharpe, title):
    rules = pd.DataFrame({"lookback": [10, 20, 30, 40], "com": 20.0, "Sharpe full": sharpe})
    returns = pd.DataFrame(index=DAYS)
    shown = texts(momentum_charts.robustness_grid(rules, returns))
    assert title in shown and "2018\u20132020" in shown


@pytest.mark.parametrize("after, verb", [([0.1, 0.0], "falls"), ([0.1, 0.9], "rises")])
def test_title_follows_the_best_rule(after, verb):
    rules = rules_table([0.1, 0.4], after, lookback=[20, 100])
    splits = {"logit": np.linspace(-1, 2, 50), "pbo": 0.31, "n_combinations": 12870}
    shown = texts(momentum_charts.overfitting(rules, "rule 1", splits))
    assert f"{verb} from a Sharpe ratio of 0.40 to {after[1]:.2f} out of sample" in shown
    assert "in 31% of 12,870 other splits" in shown


def test_baseline_shows_the_contributions_in_order():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 600), index=DAYS)
    table = pd.DataFrame({"returns": r, "gross": 2.0, "turnover": 0.1})
    contribution = pd.Series({"a": 0.02, "b": -0.01, "c": 0.005})
    summary = {"annual mean": 0.05, "max drawdown": 0.2, "annual volatility": 0.1, "Sharpe": 0.5}
    fig = momentum_charts.baseline(table, contribution, summary, 0.0005)
    ax = next(ax for ax in fig.axes if ax.get_title(loc="left").startswith("Contribution"))
    assert [label.get_text() for label in ax.get_yticklabels()] == ["b", "c", "a"]
    assert [text.get_text() for text in ax.texts] == ["\u22121.0", "+0.5", "+2.0"]
    assert "returned 5.0% a year, with a worst loss of 20%" in texts(fig)


# --------------------------------------------------------------------------- pairs and committee


def test_prices_name_the_day_of_the_widest_gap():
    pair = pd.DataFrame({"WTI": [50.0, -37.0, 60.0], "Brent": [55.0, 20.0, 58.0]}, index=DAYS[:3])
    shown = texts(pairs_charts.prices(pair, DAYS[1]))
    assert "between 57 dollars below Brent and 2 above it" in shown
    assert "on 2 January 2018, when WTI fell below zero" in shown


def test_grid_search_counts_the_rank_of_the_winner():
    rules = rules_table([0.5, 0.1, 0.2], [0.1, 0.3, 0.2])
    profit = pd.DataFrame(0.01, index=DAYS, columns=rules.index)
    chosen = {"rule 0": "best in sample", "rule 2": "textbook rule"}
    shown = texts(pairs_charts.grid_search(rules, profit, chosen, DAYS[300]))
    assert "falls from a Sharpe ratio of 0.50 to 0.10" in shown
    assert "the winner ranks 3 out of sample" in shown and "\u22120.96" in shown


def test_robust_variants_name_the_best_one():
    names = [("frozen 1988-2009", "model z"), ("walk-forward", "adaptive z")]
    profit = pd.DataFrame({name: 0.01 for name in names}, index=DAYS)
    spread = profit.groupby(profit.index.year).std() + 1
    table = pd.DataFrame({"Sharpe OOS": [0.2, 0.6], "Sharpe OOS ex Apr-May 2020": [0.1, 0.3]})
    fig = pairs_charts.robust_variants(profit, spread, table.set_index(profit.columns))
    shown = texts(fig)
    assert (
        "is 0.60: walk-forward parameters, adaptive z-score" in shown and "ratio is 0.30" in shown
    )


def test_committee_title_compares_the_two_versions_of_the_fund():
    returns = pd.DataFrame(0.001, index=DAYS, columns=["trend", "value", "capped", "controlled"])
    rows = {"Sharpe": [0, 0, 0.6, 0.5], "max drawdown": [0, 0, 0.3, 0.25]}
    table = pd.DataFrame(rows, index=returns.columns)
    exposure = pd.Series(1.0, index=DAYS)
    shown = texts(committee_charts.fund_performance(returns, exposure, table, 0.10))
    assert "lowers the fund's Sharpe ratio from 0.60 to 0.50" in shown
    assert "from 30% to 25%" in shown


def test_currency_titles():
    returns = pd.DataFrame(0.001, index=DAYS, columns=["carry", "momentum", "value", "level"])
    before = pd.Series({"carry": 5.63, "momentum": 1.0, "value": 1.0})
    since = pd.Series({"carry": -0.24, "momentum": -2.0, "value": 0.5})
    fig = fx_charts.cumulative_returns(returns, "2019-01-01", before, since)
    shown = texts(fig)
    assert "Carry returned 5.6% a year to 2018, and \u22120.2% a year since" in shown
    assert "momentum returned \u22122.0% a year and value +0.5%" in shown
    rules = rules_table([0.5, 0.1], [0.1, 0.3], style=["carry", "value"])
    shown = texts(fx_charts.grid_in_and_out_of_sample(rules, "late against early"))
    assert "ranks 2 of 2 out of sample" in shown and "correlate at \u22121.00" in shown


# --------------------------------------------------------------------------- portfolios


def test_robustness_names_the_only_rule_that_is_always_ahead():
    sharpe = pd.DataFrame([[0.2, 0.3], [0.4, 0.5], [0.5, 0.1]], columns=["x", "y"])
    sharpe.index = ["1/N", "Max div (LW)", "Min-var (LW)"]
    targeted = pd.Series({"x": True, "y": False})
    shown = texts(portfolio_charts.robustness(sharpe, targeted))
    assert "Only Max div (LW) is ahead of 1/N in all 2 settings" in shown
    sharpe.loc["Max div (LW)"] = 0.0
    shown = texts(portfolio_charts.robustness(sharpe, targeted))
    assert "None of the other 2 rules is ahead of 1/N in all 2 settings" in shown


def test_correlation_shows_the_pairs_below_the_diagonal():
    names = ["UST 2Y", "UST 10Y", "Nasdaq", "EUR", "GBP"]
    rng = np.random.default_rng(2)
    returns = pd.DataFrame(rng.normal(size=(600, 5)), index=DAYS, columns=names)
    returns["UST 10Y"] += returns["UST 2Y"]
    classes = pd.Series(["rates", "rates", "equity", "currency", "currency"], index=names)
    ax = portfolio_charts.correlation(returns, classes).axes[0]
    corr = returns.corr()
    cells = {text.xy: text.get_text() for text in ax.texts if hasattr(text, "xy")}
    assert sorted(cells) == [(j, i) for j in range(4) for i in range(j, 4)]
    assert cells[0, 0] == f"{corr.loc['UST 10Y', 'UST 2Y']:.2f}"
    assert cells[3, 3] == f"{corr.loc['GBP', 'EUR']:.2f}".replace("-", "−")


def test_drawdowns_that_began_in_the_same_year():
    path = np.r_[np.full(300, 0.001), np.full(300, -0.002)]
    net = pd.DataFrame({rule: path for rule in portfolio_charts.RULES}, index=DAYS)
    shown = texts(portfolio_charts.drawdowns(net))
    assert "Every rule's worst loss began in 2019 and was still open at the end of 2020" in shown
    recovered = net.copy()
    recovered.iloc[450:] = 0.01
    shown = texts(portfolio_charts.drawdowns(recovered))
    assert "The worst losses run from \u221226% to \u221226%" in shown
    recovered.iloc[590:] = -0.001  # a small loss is open at the end, but not the worst one
    shown = texts(portfolio_charts.drawdowns(recovered))
    assert "The worst losses run from \u221226% to \u221226%" in shown


# --------------------------------------------------------------------------- data snooping


def test_sorted_statistics_count_the_rejections():
    returns = np.random.default_rng(3).normal([0.3, 0.0, 0.0, 0.0], 1.0, (600, 4))
    tests = {name: SnoopingTest(returns, mean_block=1.0, n_boot=500, seed=1) for name in "abc"}
    shown = texts(snooping_charts.sorted_t(tests, 0.05))
    # Two rules of each grid pass the step-down test, and only one the Bonferroni threshold.
    assert "6 configurations pass the Romano-Wolf threshold and 3 the Bonferroni one" in shown
    assert "6 of 12 pass a naive test" in shown
    shown = texts(snooping_charts.max_t_null(tests, 0.05))
    assert "3 grids have a significant best configuration" in shown


def test_episodes_name_the_rules_that_turn_negative():
    lucky = pd.Series(np.r_[0.5, np.random.default_rng(4).normal(-0.0002, 0.001, 599)])
    steady = pd.Series(np.random.default_rng(5).normal(0.002, 0.001, 600))
    rules = {"a": lucky, "b": steady, "c": steady}
    episodes = {name: episode_dependence(r, (0, 1, 2)) for name, r in rules.items()}
    units = {"a": "days", "b": "months", "c": "days"}
    shown = texts(snooping_charts.episode_dependence(episodes, units))
    assert "turns negative without the best 1 days (a)" in shown
    kept = episodes["b"].loc[(2, "best removed"), "Sharpe"]
    assert f"b keeps {kept:.2f} without its best 2 months" in shown


# --------------------------------------------------------------------------- bars


def test_first_order_filled_is_on_the_path():
    path = pd.Series([4002.0, 4003.0, 3997.0, 4000.0])
    assert bar_charts._first_visit(path, 4002.5) == 0.5
    assert bar_charts._first_visit(path, 4000.0) == 1.5
    with pytest.raises(ValueError):
        bar_charts._first_visit(path, 4010.0)


def test_path_inside_a_bar_goes_first_to_the_closer_extreme():
    index = pd.bdate_range("2024-01-01", periods=3)
    quiet, bar = (4000.0, 4001.0, 3999.0, 4000.0), (4002.0, 4003.0, 3997.0, 4000.0)
    bars = pd.DataFrame([quiet, bar, quiet], columns=sessions.PRICES, index=index)
    plan = plans.empty_plan(index)
    plan.loc[index[0], ["long_type", "long_stop", "long_target"]] = [1, 3999.5, 4002.5]
    trade = engine.run(bars, plan, Instrument()).trades.iloc[0]
    example = {"bar": bars.iloc[1], "trade": trade, "stop": 3999.5, "target": 4002.5}
    ax = bar_charts.fill_path([example, example]).axes[0]
    assert [label.get_text() for label in ax.get_xticklabels()] == ["open", "high", "low", "close"]
    assert "the target fills first" in ax.get_title(loc="left")


def test_breakout_grid_counts_the_significant_rules():
    rules = rules_table([0.1, 0.4], [0.2, 0.1], entry=[10, 80], stop=[2.0, 2.0])
    rules["Sharpe full"] = [0.15, -0.2]
    bars = pd.DataFrame()
    bars.attrs["source"] = "synthetic bars"
    evidence = {"SPA p": 0.03, "significant": 1, "pbo": 0.5}
    shown = texts(bar_charts.donchian_grid(rules, "rule 1", evidence, bars))
    assert "50% of the 2 breakout rules make money, 1 of them significantly" in shown
    assert "on the simulated daily bars" in shown
    bars.attrs["source"] = "NinjaTrader export"
    shown = texts(bar_charts.donchian_grid(rules, "rule 1", evidence | {"significant": 0}, bars))
    assert "but none of them significantly" in shown and "from the platform" in shown


def test_share_of_the_growth_around_the_end_of_the_month():
    index = pd.Series(0.001, index=DAYS)
    held = pd.Series(np.arange(600) % 4 == 0, index=DAYS)
    rule = pd.DataFrame({"returns": index.where(held, 0.0) * 2, "held": held})
    fig = bar_charts.turn_of_month(rule, index, "index", 5.0)
    assert "25% of the days made 40% of the growth of the index" in texts(fig)
    losing = rule.assign(returns=-rule["returns"])
    assert "Sharpe ratio of \u2212" in texts(bar_charts.turn_of_month(losing, index, "index", 5.0))
    plt.close("all")

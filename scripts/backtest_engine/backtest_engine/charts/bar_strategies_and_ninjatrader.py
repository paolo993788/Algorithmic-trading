"""Figures of the notebook on bar strategies and NinjaTrader."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, DateFormatter

from .elements import (
    LOSS_TO_GAIN,
    colour_table,
    out_of_sample,
    sharpe_scatter,
    zero_line,
)
from .style import (
    DASH,
    DASHED,
    NEGATIVE,
    NOTEBOOK,
    SERIES,
    dot_key,
    figure_headline,
    fill_key,
    label_ends,
    line_key,
    note,
    number,
    number_axis,
    panel_key,
    percent_axis,
)

CHANNELS = {  # bars of the entry channel, by colour
    f"10{DASH}20": (10, 20),
    f"30{DASH}40": (30, 40),
    f"55{DASH}80 bars": (55, 80),
}


def _origin(bars: pd.DataFrame) -> str:
    return "simulated" if "synthetic" in bars.attrs["source"] else "from the platform"


def data(daily: pd.DataFrame, intraday: pd.DataFrame, session: np.ndarray):
    """Daily closes, and the bars of the session in the middle of the intraday sample."""
    day = intraday[session == session[len(intraday) // 2]]
    rising, first = day["close"] >= day["open"], day.index[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    left.plot(daily["close"], color=NOTEBOOK["ink2"], lw=1)
    left.margins(x=0)
    left.set_title(f"Daily closes, {_origin(daily)}")
    right.vlines(day.index, day["low"], day["high"], color=NOTEBOOK["residual"], lw=1)
    for bars, color in ((day[rising], SERIES[0]), (day[~rising], SERIES[1])):
        right.vlines(bars.index, bars["open"], bars["close"], color=color, lw=3)
    right.xaxis.set_major_formatter(DateFormatter("%H:%M"))
    right.set_title(f"5-minute bars of {first.day} {first:%B %Y}, {_origin(intraday)}")
    for ax in (left, right):
        number_axis(ax)
    figure_headline(
        fig,
        f"The rules run on {len(daily):,} daily bars and {session.max() + 1:,} sessions of "
        "5-minute bars",
        "Price in index points; the bars of the session show the open and the close (body), the "
        "high and the low (line)",
        key=[
            fill_key("close above the open", SERIES[0]),
            fill_key("close below the open", SERIES[1]),
            line_key("low to high", NOTEBOOK["residual"], 1.4),
        ],
    )
    return fig


def fill_path(examples: list):
    """Path assumed inside two bars that differ in the open, and the order that fills first.

    Each example has the `bar`, its `trade` and the levels of the `stop` and of the `target`.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, example in zip(axes, examples):
        bar, trade = example["bar"], example["trade"]
        high_first = bar["high"] - bar["open"] < bar["open"] - bar["low"]
        extremes = ["high", "low"] if high_first else ["low", "high"]
        path = bar[["open", *extremes, "close"]]
        for name, color in (("stop", NEGATIVE), ("target", SERIES[2])):
            level = example[name]
            ax.axhline(level, color=color, ls=DASHED, lw=1.4)
            place = ("axes fraction", "data")
            note(ax, f"{name} {level:,.0f}", (1, level), 6, xycoords=place)
        ax.plot(range(4), path, color=SERIES[0], marker="o", ms=6, mec=NOTEBOOK["surface"])
        for x, price in enumerate(path):
            top = price >= max(path.iloc[max(x - 1, 0) : x + 2])
            note(ax, f"{price:,.0f}", (x, price), dy=8 if top else -8)
        dot = {"ms": 10, "color": SERIES[1], "mec": NOTEBOOK["surface"], "mew": 1.5, "zorder": 4}
        ax.plot(_first_visit(path, trade["exit_price"]), trade["exit_price"], "o", **dot)
        ax.set_xticks(range(4), path.index)
        ax.set(xlim=(-0.25, 3.25), ylim=(3995, 4005))
        ax.set_title(
            f"Open at {bar['open']:,.0f}: the {trade['exit_reason']} fills first, at "
            f"{trade['exit_price']:,.0f}"
        )
    number_axis(axes[0])
    figure_headline(
        fig,
        "With the same high, low and close, the open decides which order fills first",
        "Prices inside the bar in the order that the platform assumes: after the open comes the "
        "extreme that is closer to it",
        key=[
            line_key("assumed path", SERIES[0], marker="o", ms=6),
            dot_key("first order filled", SERIES[1], 9),
            line_key("target", SERIES[2], 1.4, ls=DASHED),
            line_key("stop", NEGATIVE, 1.4, ls=DASHED),
        ],
    )
    return fig


def _first_visit(path: pd.Series, price: float) -> float:
    """Position along the path, from 0 to 3, at which it first reaches a price."""
    for x, (a, b) in enumerate(zip(path, path.iloc[1:])):
        if min(a, b) <= price <= max(a, b):
            return x + (price - a) / (b - a)
    raise ValueError("the path does not reach the price")


def donchian_baseline(result, split: pd.Timestamp, risk: float):
    """Cumulative profit of the breakout rule, and distribution of the profits of its trades."""
    equity, pnl = result.equity, result.trades["pnl"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    left.plot(equity, color=SERIES[0], lw=1.2)
    zero_line(left)
    out_of_sample(left, split, equity.index[-1], "out of sample")
    left.set_title("Cumulative profit after costs")
    step = risk / 2  # zero is the edge of a bin
    bins = np.arange(np.floor(pnl.min() / step), np.ceil(pnl.max() / step) + 1) * step
    for part, color in ((pnl[pnl < 0], NEGATIVE), (pnl[pnl >= 0], SERIES[0])):
        right.hist(part, bins=bins, color=color, ec=NOTEBOOK["surface"], lw=0.8)
    right.set_title("Number of trades, by profit")
    for ax, axis in ((left, "y"), (right, "x"), (right, "y")):
        number_axis(ax, axis)
    total, gains = equity.iloc[-1], pnl > 0
    figure_headline(
        fig,
        f"The breakout {'gains' if total > 0 else 'loses'} {abs(total):,.0f} after costs, with "
        f"{gains.mean():.0%} winners among {len(pnl)} trades",
        f"Contracts sized to lose at most {risk:,.0f} at the stop; average win "
        f"{pnl[gains].mean():,.0f}, average loss {-pnl[pnl < 0].mean():,.0f}",
        key=[fill_key("gains", SERIES[0]), fill_key("losses", NEGATIVE)],
    )
    return fig


def donchian_grid(rules: pd.DataFrame, best: str, evidence: dict, bars: pd.DataFrame):
    """Sharpe ratio by entry channel and stop, and in the two halves of the sample.

    `evidence` has the p-value of the SPA test, the number of `significant` rules and the
    probability of backtest overfitting (`pbo`).
    """
    table = rules.pivot_table(index="stop", columns="entry", values="Sharpe full", aggfunc="mean")
    limit = np.ceil(10 * table.abs().max(axis=None)) / 10
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    colour_table(left, table, limit, LOSS_TO_GAIN)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        color = "white" if abs(value) > 0.6 * limit else NOTEBOOK["ink"]
        note(left, number(value, 2), (j, i), fontsize=9.5, color=color)
    left.set_xticks(range(table.shape[1]), table.columns)
    left.set_yticks(range(table.shape[0]), [f"{stop:g} ATR" for stop in table.index])
    left.set_title("Sharpe ratio, by entry channel in bars (columns) and stop")
    key = sharpe_scatter(right, rules, best, CHANNELS, "entry")
    right.set_title("Sharpe ratio of the second half against the first, by entry channel")
    found = evidence["significant"]
    figure_headline(
        fig,
        f"{(rules['Sharpe full'] > 0).mean():.0%} of the {len(rules)} breakout rules make money, "
        + (f"{found} of them significantly" if found else "but none of them significantly"),
        f"After costs, on the {_origin(bars)} daily bars; SPA p-value of the best "
        f"{evidence['SPA p']:.2f}, probability of backtest overfitting {evidence['pbo']:.2f}",
    )
    panel_key(right, key)
    return fig


def turn_of_month(rule: pd.DataFrame, index: pd.Series, name: str, cost_bp: float):
    """Growth of the days around the end of the month and of the others, and return by year.

    `rule` has the `returns` of the rule and whether it `held` the index, whose returns are `index`.
    """
    returns = pd.DataFrame({
        "turn-of-month days": rule["returns"],
        "all other days": index.where(~rule["held"], 0.0),
        "buy and hold": index,
    })
    growth = (1 + returns).cumprod()
    colors = dict(zip(returns, (SERIES[0], SERIES[1], NOTEBOOK["residual"])))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=[1.5, 1])
    for column, color in colors.items():
        left.plot(growth[column], color=color, lw=1.2)
    low, high = growth.min(axis=None), growth.max(axis=None)
    round_values = (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500)
    ticks = [v for v in round_values if low <= v <= high]
    left.set_yscale("log")
    left.set_yticks(ticks, [f"{v:g}" for v in ticks])
    left.minorticks_off()
    left.margins(x=0)
    left.set_title("Growth of 1, logarithmic scale")
    rule_growth = (1 + rule["returns"]).groupby(rule.index.year).prod()
    yearly = 100 * (rule_growth - 1)
    right.bar(yearly.index, yearly, color=np.where(yearly >= 0, SERIES[0], NEGATIVE), width=0.8)
    zero_line(right)
    right.set_title(f"Return of the rule in each year, positive in {(yearly > 0).mean():.0%}")
    right.margins(x=0.01)
    percent_axis(right)
    inside, outside, _ = np.log(growth.iloc[-1])
    share = inside / (inside + outside)
    sharpe = np.sqrt(252) * rule["returns"].mean() / rule["returns"].std()
    figure_headline(
        fig,
        f"{rule['held'].mean():.0%} of the days made {share:.0%} of the growth of the {name}"
        if 0 < share < 1
        else f"The turn-of-month rule has a Sharpe ratio of {number(sharpe, 2)} on the {name}",
        f"Long from the last day of each month to the third of the next one, after {cost_bp:.0f} "
        "basis points per unit of turnover; shares of the log growth",
    )
    label_ends(left, growth, colors, fmt=lambda v: f"{v:,.0f}" if v >= 10 else f"{v:.1f}")
    return fig


def orb_fill_optimism(equity: pd.Series, study: pd.DataFrame, bars: pd.DataFrame, n_runs: int):
    """Profit of the opening range breakout, and Sharpe ratio on prices without trends.

    `study` has the mean Sharpe ratio and its standard error by steps inside a bar and slippage.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    left.plot(equity, color=NOTEBOOK["ink2"], lw=1.2)
    left.margins(x=0)
    left.xaxis.set_major_locator(AutoDateLocator(minticks=3, maxticks=7))
    left.set_title(f"Cumulative profit of the rule on the {_origin(bars)} bars")
    key = []
    for steps, color in zip(study.index.unique("steps per bar"), (SERIES[1], SERIES[0])):
        part = study.loc[steps]
        style = {"color": color, "marker": "o", "ms": 7, "lw": 2}
        right.errorbar(part.index, part["mean Sharpe"], yerr=2 * part["s.e."], capsize=4, **style)
        key.append(line_key(f"{steps} steps inside each bar", color, marker="o", ms=7))
    right.set_xticks([0, 1, 2], ["no slippage", "1 tick", "2 ticks"])
    right.margins(x=0.08)
    right.set_title("Annual Sharpe ratio on prices without trends")
    for ax in (left, right):
        zero_line(ax)
        number_axis(ax)
    coarse, fine = study["mean Sharpe"].xs(0.0, level="slippage (ticks)")
    figure_headline(
        fig,
        "Fills at the stop price give a worthless rule a Sharpe ratio of " + number(coarse, 1),
        f"Mean of {n_runs} simulations of 300 sessions, with 2 standard errors; with a finer path "
        f"inside the bars the ratio is {number(fine, 1)}",
    )
    panel_key(right, key)
    return fig

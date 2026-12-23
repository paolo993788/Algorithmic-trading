"""Figures of the notebook on pairs trading between WTI and Brent."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from .elements import (
    RING,
    line_keys,
    out_of_sample,
    sharpe_axes,
    splits_histogram,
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
    headline,
    line_key,
    note,
    number,
    number_axis,
    signed,
)


def prices(pair: pd.DataFrame, split: pd.Timestamp):
    """The two prices, and their difference."""
    spread = pair["WTI"] - pair["Brent"]
    low, high = spread.idxmin(), spread.idxmax()
    colors = dict(zip(pair, SERIES))
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, height_ratios=[2, 1])
    for name, color in colors.items():
        axes[0].plot(pair[name], color=color, lw=1)
    axes[0].set_title("Spot price, USD per barrel")
    axes[1].plot(spread, color=NOTEBOOK["ink2"], lw=0.8)
    axes[1].set_title("WTI minus Brent, USD per barrel")
    for ax, label in zip(axes, (f"out of sample, from {split:%Y}", None)):
        zero_line(ax)
        out_of_sample(ax, split, pair.index[-1], label)
        number_axis(ax, sign=ax is axes[1])
    figure_headline(
        fig,
        f"WTI has traded between {-spread[low]:.0f} dollars below Brent and {spread[high]:.0f} "
        "above it",
        f"Daily spot prices; the widest gap was on {low.day} {low:%B %Y}"
        + (", when WTI fell below zero" if pair.loc[low, "WTI"] < 0 else ""),
        key=line_keys(colors),
    )
    return fig


def rolling_cointegration(tests: pd.DataFrame, window: int, step: int):
    """Engle-Granger statistic over rolling windows, with the periods of cointegration."""
    statistic, critical = tests["statistic"], tests["critical 5%"]
    below = statistic < critical
    fig, ax = plt.subplots(figsize=(10, 4.2))
    options = {"interpolate": True, "color": SERIES[0], "alpha": 0.15, "lw": 0}
    ax.fill_between(tests.index, statistic, critical, where=below, **options)
    ax.plot(statistic, color=SERIES[0])
    ax.plot(critical, color=NEGATIVE, lw=1.2, ls=DASHED)
    ax.margins(x=0)
    number_axis(ax)
    headline(
        ax,
        f"WTI and Brent are cointegrated at 5% in {below.mean():.0%} of the rolling two-year "
        "windows",
        f"Engle-Granger statistic over {window} days, moved by {step} days at a time; {len(tests)} "
        "windows",
        key=[
            line_key("test statistic", SERIES[0]),
            line_key("5% critical value", NEGATIVE, 1.4, ls=DASHED),
            fill_key("cointegrated", (*to_rgb(SERIES[0]), 0.15)),
        ],
    )
    return fig


def hedge_ratio(signal: pd.DataFrame, regression: pd.Series, split: pd.Timestamp, sample: str):
    """Hedge ratio of the Kalman filter and of a rolling regression, and forecast errors."""
    beta, z = signal["beta_filt"], signal["z"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[2, 1])
    left.plot(regression, color=SERIES[1], lw=1.2)
    left.plot(beta, color=SERIES[0], lw=1.2)
    left.set(title="Hedge ratio, barrels of Brent for a barrel of WTI", ylim=(0, 1.3))
    out_of_sample(left, split, regression.index[-1], f"out of sample, from {split:%Y}")
    number_axis(left)
    broken, day = beta.min() < 0, beta.idxmin()
    if broken:  # a single day would squeeze the rest of the history
        text = f"{signed(beta[day])} on {day.day} {day:%B %Y}\n(outside the chart)"
        note(left, text, (day, 0), 6, 6)
    fill = {"histtype": "stepfilled", "fc": (*to_rgb(SERIES[0]), 0.15), "ec": SERIES[0], "lw": 1.4}
    right.hist(z.clip(-6, 6), bins=81, density=True, **fill)
    grid = np.linspace(-5, 5, 200)
    normal = np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi)
    right.plot(grid, normal, color=NOTEBOOK["ink2"], lw=1.4)
    right.set(title="Density of the forecast errors z", xlim=(-5, 5), yticks=[])
    number_axis(right, "x")
    figure_headline(
        fig,
        f"The hedge ratio has a median of {beta.median():.2f}"
        + (", but one extreme day broke it" if broken else ""),
        f"Kalman filter with parameters of {sample}; the forecast errors have an excess kurtosis "
        f"of {z.kurt():,.0f}",
        key=[
            line_key("Kalman filter", SERIES[0]),
            line_key("regression over 252 days", SERIES[1]),
            line_key("standard normal", NOTEBOOK["ink2"], 1.4),
        ],
    )
    return fig


def grid_search(rules: pd.DataFrame, profit: pd.DataFrame, chosen: dict, split: pd.Timestamp):
    """Every rule in and out of sample, and the profit of the ones in `chosen`.

    `chosen` maps the best rule in sample and the textbook one to their labels.
    """
    before, after = rules["Sharpe in sample"], rules["Sharpe out of sample"]
    best, end = next(iter(chosen)), split - pd.Timedelta(days=1)
    colors = dict(zip(chosen, (SERIES[1], SERIES[0])))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    left.scatter(before, after, s=36, color=NOTEBOOK["residual"], **RING)
    for name, color in colors.items():
        left.scatter(before[name], after[name], s=90, color=color, zorder=3, **RING)
        right.plot(profit[name].cumsum(), color=color)
    sharpe_axes(left)
    left.set_title(f"Sharpe ratio from {split:%Y} against the one to {end:%Y}")
    right.set_title("Cumulative profit after costs, USD per barrel")
    zero_line(right)
    out_of_sample(right, split, profit.index[-1], "out of sample")
    number_axis(right)
    figure_headline(
        fig,
        f"The best rule in sample {'falls' if after[best] < before[best] else 'rises'} from a "
        f"Sharpe ratio of {before[best]:.2f} to {after[best]:.2f} out of sample",
        f"{len(rules)} rules after costs; the winner ranks {after.rank(ascending=False)[best]:.0f} "
        "out of sample, and the ratios of the two periods correlate at "
        f"{number(before.corr(after), 2)}",
        key=[
            dot_key("one rule", NOTEBOOK["residual"], 6),
            *(line_key(chosen[k], color, marker="o", ms=8) for k, color in colors.items()),
        ],
    )
    return fig


def overfitting(splits: dict):
    """Rank out of sample of the best rule in sample, over all the splits of the sample."""
    before, after = (np.sqrt(252) * np.asarray(splits[k]) for k in ("is_sharpe", "oos_sharpe"))
    worse = np.asarray(splits["logit"]) <= 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    splits_histogram(axes[0], splits["logit"])
    for part, color in ((~worse, SERIES[0]), (worse, NEGATIVE)):
        axes[1].scatter(before[part], after[part], s=5, alpha=0.35, lw=0, color=color)
    zero_line(axes[1])
    axes[1].set_title("Sharpe ratio of the winner, out of sample against in sample")
    for axis in "xy":
        number_axis(axes[1], axis)
    figure_headline(
        fig,
        f"In {splits['pbo']:.0%} of {splits['n_combinations']:,} splits the best rule in sample is "
        "in the bottom half out of sample",
        "Combinatorially symmetric cross-validation over 16 blocks: half of them choose the rule, "
        "the other half judge it",
        key=[
            fill_key("top half out of sample", SERIES[0]),
            fill_key("bottom half out of sample", NEGATIVE),
        ],
    )
    return fig


def robust_variants(profit: pd.DataFrame, spread: pd.DataFrame, table: pd.DataFrame):
    """Profit out of sample of four variants, and volatility of their signals by year.

    The columns of `profit` and `spread`, and the rows of `table`, are pairs of parameters and type
    of signal.
    """
    colors = dict(zip(profit, SERIES))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, color in colors.items():
        left.plot(profit[name].cumsum(), color=color)
        right.plot(spread[name], color=color, marker="o", ms=4)
    zero_line(left)
    left.margins(x=0)
    left.set_title("Cumulative profit after costs, USD per barrel")
    number_axis(left)
    right.set(yscale="log", ylim=(0.35, 12))
    right.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"])
    right.minorticks_off()
    right.axhline(1, color=NOTEBOOK["ink2"], lw=1.2, ls=DASHED)
    right.set_title("Standard deviation of z by year, logarithmic scale (1 is ideal)")
    best = table["Sharpe OOS"].idxmax()
    figure_headline(
        fig,
        f"The highest Sharpe ratio out of sample is {table.loc[best, 'Sharpe OOS']:.2f}: {best[0]} "
        f"parameters, {best[1]}-score",
        f"Textbook thresholds, {profit.index[0]:%Y}{DASH}{profit.index[-1]:%Y}; without April and "
        f"May 2020 that ratio is {table.loc[best, 'Sharpe OOS ex Apr-May 2020']:.2f}",
        key=[
            line_key(", ".join(name).replace("-2009", f"{DASH}2009"), color)
            for name, color in colors.items()
        ],
    )
    return fig

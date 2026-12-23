"""Figures of the case study on currency styles."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .elements import RING, out_of_sample, sharpe_axes, zero_line
from .style import (
    NOTEBOOK,
    SERIES,
    dot_key,
    headline,
    label_ends,
    number,
    number_axis,
    signed,
)


def cumulative_returns(returns: pd.DataFrame, split: str, before: pd.Series, since: pd.Series):
    """Cumulative return of each style; `before` and `since` are the annual ones of two periods."""
    split = pd.Timestamp(split)
    lines = {name: (100 * returns[name].cumsum()).dropna() for name in returns}
    colors = dict(zip(returns, SERIES))
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for name, line in lines.items():
        ax.plot(line, color=colors[name])
    zero_line(ax)
    out_of_sample(ax, split, returns.index[-1], f"out of sample, from {split:%Y}")
    number_axis(ax, sign=True)
    headline(
        ax,
        f"Carry returned {number(before['carry'], 1)}% a year to {split.year - 1}, and "
        f"{number(since['carry'], 1)}% a year since",
        f"Cumulative log excess return after costs, in %; since {split:%Y} momentum returned "
        f"{signed(since['momentum'])}% a year and value {signed(since['value'])}%",
    )
    label_ends(ax, lines, colors, fmt=lambda v: f"{signed(v, 0)}%")
    return fig


def grid_in_and_out_of_sample(rules: pd.DataFrame, periods: str):
    """Sharpe ratio of every configuration in the two periods, by `style`."""
    before, after = rules["Sharpe in sample"], rules["Sharpe out of sample"]
    best = before.idxmax()
    colors = dict(zip(rules["style"].unique(), SERIES))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for style, color in colors.items():
        part = rules["style"] == style
        ax.scatter(before[part], after[part], s=44, color=color, **RING)
    circle = {"facecolors": "none", "edgecolors": NOTEBOOK["ink"], "linewidths": 1.4}
    ax.scatter(before[best], after[best], s=170, **circle)
    sharpe_axes(ax)
    headline(
        ax,
        f"The best configuration in sample ranks {after.rank(ascending=False)[best]:.0f} of "
        f"{len(rules)} out of sample",
        f"Sharpe ratio after costs, {periods}; over the {len(rules)} configurations the two "
        f"correlate at {number(before.corr(after), 2)}",
        key=[
            *(dot_key(style, color, 7) for style, color in colors.items()),
            dot_key("best in sample", NOTEBOOK["ink"], 11, hollow=True, mew=1.4),
        ],
    )
    return fig

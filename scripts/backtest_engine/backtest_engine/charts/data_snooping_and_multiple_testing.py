"""Figures of the notebook on data snooping and multiple testing."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .elements import zero_line
from .style import (
    DASHED,
    DOTTED,
    NEGATIVE,
    NOTEBOOK,
    SERIES,
    dot_key,
    figure_headline,
    line_key,
    number_axis,
    percent_axis,
)


def max_t_null(tests: dict, alpha: float):
    """Best t-statistic of each grid against its distribution without skill."""
    best = {name: test.spa() for name, test in tests.items()}
    grid = np.linspace(0.0, max(4.5, *(spa["statistic"] + 0.3 for spa in best.values())), 451)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, (name, test) in zip(axes, tests.items()):
        null = np.sort(test.null_max_t("consistent"))
        observed, search = best[name]["statistic"], best[name]["p_consistent"]
        alone = stats.norm.sf(observed)
        luck = 100 * (1.0 - np.searchsorted(null, grid, side="left") / null.size)
        ax.plot(grid, luck, color=SERIES[0])
        ax.plot(grid, 100 * stats.norm.sf(grid), color=NOTEBOOK["ink2"], lw=1.4, ls=DASHED)
        ax.axhline(100 * alpha, color=NOTEBOOK["ink2"], lw=1, ls=DOTTED)
        ax.axvline(observed, color=SERIES[1], lw=1.6)
        ring = {"ms": 8, "mec": NOTEBOOK["surface"], "mew": 1.5, "zorder": 4}
        for p, color in ((search, SERIES[0]), (alone, NOTEBOOK["ink2"])):
            ax.plot(observed, 100 * p, "o", color=color, **ring)
        ax.set(xlim=(0, grid[-1]), ylim=(0, 100))
        ax.set_title(
            f"{name}: {test.n_strategies} configurations, best t = {observed:.2f}\n"
            f"p = {alone:.3f} alone, {search:.3f} after the search"
        )
        number_axis(ax, "x")
    percent_axis(axes[0])
    passing = sum(spa["p_consistent"] < alpha for spa in best.values())
    grids = "grids have" if passing > 1 else "grid has"
    figure_headline(
        fig,
        f"{passing or 'No'} {grids} a significant best configuration once the search is accounted "
        "for",
        "Probability that luck alone gives a best t-statistic at least as large as the value on "
        "the horizontal axis; the dots are the p-values",
        key=[
            line_key("best of the grid (SPA test)", SERIES[0]),
            line_key("one configuration alone (naive test)", NOTEBOOK["ink2"], 1.4, ls=DASHED),
            line_key("observed best t", SERIES[1], 1.6),
            line_key(f"{alpha:.0%} level", NOTEBOOK["ink2"], 1, ls=DOTTED),
        ],
    )
    return fig


def sorted_t(tests: dict, alpha: float):
    """t-statistic of every configuration, from the best, with the thresholds of three tests."""
    naive = stats.norm.isf(alpha)
    tables = {name: test.romano_wolf(alpha) for name, test in tests.items()}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    for ax, (name, table) in zip(axes, tables.items()):
        t, rank = table["t"].to_numpy(), np.arange(1, len(table) + 1)
        for part, color in ((t > naive, SERIES[1]), (t <= naive, SERIES[0])):
            dots = {"ms": 5, "mec": NOTEBOOK["surface"], "mew": 0.6}
            ax.plot(rank[part], t[part], "o", color=color, **dots)
        stepdown = np.quantile(tests[name].null_max_t("upper"), 1 - alpha)
        ax.axhline(stats.norm.isf(alpha / len(t)), color=NEGATIVE, lw=1.4, ls=DASHED)
        ax.axhline(stepdown, color=NOTEBOOK["ink"], lw=1.4)
        ax.axhline(naive, color=NOTEBOOK["ink2"], lw=1.2, ls=DOTTED)
        zero_line(ax)
        ax.set_title(f"{name}: {len(t)} configurations")
    number_axis(axes[0])
    everything = pd.concat(tables)
    stepdown = sum(table["reject"].sum() for table in tables.values())
    bonferroni = sum((t["p_single"] <= alpha / len(t)).sum() for t in tables.values())
    figure_headline(
        fig,
        (
            f"{stepdown} configurations pass the Romano-Wolf threshold and {bonferroni} the "
            "Bonferroni one"
            if stepdown or bonferroni
            else "No configuration passes a threshold corrected for the search"
        )
        + f"; {(everything['t'] > naive).sum()} of {len(everything)} pass a naive test",
        "t-statistic of every configuration, from the best to the worst (horizontal axis: rank); "
        f"one-sided tests at {alpha:.0%}",
        key=[
            line_key("Bonferroni threshold", NEGATIVE, 1.4, ls=DASHED),
            line_key("Romano-Wolf threshold, first step", NOTEBOOK["ink"], 1.4),
            line_key("naive threshold", NOTEBOOK["ink2"], 1.2, ls=DOTTED),
            dot_key("above the naive threshold", SERIES[1], 6),
            dot_key("below", SERIES[0], 6),
        ],
    )
    return fig


def episode_dependence(episodes: dict, units: dict):
    """Sharpe ratio of each rule without its best or its worst periods, days or months."""
    colors = dict(zip(("best", "worst"), SERIES))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True)
    turned, kept = [], []  # rules whose Sharpe ratio turns negative, and the others
    for ax, (name, table) in zip(axes, episodes.items()):
        whole = pd.Series({0: table.loc[(0, "none"), "Sharpe"]})
        curves = {
            which: pd.concat([whole, table.xs(f"{which} removed", level="which")["Sharpe"]])
            for which in colors
        }
        for which, color in colors.items():
            ax.plot(curves[which], "o-", ms=6, color=color, mec=NOTEBOOK["surface"], mew=1)
        zero_line(ax)
        ax.set_xticks(curves["best"].index)
        ax.set_title(f"{name}: {units[name]} removed")
        best = curves["best"]
        if (best <= 0).any():
            turned.append(f"{best.index[best <= 0][0]} {units[name]} ({name})")
        else:
            last = f"{best.index[-1]} {units[name]}"
            kept.append(f"; {name} keeps {best.iloc[-1]:.2f} without its best {last}")
    number_axis(axes[0])
    figure_headline(
        fig,
        f"The Sharpe ratio turns negative without the best {' or '.join(turned)}"
        if turned
        else "No Sharpe ratio turns negative when the best periods are removed",
        "Annualised Sharpe ratio of the three rules fixed in advance, without their best or worst "
        "periods" + "".join(kept),
        key=[
            line_key(f"{which} periods removed", color, marker="o", ms=6)
            for which, color in colors.items()
        ],
    )
    return fig

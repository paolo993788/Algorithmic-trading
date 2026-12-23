"""Chart elements shared by several figures; `t` is a theme of `style.THEMES`."""

from __future__ import annotations

import numpy as np
from matplotlib import ticker
from matplotlib.colors import LinearSegmentedColormap

from .style import (
    NEGATIVE,
    NOTEBOOK,
    SERIES,
    dot_key,
    line_key,
    note,
    number_axis,
    ordinal_colors,
)

# Orange for losses and blue for gains, grey at zero.
LOSS_TO_GAIN = LinearSegmentedColormap.from_list(
    "loss to gain", [SERIES[1], NOTEBOOK["neutral"], SERIES[0]]
)
RING = {"edgecolors": NOTEBOOK["surface"], "linewidths": 1}  # around the dots of a scatter plot


def zero_line(ax, level: float = 0.0, t: dict = NOTEBOOK) -> None:
    """Horizontal line at the level that separates gains from losses."""
    ax.axhline(level, color=t["axis"], lw=1.0)


def out_of_sample(ax, start, end, label: str | None = None) -> None:
    """Grey background from the first day out of sample to the end of the data."""
    ax.margins(x=0)
    ax.axvspan(start, end, color=NOTEBOOK["neutral"], lw=0, zorder=0)
    if label:
        note(ax, label, (start, 1), 5, -5, xycoords=("data", "axes fraction"))


def log_axis(ax, least: int = 3) -> None:
    """Logarithmic y axis with round labels: the coarsest set with at least `least` in view."""
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    decades = 10.0 ** np.arange(np.floor(np.log10(low)), np.ceil(np.log10(high)) + 1)
    fine = (1, 1.2, 1.4, 1.6, 1.8, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)
    for steps in ((1, 10), (1, 2, 5), (1, 1.5, 2, 3, 5, 7), fine):
        ticks = np.unique(np.round(np.outer(decades, steps), 10))
        ticks = ticks[(ticks >= low) & (ticks <= high)]
        if len(ticks) >= least:
            break
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.yaxis.set_minor_locator(ticker.NullLocator())


def colour_table(ax, table, limit: float, cmap=LOSS_TO_GAIN):
    """Table of values as colours, without grid, ticks and spines; returns the image."""
    image = ax.imshow(table, aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
    ax.tick_params(which="both", length=0)
    ax.grid(False)
    ax.spines[:].set_visible(False)
    return image


def colour_bar(fig, image, ax, ticks: list, aspect: int = 20) -> None:
    """Scale of the colours to the right of a table."""
    bar = fig.colorbar(image, ax=ax, pad=0.02, aspect=aspect, ticks=ticks)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    number_axis(bar.ax, sign=True)


def sharpe_scatter(ax, rules, best: str, groups: dict | None = None, column: str = "") -> list:
    """Sharpe ratio of each rule out of sample against the one in sample; returns the key.

    `groups` maps the label of a colour to the range of the values of `column` that it covers.
    """
    key, before, after = [], rules["Sharpe in sample"], rules["Sharpe out of sample"]
    shades = ordinal_colors(len(groups)) if groups else []
    for (label, (low, high)), color in zip((groups or {}).items(), shades):
        part = rules[column].between(low, high)
        ax.scatter(before[part], after[part], s=36, color=color, **RING)
        key.append(dot_key(label, color, 6))
    if not groups:
        ax.scatter(before, after, s=36, color=NOTEBOOK["residual"], **RING)
    ax.scatter(before[best], after[best], s=90, color=SERIES[1], zorder=3, **RING)
    sharpe_axes(ax)
    return [*key, dot_key("best in sample", SERIES[1])]


def sharpe_axes(ax) -> None:
    """Lines at zero and numbers on both axes of a plot of Sharpe ratios."""
    zero_line(ax)
    ax.axvline(0, color=NOTEBOOK["axis"], lw=1)
    for axis in "xy":
        number_axis(ax, axis)


def splits_histogram(ax, logit) -> None:
    """Splits of the cross-validation by the rank of the winner out of sample.

    The logit is negative when the winner is in the worse half of the ranking.
    """
    _, edges, bars = ax.hist(logit, bins=40, color=SERIES[0], ec=NOTEBOOK["surface"], lw=0.8)
    for left, right, bar in zip(edges[:-1], edges[1:], bars):
        if left + right <= 0:
            bar.set_facecolor(NEGATIVE)
    ax.axvline(0, color=NOTEBOOK["ink2"], lw=1)
    ax.set_title("Logit of the winner's rank out of sample, number of splits")
    for axis in "xy":
        number_axis(ax, axis)


def line_keys(colors: dict, labels: dict | None = None) -> list:
    """Colour key of several lines, from their colours by name."""
    return [line_key((labels or {}).get(name, name), color) for name, color in colors.items()]

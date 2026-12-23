"""Figures of the notebook on portfolio construction."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elements import LOSS_TO_GAIN, RING, colour_bar, colour_table, line_keys, zero_line
from .style import (
    DASH,
    DASHED,
    NEGATIVE,
    NOTEBOOK,
    ORDINAL,
    SERIES,
    dot_key,
    figure_headline,
    fill_key,
    headline,
    label_bar_segments,
    label_ends,
    line_key,
    note,
    number,
    number_axis,
    ordinal_colors,
    percent_axis,
    row_axis,
)

CLASSES = dict(zip(("rates", "equity", "currency"), SERIES))
HIGHLIGHT = dict(zip(("ERC (LW)", "Min-var (LW)", "Max div (LW)", "Max Sharpe (sample)"), SERIES))
RULES = {"1/N": NOTEBOOK["ink2"], **HIGHLIGHT}  # the reference in grey

# --------------------------------------------------------------------------- the assets


def correlation(returns: pd.DataFrame, classes: pd.Series):
    """Correlations of the daily returns, below the diagonal."""
    corr, names = returns.corr(), list(returns)
    n = len(names) - 1
    lower = corr.iloc[1:, :-1].where(np.tri(n, dtype=bool))
    fig, ax = plt.subplots(figsize=(10, 5.6))
    image = colour_table(ax, lower, 1, LOSS_TO_GAIN.reversed())
    ax.set_xticks(range(n), [name.replace(" ", "\n") for name in names[:-1]])
    ax.set_yticks(range(n), names[1:])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color=NOTEBOOK["surface"], linewidth=2)  # gaps between the cells
    for (i, j), value in np.ndenumerate(lower.to_numpy()):
        if i >= j:
            color = "white" if abs(value) > 0.6 else NOTEBOOK["ink2"]
            note(ax, number(value, 2), (j, i), color=color)
    colour_bar(fig, image, ax, [-1, -0.5, 0, 0.5, 1], aspect=30)
    hedge = corr.loc[classes == "rates", "Nasdaq"].mean()
    rates, currencies = (_mean_correlation(corr, classes == c) for c in ("rates", "currency"))
    figure_headline(
        fig,
        f"Treasuries {'hedged' if hedge < 0 else 'moved with'} the Nasdaq: their mean correlation "
        f"is {number(hedge, 2)}",
        f"Correlation of daily excess returns, {returns.index[0]:%B %Y}{DASH}"
        f"{returns.index[-1]:%B %Y}; mean within rates {rates:.2f}, within currencies "
        f"{currencies:.2f}",
    )
    return fig


def _mean_correlation(corr: pd.DataFrame, members: pd.Series) -> float:
    """Mean correlation between different assets of a group."""
    block = corr.loc[members, members].to_numpy()
    return block[np.triu_indices(len(block), 1)].mean()


def correlation_and_volatility(stock_bond: pd.Series, volatility: pd.DataFrame):
    """Rolling correlation of stocks and bonds, and rolling volatility of four assets."""
    colors = dict(zip(volatility, (SERIES[0], ORDINAL[0], SERIES[1], SERIES[2])))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    for part, color in (
        (stock_bond.clip(lower=0), SERIES[1]),
        (stock_bond.clip(upper=0), SERIES[0]),
    ):
        left.fill_between(part.index, part, 0, color=color, alpha=0.2, lw=0)
    left.plot(stock_bond, color=NOTEBOOK["ink2"], lw=1.2)
    zero_line(left)
    left.set_title("Correlation of the Nasdaq with the 10-year Treasury")
    number_axis(left, sign=True)
    for name, color in colors.items():
        right.plot(volatility[name], color=color)
    right.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    right.set_yticks(ticks, [f"{v:g}%" for v in ticks])
    right.minorticks_off()
    right.set_title("Annual volatility, logarithmic scale")
    for ax in (left, right):
        ax.margins(x=0)
    before, since = ((part > 0).mean() for part in (stock_bond[:"2020"], stock_bond["2021":]))
    figure_headline(
        fig,
        f"Stocks and bonds moved together on {since:.0%} of days since 2021, and on {before:.0%} "
        "before",
        "Rolling windows of one year; a day counts when the correlation of its window is positive "
        f"({stock_bond.index[0]:%Y}{DASH}{stock_bond.index[-1]:%Y})",
    )
    label_ends(right, volatility, colors, fmt=lambda v: f"{v:.1f}%")
    return fig


def shrinkage_intensity(intensity: dict):
    """Weight of the target in the covariance estimate, by estimation window."""
    colors = dict(zip(intensity, ordinal_colors(len(intensity) + 1)[1:]))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for name, line in intensity.items():
        ax.plot(line, color=colors[name])
    ax.set_ylim(0, None)
    ax.margins(x=0)
    number_axis(ax)
    averages = [line.mean() for line in intensity.values()]
    low, high = f"{min(averages):.0%}", f"{max(averages):.0%}"
    headline(
        ax,
        f"Daily data need little shrinkage: {low} to {high} on average"
        if max(averages) < 0.15
        else f"The optimal shrinkage averages {low} to {high}, by window",
        "Optimal Ledoit-Wolf intensity towards constant correlation at each month-end, by "
        "estimation window",
    )
    label_ends(ax, intensity, colors, fmt=lambda v: f"{v:.2f}")
    return fig


# --------------------------------------------------------------------------- the portfolios


def exposure_by_class(exposures: dict, target: float):
    """Exposure of the highlighted rules by asset class, as a multiple of capital."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, rule in zip(axes.flat, HIGHLIGHT):
        held = exposures[rule]
        areas = [held[name] for name in CLASSES]
        edge = {"edgecolor": NOTEBOOK["surface"], "linewidth": 0.8}
        ax.stackplot(held.index, *areas, colors=list(CLASSES.values()), **edge)
        ax.margins(x=0)
        ax.set_title(f"{rule}: {held.sum(axis=1).mean():.1f} times capital on average")
    total = {rule: exposures[rule].sum(axis=1) for rule in HIGHLIGHT}
    bonds = (exposures["Min-var (LW)"]["rates"] / total["Min-var (LW)"]).mean()
    in_cash = int((total["Max Sharpe (sample)"] == 0).sum())
    days = held.index
    figure_headline(
        fig,
        f"Minimum variance is {bonds:.0%} Treasuries"
        + (f"; maximum Sharpe held only cash for {in_cash} months" if in_cash else ""),
        f"Exposure by asset class as a multiple of capital, at {target:.0%} ex-ante volatility, "
        f"{days[0]:%Y}{DASH}{days[-1]:%Y}",
        key=[fill_key(name, color) for name, color in CLASSES.items()],
    )
    return fig


def risk_share_by_class(shares: pd.DataFrame):
    """Share of the expected volatility of each rule by asset class, in percent."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    left = np.zeros(len(shares))
    rows = row_axis(ax, shares.index)
    for name, color in CLASSES.items():
        bars = ax.barh(rows, shares[name], left=left, color=color, height=0.62, linewidth=2)
        label_bar_segments(ax, bars, shares[name], lambda v: f"{v:.0f}%", min_value=9)
        left += shares[name].to_numpy()
    ax.set_xlim(0, 100)
    percent_axis(ax, "x")
    headline(
        ax,
        f"Currencies are {shares.loc['1/N', 'currency']:.0f}% of the risk of 1/N, and Treasuries "
        f"{shares.loc['Min-var (LW)', 'rates']:.0f}% of that of minimum variance",
        "Average share of ex-ante volatility by asset class (Euler contributions, with one "
        "Ledoit-Wolf risk model for all rules)",
        key=[fill_key(name, color) for name, color in CLASSES.items()],
    )
    return fig


def leverage(gross: pd.DataFrame, cap: float, target: float):
    """Gross leverage of the rules at each rebalance, and the cap."""
    at_cap = (gross["Min-var (LW)"] >= cap - 1e-9).mean()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for rule, color in RULES.items():
        ax.plot(gross[rule], color=color)
    ax.axhline(cap, color=NEGATIVE, lw=1.2, ls=DASHED)
    ax.set_ylim(0, cap * 1.08)
    ax.margins(x=0)
    number_axis(ax)
    headline(
        ax,
        f"Minimum variance was at the leverage cap in {at_cap:.0%} of the months",
        f"Gross notional as a multiple of capital, needed for {target:.0%} ex-ante volatility, at "
        "each rebalance",
        key=[
            *line_keys(RULES),
            line_key(f"cap of {cap:.0f} times capital", NEGATIVE, 1.4, ls=DASHED),
        ],
    )
    return fig


def wealth(net: pd.DataFrame, crises: dict, target: float):
    """Growth of 1 after costs, with the crises; `crises` maps names to first and last days."""
    growth = (1.0 + net).cumprod()
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, (start, end) in crises.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        ax.axvspan(start, end, color=NOTEBOOK["neutral"], lw=0, zorder=0)
        middle, text = start + (end - start) / 2, "\n".join(name.rsplit(" ", 1))
        place = {"xycoords": ("data", "axes fraction"), "fontsize": 8.5}
        note(ax, text, (middle, 1), 0, -3, **place)
    for rule, color in RULES.items():
        ax.plot(growth[rule], color=color, zorder=3)
    room = 1.45  # above the lines, for the names of the crises
    ax.set(yscale="log", ylim=(0.7, room * growth[list(RULES)].max(axis=None)))
    ticks = [0.75, 1, 1.5, 2, 3, 4]
    ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.margins(x=0)
    start, end = crises["2022 inflation shock"]
    loss, final = 1.0 - (1.0 + net.loc[start:end]).prod(), growth.iloc[-1]
    headline(
        ax,
        f"When stocks and bonds fell in 2022, every rule lost between {loss.min():.0%} and "
        f"{loss.max():.0%}"
        if loss.min() > 0
        else f"A capital of 1 grows to between {final.min():.1f} and {final.max():.1f}, by rule",
        f"Growth of 1, net of costs, at {target:.0%} ex-ante volatility, logarithmic scale; the "
        "crisis windows were fixed in advance",
    )
    label_ends(ax, growth[list(RULES)], RULES, fmt=lambda v: f"{v:.2f}")
    return fig


def drawdowns(net: pd.DataFrame):
    """Loss from the previous peak of the highlighted rules and of 1/N."""
    growth = (1.0 + net).cumprod()
    loss = (growth / growth.cummax() - 1.0) * 100
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True, sharey=True)
    for ax, (rule, color) in zip(axes.flat, HIGHLIGHT.items()):
        line = loss[rule]
        ax.plot(loss["1/N"], color=RULES["1/N"], lw=1)
        ax.fill_between(line.index, line, 0.0, color=color, alpha=0.15, linewidth=0)
        ax.plot(line, color=color, lw=1.2)
        ax.margins(x=0)
        ax.set_title(f"{rule}: worst {number(line.min())}%, {number(line.iloc[-1])}% at the end")
        percent_axis(ax)
    peaks = {rule: growth[rule].loc[: loss[rule].idxmin()].idxmax() for rule in loss}
    years = {peak.year for peak in peaks.values()}
    still_open = all(growth[rule].idxmax() == peak for rule, peak in peaks.items())
    figure_headline(
        fig,
        f"Every rule's worst loss began in {years.pop()} and was still open at the end of "
        f"{net.index[-1]:%Y}"
        if len(years) == 1 and still_open
        else f"The worst losses run from {number(loss.min().max())}% to "
        f"{number(loss.min().min())}%",
        "Loss from the previous peak, net of costs; the grey line in each plot is 1/N",
        key=[line_key("1/N (reference)", RULES["1/N"], 1.4), *line_keys(HIGHLIGHT)],
    )
    return fig


def robustness(sharpe: pd.DataFrame, targeted: pd.Series):
    """Sharpe ratio of the rules in every setting.

    `sharpe` has the rules as rows, and `targeted` tells which settings have a volatility target.
    """
    treatments = {
        "10% ex-ante volatility": (targeted, SERIES[0], 0.14),
        "unlevered, fully invested": (~targeted, SERIES[1], -0.14),
    }
    reference = sharpe.loc["1/N"].median()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    rows = row_axis(ax, sharpe.index)
    ax.axvline(reference, color=NOTEBOOK["ink2"], lw=1.2, ls=DASHED)
    dots = {**RING, "linewidths": 1.2, "s": 44, "zorder": 3}
    for settings, color, shift in treatments.values():
        for row, (_, values) in zip(rows, sharpe.loc[:, settings].iterrows()):
            ax.scatter(values, np.full(len(values), row + shift), color=color, **dots)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    number_axis(ax, "x")
    ahead = [rule for rule in sharpe.index if (sharpe.loc[rule] > sharpe.loc["1/N"]).all()]
    others, settings = len(sharpe) - 1, sharpe.shape[1]
    headline(
        ax,
        f"Only {ahead[0]} is ahead of 1/N in all {settings} settings"
        if len(ahead) == 1
        else f"{len(ahead) or 'None'} of the other {others} rules {'are' if ahead else 'is'} ahead "
        f"of 1/N in all {settings} settings",
        f"Net Sharpe ratio of all {sharpe.size} configurations; each dot is one window and "
        "rebalancing frequency",
        key=[
            *(dot_key(name, color, 7) for name, (_, color, _) in treatments.items()),
            line_key(f"1/N, median setting ({reference:.2f})", NOTEBOOK["ink2"], 1.4, ls=DASHED),
        ],
    )
    return fig

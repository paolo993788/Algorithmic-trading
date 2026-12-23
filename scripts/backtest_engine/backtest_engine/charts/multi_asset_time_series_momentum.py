"""Figures of the notebook on time-series momentum."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import YearLocator

from .elements import (
    colour_bar,
    colour_table,
    line_keys,
    log_axis,
    sharpe_scatter,
    splits_histogram,
    zero_line,
)
from .style import (
    DASH,
    DASHED,
    NEGATIVE,
    NOTEBOOK,
    SERIES,
    figure_headline,
    fill_key,
    number_axis,
    panel_key,
    percent_axis,
    signed,
)

LOOKBACKS = {  # days, by colour
    f"10{DASH}60": (10, 60),
    f"70{DASH}130": (70, 130),
    f"140{DASH}200": (140, 200),
    f"210{DASH}260 days": (210, 260),
}


def _years(table) -> str:
    return f"{table.index[0]:%Y}{DASH}{table.index[-1]:%Y}"


def universe(prices: pd.DataFrame, volatility: pd.Series):
    """Price of each market from the first one, with its annual volatility in the title."""
    rebased = prices / prices.bfill().iloc[0]
    fig, axes = plt.subplots(2, 4, figsize=(11, 4.8), sharex=True)
    for ax, name in zip(axes.flat, rebased):
        ax.plot(rebased[name].dropna(), color=SERIES[0], lw=1)
        ax.margins(x=0)
        ax.xaxis.set_major_locator(YearLocator(10))
        log_axis(ax)
        ax.set_title(f"{name}: {volatility[name]:.0%}")
    low, high = (
        f"{volatility[name]:.0%} ({name.replace(' (in EUR)', '')})"
        for name in (volatility.idxmin(), volatility.idxmax())
    )
    figure_headline(
        fig,
        f"Annual volatility runs from {low} to {high}",
        f"Price of the {len(volatility)} markets, {prices.index[0]:%Y} = 1, logarithmic scales; "
        "the annual volatility is in the titles",
    )
    return fig


def baseline(backtest: pd.DataFrame, contribution: pd.Series, summary: dict, cost: float):
    """Growth, loss from the peak, contributions of the markets, leverage and turnover."""
    top, bottom = ["growth"] * 3 + ["loss"] * 3, ["contribution", "leverage", "turnover"]
    layout = [top, [name for name in bottom for _ in range(2)]]
    fig, axes = plt.subplot_mosaic(layout, figsize=(11, 6.4))
    growth = (1 + backtest["returns"]).cumprod()
    axes["growth"].plot(growth, color=SERIES[0], lw=1.2)
    zero_line(axes["growth"], 1)
    log_axis(axes["growth"])
    axes["growth"].set_title("Growth of 1, logarithmic scale")
    loss = 100 * (growth / growth.cummax() - 1)
    axes["loss"].fill_between(loss.index, loss, 0, color=NEGATIVE, alpha=0.15, lw=0)
    axes["loss"].plot(loss, color=NEGATIVE, lw=1)
    axes["loss"].set_title("Loss from the previous peak")
    percent_axis(axes["loss"])
    _contributions(axes["contribution"], (100 * contribution).sort_values())
    axes["leverage"].plot(backtest["gross"].rolling(21).mean(), color=SERIES[0], lw=1.2)
    axes["leverage"].set(title="Gross leverage, average of a month", ylim=(0, None))
    axes["turnover"].plot(backtest["turnover"].rolling(252).sum(), color=SERIES[0], lw=1.2)
    axes["turnover"].set(title="Turnover over a year, times capital", ylim=(0, None))
    for name in ("growth", "loss", "leverage", "turnover"):
        axes[name].margins(x=0)
    for name in ("leverage", "turnover"):
        axes[name].xaxis.set_major_locator(YearLocator(5))
        number_axis(axes[name])
    figure_headline(
        fig,
        f"The 12-month trend rule returned {summary['annual mean']:.1%} a year, with a worst loss "
        f"of {summary['max drawdown']:.0%}",
        f"After costs of {1e4 * cost:.0f} basis points per unit of turnover, {_years(backtest)}; "
        f"annual volatility {summary['annual volatility']:.0%}, Sharpe ratio "
        f"{summary['Sharpe']:.2f}",
    )
    return fig


def _contributions(ax, values: pd.Series) -> None:
    """Contribution of each market to the annual return, as labelled bars."""
    bars = ax.barh(values.index, values, color=SERIES[0], height=0.62)
    labels = [signed(v) for v in values]
    ax.bar_label(bars, labels, padding=4, fontsize=9, color=NOTEBOOK["ink2"])
    ax.axvline(0, color=NOTEBOOK["axis"], lw=1)
    ax.margins(x=0.15)
    ax.set(title="Contribution before costs, % a year", xticks=[])
    ax.grid(visible=False)


def robustness_grid(rules: pd.DataFrame, returns: pd.DataFrame):
    """Sharpe ratio of every look-back and volatility window."""
    table = rules.pivot(index="com", columns="lookback", values="Sharpe full")
    fig, ax = plt.subplots(figsize=(11, 3.4))
    image = colour_table(ax, table, 0.8)
    ax.set_xticks(range(1, table.shape[1], 2), table.columns[1::2])
    ax.set_yticks(range(table.shape[0]), [f"{com:g}" for com in table.index])
    colour_bar(fig, image, ax, [-0.8, -0.4, 0, 0.4, 0.8])
    losing = (table.max(axis=0) < 0).to_numpy().cumprod().astype(bool)  # from the shortest one
    positive = f"{(rules['Sharpe full'] > 0).mean():.0%} of the {len(rules)} rules"
    figure_headline(
        fig,
        f"Every look-back up to {table.columns[losing].max()} days loses money after costs"
        if losing.any()
        else f"{positive} have a positive Sharpe ratio after costs",
        f"Sharpe ratio, {_years(returns)}, by look-back (columns) and centre of mass of the "
        f"volatility estimate (rows), in days; {positive} are positive",
    )
    return fig


def overfitting(rules: pd.DataFrame, best: str, splits: dict):
    """The best rule in sample against the others, and in the cross-validation."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    key = sharpe_scatter(axes[0], rules, best, LOOKBACKS, "lookback")
    axes[0].set_title(f"Sharpe ratio 2013{DASH}2025 against 1999{DASH}2012, by look-back")
    splits_histogram(axes[1], splits["logit"])
    before, after = rules["Sharpe in sample"], rules["Sharpe out of sample"]
    figure_headline(
        fig,
        f"The best rule in sample {'falls' if after[best] < before[best] else 'rises'} from a "
        f"Sharpe ratio of {before[best]:.2f} to {after[best]:.2f} out of sample",
        f"{len(rules)} rules after costs, correlation between the periods "
        f"{before.corr(after):.2f}; in {splits['pbo']:.0%} of {splits['n_combinations']:,} other "
        "splits the best rule ends in the bottom half",
    )
    panel_key(axes[0], key)
    panel_key(axes[1], [fill_key("top half", SERIES[0]), fill_key("bottom half", NEGATIVE)])
    return fig


def ensemble(returns: pd.DataFrame, end_of_sample: str, labels: dict, target: float):
    """Growth, losses and volatility of four variants; the last one has a volatility target."""
    late = returns[returns.index > end_of_sample]
    growth = (1 + late).cumprod()
    volatility = (100 * returns.rolling(126).std() * np.sqrt(252)).dropna()
    panels = {
        "Growth of 1, logarithmic scale": growth,
        "Loss from the previous peak": 100 * (growth / growth.cummax() - 1),
        f"Volatility over six months, {_years(returns)}": volatility,
    }
    colors = dict(zip(returns, SERIES))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    for ax, (title, table), years in zip(axes, panels.items(), (4, 4, 5)):
        for name, color in colors.items():
            ax.plot(table[name], lw=1.1, color=color)
        ax.margins(x=0)
        ax.set_title(title)
        ax.xaxis.set_major_locator(YearLocator(years))
    zero_line(axes[0], 1)
    log_axis(axes[0])
    axes[2].axhline(100 * target, color=NOTEBOOK["ink2"], ls=DASHED, lw=1.2)
    axes[2].set_ylim(0, None)
    for ax in axes[1:]:
        percent_axis(ax)
    first, plain, targeted = returns.columns[0], *returns.columns[-2:]
    sharpe, realised = np.sqrt(252) * late.mean() / late.std(), late.std() * np.sqrt(252)
    figure_headline(
        fig,
        f"Out of sample the 12-month rule has a Sharpe ratio of {signed(sharpe[first], 2)}, the "
        f"average with a target {signed(sharpe[targeted], 2)}",
        f"{_years(late)} after costs; the target of {target:.0%} gave a volatility of "
        f"{realised[targeted]:.1%}, against {realised[plain]:.1%} without it",
        key=line_keys(colors, labels),
    )
    return fig

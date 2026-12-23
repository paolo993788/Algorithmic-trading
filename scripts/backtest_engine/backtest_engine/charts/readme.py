"""Charts of the README, from the same data, rules and engines as the notebooks.

    python -m backtest_engine.charts.readme                  # all of them, in docs/figures/
    python -m backtest_engine.charts.readme --only fx_styles --out outputs/figures
    python -m backtest_engine.charts.readme --synthetic      # offline check on random data

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import YearLocator

from .. import data
from ..bars import engine, plans, sessions
from ..data.multi_asset import ASSUMED_COST_BP
from ..evaluation import metrics
from ..notebook import PLACEHOLDER
from ..portfolio import rebalance
from ..portfolio.allocation import RULES
from ..portfolio.fund import Fund
from ..strategies import currency_styles, kalman, momentum, pairs
from .style import (
    DASH,
    DOTTED,
    MINUS,
    blend,
    canvas,
    compose,
    direct_labels,
    dot_key,
    fill_key,
    gutter,
    line_key,
    note,
    number,
    number_axis,
    panel_title,
    percent_axis,
    render,
    signed,
)

# Settings of the notebooks.
MOMENTUM = {"target_vol": 0.40, "max_leverage": 5.0, "cost": 0.0005, "lag": 1}
COM, WARMUP = 60.0, 300  # days
PAIRS = {"entry": 2.0, "exit": 0.5, "stop": 4.0, "cost_per_unit": 0.02, "lag": 1, "start": 60}
END_OF_SAMPLE = {"momentum": "2012-12-31", "pairs": "2009-12-31", "calendar": "2000-12-31"}
TARGET = 0.10  # annual volatility of the portfolios
INVESTED = "2003-10-02"  # first day on which every configuration of the portfolios is invested
SHOCK = ("2022-01-03", "2022-10-14")  # when stocks and bonds fell together
FX_SPLIT = "2013-01-01"  # the currency styles were fixed on the years before
ALLOCATIONS = {
    "1/N": "1/N",
    "Risk parity": "ERC (LW)",
    "Minimum variance": "Min-var (LW)",
    "Maximum diversification": "Max div (LW)",
    "Maximum Sharpe": "Max Sharpe (sample)",
}
PRICES = (
    "Source: ECB euro reference rates; EIA spot prices and Federal Reserve H.15 yields via FRED"
)
BAR = 0.42  # thickness of the horizontal bars, in rows


class Inputs:
    """Data and results that the figures need, computed once and only if a figure asks for them."""

    def __init__(self, official: bool = True):
        self.official = official
        self.data = data if official else data.synthetic

    def source(self, text: str) -> str:
        """The source of a figure, or a warning if the data are synthetic."""
        return text if self.official else PLACEHOLDER

    @cached_property
    def universe(self) -> pd.DataFrame:
        """Prices of the eight markets of the momentum rules."""
        return self.data.momentum_universe()

    @cached_property
    def pair(self) -> tuple[pd.Series, pd.Series]:
        """Prices of WTI and Brent."""
        prices = self.data.wti_brent()
        return prices["WTI"], prices["Brent"]


# --------------------------------------------------------------------------- shared elements


def _labelled_bars(ax, t: dict, bars: dict, ends) -> None:
    """Finish a plot of horizontal bars: name above each one, value at its end, and zero line.

    `bars` maps the names, from the first row, to the texts of the values, which stand at `ends`.
    """
    rows = _rows(bars)
    for y, (name, value), end in zip(rows, bars.items(), ends):
        edge = [y - BAR / 2 - 0.05, y + BAR / 2 + 0.05]
        ax.plot([0, 0], edge, color=t["axis"], lw=0.9, zorder=4, solid_capstyle="butt")
        place = {"xycoords": ("axes fraction", "data"), "ha": "left", "color": t["ink"]}
        note(ax, name, (0, y + BAR / 2), dy=3, t=t, fontsize=9.5, **place)
        note(ax, value, (end, y), dx=6, t=t, fontsize=9.5)
    ax.set_ylim(-0.4, len(rows) - 0.3)
    ax.grid(False)
    ax.tick_params(labelbottom=False, labelleft=False)
    ax.spines["bottom"].set_visible(False)


def _rows(names) -> np.ndarray:
    """Positions of horizontal bars, from the top."""
    return np.arange(len(names))[::-1]


# --------------------------------------------------------------------------- momentum


def momentum_overfitting(t: dict, d: Inputs):
    """Sharpe ratio of every momentum rule before and after the end of the sample."""
    before, after = "Sharpe in sample", "Sharpe out of sample"
    grid, rules = momentum.grid(
        d.universe, range(10, 261, 10), [20.0, 40.0, 60.0, 90.0], **MOMENTUM
    )
    split = END_OF_SAMPLE["momentum"]
    rules = rules.join(metrics.sharpe_by_period(grid.iloc[WARMUP:], split))
    base = momentum.backtest(d.universe, 252, COM, **MOMENTUM)[["returns"]].iloc[WARMUP:]
    base = metrics.sharpe_by_period(base, split).iloc[0]
    best = rules.loc[rules[before].idxmax()]
    chosen = [
        (best["lookback"], best[before], best[after], t["series"][1]),
        (252, base[before], base[after], t["series"][2]),
    ]
    values = np.r_[rules[before], rules[after], base[before], base[after]]
    limits = (values.min() - 0.08, values.max() + 0.12)
    shades = {before: t["ordinal"][1], after: t["ordinal"][3]}
    fig, (left, right) = canvas(5.4, 2)
    left.plot(limits, limits, color=t["axis"], lw=0.9, ls=DOTTED, zorder=2)
    ring = {"mec": t["surface"], "mew": 1.0, "zorder": 3}
    left.plot(rules[before], rules[after], "o", ms=6, color=t["residual"], **ring)
    left.axvline(0, color=t["axis"], lw=0.8, zorder=1)
    place = {"xycoords": "axes fraction", "ha": "left", "va": "top", "color": t["muted"]}
    note(left, "Same Sharpe ratio\nin both periods", (0.24, 0.16), t=t, **place)
    left.set_xlim(limits)
    number_axis(left, "x")
    for period, color in shades.items():
        for _, window in rules.groupby("com"):
            right.plot(window["lookback"], window[period], color=color, lw=1.3, zorder=3)
    for lookback, x, y, color in chosen:
        mark = {"color": color, "mec": t["surface"], "zorder": 5}
        left.plot([x], [y], "o", ms=9.5, mew=1.8, **mark)
        right.plot([lookback] * 2, [x, y], color=color, lw=2.2, zorder=4)
        right.plot([lookback] * 2, [x, y], "o", ms=8, mew=1.6, clip_on=False, **mark)
    right.set_xlim(rules["lookback"].min(), rules["lookback"].max())
    right.set_xticks([10, 60, 120, 180, 240])
    for ax in (left, right):
        ax.axhline(0, color=t["axis"], lw=0.8, zorder=1)
        ax.set_ylim(limits)
        ax.spines["bottom"].set_visible(False)
        number_axis(ax)
    right.tick_params(labelleft=False)
    first, second = f"1999{DASH}2012", f"2013{DASH}2025"
    panel_title(left, t, "All the rules", f"Sharpe ratio in {second} against {first}")
    text = "Sharpe ratio by look-back in days, a line per volatility window"
    panel_title(right, t, "By look-back period", text)
    lost = 1 - best[after] / best[before]
    compose(
        fig,
        (left, right),
        t,
        f"The best of {len(rules)} momentum rules lost {lost:.0%} of its Sharpe ratio out of sample"
        if 0 < lost < 1
        else f"Sharpe ratios of {len(rules)} momentum rules in and out of sample",
        "Time-series momentum on eight currency, energy and bond series, after costs: the best "
        f"rule of {first} goes from {best[before]:.2f}\n"
        f"to {best[after]:.2f} in {second}, the 12-month rule from {base[before]:.2f} to "
        f"{base[after]:.2f}",
        d.source(PRICES),
        key=[
            dot_key("One rule", t["residual"], 6),
            dot_key(f"Best rule of {first} ({best['lookback']:.0f} days)", chosen[0][-1]),
            dot_key("12-month rule, set in advance", chosen[1][-1]),
            line_key(first, shades[before]),
            line_key(second, shades[after]),
        ],
        wspace=0.35,
    )
    return fig


def volatility_target(t: dict, d: Inputs):
    """Rolling volatility of a momentum portfolio with and without a target."""
    scaling = {"portfolio_target_vol": TARGET, "portfolio_com": COM, "max_scale": 3.0}
    plain, targeted = (
        momentum.ensemble(d.universe, com=COM, **MOMENTUM, **options)["returns"].iloc[WARMUP:]
        for options in ({}, scaling)
    )
    names = {"Without a portfolio target": plain, f"With a {TARGET:.0%} target": targeted}
    vol = 100 * pd.DataFrame(names).rolling(126).std().dropna() * np.sqrt(252)
    target, colors = 100 * TARGET, dict(zip(vol, (t["residual"], t["series"][0])))
    fig, ax = canvas(4.8)
    ax.axhspan(target - 2, target + 2, color=t["neutral"], lw=0, zorder=0)
    ax.axhline(target, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=2)
    for (name, color), width in zip(colors.items(), (1.4, 1.8)):
        ax.plot(vol.index, vol[name], color=color, lw=width, zorder=3)
    ax.margins(x=0)
    ax.set_ylim(0, 1.2 * vol.max(axis=None))
    percent_axis(ax)
    line = vol.iloc[:, 1]
    if d.official:
        text = f"Henry Hub gas price spike,\n{line.idxmax():%B %Y}: {line.max():.0f}%"
        note(ax, text, (line.idxmax(), line.max()), -6, 3, t=t, fontsize=9.5)
    without, inside = ((vol - target).abs() < 2).mean()
    compose(
        fig,
        ax,
        t,
        f"Volatility is within 2 points of its {target:.0f}% target on {inside:.0%} of days, up "
        f"from {without:.0%}"
        if inside > without
        else "Volatility with and without a portfolio target",
        "Annualised volatility over rolling six-month windows of a momentum ensemble with "
        "look-backs of 1, 3, 6 and 12 months",
        d.source(PRICES),
        key=[
            *(line_key(name, color, 2.2) for name, color in colors.items()),
            line_key(f"Target: {target:.0f}%", t["ink2"], 1.0, ls=DOTTED),
            fill_key("Within 2 points of the target", t["neutral"], edgecolor="none"),
        ],
    )
    return fig


# --------------------------------------------------------------------------- pairs and fund


def pairs_variants(t: dict, d: Inputs):
    """Profit of four ways of trading the WTI-Brent spread, and how much came from one month."""
    (y, x), split = d.pair, END_OF_SAMPLE["pairs"]
    mle = kalman.fit(y.loc[:split], x.loc[:split], burn_in=60)
    moving, _ = kalman.walk_forward(y, x, first_year=int(split[:4]) + 1)
    signals = {}
    fixed = kalman.regression(y, x, mle["delta"], mle["obs_var"])
    for name, signal in (("Frozen", fixed), ("Walk-forward", moving)):
        signals[f"{name}, model z"] = signal
        signals[f"{name}, adaptive z"] = signal.assign(z=kalman.adaptive_zscore(signal))
    pnl = {name: pairs.backtest(y, x, s, **PAIRS)["pnl"] for name, s in signals.items()}
    pnl = pd.DataFrame(pnl)
    pnl = pnl[pnl.index > split]
    total, shock = pnl.sum(), pnl.loc["2020-04"].sum()  # WTI fell below zero in that month
    rest, colors = total - shock, t["series"][:4]
    fig, (left, right) = canvas(5.2, 2)
    for color, name in zip(colors, pnl):
        left.plot(pnl.index, pnl[name].cumsum(), color=color, lw=1.7, zorder=3)
    left.axhline(0, color=t["axis"], lw=0.9, zorder=2)
    left.margins(x=0)
    left.xaxis.set_major_locator(YearLocator(5))
    number_axis(left, sign=True)
    start = np.where(rest * shock > 0, rest, 0.0)  # stacked when the signs agree
    faded = [blend(color, t["surface"], 0.38) for color in colors]
    right.barh(_rows(total), rest, BAR, color=faded, zorder=3)
    right.barh(_rows(total), shock, BAR, left=start, color=colors, zorder=3)
    ends = np.maximum.reduce([rest, start + shock, 0 * rest])
    sharpe = {name: f"{name}: Sharpe {metrics.sharpe_ratio(pnl[name]):.2f}" for name in pnl}
    _labelled_bars(right, t, {sharpe[k]: signed(v, 0) for k, v in total.items()}, ends)
    right.set_xlim(right=1.12 * max(ends))
    panel_title(left, t, "Cumulative P&L", "USD per barrel")
    text = "April 2020 (full colour) and all the other months (faded)"
    panel_title(right, t, "Where it came from", text)
    most = int((shock > 0.5 * total).sum())
    compose(
        fig,
        (left, right),
        t,
        f"One month, April 2020, made most of the profit of {most} of the {len(total)} rules"
        if most > 1
        else "Four ways of trading the WTI-Brent spread",
        f"Pairs trading between WTI and Brent spot prices, {pnl.index[0]:%Y}{DASH}"
        f"{pnl.index[-1]:%Y}, out of sample and after costs. Parameters are frozen or "
        "re-estimated\n"
        "every year (walk-forward), the signal is scaled by the model or by its recent volatility "
        "(adaptive)" + ("; in April 2020 WTI fell below zero" if d.official else ""),
        d.source("Source: EIA spot prices via FRED"),
        key=[line_key(name, color, 2.2) for color, name in zip(colors, pnl)],
        wspace=0.4,
    )
    return fig


def fund_growth(t: dict, d: Inputs):
    """Growth of the fund of the case study and of its two sleeves."""
    rules = Fund()
    relative_value = rules.relative_value(*d.pair)["returns"]
    sleeves = pd.DataFrame({"Trend": rules.trend(d.universe), "Relative value": relative_value})
    sleeves = sleeves.fillna(0.0).loc[str(rules.first_year) : rules.end]
    fund = rules.controlled(rules.capped(sleeves), rules.drawdown_window)["returns"]
    returns = pd.concat([fund.rename("Fund"), sleeves.loc[rules.evaluation :]], axis=1)
    growth = (1 + returns).cumprod()
    fig, ax = canvas(5.0)
    ends, sharpe = [], []
    for color, name in zip(t["series"], growth):
        line, first = growth[name], name == "Fund"
        ax.plot(line.index, line, color=color, lw=2.2 if first else 1.5, zorder=4 if first else 3)
        summary = metrics.performance_summary(returns[name])
        sharpe.append(summary["Sharpe"])
        text = (
            f"{name} {line.iloc[-1]:.2f}\n"
            f"Sharpe {summary['Sharpe']:.2f}, worst loss {summary['max drawdown']:.0%}"
        )
        ends.append((line.index[-1], line.iloc[-1], text, color))
    ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    ax.margins(x=0)
    number_axis(ax)
    compose(
        fig,
        ax,
        t,
        f"Combining two strategies raises the Sharpe ratio to {sharpe[0]:.2f}, from "
        f"{sharpe[1]:.2f} and {sharpe[2]:.2f}"
        if sharpe[0] > max(sharpe[1:])
        else "Performance of a fund that combines two strategies",
        f"Growth of 1 invested in {growth.index[0]:%B %Y}, after trading costs: trend following on "
        "currencies, energy and Treasuries,\n"
        "relative value between WTI and Brent, and the fund, with a volatility cap and a drawdown "
        "control",
        d.source(f"{PRICES}; case study notebook"),
        gutter=gutter(fig, [text for _, _, text, _ in ends]),
    )
    direct_labels(ax, t, ends, min_gap=27)
    return fig


# --------------------------------------------------------------------------- allocation, currencies


def portfolio_rules(t: dict, d: Inputs):
    """Growth of five allocation rules, and their loss when stocks and bonds fell together."""
    assets = d.data.multi_asset_returns()
    costs = pd.Series(ASSUMED_COST_BP)[assets.columns].to_numpy() / 1e4
    options = {"cost": costs, "target_vol": TARGET, "max_leverage": 10.0}
    returns = pd.DataFrame({
        name: rebalance.walk_forward(assets, RULES[rule], **options)["daily"]["net"]
        for name, rule in ALLOCATIONS.items()
    }).loc[INVESTED:]
    growth = (1 + returns).cumprod()
    start, end = map(pd.Timestamp, SHOCK)
    loss = 100 * (1 - (1 + returns.loc[start:end]).prod())
    colors = [t["ink2"], *t["series"]][: returns.shape[1]]
    fig, (left, right) = canvas(5.4, 2)
    shade = blend(t["negative"], t["surface"], t["band"][0])
    left.axvspan(start, end, color=shade, lw=0, zorder=0)
    for color, name in zip(colors, growth):
        left.plot(growth.index, growth[name], color=color, lw=1.6, zorder=3)
    left.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    left.margins(x=0)
    left.xaxis.set_major_locator(YearLocator(5))
    number_axis(left)
    right.barh(_rows(loss), loss, BAR, color=colors, zorder=3)
    sharpe = {name: f"{name}: Sharpe {metrics.sharpe_ratio(returns[name]):.2f}" for name in returns}
    bars = {sharpe[name]: f"{number(value)}%" for name, value in loss.items()}
    _labelled_bars(right, t, bars, loss.clip(lower=0))
    right.set_xlim(min(loss.min(), 0.0), 1.12 * loss.max())
    since = growth.index[0]
    panel_title(left, t, "Growth of 1", f"From {since:%B %Y}, after assumed costs")
    text = f"{start:%-d %B} to {end:%-d %B %Y} (shaded); Sharpe ratio since {since:%Y}"
    panel_title(right, t, "Loss in the 2022 shock", text)
    compose(
        fig,
        (left, right),
        t,
        f"When stocks and bonds fell in 2022, every rule lost between {loss.min():.0f}% and "
        f"{loss.max():.0f}%"
        if loss.min() > 0
        else "Five allocation rules out of sample",
        "Eleven futures-like positions in Treasuries, stock indices and currencies, weights "
        "re-estimated every month on the previous\n"
        "two years of returns and scaled to an expected volatility of 10%",
        d.source(
            "Source: Federal Reserve H.15 and H.10, Nasdaq, Nikkei, OECD (FRED); portfolio "
            "construction notebook"
        ),
        key=[line_key(name, color, 2.2) for color, name in zip(colors, returns)],
        wspace=0.4,
    )
    return fig


def fx_styles(t: dict, d: Inputs):
    """Growth of the three currency styles, before and after the end of the sample."""
    panel = d.data.fx_panel()
    rx = currency_styles.excess_returns(panel["spot"], panel["rates"])
    returns = {}
    for name, signal in currency_styles.styles(panel, rx).items():
        weights = currency_styles.cross_sectional_weights(signal)
        returns[name] = currency_styles.portfolio_returns(weights, rx)["net"]
    names = {"carry": "Carry", "momentum": "Momentum", "value": "Value (five-year reversal)"}
    returns, split = pd.DataFrame(returns).rename(columns=names), pd.Timestamp(FX_SPLIT)
    growth = np.exp(returns.fillna(0.0).cumsum()).where(returns.notna().cummax())
    sharpe = metrics.sharpe_by_period(returns, split - pd.Timedelta(days=1), 12)
    fig, axes = canvas(4.7, returns.shape[1])
    for ax, color, name in zip(axes, t["series"], growth):
        ax.axvspan(split, growth.index[-1], color=t["neutral"], lw=0, zorder=0)
        ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
        ax.plot(growth.index, growth[name], color=color, lw=2.0, zorder=3)
        ax.set_xlim(growth.index[0], growth.index[-1])
        ax.set_ylim(0.95 * growth.min(axis=None), 1.06 * growth.max(axis=None))
        ax.xaxis.set_major_locator(YearLocator(10))
        ax.tick_params(labelleft=ax is axes[0])
        number_axis(ax)
        before, after = sharpe.loc[name, ["Sharpe in sample", "Sharpe out of sample"]]
        text = f"Sharpe {before:.2f} to 2012, {after:.2f} since"
        panel_title(ax, t, name, text.replace("-", MINUS))
    before, after = sharpe.loc["Carry", ["Sharpe in sample", "Sharpe out of sample"]]
    compose(
        fig,
        axes,
        t,
        f"Currency carry paid until {split.year - 1}, and very little since"
        if before > 0.3 > after
        else f"Three currency styles before and after {split.year}",
        "Growth of 1 in three G10 currency styles, after costs: each month long the three "
        "currencies with the highest signal and short\n"
        f"the three with the lowest, against the euro; shaded: out of sample, from {split.year}",
        d.source("Source: ECB euro reference rates; OECD 3-month interbank rates (FRED)"),
        gutter=gutter(fig, ["0.00"]),
        wspace=0.12,
    )
    for ax, color, name in zip(axes, t["series"], growth):
        last = growth[name].iloc[-1]
        direct_labels(ax, t, [(growth.index[-1], last, f"{last:.2f}", color)])
    return fig


# --------------------------------------------------------------------------- calendar


def turn_of_month(t: dict, d: Inputs):
    """Growth of an index in the days around the end of the month and in all the others."""
    name, close = next(iter(d.data.index_closes().items()))
    bars, always = sessions.bars_from_closes(close), close.pct_change().fillna(0.0)
    rule = engine.index_returns(bars, plans.turn_of_month(bars), cost_bp=5.0)
    returns = pd.DataFrame({
        "Turn-of-month days": rule["returns"],
        "All other days": always.where(~rule["held"], 0.0),
        "Buy and hold": always,
    })
    growth = (1 + returns).cumprod()
    end_of_sample = pd.Timestamp(END_OF_SAMPLE["calendar"])
    split = end_of_sample + pd.Timedelta(days=1)
    sharpe = metrics.sharpe_by_period(returns, end_of_sample)
    colors = dict(zip(returns, (t["series"][0], t["series"][1], t["residual"])))
    fig, ax = canvas(5.0)
    ax.axvspan(split, growth.index[-1], color=t["neutral"], lw=0, zorder=0)
    ends = []
    for column, color in colors.items():
        width, last = 1.4 if column == "Buy and hold" else 2.0, growth[column].iloc[-1]
        ax.plot(growth.index, growth[column], color=color, lw=width, zorder=3)
        before, after = sharpe.loc[column, ["Sharpe in sample", "Sharpe out of sample"]]
        text = f"{column} {last:.0f}\nSharpe {before:.2f} to {split.year - 1}, {after:.2f} since"
        ends.append((growth.index[-1], last, text, color))
    ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    top = 1.6 * growth.max(axis=None)
    ax.set_yscale("log")
    ax.set_yticks([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500) if v < top])
    ax.minorticks_off()
    ax.set_ylim(top=top)
    ax.margins(x=0)
    number_axis(ax)
    place = {"xycoords": ("data", "axes fraction"), "color": t["muted"]}
    note(ax, f"Out of sample, from {split:%Y}", (split, 1), 6, -6, t=t, **place)
    logs = np.log1p(returns.iloc[:, :2])
    share = logs.sum().iloc[0] / logs.sum().sum()
    early = logs.iloc[:, 0].loc[:end_of_sample].sum() / logs.iloc[:, 0].sum()
    index = "Nasdaq" if d.official else name
    compose(
        fig,
        ax,
        t,
        f"Four days a month made {share:.0%} of the {index}\u2019s growth"
        + (f", mostly before {split.year}" if early > 0.6 else ""),
        f"Growth of 1 since {growth.index[0]:%Y}, logarithmic scale: the last trading day of each "
        f"month and the first three of the next ({rule['held'].mean():.0%} of days,\n"
        "after costs), all other days, and buy and hold",
        d.source("Source: Nasdaq Composite Index via FRED; bar-strategies notebook"),
        gutter=gutter(fig, [text for _, _, text, _ in ends]),
    )
    direct_labels(ax, t, ends, min_gap=27)
    return fig


FIGURES = {
    figure.__name__: figure
    for figure in (
        fund_growth,
        momentum_overfitting,
        pairs_variants,
        volatility_target,
        fx_styles,
        portfolio_rules,
        turn_of_month,
    )
}


def main(argv=None) -> None:
    folder = data.repository_root() / "docs" / "figures"
    parser = argparse.ArgumentParser(
        description="Draw the README figures (light and dark variants)."
    )
    parser.add_argument("--out", type=Path, default=folder)
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    parser.add_argument("--synthetic", action="store_true", help="use random data, offline")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    inputs = Inputs(official=not args.synthetic)
    for name in args.only or FIGURES:
        for path in render(FIGURES[name], name, args.out, inputs):
            print(path)


if __name__ == "__main__":
    main()

"""Figures shown in the README, computed with the same rules, data and engines as the notebooks.

Run from the repository root (official data are downloaded and cached on first use):

    python -m backtest_engine.readme_figures              # writes docs/figures/*-light.png and *-dark.png
    python -m backtest_engine.readme_figures --synthetic  # offline check on simulated prices

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import YearLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import allocation as al, bars as bl, covariance as cv, data, fx_factors as fx, metrics as mt, portfolio as pf
from . import rebalance as rb, strategies as st, synthetic, universes as un
from .figstyle import (DASH, DOTTED, MINUS, blend, canvas, compose, direct_labels, gutter, number, number_axis, panel_title,
                       percent_axis, render, signed)

START, END = "1999-01-04", "2025-12-31"
IS_END_MOMENTUM, IS_END_PAIRS = "2012-12-31", "2009-12-31"
LOOKBACK, COM, ASSET_VOL, MAX_LEVERAGE, COST, LAG, WARMUP = 252, 60.0, 0.40, 5.0, 0.0005, 1, 300
ENTRY, EXIT, STOP, COST_PAIRS, BURN_IN, Z_HALFLIFE = 2.0, 0.5, 4.0, 0.02, 60, 60
TARGET_VOL, VOL_WINDOW = 0.10, 126     # portfolio volatility target; days of the rolling volatility shown
NEGATIVE_WTI = "2020-04"               # month in which the WTI price fell below zero
FUND_START, EVAL_START, SLEEVE_VOL, DD_LEVELS, DD_WINDOW = "2010-01-01", "2013-01-01", 0.10, ((0.10, 0.5), (0.20, 0.25)), 252
FX_SPLIT = "2013-01-01"                # the currency styles are fixed on the years before
PORTFOLIO_EVAL_START = "2003-10-02"    # first day on which all 96 configurations of the portfolio notebook are invested
SHOCK_2022 = ("2022-01-03", "2022-10-14")
CALENDAR_IS_END, CALENDAR_COST_BP = "2000-12-31", 5.0   # turn-of-month study: in sample to 2000, 5 bp per unit of turnover
BAR = 0.42                             # thickness of horizontal bars, in rows


# --------------------------------------------------------------------------- inputs

def load(official=True) -> dict:
    """Momentum grid and ensemble, pairs variants and two-strategy fund of the trend, pairs and case-study notebooks."""
    if official:
        universe = data.load_momentum_universe(START, END)
        pair = data.load_wti_brent("1988-01-01", END)
        source = "Source: ECB euro reference rates; EIA spot prices and Federal Reserve H.15 yields via FRED"
        source_pairs = "Source: EIA spot prices via FRED"
    else:
        universe = synthetic.trending_prices(n=7000, n_assets=8, start=START)
        pair = synthetic.cointegrated_pair(n=9500, start="1988-01-04").rename(columns={"y": "WTI", "x": "Brent"})
        source = source_pairs = "Simulated prices, not market data"
    universe = universe.loc[START:END].ffill(limit=5)
    y, x = pair["WTI"], pair["Brent"]
    out = {"source": source, "source_pairs": source_pairs, "official": official}

    # Momentum: robustness grid (selection in 1999-2012), 12-month rule, ensemble with and without portfolio target.
    grid, configs = st.tsmom_grid(universe, list(range(10, 261, 10)), [20.0, 40.0, 60.0, 90.0], ASSET_VOL, MAX_LEVERAGE, COST, LAG)
    base = st.tsmom_backtest(universe, LOOKBACK, COM, ASSET_VOL, MAX_LEVERAGE, COST, LAG)["returns"]
    halves = {"is": slice(None, IS_END_MOMENTUM), "oos": slice(pd.Timestamp(IS_END_MOMENTUM) + pd.Timedelta(days=1), None)}
    for half, dates in halves.items():
        configs[half] = grid.iloc[WARMUP:].loc[dates].apply(mt.sharpe_ratio)
    out["grid"] = configs
    out["baseline"] = {half: mt.sharpe_ratio(base.iloc[WARMUP:].loc[dates]) for half, dates in halves.items()}
    ens = st.tsmom_ensemble(universe, [21, 63, 126, 252], COM, ASSET_VOL, MAX_LEVERAGE, COST, LAG)
    ens_vt = st.tsmom_ensemble(universe, [21, 63, 126, 252], COM, ASSET_VOL, MAX_LEVERAGE, COST, LAG,
                               portfolio_target_vol=TARGET_VOL, portfolio_com=60.0, max_scale=3.0)
    out["ensemble"] = pd.DataFrame({"Without a portfolio target": ens["returns"],
                                    f"With a {TARGET_VOL:.0%} target": ens_vt["returns"]}).iloc[WARMUP:]

    # Pairs: frozen versus walk-forward hyperparameters, model versus adaptive z-score (textbook thresholds).
    mle = st.fit_kalman_mle(y.loc[:IS_END_PAIRS], x.loc[:IS_END_PAIRS], burn_in=BURN_IN)
    frozen = st.kalman_hedge(y, x, mle["delta"], mle["obs_var"])
    wf, _ = st.walk_forward_kalman(y, x, first_year=int(IS_END_PAIRS[:4]) + 1, burn_in=BURN_IN)
    variants = {"Frozen, model z": frozen, "Frozen, adaptive z": frozen.assign(z=st.adaptive_zscore(frozen, Z_HALFLIFE)),
                "Walk-forward, model z": wf, "Walk-forward, adaptive z": wf.assign(z=st.adaptive_zscore(wf, Z_HALFLIFE))}
    pnl = {k: st.pairs_backtest(y, x, s, ENTRY, EXIT, STOP, COST_PAIRS, LAG, BURN_IN)["pnl"] for k, s in variants.items()}
    out["pairs"] = pd.DataFrame(pnl).loc[pd.Timestamp(IS_END_PAIRS) + pd.Timedelta(days=1):END]

    # Fund: 12-month trend sleeve with its volatility target, walk-forward pairs sleeve sized on unit risk,
    # fund volatility cap and drawdown control from the 12-month peak (as in the case-study notebook).
    trend = st.tsmom_ensemble(universe, [LOOKBACK], COM, ASSET_VOL, MAX_LEVERAGE, COST, LAG,
                              portfolio_target_vol=SLEEVE_VOL, portfolio_com=60.0, max_scale=3.0)["returns"]
    unit_risk = y.diff() - variants["Walk-forward, adaptive z"]["beta_filt"].shift(1) * x.diff()
    rv = pf.volatility_targeted(pnl["Walk-forward, adaptive z"], SLEEVE_VOL, halflife=60, risk=unit_risk)
    sleeves = pd.DataFrame({"Trend": trend, "Relative value": rv}).fillna(0.0).loc[FUND_START:END]
    capped = pf.volatility_targeted(sleeves.sum(axis=1), 0.10, halflife=60, max_scale=1.0)
    fund = pf.drawdown_control(capped.loc[EVAL_START:], levels=DD_LEVELS, window=DD_WINDOW)["returns"]
    out["fund"] = pd.concat([fund.rename("Fund"), sleeves.loc[EVAL_START:]], axis=1)
    return out


def load_fx(official=True) -> dict:
    """Pre-specified FX style portfolios of the currency notebook (net of 3 bp per unit of turnover)."""
    panel = fx.load_fx_panel(fx.G10, "1999-01-01", "2025-12-31", official=official)
    rx = fx.excess_returns(panel["spot"], panel["rates"])
    signals = {"Carry": fx.carry_signal(panel["rates"], fx.G10), "Momentum": fx.momentum_signal(rx, 12, 1),
               "Value (five-year reversal)": fx.value_signal(panel["spot"], 60)}
    returns = pd.DataFrame({k: fx.portfolio_returns(fx.cross_sectional_weights(s_, 3), rx, 3.0)["net"] for k, s_ in signals.items()})
    source = ("Source: ECB euro reference rates; OECD 3-month interbank rates (FRED)" if official
              else "Simulated currency panel, not market data")
    return {"fx": returns, "source": source}


def load_portfolio(official=True) -> dict:
    """Main setting of the portfolio-construction notebook for five of its eight rules: 504-day window, month-end
    decisions traded the next day, assumed costs, 10% ex-ante volatility with a leverage cap of 10."""
    returns = un.load_multi_asset_excess_returns() if official else un.synthetic_multi_asset()
    costs = pd.Series(un.ASSUMED_COST_BP)[returns.columns].to_numpy() / 1e4

    def lw(window):
        return cv.ledoit_wolf(window)[0]

    rules = {"1/N": lambda w, c: al.equal_weight(w.shape[1]), "Risk parity": lambda w, c: al.risk_budget(lw(w)),
             "Minimum variance": lambda w, c: al.minimum_variance(lw(w)),
             "Maximum diversification": lambda w, c: al.maximum_diversification(lw(w)),
             "Maximum Sharpe": lambda w, c: al.maximum_sharpe(w.mean(axis=0), cv.sample_covariance(w))}
    net = pd.DataFrame({name: rb.walk_forward_allocation(returns, f, lookback=504, frequency="ME", lag=1, cost=costs,
                                                         target_vol=0.10, max_leverage=10.0)["daily"]["net"]
                        for name, f in rules.items()})
    source = ("Source: Federal Reserve H.15 and H.10, Nasdaq, Nikkei, OECD (FRED); portfolio construction notebook"
              if official else "Simulated multi-asset returns, not market data")
    return {"portfolio": net.loc[PORTFOLIO_EVAL_START:], "source": source}


def load_calendar(official=True) -> dict:
    """Turn-of-the-month rule of the bar-strategies notebook on the Nasdaq Composite closes (bars whose open is the
    previous close, long from the second-last close of the month to the third close of the next one, net of costs)."""
    if official:
        close = data.load_fred(["NASDAQCOM"], start="1971-02-05", end=END)["NASDAQCOM"].dropna()
        name, source = "Nasdaq", "Source: Nasdaq Composite Index via FRED; bar-strategies notebook"
    else:
        close = synthetic.daily_bars(n=6500, start="2000-01-03", seed=20260929)["close"]
        name, source = "simulated index", "Simulated prices, not market data"
    index_bars = bl.bars_from_closes(close)
    result = bl.run(index_bars, bl.turn_of_month_plan(index_bars, bl.INSTRUMENTS["index"], 1, 3), bl.INSTRUMENTS["index"])
    turnover = result.position.diff().abs().fillna(0.0)
    rule = (result.pnl / index_bars["close"].shift(1) - CALENDAR_COST_BP * 1e-4 * turnover).fillna(0.0)
    held = result.position.shift(1).fillna(0.0) != 0
    buy_hold = close.pct_change().fillna(0.0)
    return {"calendar": pd.DataFrame({"Turn-of-month days": rule, "All other days": buy_hold.where(~held, 0.0),
                                      "Buy and hold": buy_hold}), "held": held, "name": name, "source": source}


# --------------------------------------------------------------------------- figures

def _bar_labels(ax, t, rows, names, ends, labels):
    """Finish a plot of horizontal bars: the name above each bar, its value at the right end, the zero line, no axis."""
    for y, name, end, label in zip(rows, names, ends, labels):
        ax.plot([0, 0], [y - BAR / 2 - 0.05, y + BAR / 2 + 0.05], color=t["axis"], lw=0.9, zorder=4, solid_capstyle="butt")
        ax.annotate(name, (0, y + BAR / 2), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                    ha="left", va="bottom", fontsize=9.5, color=t["ink"])
        ax.annotate(label, (end, y), xytext=(6, 0), textcoords="offset points", ha="left", va="center", fontsize=9.5,
                    color=t["ink2"])
    ax.set_ylim(-0.4, len(rows) - 0.3)
    ax.grid(False)
    ax.tick_params(labelbottom=False, labelleft=False)
    ax.spines["bottom"].set_visible(False)


def fund_growth(t, d):
    returns = d["fund"]
    growth = (1 + returns).cumprod()
    stats = {name: mt.performance_summary(r) for name, r in returns.items()}
    fig, ax = canvas(5.0)
    for k, (color, name) in enumerate(zip(t["series"], growth)):
        ax.plot(growth.index, growth[name], color=color, lw=1.5 if k else 2.2, zorder=3 if k else 4)
    ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    ax.margins(x=0)
    number_axis(ax)
    ends = [(growth.index[-1], growth[name].iloc[-1], f"{name} {growth[name].iloc[-1]:.2f}\nSharpe {s['Sharpe']:.2f}, "
             f"worst loss {s['max drawdown']:.0%}", color) for color, (name, s) in zip(t["series"], stats.items())]
    fund, *sleeves = (s["Sharpe"] for s in stats.values())
    compose(fig, ax, t, f"Combining two strategies raises the Sharpe ratio to {fund:.2f}, from {sleeves[0]:.2f} and {sleeves[1]:.2f}"
            if fund > max(sleeves) else "Performance of a fund that combines two strategies",
            f"Growth of 1 invested in {growth.index[0]:%B %Y}, after trading costs: trend following on currencies, energy and Treasuries,\n"
            "relative value between WTI and Brent, and the fund, with a volatility cap and a drawdown control",
            d["source"] + "; case study notebook", gutter=gutter(fig, [e[2] for e in ends]))
    direct_labels(ax, t, ends, min_gap=27)
    return fig


def momentum_overfitting(t, d):
    g, rule = d["grid"], d["baseline"]
    best = g.loc[g["is"].idxmax()]
    early, late = t["ordinal"][1], t["ordinal"][3]
    chosen = [(best["lookback"], best["is"], best["oos"], t["series"][1]), (LOOKBACK, rule["is"], rule["oos"], t["series"][2])]
    values = np.r_[g["is"], g["oos"], rule["is"], rule["oos"]]
    lims = (values.min() - 0.08, values.max() + 0.12)
    fig, (left, right) = canvas(5.4, 2)
    left.plot(lims, lims, color=t["axis"], lw=0.9, ls=DOTTED, zorder=2)
    left.plot(g["is"], g["oos"], "o", ms=6, color=t["residual"], mec=t["surface"], mew=1.0, zorder=3)
    left.axvline(0, color=t["axis"], lw=0.8, zorder=1)
    left.annotate("Same Sharpe ratio\nin both periods", (0.24, 0.16), xycoords="axes fraction", ha="left", va="top", fontsize=9,
                  color=t["muted"])
    left.set_xlim(lims)
    number_axis(left, "x")
    for period, color in (("is", early), ("oos", late)):
        for _, window in g.groupby("com"):
            right.plot(window["lookback"], window[period], color=color, lw=1.3, zorder=3)
    for lookback, before, after, color in chosen:
        left.plot([before], [after], "o", ms=9.5, color=color, mec=t["surface"], mew=1.8, zorder=5)
        right.plot([lookback] * 2, [before, after], color=color, lw=2.2, zorder=4)
        right.plot([lookback] * 2, [before, after], "o", ms=8, color=color, mec=t["surface"], mew=1.6, zorder=5, clip_on=False)
    right.set_xlim(g["lookback"].min(), g["lookback"].max())
    right.set_xticks([10, 60, 120, 180, 240])
    for ax in (left, right):
        ax.axhline(0, color=t["axis"], lw=0.8, zorder=1)
        ax.set_ylim(lims)
        ax.spines["bottom"].set_visible(False)
        number_axis(ax)
    right.tick_params(labelleft=False)
    first, second = f"1999{DASH}2012", f"2013{DASH}2025"
    panel_title(left, t, "All the rules", f"Sharpe ratio in {second} against {first}")
    panel_title(right, t, "By look-back period", "Sharpe ratio by look-back in days, a line for each volatility window")
    key = [Line2D([], [], color=t["residual"], marker="o", ms=6, lw=0, label="One rule"),
           Line2D([], [], color=chosen[0][3], marker="o", ms=8, lw=0, label=f"Best rule of {first} ({best['lookback']:.0f} days)"),
           Line2D([], [], color=chosen[1][3], marker="o", ms=8, lw=0, label="12-month rule, set in advance"),
           Line2D([], [], color=early, lw=2, label=first), Line2D([], [], color=late, lw=2, label=second)]
    lost = 1 - best["oos"] / best["is"]
    compose(fig, (left, right), t, f"The best of {len(g)} momentum rules lost {lost:.0%} of its Sharpe ratio out of sample"
            if 0 < lost < 1 else f"Sharpe ratios of {len(g)} momentum rules in and out of sample",
            f"Time-series momentum on eight currency, energy and bond series, after costs: the best rule of {first} goes from "
            f"{best['is']:.2f}\nto {best['oos']:.2f} in {second}, the 12-month rule from {rule['is']:.2f} to {rule['oos']:.2f}", d["source"], key=key,
            wspace=0.35)
    return fig


def pairs_variants(t, d):
    pnl = d["pairs"]
    total, shock = pnl.sum(), pnl.loc[NEGATIVE_WTI].sum()
    rest, colors = total - shock, t["series"]
    fig, (left, right) = canvas(5.2, 2)
    for color, name in zip(colors, pnl):
        left.plot(pnl.index, pnl[name].cumsum(), color=color, lw=1.7, zorder=3)
    left.axhline(0, color=t["axis"], lw=0.9, zorder=2)
    left.margins(x=0)
    left.xaxis.set_major_locator(YearLocator(5))
    number_axis(left, sign=True)
    rows, stack = np.arange(len(total))[::-1], np.where(rest * shock > 0, rest, 0.0)    # stacked when the signs agree
    right.barh(rows, rest, BAR, color=[blend(c, t["surface"], 0.38) for c in colors[:len(rows)]], zorder=3)
    right.barh(rows, shock, BAR, left=stack, color=colors[:len(rows)], zorder=3)
    ends = np.maximum.reduce([rest, stack + shock, 0 * rest])
    _bar_labels(right, t, rows, [f"{name}: Sharpe {mt.sharpe_ratio(pnl[name]):.2f}" for name in pnl], ends,
                [signed(v, 0) for v in total])
    right.set_xlim(right=1.12 * max(ends))
    panel_title(left, t, "Cumulative P&L", "USD per barrel")
    panel_title(right, t, "Where it came from", "April 2020 (full colour) and all the other months (faded)")
    most = int((shock > 0.5 * total).sum())
    compose(fig, (left, right), t, f"One month, April 2020, made most of the profit of {most} of the {len(total)} rules"
            if most > 1 else "Four ways of trading the WTI-Brent spread",
            f"Pairs trading between WTI and Brent spot prices, {pnl.index[0]:%Y}{DASH}{pnl.index[-1]:%Y}, out of sample and after costs. "
            "Parameters are frozen or re-estimated\nevery year (walk-forward), the signal is scaled by the model or by its recent "
            "volatility (adaptive)" + ("; in April 2020 WTI fell below zero" if d["official"] else ""), d["source_pairs"],
            key=[Line2D([], [], color=c, lw=2.2, label=name) for c, name in zip(colors, pnl)], wspace=0.4)
    return fig


def volatility_target(t, d):
    vol = 100 * d["ensemble"].rolling(VOL_WINDOW).std().dropna() * np.sqrt(252)
    target, colors = 100 * TARGET_VOL, (t["residual"], t["series"][0])
    fig, ax = canvas(4.8)
    ax.axhspan(target - 2, target + 2, color=t["neutral"], lw=0, zorder=0)
    ax.axhline(target, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=2)
    for color, name, width in zip(colors, vol, (1.4, 1.8)):
        ax.plot(vol.index, vol[name], color=color, lw=width, zorder=3)
    ax.margins(x=0)
    ax.set_ylim(0, 1.2 * vol.to_numpy().max())
    percent_axis(ax)
    peak = vol.iloc[:, 1].idxmax()
    if d["official"]:
        ax.annotate(f"Henry Hub gas price spike,\n{peak:%B %Y}: {vol.iloc[:, 1].max():.0f}%", (peak, vol.iloc[:, 1].max()),
                    xytext=(-6, 3), textcoords="offset points", ha="right", va="bottom", fontsize=9.5, color=t["ink2"])
    inside = ((vol - target).abs() < 2).mean()
    key = [Line2D([], [], color=c, lw=2.2, label=name) for c, name in zip(colors, vol)]
    key += [Line2D([], [], color=t["ink2"], lw=1.0, ls=DOTTED, label=f"Target: {target:.0f}%"),
            Patch(facecolor=t["neutral"], edgecolor="none", label="Within 2 points of the target")]
    compose(fig, ax, t, f"Volatility is within 2 points of its {target:.0f}% target on {inside.iloc[1]:.0%} of days, up from {inside.iloc[0]:.0%}"
            if inside.iloc[1] > inside.iloc[0] else "Volatility with and without a portfolio target",
            "Annualised volatility over rolling six-month windows of a momentum ensemble with look-backs of 1, 3, 6 and 12 months",
            d["source"], key=key)
    return fig


def portfolio_rules(t, d):
    returns = d["portfolio"]
    growth = (1 + returns).cumprod()
    start, end = map(pd.Timestamp, SHOCK_2022)
    loss = 100 * (1 - (1 + returns.loc[start:end]).prod())
    colors = [t["ink2"], *t["series"]][:returns.shape[1]]
    fig, (left, right) = canvas(5.4, 2)
    left.axvspan(start, end, color=blend(t["negative"], t["surface"], t["band"][0]), lw=0, zorder=0)
    for color, name in zip(colors, growth):
        left.plot(growth.index, growth[name], color=color, lw=1.6, zorder=3)
    left.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    left.margins(x=0)
    left.xaxis.set_major_locator(YearLocator(5))
    number_axis(left)
    rows = np.arange(len(loss))[::-1]
    right.barh(rows, loss, BAR, color=colors, zorder=3)
    _bar_labels(right, t, rows, [f"{name}: Sharpe {mt.sharpe_ratio(returns[name]):.2f}" for name in returns],
                loss.clip(lower=0), [f"{number(v)}%" for v in loss])
    right.set_xlim(min(loss.min(), 0.0), 1.12 * loss.max())
    panel_title(left, t, "Growth of 1", f"From {growth.index[0]:%B %Y}, after assumed costs")
    panel_title(right, t, "Loss in the 2022 shock", f"{start:%-d %B} to {end:%-d %B %Y} (shaded); Sharpe ratio since {growth.index[0]:%Y}")
    compose(fig, (left, right), t, f"When stocks and bonds fell in 2022, every rule lost between {loss.min():.0f}% and {loss.max():.0f}%"
            if loss.min() > 0 else "Five allocation rules out of sample",
            "Eleven futures-like positions in Treasuries, stock indices and currencies, weights re-estimated every month on the previous\n"
            "two years of returns and scaled to an expected volatility of 10%", d["source"],
            key=[Line2D([], [], color=c, lw=2.2, label=name) for c, name in zip(colors, returns)], wspace=0.4)
    return fig


def turn_of_month(t, d):
    returns = d["calendar"]
    growth = (1 + returns).cumprod()
    split = pd.Timestamp(CALENDAR_IS_END) + pd.Timedelta(days=1)
    colors = dict(zip(returns, (t["series"][0], t["series"][1], t["residual"])))
    fig, ax = canvas(5.0)
    ax.axvspan(split, growth.index[-1], color=t["neutral"], lw=0, zorder=0)
    for name, color in colors.items():
        ax.plot(growth.index, growth[name], color=color, lw=1.4 if name == "Buy and hold" else 2.0, zorder=3)
    ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
    top = 1.6 * growth.to_numpy().max()
    ax.set_yscale("log")
    ax.set_yticks([v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500) if v < top])
    ax.minorticks_off()
    ax.set_ylim(top=top)
    ax.margins(x=0)
    number_axis(ax)
    ax.annotate(f"Out of sample, from {split:%Y}", (split, 1), xycoords=("data", "axes fraction"), xytext=(6, -6),
                textcoords="offset points", va="top", fontsize=9, color=t["muted"])
    ends = []
    for name, color in colors.items():
        before, after = (mt.sharpe_ratio(r) for r in (returns[name].loc[:CALENDAR_IS_END], returns[name].loc[split:]))
        ends.append((growth.index[-1], growth[name].iloc[-1], f"{name} {growth[name].iloc[-1]:.0f}\nSharpe {before:.2f} to {split.year - 1}, "
                     f"{after:.2f} since", color))
    logs = np.log1p(returns[["Turn-of-month days", "All other days"]])
    share, early = logs.sum().iloc[0] / logs.sum().sum(), logs.iloc[:, 0].loc[:CALENDAR_IS_END].sum() / logs.iloc[:, 0].sum()
    compose(fig, ax, t, f"Four days a month made {share:.0%} of the {d['name']}'s growth" + (f", mostly before {split.year}" if early > 0.6 else ""),
            f"Growth of 1 since {growth.index[0]:%Y}, logarithmic scale: the last trading day of each month and the first three of the next "
            f"({d['held'].mean():.0%} of days,\nafter costs), all other days, and buy and hold", d["source"], gutter=gutter(fig, [e[2] for e in ends]))
    direct_labels(ax, t, ends, min_gap=27)
    return fig


def fx_styles(t, d):
    returns, split = d["fx"], pd.Timestamp(FX_SPLIT)
    growth = np.exp(returns.fillna(0.0).cumsum()).where(returns.notna().cummax())
    sharpe = {name: [mt.sharpe_ratio(half.dropna(), 12) for half in (r.loc[:split], r.loc[split:])] for name, r in returns.items()}
    fig, axes = canvas(4.7, returns.shape[1])
    for ax, color, name in zip(axes, t["series"], growth):
        ax.axvspan(split, growth.index[-1], color=t["neutral"], lw=0, zorder=0)
        ax.axhline(1, color=t["axis"], lw=0.9, zorder=2)
        ax.plot(growth.index, growth[name], color=color, lw=2.0, zorder=3)
        ax.set_xlim(growth.index[0], growth.index[-1])
        ax.set_ylim(0.95 * growth.min().min(), 1.06 * growth.max().max())
        ax.xaxis.set_major_locator(YearLocator(10))
        ax.tick_params(labelleft=ax is axes[0])
        number_axis(ax)
        panel_title(ax, t, name, "Sharpe {:.2f} to 2012, {:.2f} since".format(*sharpe[name]).replace("-", MINUS))
    carry = sharpe["Carry"]
    compose(fig, axes, t, f"Currency carry paid until {split.year - 1}, and very little since" if carry[0] > 0.3 > carry[1]
            else f"Three currency styles before and after {split.year}",
            "Growth of 1 in three G10 currency styles, after costs: each month long the three currencies with the highest signal and short\n"
            f"the three with the lowest, against the euro; shaded: out of sample, from {split.year}", d["source"],
            gutter=gutter(fig, ["0.00"]), wspace=0.12)
    for ax, color, name in zip(axes, t["series"], growth):
        direct_labels(ax, t, [(growth.index[-1], growth[name].iloc[-1], f"{growth[name].iloc[-1]:.2f}", color)])
    return fig


FIGURES = {"fund_growth": (fund_growth, "main"), "momentum_overfitting": (momentum_overfitting, "main"),
           "pairs_variants": (pairs_variants, "main"), "volatility_target": (volatility_target, "main"),
           "fx_styles": (fx_styles, "fx"), "portfolio_rules": (portfolio_rules, "portfolio"),
           "turn_of_month": (turn_of_month, "calendar")}
LOADERS = {"main": load, "fx": load_fx, "portfolio": load_portfolio, "calendar": load_calendar}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the README figures (light and dark variants).")
    parser.add_argument("--out", default=str(data.repository_root() / "docs" / "figures"))
    parser.add_argument("--synthetic", action="store_true", help="use simulated prices (offline)")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    names = args.only or list(FIGURES)
    inputs = {key: LOADERS[key](official=not args.synthetic) for key in {FIGURES[n][1] for n in names}}
    for name in names:
        builder, key = FIGURES[name]
        for path in render(builder, name, Path(args.out), inputs[key]):
            print(path)


if __name__ == "__main__":
    main()

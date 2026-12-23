"""Figures of the case study on the investment committee."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elements import line_keys, zero_line
from .style import (
    DASH,
    DASHED,
    NOTEBOOK,
    SERIES,
    figure_headline,
    line_key,
    number_axis,
    percent_axis,
)


def fund_performance(returns: pd.DataFrame, exposure: pd.Series, table: pd.DataFrame, cap: float):
    """Growth, losses, volatility and exposure of the sleeves and of the fund.

    The last two columns of `returns` are the fund before and after the drawdown control.
    """
    *sleeves, capped, fund = returns
    colors = dict(zip(returns, (SERIES[1], SERIES[2], NOTEBOOK["residual"], SERIES[0])))
    growth = (1 + returns).cumprod()
    loss = 100 * (growth / growth.cummax() - 1)
    volatility = 100 * returns.rolling(126).std() * np.sqrt(252)
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6))
    for name, color in colors.items():
        width = 1.6 if name == fund else 1.0
        axes[0, 0].plot(growth[name], lw=width, color=color)
        axes[1, 0].plot(volatility[name], lw=width, color=color)
        if name not in sleeves:
            axes[0, 1].plot(loss[name], lw=1.2, color=color)
    zero_line(axes[0, 0], 1)
    axes[0, 0].set_title("Growth of 1")
    axes[0, 1].set_title("Loss of the fund from its previous peak")
    axes[1, 0].axhline(100 * cap, color=NOTEBOOK["ink2"], ls=DASHED, lw=1.2)
    axes[1, 0].set(title="Annual volatility over the previous six months", ylim=(0, None))
    days, percent = exposure.index, 100 * exposure
    area = {"color": colors[fund], "alpha": 0.15, "lw": 0, "step": "post"}
    axes[1, 1].fill_between(days, percent, **area)
    axes[1, 1].step(days, percent, color=colors[fund], lw=1.2, where="post")
    axes[1, 1].set(title="Exposure allowed by the drawdown control", ylim=(0, 108))
    number_axis(axes[0, 0])
    for ax in axes.flat:
        ax.margins(x=0)
        if ax is not axes[0, 0]:
            percent_axis(ax)
    sharpe, worst = table["Sharpe"], table["max drawdown"]
    figure_headline(
        fig,
        f"The drawdown control {'raises' if sharpe[fund] > sharpe[capped] else 'lowers'} the "
        f"fund's Sharpe ratio from {sharpe[capped]:.2f} to {sharpe[fund]:.2f}",
        f"{returns.index[0]:%Y}{DASH}{returns.index[-1]:%Y}, after costs; the maximum loss goes "
        f"from {worst[capped]:.0%} to {worst[fund]:.0%}",
        key=[
            *line_keys(colors),
            line_key("volatility cap", NOTEBOOK["ink2"], 1.4, ls=DASHED),
        ],
    )
    return fig

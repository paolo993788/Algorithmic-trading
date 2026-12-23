"""Simulation of an order plan on price bars, with the fills of NinjaTrader 8.

The C++ engine (`cpp/bars.hpp`) fills orders as the platform does in a historical backtest with
`Calculate.OnBarClose` and the Standard fill resolution. Orders decided at the close of bar t work
during bar t + 1:

- market orders fill at the open;
- stop orders fill at the stop price, or at the open when the bar opens beyond it;
- limit orders and profit targets fill at the limit price once the bar trades through it, or at the
  open when the bar opens beyond it;
- inside the bar, prices move O -> H -> L -> C when the open is closer to the high than to the low,
  and O -> L -> H -> C otherwise;
- slippage, in ticks, applies to market and stop fills.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import require_cpp
from .instruments import INSTRUMENTS, Instrument
from .plans import COLUMN_TYPES, PLAN_COLUMNS
from .sessions import PRICES, check_bars, session_ids

EXIT_REASONS = {
    1: "stop",
    2: "target",
    3: "market exit",
    4: "session close",
    5: "reversal",
    6: "end of data",
}


@dataclass
class BarBacktest:
    """Result of a plan: profit and position by bar, and the list of the trades."""

    pnl: pd.Series  # currency per bar, net of commissions
    position: pd.Series  # contracts at the close of each bar
    trades: pd.DataFrame  # one row per closed trade
    n_fills: int
    instrument: Instrument

    @property
    def equity(self) -> pd.Series:
        """Cumulative profit."""
        return self.pnl.cumsum().rename("equity")

    def daily_pnl(self) -> pd.Series:
        """Profit by calendar day."""
        return self.pnl.groupby(self.pnl.index.normalize()).sum()


def _arrays(bars: pd.DataFrame, session) -> tuple:
    """Prices and sessions of checked bars, as the engine takes them."""
    check_bars(bars)
    session = session_ids(bars.index) if session is None else session
    prices = (np.ascontiguousarray(bars[k].to_numpy(dtype=float)) for k in PRICES)
    return *prices, np.ascontiguousarray(session, dtype=np.int64)


def _plan_arrays(plan: pd.DataFrame, bars: pd.DataFrame) -> dict:
    """Columns of a plan, as the engine takes them."""
    if len(plan) != len(bars):
        raise ValueError("the plan must have one row per bar")
    return {
        name: np.ascontiguousarray(plan[name].to_numpy(), dtype=COLUMN_TYPES[name.split("_", 1)[1]])
        for name in PLAN_COLUMNS
    }


def _trade_list(trades: dict, index: pd.Index) -> pd.DataFrame:
    """The trades numbered from 1, with the times of their bars and the names of the exits."""
    frame = pd.DataFrame(trades)
    for k, side in enumerate(("entry", "exit")):
        frame.insert(k, f"{side}_time", pd.DatetimeIndex(index)[frame[f"{side}_bar"]])
    frame["exit_reason"] = frame["exit_reason"].map(EXIT_REASONS)
    frame["bars"] = frame["exit_bar"] - frame["entry_bar"]
    return frame.set_axis(pd.RangeIndex(1, len(frame) + 1, name="trade"))


def run(bars: pd.DataFrame, plan: pd.DataFrame, inst: Instrument, session=None) -> BarBacktest:
    """Simulate a plan; `session` identifies the session of each bar (by default its date)."""
    core = require_cpp()
    arrays = _arrays(bars, session)
    out = core.bar_backtest(*arrays, _plan_arrays(plan, bars), inst.to_dict())
    return BarBacktest(
        pnl=pd.Series(out["pnl"], index=bars.index, name="pnl"),
        position=pd.Series(out["position"], index=bars.index, name="position"),
        trades=_trade_list(out["trades"], bars.index),
        n_fills=int(out["n_fills"]),
        instrument=inst,
    )


def run_many(bars: pd.DataFrame, plans: dict, inst: Instrument, session=None, n_threads=0) -> tuple:
    """Profit per bar of each named plan (bars by plans) and its number of trades, in parallel."""
    core = require_cpp()
    arrays = _arrays(bars, session)
    columns = [_plan_arrays(plan, bars) for plan in plans.values()]
    out = core.bar_backtest_many(*arrays, columns, inst.to_dict(), n_threads)
    pnl = pd.DataFrame(out["pnl"], index=bars.index, columns=list(plans))
    return pnl, pd.Series(out["n_trades"], index=list(plans), name="trades")


def index_returns(bars: pd.DataFrame, plan: pd.DataFrame, cost_bp: float) -> pd.DataFrame:
    """Daily `returns` of a rule on an index, and whether it `held` the index on each day.

    The bars come from `sessions.bars_from_closes`, so the rule trades at the closes. The cost is in
    basis points per unit of turnover.
    """
    result = run(bars, plan, INSTRUMENTS["index"])
    turnover = result.position.diff().abs().fillna(0.0)
    returns = result.pnl / bars["close"].shift(1) - cost_bp * 1e-4 * turnover
    held = result.position.shift(1).fillna(0.0) != 0
    return pd.DataFrame({"returns": returns.fillna(0.0), "held": held})


def trade_statistics(result: BarBacktest, periods_per_year: float = 252.0) -> dict:
    """Statistics of the trades, as in the report of a platform, and Sharpe ratio by day."""
    trades, daily = result.trades, result.daily_pnl()
    pnl = trades["pnl"].to_numpy(dtype=float)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    equity = daily.cumsum()
    sd = daily.std(ddof=1) if len(daily) > 1 else 0.0
    sharpe = daily.mean() / sd * math.sqrt(periods_per_year) if sd > 0 else math.nan

    def mean(values):
        return float(np.mean(values)) if len(values) else math.nan

    return {
        "net profit": float(pnl.sum()),
        "gross profit": float(wins.sum()),
        "gross loss": float(losses.sum()),
        "profit factor": float(wins.sum() / -losses.sum()) if losses.size else math.nan,
        "trades": len(trades),
        "win rate": mean(pnl > 0),
        "average trade": mean(pnl),
        "average win": mean(wins),
        "average loss": mean(losses),
        "largest loss": float(losses.min()) if losses.size else 0.0,
        "commissions": float(trades["commission"].sum()),
        "max drawdown": float((equity.cummax() - equity).max()),
        "average MAE (points)": mean(trades["mae"]),
        "average MFE (points)": mean(trades["mfe"]),
        "annual Sharpe (daily P&L)": float(sharpe),
        "days": len(daily),
    }

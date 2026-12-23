"""Pairs trading on the signals of `kalman.regression`.

The spread is sold when z is above `entry` and bought when it is below -`entry`. The position is
closed when z returns inside `exit`, or when |z| reaches `stop`; after a stop no trade is opened
until z is back inside the entry band. One unit of y is traded against `beta_filt` units of x. Costs
are per unit traded on each leg. The engine is in `cpp/pairs.hpp`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import require_cpp


def backtest(
    y: pd.Series,
    x: pd.Series,
    signal: pd.DataFrame,
    entry=2.0,
    exit=0.5,
    stop=4.0,
    cost_per_unit=0.0,
    lag=1,
    start=0,
) -> pd.DataFrame:
    """Daily profit and units held; the numbers of trades and of stops are in `attrs`.

    `signal` has the columns `z` and `beta_filt`. No trade is opened in the first `start` days.
    """
    series = (y, x, signal["z"], signal["beta_filt"])
    values = (s.to_numpy(dtype=float) for s in series)
    out = require_cpp().pairs_backtest(*values, entry, exit, stop, cost_per_unit, lag, start)
    columns = {name: out[name] for name in ("pnl", "units_y", "units_x")}
    table = pd.DataFrame(columns, index=y.index)
    table.attrs.update(n_trades=out["n_trades"], n_stops=out["n_stops"])
    return table


def grid(
    y: pd.Series,
    x: pd.Series,
    deltas,
    obs_var: float,
    entries,
    exits,
    stop=4.0,
    cost_per_unit=0.0,
    lag=1,
    start=0,
    n_threads=0,
) -> tuple:
    """Daily profit of every combination of delta, entry and exit, and the table of the rules."""
    prices = (y.to_numpy(dtype=float), x.to_numpy(dtype=float))
    deltas, entries, exits = (np.asarray(v, dtype=float) for v in (deltas, entries, exits))
    options = (stop, cost_per_unit, lag, start, n_threads)
    out = require_cpp().pairs_grid(*prices, deltas, obs_var, entries, exits, *options)
    rules = pd.DataFrame(out["config"], columns=["delta", "entry", "exit"])
    rules["n_trades"] = out["n_trades"]
    rules.index = [f"d={d:.3g} in={inner:g} out={outer:g}" for d, inner, outer in out["config"]]
    return pd.DataFrame(out["pnl"], index=y.index, columns=rules.index), rules


def unit_risk(y: pd.Series, x: pd.Series, signal: pd.DataFrame) -> pd.Series:
    """Daily profit of one unit of spread that is always open: the risk of a position."""
    return y.diff() - signal["beta_filt"].shift(1) * x.diff()

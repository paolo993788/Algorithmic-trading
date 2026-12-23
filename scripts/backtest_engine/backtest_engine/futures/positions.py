"""Positions in whole contracts: profit and loss, size for a risk budget and margin."""

from __future__ import annotations

import numpy as np
import pandas as pd


def contract_positions(held: pd.Series, n_contracts) -> pd.DataFrame:
    """Contracts held after each close, by code: `n_contracts` of the contract `held`.

    `n_contracts` is a number, an array aligned with `held` or a series; NaN counts as 0.
    """
    if isinstance(n_contracts, pd.Series):
        n = n_contracts.reindex(held.index).astype(float).fillna(0.0).to_numpy()
    else:
        n = np.broadcast_to(np.nan_to_num(np.asarray(n_contracts, dtype=float)), (len(held),))
    codes = list(pd.unique(held.dropna()))
    values = np.zeros((len(held), len(codes)))
    column = pd.Index(codes).get_indexer(held.where(held.notna(), "\x00"))
    rows = np.flatnonzero(column >= 0)
    values[rows, column[rows]] = n[rows]
    return pd.DataFrame(values, index=held.index, columns=codes)


def profit_and_loss(
    prices: pd.DataFrame,
    positions: pd.DataFrame,
    multiplier: float,
    cost_per_contract: float = 0.0,
) -> pd.DataFrame:
    """Daily profit of positions in contracts, marked to market, in currency.

    pnl_t = multiplier * sum_c n_{t-1,c} (F_{t,c} - F_{t-1,c})
            - cost_per_contract * sum_c |n_{t,c} - n_{t-1,c}|.
    A roll of n contracts trades 2|n| contracts: it closes the old ones and opens the new ones. A
    ValueError is raised if a position cannot be marked to market because a price is missing.
    """
    positions = positions.reindex(index=prices.index).fillna(0.0)
    missing = [c for c in positions.columns if c not in prices.columns]
    if missing:
        raise ValueError(f"no prices for contracts {missing[:5]}")
    prices = prices[positions.columns]
    before, move = positions.shift(1, fill_value=0.0), prices.diff()
    unmarked = ((before != 0.0) & move.isna()).any(axis=1)
    if unmarked.any():
        first = move.index[unmarked][0]
        raise ValueError(
            f"cannot mark positions to market on {unmarked.sum()} dates, first {first:%Y-%m-%d}"
        )
    gross = (before * move.fillna(0.0)).sum(axis=1) * multiplier
    traded = (positions - before).abs().sum(axis=1)
    columns = {
        "pnl": gross - cost_per_contract * traded,
        "gross_pnl": gross,
        "costs": cost_per_contract * traded,
        "contracts_traded": traded,
        "notional": (positions.abs() * prices.fillna(0.0).abs()).sum(axis=1) * multiplier,
    }
    return pd.DataFrame(columns)


def contracts_for_risk(
    capital: float, target_vol: float, annual_vol, price, multiplier: float
) -> np.ndarray:
    """Whole contracts whose annual volatility in dollars is closest to capital x target_vol.

    `annual_vol` is the volatility of the excess returns of the contract, estimated from past data,
    and `price` its current price. Rounding to whole contracts is the main error in the size of the
    positions of small accounts.
    """
    price = np.abs(np.asarray(price, dtype=float))
    exposure = np.asarray(annual_vol, dtype=float) * price * multiplier
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(exposure > 0, capital * target_vol / exposure, 0.0)
    return np.rint(raw)


def margin_utilisation(
    positions: pd.DataFrame, margin_per_contract: float, capital: float
) -> pd.Series:
    """Initial margin of the open contracts as a share of capital; exchanges change the margin."""
    margin = positions.abs().sum(axis=1) * margin_per_contract
    return (margin / capital).rename("margin_utilisation")

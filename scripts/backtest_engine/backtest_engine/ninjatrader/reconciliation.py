"""Comparison of the trades of `bars.engine.run` with the list of the platform."""

from __future__ import annotations

import pandas as pd

COMPARED = ["side", "entry_time", "exit_time", "qty", "entry_price", "exit_price", "pnl"]


def _match(ours: pd.DataFrame, theirs: pd.DataFrame, tolerance: pd.Timedelta) -> dict:
    """Trade of the platform for each of ours: same side and nearest entry time."""
    pairs = {}
    for number, trade in ours.iterrows():
        free = theirs[(theirs["side"] == trade["side"]) & ~theirs.index.isin(pairs.values())]
        gaps = (free["entry_time"] - trade["entry_time"]).abs()
        gaps = gaps[gaps <= tolerance]
        if len(gaps):
            pairs[number] = gaps.idxmin()
    return pairs


def reconcile(ours: pd.DataFrame, theirs: pd.DataFrame, tolerance="1D", price_tol=1e-9) -> dict:
    """Match the trades by side and entry time, and compare quantities, prices and profit.

    The `tolerance` is one bar for intraday data or a day for daily bars. The result has the
    `matched` trades with their differences, those found in one list (`only_ours`, `only_theirs`)
    and a `summary`. Our trades still open at the end of the data are dropped, since the list of the
    platform has only closed trades.
    """
    if "exit_reason" in ours:
        ours = ours[ours["exit_reason"] != "end of data"]
    pairs = _match(ours, theirs, pd.Timedelta(tolerance))
    left = ours.loc[list(pairs), COMPARED].rename_axis("trade").reset_index()
    right = theirs.loc[list(pairs.values())].reindex(columns=COMPARED)
    right = right.rename_axis("trade").reset_index()
    matched = pd.concat([left.add_suffix("_ours"), right.add_suffix("_theirs")], axis=1)
    for name in ("entry_price", "exit_price", "pnl"):
        matched[f"{name}_diff"] = matched[f"{name}_theirs"] - matched[f"{name}_ours"]
    prices = matched[["entry_price_diff", "exit_price_diff"]].abs()
    same_size = matched["qty_ours"] == matched["qty_theirs"]
    matched["prices_agree"] = (prices <= price_tol).all(axis=1) & same_size
    only_ours = ours[~ours.index.isin(pairs)]
    only_theirs = theirs[~theirs.index.isin(pairs.values())]
    summary = {
        "ours": len(ours),
        "theirs": len(theirs),
        "matched": len(matched),
        "matched with equal prices and quantities": int(matched["prices_agree"].sum()),
        "only ours": len(only_ours),
        "only theirs": len(only_theirs),
        "max |entry price difference|": float(prices["entry_price_diff"].max()),
        "max |exit price difference|": float(prices["exit_price_diff"].max()),
        "net profit ours": float(ours["pnl"].sum()),
        "net profit theirs": float(theirs["pnl"].sum()) if "pnl" in theirs else float("nan"),
    }
    return {
        "matched": matched,
        "only_ours": only_ours,
        "only_theirs": only_theirs,
        "summary": summary,
    }

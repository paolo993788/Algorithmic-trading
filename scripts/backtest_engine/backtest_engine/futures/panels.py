"""Tables of futures prices: reading, conversion between the two formats and checks."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .rolls import nearby_contracts


def read_csv(path) -> pd.DataFrame:
    """Contract panel from a file with the columns date, contract and settle, one price a row."""
    frame = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "contract", "settle"}
    if not required <= set(frame.columns):
        raise ValueError(f"CSV needs the columns {sorted(required)}")
    if frame.duplicated(["date", "contract"]).any():
        raise ValueError("duplicate (date, contract) rows")
    return frame.pivot(index="date", columns="contract", values="settle").sort_index()


def from_nearby(nearby: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Contract panel from a nearby panel, whose column k holds the price of the k-th contract."""
    codes = {k: nearby_contracts(nearby.index, calendar, int(k)) for k in nearby.columns}
    long = pd.concat([
        pd.DataFrame({"date": nearby.index, "contract": codes[k].array, "price": nearby[k].array})
        for k in nearby.columns
    ]).dropna()
    panel = long.pivot(index="date", columns="contract", values="price").reindex(nearby.index)
    panel.index.name = nearby.index.name
    return panel[[c for c in calendar.index if c in panel.columns]]


def validate(prices: pd.DataFrame, calendar: pd.DataFrame, max_abs_log_move: float = 0.5) -> dict:
    """Problems of a contract panel by kind; the lists are empty when it is clean.

    Non-positive prices are possible (WTI on 20 April 2020), but they break the ratio adjustment and
    the log returns. Daily log moves larger than `max_abs_log_move` are errors in the data or
    genuine extremes to inspect.
    """
    late, non_positive, large = [], [], []
    known = [code for code in prices.columns if code in calendar.index]
    for code in known:
        series = prices[code].dropna()
        moves = np.log(series[series > 0.0]).diff().abs()
        expired = series.index > calendar.loc[code, "last_trade"]
        late += [(code, day) for day in series.index[expired]]
        non_positive += [(code, day) for day in series.index[series <= 0.0]]
        large += [(code, day) for day in moves.index[moves > max_abs_log_move]]
    ordered = prices.index.is_monotonic_increasing and prices.index.is_unique
    return {
        "unsorted_or_duplicate_dates": [] if ordered else ["index"],
        "unknown_contracts": [code for code in prices.columns if code not in known],
        "prices_after_last_trade": late,
        "non_positive_prices": non_positive,
        "large_moves": large,
    }


def roll_alignment(nearby: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Does a nearby panel change contracts on the dates of the expiry calendar?

    On the first trading day t after a last trade date, the contract in position k was in position k
    + 1 at t - 1. If the calendar is right, ln F_k(t) - ln F_{k+1}(t-1) is an ordinary daily move,
    whereas ln F_k(t) - ln F_k(t-1) contains the spread between neighbouring contracts. For each
    change the report gives the mean absolute value of both over the positions, and whether the
    calendar is the better explanation. A single day is a weak signal when the spreads are small
    compared with the daily moves (a flat curve is uninformative rather than wrong), so the changes
    are also pooled: attrs["advantage"] is the mean gain of the calendar and attrs["t_stat"] its
    t-statistic, clearly positive for a correct calendar and negative for one shifted by a day.
    """
    codes = nearby_contracts(nearby.index, calendar, 1)
    before = codes.shift(1)
    changes = (codes != before) & before.notna()
    logs = np.log(nearby.where(nearby > 0.0))
    ahead = logs.shift(-1, axis=1).iloc[:, :-1]  # the next position, for all but the last one
    columns = {
        "expired": before,
        "mean_abs_switch": (logs.iloc[:, :-1] - ahead.shift(1)).abs().mean(axis=1),
        "mean_abs_stay": (logs.iloc[:, :-1] - logs.iloc[:, :-1].shift(1)).abs().mean(axis=1),
    }
    report = pd.DataFrame(columns)[changes].rename_axis("date")
    gain = (report["mean_abs_stay"] - report["mean_abs_switch"]).dropna()
    report["calendar_consistent"] = report["mean_abs_switch"] < report["mean_abs_stay"]
    report.attrs["advantage"] = gain.mean()
    report.attrs["t_stat"] = gain.mean() / gain.std() * math.sqrt(len(gain))
    return report

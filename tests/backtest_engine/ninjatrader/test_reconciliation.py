"""Comparison of our trades with those of the platform."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.ninjatrader.reconciliation import reconcile


@pytest.fixture
def ours():
    """Three closed trades and one still open at the end of the data."""
    days = pd.bdate_range("2024-01-01", periods=9)
    return pd.DataFrame(
        {
            "side": [1, -1, 1, 1],
            "entry_time": days[[0, 2, 4, 7]],
            "exit_time": days[[1, 3, 6, 8]],
            "qty": [1, 2, 1, 1],
            "entry_price": [100.0, 101.0, 102.0, 103.0],
            "exit_price": [101.0, 100.0, 104.0, 103.0],
            "pnl": [1.0, 2.0, 2.0, 0.0],
            "exit_reason": ["stop", "reversal", "stop", "end of data"],
        },
        index=pd.Index([1, 2, 3, 4], name="trade"),
    )


def test_equal_lists_agree(ours):
    report = reconcile(ours, ours.iloc[:3].drop(columns="exit_reason"))
    summary = report["summary"]
    assert summary["ours"] == summary["theirs"] == summary["matched"] == 3
    assert summary["matched with equal prices and quantities"] == 3
    assert summary["only ours"] == summary["only theirs"] == 0
    assert summary["net profit ours"] == summary["net profit theirs"] == 5.0
    assert report["matched"]["trade_ours"].tolist() == [1, 2, 3]


def test_differences_in_prices_quantities_and_trades(ours):
    theirs = ours.iloc[:3].drop(columns="exit_reason").set_axis([10, 20, 30])
    theirs.loc[10, "exit_price"], theirs.loc[10, "pnl"] = 101.25, 1.25
    theirs.loc[20, "qty"] = 3
    theirs.loc[30, "side"] = -1  # a trade on the other side is another trade
    report = reconcile(ours, theirs)
    matched, summary = report["matched"], report["summary"]
    assert matched["trade_theirs"].tolist() == [10, 20]
    assert matched["prices_agree"].tolist() == [False, False]
    assert matched["pnl_diff"].tolist() == [0.25, 0.0]
    assert summary["max |exit price difference|"] == 0.25
    assert summary["max |entry price difference|"] == 0.0
    assert report["only_ours"].index.tolist() == [3] and report["only_theirs"].index.tolist() == [
        30
    ]
    assert summary["only ours"] == summary["only theirs"] == 1


def test_nearest_entry_within_the_tolerance(ours):
    theirs = ours.iloc[[0, 0, 0]].drop(columns=["exit_reason", "pnl"]).set_axis([1, 2, 3])
    theirs["entry_time"] += pd.to_timedelta([3, 1, 30], unit="h")
    report = reconcile(ours.iloc[:1], theirs, tolerance="5h")
    assert report["matched"]["trade_theirs"].tolist() == [2]
    assert np.isnan(report["summary"]["net profit theirs"])
    assert reconcile(ours.iloc[:1], theirs, tolerance="30min")["summary"]["matched"] == 0


def test_a_trade_is_matched_only_once(ours):
    twice = ours.iloc[[0, 0]].set_axis([1, 2])
    report = reconcile(twice, ours.iloc[:1])
    assert report["summary"]["matched"] == 1 and report["only_ours"].index.tolist() == [2]

"""Criteria of a decision, agreed before looking at the results."""

from __future__ import annotations

import operator

import pandas as pd

OPERATORS = {">=": operator.ge, ">": operator.gt, "<=": operator.le}


def check(criteria: dict, values: dict) -> pd.DataFrame:
    """Threshold, value and outcome of each criterion, given as an operator and a threshold."""
    rows = {}
    for name, (symbol, threshold) in criteria.items():
        met = bool(OPERATORS[symbol](values[name], threshold))
        rows[name] = {"threshold": f"{symbol} {threshold:g}", "value": values[name], "pass": met}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("criterion")

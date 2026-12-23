"""Criteria of a decision."""

import pytest

from backtest_engine.evaluation import criteria


def test_each_operator_and_its_limit():
    limits = {"at least": (">=", 0.5), "more": (">", 0.0), "at most": ("<=", 0.2)}
    at_limit = criteria.check(limits, {"at least": 0.5, "more": 0.0, "at most": 0.2})
    assert at_limit["pass"].tolist() == [True, False, True]
    assert at_limit["threshold"].tolist() == [">= 0.5", "> 0", "<= 0.2"]
    worse = criteria.check(limits, {"at least": 0.49, "more": 0.1, "at most": 0.21})
    assert worse["pass"].tolist() == [False, True, False] and worse.loc["at most", "value"] == 0.21
    with pytest.raises(KeyError):
        criteria.check(limits, {"at least": 1.0})

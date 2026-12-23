"""What every notebook does at the start, after a chart and after a table."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from backtest_engine import data, notebook


@pytest.fixture
def root(tmp_path, monkeypatch):
    """Results in an empty folder and display options restored at the end."""
    monkeypatch.setattr(data, "repository_root", lambda: tmp_path)
    with pd.option_context("display.float_format", None):
        yield tmp_path


def test_synthetic_run_warns_and_marks_its_charts(root, monkeypatch, capsys):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_MODE", "synthetic")
    run = notebook.start("example", decimals=1)
    assert run.data is data.synthetic and not run.official
    assert "WARNING: synthetic data" in capsys.readouterr().out
    fig, ax = plt.subplots()
    ax.plot([1, 2])
    run.show(fig, "chart")
    run.save(pd.DataFrame({"a": [1.25]}), "table")
    assert sorted(p.name for p in (root / "outputs/example").iterdir()) == [
        "chart.png",
        "table.csv",
    ]
    assert notebook.PLACEHOLDER in [text.get_text() for text in fig.texts]
    assert "1.2" in repr(pd.DataFrame({"a": [1.21]})) and "1.21" not in repr(
        pd.DataFrame({"a": [1.21]})
    )


def test_official_data_are_the_default_and_other_modes_are_refused(root, monkeypatch, capsys):
    monkeypatch.delenv("BACKTEST_ENGINE_DATA_MODE", raising=False)
    assert notebook.start("example").official and "WARNING" not in capsys.readouterr().out
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_MODE", "offline")
    with pytest.raises(ValueError, match="'official' or 'synthetic'"):
        notebook.start("example")


def test_timed_returns_the_result_and_the_average_duration(monkeypatch):
    calls = []

    def add(x, y=0):
        calls.append(x)
        return x + y

    monkeypatch.setattr(notebook.time, "perf_counter", iter([10.0, 18.0]).__next__)
    assert notebook.timed(add, 2, y=3, repeat=4) == (5, 2.0) and calls == [2, 2, 2, 2]

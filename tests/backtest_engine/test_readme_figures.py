"""The README figures draw in both themes on simulated prices, without text beyond the canvas."""

import warnings

import pytest

pytest.importorskip("matplotlib").use("Agg")

from backtest_engine import readme_figures  # noqa: E402
from backtest_engine.figstyle import render  # noqa: E402


def test_all_readme_figures_render_in_both_themes(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "800")
    inputs = {key: loader(official=False) for key, loader in readme_figures.LOADERS.items()}
    assert {key for _, key in readme_figures.FIGURES.values()} == set(inputs)   # every loader is used and tested
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)                           # text overflowing the canvas fails
        for name, (builder, key) in readme_figures.FIGURES.items():
            paths = render(builder, name, tmp_path, inputs[key])
            assert [p.name for p in paths] == [f"{name}-light.png", f"{name}-dark.png"]
            assert all(p.stat().st_size > 10_000 for p in paths)

"""README figures: inside the canvas in both modes, and all shown with a description."""

import re
import warnings

import pytest

from backtest_engine import data
from backtest_engine.charts import readme
from backtest_engine.charts.style import THEMES, render


@pytest.fixture(scope="module")
def inputs():
    return readme.Inputs(official=False)


@pytest.mark.parametrize("name", list(readme.FIGURES))
def test_figures_fit_the_canvas_in_both_modes(name, inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "800")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        paths = render(readme.FIGURES[name], name, tmp_path, inputs)
    assert [p.name for p in paths] == [f"{name}-{mode}.png" for mode in THEMES]


def test_the_readme_shows_every_figure_with_a_description():
    root = data.repository_root()
    text = (root / "README.md").read_text(encoding="utf-8")
    picture = (
        r'srcset="docs/figures/(\w+)-dark\.png">\s*'
        r'<img alt="[^"]{80,}" src="docs/figures/(\w+)-light\.png"'
    )
    shown = [dark for dark, light in re.findall(picture, text) if dark == light]
    assert sorted(shown) == sorted(readme.FIGURES)
    files = (root / "docs" / "figures").glob("*.png")
    assert {f.stem.rsplit("-", 1)[0] for f in files} == set(readme.FIGURES)

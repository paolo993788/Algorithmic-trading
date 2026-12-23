"""Elements shared by the charts of the notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from backtest_engine.charts import elements
from backtest_engine.charts.style import NEGATIVE, SERIES


@pytest.mark.parametrize(
    "limits, labels",
    [
        ((0.05, 20), ["0.1", "1", "10"]),
        ((0.8, 6), ["1", "2", "5"]),
        ((0.9, 2.2), ["1", "1.5", "2"]),
        ((1.05, 1.9), ["1.2", "1.4", "1.6", "1.8"]),
    ],
)
def test_logarithmic_axis_has_round_labels(limits, labels):
    _, ax = plt.subplots()
    ax.plot([0, 1], limits)
    ax.set_ylim(limits)
    elements.log_axis(ax)
    assert [label.get_text() for label in ax.get_yticklabels()] == labels


def test_the_out_of_sample_period_reaches_the_last_day():
    days = pd.bdate_range("2020-01-01", periods=10)
    _, ax = plt.subplots()
    ax.plot(days, range(10))
    elements.out_of_sample(ax, days[6], days[-1], "out of sample")
    band = ax.patches[0].get_window_extent().x1
    assert band == pytest.approx(ax.transData.transform((ax.convert_xunits(days[-1]), 0))[0])
    assert ax.texts[0].get_text() == "out of sample"
    elements.out_of_sample(ax, days[6], days[-1])
    assert len(ax.texts) == 1


def test_splits_in_the_worse_half_are_red():
    _, ax = plt.subplots()
    elements.splits_histogram(ax, np.linspace(-1.0, 1.0, 81))
    middle = [bar.get_x() + bar.get_width() / 2 for bar in ax.patches]
    colors = [to_hex(bar.get_facecolor()) for bar in ax.patches]
    assert colors == [NEGATIVE if x <= 0 else SERIES[0] for x in middle]


def test_scatter_of_the_rules_by_group():
    names = ["Sharpe in sample", "Sharpe out of sample"]
    rules = pd.DataFrame([[0.1, 0.2], [0.5, -0.1], [0.3, 0.3]], index=list("abc"), columns=names)
    rules["days"] = [10, 20, 30]
    _, ax = plt.subplots()
    key = elements.sharpe_scatter(ax, rules, "b", {"short": (10, 20), "long": (30, 30)}, "days")
    assert [entry.get_label() for entry in key] == ["short", "long", "best in sample"]
    points = [dots.get_offsets().tolist() for dots in ax.collections]
    assert points == [[[0.1, 0.2], [0.5, -0.1]], [[0.3, 0.3]], [[0.5, -0.1]]]
    colors = [to_hex(dots.get_facecolor()[0]) for dots in ax.collections]
    assert colors[2] == SERIES[1] and SERIES[1] not in colors[:2]


def test_colours_of_a_table_are_symmetric_around_zero():
    fig, ax = plt.subplots()
    image = elements.colour_table(ax, pd.DataFrame([[-0.5, 0.0, 0.5]]), 0.5)
    low, zero, high = image.cmap(image.norm([-0.5, 0.0, 0.5]))
    assert [to_hex(c) for c in (low, high)] == [SERIES[1], SERIES[0]]
    assert max(zero[:3]) - min(zero[:3]) < 0.05  # grey
    elements.colour_bar(fig, image, ax, [-0.5, 0, 0.5])
    fig.canvas.draw()
    labels = [label.get_text() for label in fig.axes[1].get_yticklabels()]
    assert labels == ["\u22120.5", "0", "+0.5"]

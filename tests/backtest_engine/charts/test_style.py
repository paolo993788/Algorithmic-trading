"""Style of the charts: colours of the palette, layout, headings, labels, keys and export."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from PIL import Image

from backtest_engine.charts import style as fs

# Machado, Oliveira and Fernandes (2009) simulation of protanopia and deuteranopia at severity 1
# (linear RGB), the model used by the data-visualisation palette validator that calibrated the
# thresholds below.
CVD = {
    "protan": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deutan": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
}

# Ottosson (2020): linear RGB to cone responses, and their cube roots to OKLab.
TO_LMS = [
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
]
TO_LAB = [
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
]


# --------------------------------------------------------------------------- colours


def _box(fig, artist):
    return artist.get_window_extent(fig.canvas.get_renderer())


def _linear(color):
    rgb = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _oklab(rgb):
    lms = np.cbrt(np.maximum(np.dot(TO_LMS, rgb), 0.0))
    return np.dot(TO_LAB, lms)


def _contrast(a, b):
    low, high = sorted(fs.luminance(c) for c in (a, b))
    return (high + 0.05) / (low + 0.05)


def _delta_e(a, b, deficiency=None):
    """OKLab distance (x 100), optionally as seen with a colour-vision deficiency."""
    matrix = np.eye(3) if deficiency is None else np.array(CVD[deficiency])
    first, second = (_oklab(np.clip(matrix @ _linear(color), 0, 1)) for color in (a, b))
    return 100 * np.linalg.norm(first - second)


@pytest.mark.parametrize("mode, band", [("light", (0.43, 0.78)), ("dark", (0.48, 0.70))])
def test_categorical_palette_passes_the_colour_checks(mode, band):
    t = fs.THEMES[mode]
    for color in t["series"]:
        lightness, a, b = _oklab(_linear(color))
        assert band[0] <= lightness <= band[1]
        assert np.hypot(a, b) >= 0.10  # reads as a hue, not as a grey
        assert _contrast(color, t["surface"]) >= 3.0
    for left, right in zip(t["series"], t["series"][1:]):  # neighbours in the fixed order
        assert _delta_e(left, right) >= 15.0
        assert min(_delta_e(left, right, d) for d in CVD) >= 8.0
    assert _contrast(t["residual"], t["surface"]) >= 3.0
    assert min(_contrast(t[ink], t["surface"]) for ink in ("ink", "ink2", "muted")) >= 4.5


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_ordinal_ramp_has_one_hue_and_even_steps(mode):
    t = fs.THEMES[mode]
    lab = np.array([_oklab(_linear(c)) for c in t["ordinal"]])
    steps = np.diff(lab[:, 0])
    assert (steps < -0.06).all() or (steps > 0.06).all()
    hues = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
    assert np.ptp(hues) <= 5.0
    assert min(_contrast(c, t["surface"]) for c in t["ordinal"]) >= 2.0
    first, *_, last = (to_hex(color) for color in fs.ordinal_colors(7, mode))
    assert (first, last) == (t["ordinal"][0], t["ordinal"][-1])


def test_luminance_of_known_colours():
    assert fs.luminance("#ffffff") == pytest.approx(1.0) and fs.luminance("#000000") == 0.0
    assert fs.luminance("#808080") == pytest.approx(0.2159, abs=1e-4)


def test_numbers_use_the_typographic_minus():
    values = [fs.signed(3.26), fs.signed(-1.14), fs.signed(-0.04), fs.signed(1234.5, 0)]
    assert values == ["+3.3", "\u22121.1", "0", "+1,234"]
    assert [fs.number(-1500), fs.number(-0.2), fs.number(2.54, 1)] == ["\u22121,500", "0", "2.5"]


@pytest.mark.parametrize(
    "ticks, unit, labels",
    [
        ((-10, 0, 10), "%", ["\u221210%", "0%", "10%"]),
        ((3.25, 3.5, 3.75), "%", ["3.25%", "3.50%", "3.75%"]),
        ((0, 1000, 2000), "", ["0", "1,000", "2,000"]),
        ((0.5, 1.0), "", ["0.5", "1.0"]),
    ],
)
def test_tick_labels_show_the_decimals_that_the_ticks_need(ticks, unit, labels):
    fig, ax = plt.subplots()
    ax.set_yticks(ticks)
    fs.number_axis(ax, unit=unit)
    fig.canvas.draw()
    assert [label.get_text() for label in ax.get_yticklabels()] == labels


# --------------------------------------------------------------------------- marks, notes and keys


def test_rows_are_read_from_the_top():
    fig, ax = plt.subplots()
    assert list(fs.row_axis(ax, ["first", "second", "third"])) == [2, 1, 0]
    ax.set_ylim(-0.5, 2.5)
    fig.canvas.draw()
    height = {label.get_text(): _box(fig, label).y0 for label in ax.get_yticklabels()}
    assert height["first"] > height["second"] > height["third"]


@pytest.mark.parametrize("dx, dy", [(8, 0), (-8, 0), (0, 8), (0, -8)])
def test_notes_stay_on_their_side_of_the_point(dx, dy):
    fig, ax = plt.subplots()
    box = _box(fig, fs.note(ax, "12.5%", (0.5, 0.5), dx, dy))
    x, y = ax.transData.transform((0.5, 0.5))
    beside = {(8, 0): box.x0 > x, (-8, 0): box.x1 < x, (0, 8): box.y0 > y, (0, -8): box.y1 < y}
    assert beside[dx, dy]
    centre = (box.y0 + box.y1) / 2 - y if dx else (box.x0 + box.x1) / 2 - x
    assert abs(centre) < 2.0


def test_keys_show_the_marks_that_they_describe():
    line, fill = fs.line_key("Line", "#0a5f96", 1.5), fs.fill_key("Bar", "#b25722")
    assert (line.get_label(), line.get_color(), line.get_linewidth()) == ("Line", "#0a5f96", 1.5)
    assert fill.get_label() == "Bar" and to_hex(fill.get_facecolor()) == "#b25722"
    full, hollow = fs.dot_key("Last", "#0a5f96"), fs.dot_key("First", "#0a5f96", hollow=True)
    assert full.get_markerfacecolor() == hollow.get_markeredgecolor() == "#0a5f96"
    assert hollow.get_markerfacecolor() == fs.NOTEBOOK["surface"]


# --------------------------------------------------------------------------- README layout


@pytest.mark.parametrize("ncols", [1, 2])
def test_compose_reads_title_subtitle_key_plot_source_from_one_left_edge(ncols):
    t = fs.THEMES["light"]
    fig, axes = fs.canvas(5.0, ncols)
    panels = np.atleast_1d(axes)
    for ax in panels:
        ax.plot([2000, 2010, 2020], [100, 120, 135])
        fs.percent_axis(ax)
        fs.panel_title(ax, t, "Panel", "What it shows")
    parts = fs.compose(
        fig,
        axes,
        t,
        "A takeaway title",
        "What is plotted, in which units",
        "Source: synthetic test data",
        key=[Line2D([], [], color="k", label="Series")],
        gutter=1.0,
    )
    fig.canvas.draw()
    title, subtitle, key, source = (_box(fig, part) for part in parts.values())
    assert title.y0 > subtitle.y1 > subtitle.y0 > key.y1
    for ax in panels:
        plot, headings = _box(fig, ax), [_box(fig, a) for a in ax.texts]
        ticks = [_box(fig, lab) for lab in ax.get_xticklabels() if lab.get_text()]
        assert key.y0 > max(b.y1 for b in headings) and min(b.y0 for b in headings) > plot.y1
        assert plot.y0 > max(b.y1 for b in ticks) and min(b.y0 for b in ticks) > source.y1
        assert not headings[0].overlaps(headings[1])
    left = min(_box(fig, lab).x0 for lab in panels[0].get_yticklabels() if lab.get_text())
    for box in (title, subtitle, key, source):
        assert abs(box.x0 - left) <= 3.0  # one left edge, within 3 pixels
    assert fig.bbox.x1 - _box(fig, panels[-1]).x1 >= 1.0 * fig.dpi  # room for the labels


def test_axis_titles_read_horizontally_and_stay_inside_the_layout():
    t = fs.THEMES["dark"]
    fig, ax = fs.canvas(4.5)
    ax.plot([1, 2, 3], [0.1, 0.2, 0.3])
    fs.axis_titles(ax, t, "Risk", "Cost")
    parts = fs.compose(fig, ax, t, "Title", "Subtitle", "Source")
    fig.canvas.draw()
    x_title, y_title = _box(fig, ax.xaxis.label), _box(fig, ax.texts[0])
    assert _box(fig, parts["source"]).y1 < x_title.y0 < x_title.y1 < _box(fig, ax).y0
    assert _box(fig, ax).y1 < y_title.y0 < y_title.y1 < _box(fig, parts["subtitle"]).y0
    assert abs(y_title.x0 - _box(fig, parts["title"]).x0) <= 3.0


def test_direct_labels_do_not_overlap_and_move_as_little_as_possible():
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_ylim(0, 100)
    wanted = [50.0, 51.0, 10.0, 49.0]
    offsets = np.array(fs.label_offsets(ax, wanted, min_gap=14.0))
    points = np.array([ax.transData.transform((0, v))[1] for v in wanted]) * 72 / fig.dpi + offsets
    assert np.diff(np.sort(points)).min() >= 14.0 - 1e-9
    assert offsets[2] == 0.0  # far from the others: not moved
    assert offsets[[0, 1, 3]].sum() == pytest.approx(0.0, abs=1e-9)  # the cluster stays centred
    assert list(np.argsort(points)) == list(np.argsort(wanted))
    labels = [(0.5, v, f"{v:.0f}", "C0") for v in wanted]
    fs.direct_labels(ax, fs.THEMES["light"], labels, min_gap=14.0)
    fig.canvas.draw()
    boxes = [_box(fig, a) for a in ax.texts if a.get_text()]
    assert len(boxes) == 4
    assert not any(a.overlaps(b) for k, a in enumerate(boxes) for b in boxes[:k])


def _figure(t, title="Observed and fitted values"):
    fig, ax = fs.canvas(4.0)
    ax.plot([0, 1, 2], [1, 2, 1])
    fs.compose(fig, ax, t, title, "Illustrative series", "Source: synthetic test data")
    return fig


def test_render_saves_both_modes_at_the_requested_width(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "1200")
    monkeypatch.setenv("RESEARCH_CHART_SVG", "1")
    paths = fs.render(_figure, "publication", tmp_path)
    assert [p.name for p in paths] == ["publication-light.png", "publication-dark.png"]
    for path in paths:
        with Image.open(path) as image:
            assert image.width == 1200
        assert path.with_suffix(".svg").exists()
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "100")
    with pytest.raises(ValueError):
        fs.render(_figure, "publication", tmp_path)


def test_long_titles_shrink_and_impossible_ones_are_reported(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "800")
    fig = _figure(fs.THEMES["light"], "A title that is a little too long for the canvas " * 2)
    fs._fit_figure_text(fig)
    assert all(_box(fig, a).x1 <= fig.bbox.x1 for a in fig.texts)
    with pytest.warns(RuntimeWarning, match="exceeds canvas"):
        fs.render(lambda t: _figure(t, "Too long " * 60), "overflow", tmp_path)


# --------------------------------------------------------------------------- notebooks


def test_figure_headline_reads_title_subtitle_key_plots_from_one_left_edge():
    fs.notebook_style()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    lines = [
        ax.plot([0, 1], [0, 1], label=name)[0]
        for ax, name in zip(axes, ("First series", "Second series"))
    ]
    axes[0].set_title("Panel")
    fs.figure_headline(fig, "Title", "Subtitle", key=lines)
    fig.canvas.draw()
    title, subtitle = (_box(fig, t) for t in fig.texts)
    key, panel = _box(fig, fig.legends[0]), _box(fig, axes[0]._left_title)
    assert title.y0 > subtitle.y1 and subtitle.y0 > key.y1
    assert key.y0 > panel.y1 and panel.y0 > _box(fig, axes[0]).y1
    assert np.ptp([box.x0 for box in (title, subtitle, key)]) <= 2.0


def test_long_headlines_wrap_and_long_keys_take_more_rows():
    fs.notebook_style()
    fig, ax = plt.subplots(figsize=(5, 4))
    lines = [ax.plot([0, 1], [0, k], label=f"A long series name, number {k}")[0] for k in range(5)]
    fs.headline(
        ax,
        "A takeaway title that does not fit on one line of a narrow figure",
        "A short subtitle",
        key=lines,
    )
    fig.canvas.draw()
    title, subtitle, key = (_box(fig, artist) for artist in (*fig.texts, fig.legends[0]))
    assert fig.texts[0].get_text().count("\n") == 1
    assert max(box.x1 for box in (title, subtitle, key)) <= fig.bbox.x1
    assert title.y0 > subtitle.y1 and subtitle.y0 > key.y1 and key.y0 > _box(fig, ax).y1
    rows = {round(_box(fig, text).y0) for text in fig.legends[0].get_texts()}
    assert len(rows) > 1


def test_panel_key_sits_between_the_panel_title_and_the_plot():
    fs.notebook_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    lines = [axes[1].plot([0, 1], [0, k], label=f"{k}")[0] for k in range(3)]
    axes[1].set_title("By parameter value")
    fs.panel_key(axes[1], lines)
    fs.figure_headline(fig, "Title")
    fig.canvas.draw()
    key, title = _box(fig, axes[1].get_legend()), _box(fig, axes[1]._left_title)
    assert _box(fig, axes[1]).y1 <= key.y0 and key.y1 <= title.y0
    assert title.y1 <= _box(fig, fig.texts[0]).y0


def test_panel_titles_of_a_row_stay_level():
    fs.notebook_style()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax in axes.flat:
        for k in range(4):
            ax.plot([0, 1], [0, k], label=f"{k}")
        ax.set_title("Panel")
    fs.panel_key(axes[0, 1], axes[0, 1].get_lines(), cols=2)
    axes[0, 0].set_title("Set after the key of its neighbour")
    fs.figure_headline(fig, "Title")
    fig.canvas.draw()
    top, bottom = ([_box(fig, ax._left_title).y0 - _box(fig, ax).y1 for ax in row] for row in axes)
    assert top[0] == pytest.approx(top[1], abs=0.5)
    assert bottom[0] == pytest.approx(bottom[1], abs=0.5)
    assert top[0] > bottom[0] + 20


def test_headline_of_one_panel_sits_above_that_panel():
    fs.notebook_style()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
    (first,) = right.plot([0, 1], [0, 1], label="First series")
    fs.headline(right, "Title", "Subtitle", key=[first])
    fig.canvas.draw()
    plot, key = _box(fig, right), _box(fig, right.get_legend())
    subtitle, title = (
        _box(fig, next(a for a in right.texts if a.get_text() == "Subtitle")),
        _box(fig, right._left_title),
    )
    assert plot.y1 <= key.y0 and key.y1 <= subtitle.y0 and subtitle.y1 <= title.y0
    assert title.x0 > _box(fig, left).x1


def test_end_labels_are_spread_and_linked_to_their_lines():
    fs.notebook_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    a, b = pd.Series([1.0, 2.0], index=[2000, 2001]), pd.Series([1.0, 2.01], index=[2000, 2001])
    ax.plot(a.index, a.values)
    ax.plot(b.index, b.values)
    ax.set_xlim(1999.5, 2001.5)
    fs.label_ends(ax, {"a": a, "b": b}, {"a": "C0", "b": "C1"})
    fig.canvas.draw()
    boxes = [_box(fig, text) for text in ax.texts if text.get_text()]
    assert len(boxes) == 2 and not boxes[0].overlaps(boxes[1])
    assert sum(1 for text in ax.texts if not text.get_text() and text.arrow_patch is not None) == 2

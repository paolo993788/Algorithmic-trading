"""Style of every chart: palette, type and layout, documented in docs/figure-style.md.

1. Numbers and colours: `number`, `signed`, `percent_axis`, `blend`.
2. Marks, notes and keys: `row_axis`, `note`, `line_key`, `fill_key`, `dot_key`.
3. README figures: laid out by `compose` and saved in a light and a dark variant by `render`.
4. Figures of the notebooks: `notebook_style` once, then `headline`, `label_ends` and `source`.

The module is the same in all the repositories of the author.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import Formatter

# The same five hues in the same order in both modes, stepped so that every slot passes the
# categorical checks of the data-visualisation palette validator (OKLCH lightness band, chroma of at
# least 0.10, adjacent colour-vision separation, contrast of at least 3:1 with the surface); the
# tests repeat the checks. The dark surface is GitHub's dark canvas, so the README charts sit on the
# page without a visible box. `residual` is a neutral for residual items and context, `ordinal` one
# hue in five steps for ordered categories such as dates, `band` the opacities of the outer and
# inner uncertainty bands.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#162738",
        "ink2": "#445566",
        "muted": "#566574",
        "grid": "#e3e8ec",
        "axis": "#778594",
        "neutral": "#eef2f5",
        "residual": "#8c96a0",
        "series": ["#0a5f96", "#b25722", "#00826f", "#a2790d", "#7f4b8c"],
        "ordinal": ["#7eb7ea", "#5198d4", "#2c7ab6", "#075c94", "#044069"],
        "negative": "#ad3838",
        "band": (0.12, 0.23),
    },
    "dark": {
        "surface": "#0d1117",
        "ink": "#e6edf3",
        "ink2": "#b8c2cc",
        "muted": "#8b949e",
        "grid": "#262c36",
        "axis": "#6e7681",
        "neutral": "#161b22",
        "residual": "#7d8590",
        "series": ["#4496d6", "#d97742", "#17ac9d", "#bc912b", "#af76bd"],
        "ordinal": ["#175686", "#2574b0", "#4292d3", "#6db1ec", "#a3d0f9"],
        "negative": "#f0766f",
        "band": (0.22, 0.40),
    },
}

NOTEBOOK = THEMES["light"]
SERIES = NOTEBOOK["series"]  # categorical order; use distinct markers or line styles where needed
NEGATIVE = NOTEBOOK["negative"]  # losses, breaches and thresholds
MUTED = NOTEBOOK["muted"]  # context series drawn behind the ones that matter
ORDINAL = NOTEBOOK["ordinal"]  # one hue, light to dark, for ordered categories

WIDTH = 10.0  # width of the README figures, inches
MARGIN = 0.32  # their outer margin, inches
MINUS = "\u2212"  # typographic minus sign
DASH = "\u2013"  # en dash, for ranges
DOTTED = (0, (1, 2.5))  # reference levels
DASHED = (0, (4, 2))  # model values, projections


def rc(t: dict) -> dict:
    """Matplotlib parameters of a theme: neutral inks, hairline horizontal grid, only one spine."""
    return {
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10.5,  # bundled with Matplotlib
        "text.color": t["ink"],
        "axes.labelcolor": t["ink2"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelcolor": t["ink2"],
        "ytick.labelcolor": t["ink2"],
        "axes.edgecolor": t["axis"],
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": t["grid"],
        "grid.linewidth": 0.65,
        "grid.linestyle": "-",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.axisbelow": True,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": t["ink2"],
        "axes.prop_cycle": plt.cycler(color=t["series"]),
    }


# --------------------------------------------------------------------------- numbers and colours


def signed(value: float, decimals: int = 1) -> str:
    """Number with an explicit sign and a typographic minus: +3.3, \u22121.1, 0."""
    return "0" if round(value, decimals) == 0 else f"{value:+,.{decimals}f}".replace("-", MINUS)


def number(value: float, decimals: int = 0) -> str:
    """Number with thousands separators and a typographic minus."""
    return f"{0.0 if round(value, decimals) == 0 else value:,.{decimals}f}".replace("-", MINUS)


class _Number(Formatter):
    """Tick labels with a typographic minus and just the decimals that the ticks need."""

    def __init__(self, unit: str = "", sign: bool = False):
        self.unit, self.form = unit, signed if sign else number

    def format_ticks(self, values):
        decimals = next(
            (d for d in range(6) if np.allclose(values, np.round(values, d), rtol=0, atol=1e-9)), 6
        )
        return [self.form(v, decimals) + self.unit for v in values]

    def __call__(self, value, pos=None):
        return self.format_ticks([value])[0]


def number_axis(ax, axis: str = "y", unit: str = "", sign: bool = False) -> None:
    """Number the ticks with a typographic minus, a unit such as "%" and, on request, a plus."""
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(_Number(unit, sign))


def percent_axis(ax, axis: str = "y") -> None:
    """Number the ticks as percentages."""
    number_axis(ax, axis, "%")


def blend(color, surface, alpha: float) -> tuple:
    """Opaque equivalent of `color` drawn with opacity `alpha` over `surface`."""
    c, s = np.array(to_rgb(color)), np.array(to_rgb(surface))
    return tuple(alpha * c + (1 - alpha) * s)


def ordinal_colors(n: int, mode: str = "light") -> list:
    """n colours along the validated blue ramp, for ordered categories."""
    cmap = LinearSegmentedColormap.from_list("ordinal", THEMES[mode]["ordinal"])
    return [cmap(v) for v in np.linspace(0.0, 1.0, n)]


def luminance(color) -> float:
    """Relative luminance of a colour, from 0 (black) to 1 (white)."""
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
    return float(np.dot([0.2126, 0.7152, 0.0722], linear))


# --------------------------------------------------------------------------- marks, notes and keys


def row_axis(ax, labels) -> np.ndarray:
    """Rows read from the top, with their labels and a vertical grid; returns their positions."""
    rows = np.arange(len(labels))[::-1]
    ax.set_yticks(rows, labels)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    return rows


def note(ax, text: str, xy, dx: float = 0.0, dy: float = 0.0, t: dict = NOTEBOOK, **style):
    """Small text `dx` and `dy` points away from a point of the plot, aligned on its side."""
    place = {
        "ha": "left" if dx > 0 else "right" if dx < 0 else "center",
        "va": "bottom" if dy > 0 else "top" if dy < 0 else "center",
    }
    style = {"fontsize": 9, "color": t["ink2"], **place, **style}
    return ax.annotate(text, xy, xytext=(dx, dy), textcoords="offset points", **style)


def line_key(label: str, color, lw: float = 2.0, **style) -> Line2D:
    """Entry of a colour key for a line."""
    return Line2D([], [], color=color, lw=lw, label=label, **style)


def fill_key(label: str, color, **style) -> Patch:
    """Entry of a colour key for bars and areas."""
    return Patch(facecolor=color, label=label, **style)


def dot_key(
    label: str, color, size: float = 8.0, hollow: bool = False, t: dict = NOTEBOOK, **style
) -> Line2D:
    """Entry of a colour key for a mark; a hollow one is filled with the colour of the surface."""
    face = {"mfc": t["surface"], "mec": color, "mew": 1.7} if hollow else {"color": color}
    return Line2D([], [], marker="o", ls="none", ms=size, label=label, **{**face, **style})


# --------------------------------------------------------------------------- README figures


def canvas(height: float, ncols: int = 1):
    """A README figure with one or more plots in a row; `compose` sets their final position."""
    fig = plt.figure(figsize=(WIDTH, height))
    axes = [fig.add_axes([0.1 + 0.8 * k / ncols, 0.12, 0.7 / ncols, 0.6]) for k in range(ncols)]
    return fig, axes[0] if ncols == 1 else axes


def text_width(fig, text: str, fontsize: float, weight: str = "normal") -> float:
    """Width of `text` in inches, measured with the figure's renderer."""
    probe = fig.text(0, 0, text, fontsize=fontsize, weight=weight)
    try:
        return probe.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi
    finally:
        probe.remove()


def gutter(fig, labels, dx: float = 10.0, fontsize: float = 9.5) -> float:
    """Room in inches for direct labels to the right of a plot."""
    return (dx + 6) / 72 + max(text_width(fig, s, fontsize) for s in labels)


def _above(
    ax, text: str, lift: float, size: float, color, x=0.0, xycoords="axes fraction", **style
):
    """Text above a plot, `lift` points from its top edge."""
    place = {"xycoords": xycoords, "textcoords": "offset points", "annotation_clip": False}
    style = {"fontsize": size, "color": color, "ha": "left", "va": "bottom", **style}
    return ax.annotate(text, (x, 1), xytext=(0, lift), **place, **style)


def panel_title(ax, t: dict, title: str, note: str | None = None) -> None:
    """Bold title of one plot of a row, with an optional lighter line below it."""
    lift = 7.0
    if note:
        _above(ax, note, lift, 9.5, t["ink2"], gid="panel title")
        lift += 9.5 * 1.35 * (note.count("\n") + 1) + 3
    _above(ax, title, lift, 10.5, t["ink"], weight="bold", gid="panel title")


def axis_titles(ax, t: dict, x: str, y: str) -> None:
    """Axis titles that read horizontally: y above the plot, from the left of the figure, x below.

    Charts with one obvious axis state the unit in the subtitle instead.
    """
    ax.set_xlabel(x, fontsize=9.5, loc="left", labelpad=7)
    edge = {"x": MARGIN / WIDTH, "xycoords": ("figure fraction", "axes fraction")}
    _above(ax, y, 7.0, 9.5, t["ink2"], gid="panel title", **edge)


def _overhang(ax, renderer) -> tuple[float, float, float]:
    """Pixels taken by the axis labels left of a plot and below it, and by its titles above."""
    box = ax.get_window_extent(renderer)
    x_axis, y_axis = ax.xaxis.get_tightbbox(renderer), ax.yaxis.get_tightbbox(renderer)
    titles = [a.get_window_extent(renderer).y1 for a in ax.texts if a.get_gid() == "panel title"]
    return (
        max(0.0, box.x0 - y_axis.x0) if y_axis else 0.0,
        max(0.0, box.y0 - x_axis.y0) if x_axis else 0.0,
        max([0.0] + [y1 - box.y1 for y1 in titles]),
    )


def _text_height(fig, text: str, size: float, spacing: float, gap: float) -> float:
    """Share of the height of a figure that a text takes, with a gap in points after it."""
    points = size * spacing * (text.count("\n") + 1) + gap
    return points / 72 / fig.get_figheight()


def _header(fig, t: dict, title: str, subtitle: str | None, key, key_cols: int | None) -> tuple:
    """Title, subtitle and colour key at the top of a figure, and the height at which they end."""
    x, y = MARGIN / fig.get_figwidth(), 1 - 0.24 / fig.get_figheight()
    place = {"ha": "left", "va": "top"}
    out = {"title": fig.text(x, y, title, fontsize=15.5, weight="bold", color=t["ink"], **place)}
    y -= _text_height(fig, title, 15.5, 1.22, 6)
    if subtitle:
        style = {"fontsize": 10.5, "color": t["ink2"], "linespacing": 1.35}
        out["subtitle"] = fig.text(x, y, subtitle, **style, **place)
        y -= _text_height(fig, subtitle, 10.5, 1.35, 10)
    if key:
        out["key"] = fig.legend(
            handles=key,
            loc="upper left",
            bbox_to_anchor=(x, y),
            bbox_transform=fig.transFigure,
            ncol=key_cols or len(key),
            frameon=False,
            borderaxespad=0,
            borderpad=0,
            fontsize=9.5,
            handlelength=1.7,
            handleheight=0.9,
            handletextpad=0.6,
            columnspacing=2.0,
            labelcolor=t["ink2"],
        )
        fig.canvas.draw()
        y = out["key"].get_window_extent().transformed(fig.transFigure.inverted()).y0
    return out, y


def _place_plots(fig, axes, top: float, base: float, gutter: float, wspace: float) -> None:
    """Equal plots side by side between two heights, with the room for their labels and titles."""
    width, height = fig.get_size_inches()
    margin, n = MARGIN / width, len(axes)
    for _ in range(2):  # tick labels can change once the plots take their final size
        fig.canvas.draw()
        hangs = [_overhang(ax, fig.canvas.get_renderer()) for ax in axes]
        left = margin + hangs[0][0] / fig.dpi / width
        bottom = base + max(h[1] for h in hangs) / fig.dpi / height
        upper = top - 14 / 72 / height - max(h[2] for h in hangs) / fig.dpi / height
        panel = (1 - margin - left - n * gutter / width - (n - 1) * wspace / width) / n
        for k, ax in enumerate(axes):
            x = left + k * (panel + (gutter + wspace) / width)
            ax.set_position([x, bottom, panel, upper - bottom])


def compose(
    fig,
    axes,
    t: dict,
    title: str,
    subtitle: str | None = None,
    source: str | None = None,
    key=None,
    key_cols: int | None = None,
    gutter: float = 0.0,
    wspace: float = 0.45,
) -> dict:
    """Lay out a README figure in reading order: title, subtitle, colour key, plot(s), source.

    Title, subtitle, key and source start at the outer margin, and the first plot starts right after
    its y tick labels, which are measured, so that everything shares one left edge. The room for
    axis labels below the plots and for `panel_title` above them is measured as well. `gutter`
    (inches) stays free to the right of each plot for direct labels and `wspace` (inches) separates
    the plots of a row. Call it after the axes are drawn and formatted, and add direct labels
    afterwards. Returns the artists.
    """
    out, top = _header(fig, t, title, subtitle, key, key_cols)
    width, height = fig.get_size_inches()
    base = 0.16 / height
    if source:
        style = {"fontsize": 8.5, "color": t["muted"], "linespacing": 1.3}
        out["source"] = fig.text(MARGIN / width, base, source, ha="left", va="bottom", **style)
        base += _text_height(fig, source, 8.5, 1.3, 14)
    else:
        base += 8 / 72 / height
    _place_plots(fig, list(np.atleast_1d(axes)), top, base, gutter, wspace)
    return out


def direct_labels(
    ax, t: dict, items, min_gap: float = 13.0, dx: float = 10.0, fontsize: float = 9.5
) -> None:
    """Labels right of chosen points, e.g. line ends: `items` is a list of (x, y, text, colour).

    Each point gets a dot with a surface ring; labels are spread vertically to at least `min_gap`
    points, and a hairline links a label that had to move to its point, so labels can sit in the
    margin right of the plot.
    """
    offsets = label_offsets(ax, [y for _, y, _, _ in items], min_gap=min_gap)
    for (x, y, text, color), dy in zip(items, offsets):
        ax.plot(
            [x], [y], "o", ms=6.5, color=color, mec=t["surface"], mew=1.8, zorder=6, clip_on=False
        )
        if abs(dy) >= 1.0:
            line = {"arrowstyle": "-", "color": t["muted"], "lw": 0.7, "shrinkA": 0, "shrinkB": 4.5}
            note(ax, "", (x, y), dx - 2, dy, annotation_clip=False, arrowprops=line)
        place = {"ha": "left", "va": "center", "annotation_clip": False}
        note(ax, text, (x, y), dx, dy, t, fontsize=fontsize, **place)


def label_offsets(ax, values, min_gap: float = 13.0) -> list[float]:
    """Vertical offsets in points, in the order of `values`, that keep labels `min_gap` apart.

    Labels that collide are spread evenly around their mean height, so that no label moves more than
    necessary.
    """
    fig = ax.figure
    fig.canvas.draw()
    y = np.array([ax.transData.transform((0, v))[1] for v in values]) * 72.0 / fig.dpi
    clusters = []  # [sum of the wanted positions of its first label, size]
    for value in np.sort(y):
        clusters.append([value, 1])
        while len(clusters) > 1:
            (a, m), (b, n) = clusters[-2:]
            if b / n >= a / m + m * min_gap:
                break
            clusters[-2:] = [[a + b - n * m * min_gap, m + n]]
    placed = [total / size + k * min_gap for total, size in clusters for k in range(size)]
    offsets = np.empty(len(y))
    offsets[np.argsort(y, kind="stable")] = placed
    return list(offsets - y)


def render(builder, name: str, out: Path, *args, **kwargs) -> list[Path]:
    """Draw a figure with `builder(theme, ...)` and save its light and dark PNG.

    RESEARCH_CHART_WIDTH_PX sets the raster width (default 2400); RESEARCH_CHART_SVG=1 also writes
    SVG files, without changing the return value.
    """
    width_px = int(os.environ.get("RESEARCH_CHART_WIDTH_PX", "2400"))
    if not 800 <= width_px <= 7680:
        raise ValueError("RESEARCH_CHART_WIDTH_PX must be between 800 and 7680")
    vector = os.environ.get("RESEARCH_CHART_SVG", "0") == "1"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for mode, t in THEMES.items():
        with plt.rc_context(rc(t)):
            fig = builder(t, *args, **kwargs)
            try:
                _fit_figure_text(fig)
                path = out / f"{name}-{mode}.png"
                fig.savefig(path, dpi=width_px / fig.get_figwidth(), facecolor=t["surface"])
                paths.append(path)
                if vector:
                    fig.savefig(path.with_suffix(".svg"), facecolor=t["surface"])
            finally:
                plt.close(fig)
    return paths


def _fit_figure_text(fig) -> None:
    """Fit titles and notes to the canvas without moving the plots.

    Long lines are reduced only as necessary. Text that cannot fit at the minimum size is reported
    with a warning rather than silently clipped.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [a for a in fig.texts if a.get_visible() and a.get_text()]
    for artist in texts:
        bounds = artist.get_window_extent(renderer)
        available = max(1.0, fig.bbox.x1 - bounds.x0 - 0.025 * fig.bbox.width)
        if bounds.width > available and artist.get_ha() == "left":
            minimum = min(7.5, artist.get_fontsize())
            artist.set_fontsize(max(minimum, artist.get_fontsize() * available / bounds.width))
    fig.canvas.draw()
    for artist in texts:
        bounds = artist.get_window_extent(renderer)
        if (
            bounds.x0 < -1
            or bounds.y0 < -1
            or bounds.x1 > fig.bbox.x1 + 1
            or bounds.y1 > fig.bbox.y1 + 1
        ):
            warnings.warn(
                "Figure text exceeds canvas: " + artist.get_text()[:100],
                RuntimeWarning,
                stacklevel=2,
            )


# --------------------------------------------------------------------------- notebooks


def notebook_style(dpi: int = 144) -> None:
    """Matplotlib defaults for the notebooks, matching the README charts.

    - fixed categorical order, never cycled;
    - a clear hierarchy of type: a bold headline (see `headline`), a lighter subtitle, panel titles
      and axis text in secondary ink;
    - solid hairline grid behind the marks, no top, right or left spine, no tick marks;
    - 1.5 pt lines, a thin surface-coloured edge on every bar and patch so that touching fills are
      separated by a gap rather than an outline;
    - frameless legends and constrained layout, so that the title block and direct labels never
      overlap data.
    """
    params = rc(NOTEBOOK)
    params.update({
        "figure.dpi": dpi,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.h_pad": 0.06,
        "figure.constrained_layout.w_pad": 0.06,
        "axes.titlesize": 10.5,
        "axes.titlelocation": "left",
        "axes.titlepad": 8,
        "axes.titlecolor": NOTEBOOK["ink2"],
        "axes.labelsize": 9.5,
        "xaxis.labellocation": "left",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.handlelength": 1.4,
        "legend.columnspacing": 1.6,
        "lines.linewidth": 1.5,
        "patch.force_edgecolor": True,
        "patch.edgecolor": NOTEBOOK["surface"],
        "patch.linewidth": 1.0,
    })
    plt.rcParams.update(params)


def figure_headline(
    fig,
    title: str,
    subtitle: str | None = None,
    key: list | None = None,
    key_cols: int | None = None,
) -> None:
    """Bold takeaway title, lighter subtitle (what is plotted, in which units) and colour key.

    The three start at the left edge of the figure, like those of the README charts, in a band that
    constrained layout then keeps free. `key` is a list of labelled artists (lines, fills, bars),
    drawn in one row or in as many columns as fit (at most `key_cols`). Lines wider than the figure
    are wrapped. Call it once, after the plots are drawn.
    """
    _align_titles(fig)
    width, height = fig.get_size_inches()
    x, room, y = 0.08 / width, width - 0.16, 6.0  # y: points below the top edge
    for text, size, weight, color, gap in (
        (title, 13.0, "bold", "ink", 5.0),
        (subtitle, 9.5, "normal", "ink2", 8.0),
    ):
        if text:
            text = _wrap(fig, text, size, weight, room)
            fig.text(
                x,
                1 - y / 72 / height,
                text,
                fontsize=size,
                fontweight=weight,
                color=NOTEBOOK[color],
                ha="left",
                va="top",
                linespacing=1.3,
            )
            y += size * 1.3 * (text.count("\n") + 1) + gap
    for cols in range(key_cols or len(key), 0, -1) if key else ():
        legend = fig.legend(
            handles=key,
            loc="upper left",
            bbox_to_anchor=(x, 1 - y / 72 / height),
            ncol=cols,
            borderaxespad=0.0,
            borderpad=0.0,
            handletextpad=0.6,
            columnspacing=1.8,
        )
        fig.canvas.draw()
        box = legend.get_window_extent()
        if cols == 1 or box.width <= room * fig.dpi:
            y += box.height * 72 / fig.dpi + 6
            break
        legend.remove()
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - y / 72 / height))


def headline(
    ax,
    title: str,
    subtitle: str | None = None,
    key: list | None = None,
    key_cols: int | None = None,
) -> None:
    """Title, subtitle and colour key of one plot.

    They are those of the figure (see `figure_headline`) when `ax` is alone. Otherwise they stand
    above `ax`, where constrained layout reserves room for them: keep them to one line there.
    """
    if len(ax.figure.axes) == 1:
        return figure_headline(ax.figure, title, subtitle, key, key_cols)
    lift = 7.0 + (panel_key(ax, key, key_cols) if key else 0.0)
    if subtitle:
        _above(ax, subtitle, lift, 9.5, NOTEBOOK["ink2"])
        lift += 9.5 * 1.3 + 6
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=NOTEBOOK["ink"], pad=lift)


def panel_key(ax, key: list, cols: int | None = None) -> float:
    """Colour key of one plot of a figure, between its title and the plot; returns its height.

    For plots whose colours do not mean the same as in the others. The key has one row, or `cols`
    columns, and the height is in points.
    """
    legend = ax.legend(
        handles=key,
        loc="lower left",
        bbox_to_anchor=(0, 1),
        ncol=cols or len(key),
        borderaxespad=0.5,
        borderpad=0.0,
        handletextpad=0.6,
        columnspacing=1.6,
    )
    ax.figure.canvas.draw()
    height = legend.get_window_extent().height * 72 / ax.figure.dpi + 9
    ax.set_title(ax.get_title("left"), loc="left", pad=8 + height)
    _align_titles(ax.figure)
    return height


def _align_titles(fig) -> None:
    """Lift the titles of each row of plots to the highest one, above keys of different heights."""
    rows = {}
    for ax in fig.axes:
        if ax.get_subplotspec() is not None:
            rows.setdefault(ax.get_subplotspec().rowspan.start, []).append(ax)
    for row in rows.values():
        pads = [ax.titleOffsetTrans.transform((0.0, 0.0))[1] * 72 / fig.dpi for ax in row]
        for ax, pad in zip(row, pads):
            if pad < max(pads) - 0.1:
                ax.set_title(ax.get_title("left"), loc="left", pad=max(pads))


def _wrap(fig, text: str, fontsize: float, weight: str, width: float) -> str:
    """`text` broken at spaces into lines no wider than `width` inches."""
    lines = []
    for paragraph in text.split("\n"):
        line, *words = paragraph.split(" ")
        for word in words:
            if text_width(fig, f"{line} {word}", fontsize, weight) > width:
                lines.append(line)
                line = word
            else:
                line += f" {word}"
        lines.append(line)
    return "\n".join(lines)


def label_ends(ax, series: dict, colors: dict, fmt=None, min_gap: float = 12.0) -> None:
    """Direct labels in the margin to the right of line series, which then need no colour key.

    `series` maps a name to a pandas Series; each label is a dot with a surface ring on the last
    point and the name (and, with `fmt`, the last value) in neutral ink. Labels are spread
    vertically to at least `min_gap` points, and a hairline links each label that had to move to the
    end of its line. Let the x axis end at the last data point, for example with
    ``ax.margins(x=0)``, and call `headline` or `figure_headline` first: they set the height of the
    plot.
    """
    items = []
    for name, line in series.items():
        text = name if fmt is None else f"{name}  {fmt(line.iloc[-1])}"
        items.append((line.index[-1], float(line.iloc[-1]), text, colors[name]))
    direct_labels(ax, NOTEBOOK, items, min_gap=min_gap, fontsize=9)


def source(fig, text: str) -> None:
    """Sources at the bottom left of the figure. Call it last: it makes room below the plots."""
    fig.supxlabel(
        text, x=0.08 / fig.get_figwidth(), ha="left", fontsize=8.5, color=NOTEBOOK["muted"]
    )


def label_bar_segments(ax, bars, values, fmt, min_value: float) -> None:
    """Values centred inside the horizontal bar segments of at least `min_value`.

    They are white or ink according to the luminance of the fill. Smaller segments are left to the
    legend and to the table.
    """
    for bar, value in zip(bars, values):
        if value < min_value:
            continue
        ink = NOTEBOOK["ink"] if luminance(bar.get_facecolor()) > 0.18 else "white"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_y() + bar.get_height() / 2,
            fmt(value),
            ha="center",
            va="center",
            fontsize=8,
            color=ink,
        )

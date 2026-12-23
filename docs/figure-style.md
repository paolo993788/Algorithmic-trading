# Figure preparation

<div align="justify">

The figures in this repository follow a common publication style. The purpose is to make the numerical evidence readable without changing model assumptions, estimation procedures or results. The conventions are implemented in [`style.py`](../scripts/backtest_engine/backtest_engine/charts/style.py) and checked by [`test_style.py`](../tests/backtest_engine/charts/test_style.py).

Every figure is a function that receives the data and returns the figure, so the notebooks hold no drawing code:

| Module of `backtest_engine.charts` | Content |
| :--- | :--- |
| [`style`](../scripts/backtest_engine/backtest_engine/charts/style.py) | Palette, numbers, labels, keys and layout |
| [`elements`](../scripts/backtest_engine/backtest_engine/charts/elements.py) | Parts shared by several figures: out-of-sample period, growth on a logarithmic axis, tables of colours, Sharpe ratios in and out of sample |
| `fx_style_premia`, `wti_brent_kalman_pairs`, ... | The figures of the notebook with the same name |
| [`readme`](../scripts/backtest_engine/backtest_engine/charts/readme.py) | The figures of the README, in a light and a dark variant |

## Editorial conventions

- Use sentence case. State the statistic or the empirical finding; qualify conclusions by sample, model and uncertainty where relevant.
- Identify units, sample period and data source. Distinguish observed, fitted, projected and simulated values.
- Reserve red for losses, breaches or adverse scenarios. Use line styles or markers as well as colour where identification matters.
- Use a zero baseline for magnitude comparisons in bar charts. Identify non-linear axes explicitly. Use a common scale for comparable panels.
- State the confidence level and definition of uncertainty bands. Identify in-sample and out-of-sample observations.
- Avoid promotional language, decorative icons, gradients and unsupported claims. Use British English consistently, except in established technical terms.

## Layout

The README figures share one layout, set by `compose()`, so that every chart reads in the same order and from one left edge:

1. **Title**: the finding, as a sentence.
2. **Subtitle**: what is plotted, the unit and the perimeter.
3. **Colour key**: one row between the subtitle and the plot, never inside the plot or in a column beside it.
4. **Plot**: the y-axis labels start at the outer margin. Small multiples replace grouped bars when more than two series would compete, and each panel carries its own heading.
5. **Source and notes**, at the bottom left.

Lines carry direct labels at their last point (`direct_labels()`), set in a margin to the right of the plot and linked to their line by a hairline when they have to move apart. Bars carry their values when there are few of them. Axis titles are used only when both axes need one, and they read horizontally. Tick labels show no more decimals than the ticks need. Negative numbers use the typographic minus sign (−) and ranges an en dash (2015–2021). The colour key above the plot follows Datawrapper's practice, direct labels at line ends follow Our World in Data, and takeaway titles follow the FT Visual Vocabulary.

The charts of the notebooks follow the same order. `figure_headline()` sets the title, the subtitle and the colour key above the plots, `panel_key()` the key of a single panel, and `label_ends()` the direct labels in the right margin. Titles that state a result are computed from the data of the run, so they stay true with revised or synthetic inputs.

## Palette

The categorical palette has five hues in a fixed order, never cycled. Each mode has its own steps (`THEMES` in `style.py`):

| Slot | Light | Dark |
| :--- | :--- | :--- |
| 1 blue | `#0a5f96` | `#4496d6` |
| 2 rust | `#b25722` | `#d97742` |
| 3 teal | `#00826f` | `#17ac9d` |
| 4 ochre | `#a2790d` | `#bc912b` |
| 5 plum | `#7f4b8c` | `#af76bd` |
| Negative (losses, breaches) | `#ad3838` | `#f0766f` |
| Residual (neutral) | `#8c96a0` | `#7d8590` |
| Surface | `#ffffff` | `#0d1117` |

Both modes pass the categorical checks of the data-visualisation palette validator used to choose them: OKLCH lightness within the band of the mode (0.43 to 0.78 in light mode, 0.48 to 0.70 in dark mode), chroma of at least 0.10, neighbours in the fixed order separated by an OKLab ΔE (× 100) of at least 15 for normal vision and of at least 8 under simulated protanopia and deuteranopia (Machado, Oliveira and Fernandes, 2009), and contrast of at least 3:1 with the surface. The closest neighbours are ochre and teal in light mode (ΔE 10.3 under protanopia) and teal and rust in dark mode (ΔE 12.7 under deuteranopia). The dark surface is GitHub's dark canvas, so the charts do not show as a box on the page.

Ordered categories such as dates use one hue in five steps, `#7eb7ea`, `#5198d4`, `#2c7ab6`, `#075c94` and `#044069` in light mode, with even steps in lightness (`ordinal_colors()`). The R notebooks in `notebooks/r_crosschecks/` use the same light steps and neutral inks in their `ggplot2` theme.

## Reproducing the figures

The published PNGs use the regular and bold DejaVu Sans faces bundled with Matplotlib. The generator writes a light and a dark PNG for each chart, 2,400 pixels wide by default, and the README selects the one that suits the reader's colour preference.

Run these commands from the repository root after installing the locked dependencies. The first regenerates the published figures from the official inputs. The second draws a private preview from simulated inputs; never replace published figures with synthetic ones.

```bash
python -m backtest_engine.charts.readme
python -m backtest_engine.charts.readme --synthetic --out outputs/figures-synthetic
```

Set `RESEARCH_CHART_WIDTH_PX=3840` for a 4K raster export or `RESEARCH_CHART_SVG=1` to write SVGs as well, and use `--out` to keep these optional exports outside `docs/figures`. Text that would overflow the canvas raises a warning, but look at every chart at GitHub display size before publishing: the check does not cover labels inside the plots. Live source data can be revised. The fingerprints in [`figures/source-sha256.txt`](figures/source-sha256.txt) identify the input files used for this rendering.

## References

- Office for National Statistics, [Data visualisation guidance](https://service-manual.ons.gov.uk/data-visualisation/guidance).
- Office for National Statistics, [Using colours in charts](https://service-manual.ons.gov.uk/data-visualisation/colours/using-colours-in-charts).
- European Union, [Data visualisation guide](https://data.europa.eu/apps/data-visualisation-guide/).
- Financial Times Visual Journalism Team, [Visual Vocabulary](https://github.com/Financial-Times/chart-doctor/tree/main/visual-vocabulary).
- Datawrapper, [What to consider when creating line charts](https://www.datawrapper.de/blog/line-charts).
- Machado, G. M., Oliveira, M. M. and Fernandes, L. A. F. (2009). A physiologically-based model for simulation of color vision deficiency. *IEEE Transactions on Visualization and Computer Graphics*, 15(6), 1291-1298.

These references inform editorial conventions; the palette and implementation are independent.

</div>

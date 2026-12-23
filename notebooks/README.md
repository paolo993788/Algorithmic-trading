# Notebooks

<div align="justify">

Store notebooks here, grouped by topic. Each notebook states its language and version, its dependencies, its data sources and, where relevant, the order in which the notebooks should be run.

Before publishing a notebook, restart the kernel and run all cells in order. Remove outputs that contain confidential data or credentials, as well as unnecessarily large results, and save generated files to `outputs/`.

A cell takes one step: it prepares the data, calls the module of the topic or shows a result. The figures of a notebook are functions of the module of [`charts/`](../scripts/backtest_engine/backtest_engine/charts) with the same name.

Add every published notebook to the catalogue in the [main README](../README.md).

Notebooks are published with their outputs, produced by a full run on official data, so that tables and charts can be read on GitHub without running them. `r_crosschecks/` contains R notebooks that verify the main results with independent R packages.

</div>

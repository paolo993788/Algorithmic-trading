"""Backtests of systematic trading strategies, with engines in C++.

In reading order:

- `data`: official loaders by source, and synthetic stand-ins with the same functions;
- `strategies`: momentum, pairs trading with a Kalman filter, cointegration and currency styles;
- `bars`: rules on open, high, low and close bars with the fills of a trading platform;
- `ninjatrader`: data files, trade lists and strategies for NinjaTrader 8;
- `futures`: calendars, rolls, tradable returns, carry and profit of futures contracts;
- `portfolio`: covariances, allocation rules, rebalancing, risk and its controls;
- `evaluation`: performance, tests against data snooping and overfitting, cross-validation;
- `charts`: style, shared elements and one module with the figures of each notebook;
- `notebook`: what every notebook does at the start, after a chart and after a table;
- `reference`: the engines in plain Python, to check the compiled ones.

The compiled extension `backtest_engine._core` has the engines: the Kalman filter, the backtests of
pairs and momentum with their parameter grids, the simulation of orders on bars, the combinatorial
cross-validation and the stationary bootstrap.
"""

__version__ = "0.1.0"

try:
    from . import _core  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on the local build
    _core = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


def require_cpp():
    """Return the compiled extension or raise an informative error."""
    if _core is None:
        raise ImportError(
            "The C++ extension backtest_engine._core is not built. From the repository root run "
            "`python -m pip install -e scripts/backtest_engine` (a C++17 compiler is required)."
        ) from _IMPORT_ERROR
    return _core

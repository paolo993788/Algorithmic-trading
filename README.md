# Algorithmic Trading

[![CI](https://github.com/paolo993788/Algorithmic-trading/actions/workflows/ci.yml/badge.svg)](https://github.com/paolo993788/Algorithmic-trading/actions/workflows/ci.yml)

<div align="justify">

This project evaluates systematic trading rules and portfolio allocations using historical market data. The analysis tests how transaction costs, execution lags, re-estimation and multiple comparisons affect the results. A C++17 engine runs the backtests and statistical tests, and Python notebooks document the research. The bar engine also supports NinjaTrader 8 order-fill conventions and trade-list reconciliation.

## Highlights

Results on official data up to December 2025, after transaction costs: ECB euro reference rates, EIA spot prices, Federal Reserve Treasury yields and exchange rates, OECD interest rates, and the Nasdaq and Nikkei indices via FRED. Daily strategies trade with a one-day execution lag, the currency portfolios at month-ends and the allocation rules on the day after each month-end.

| Study | Main result |
| :--- | :--- |
| [Investment committee review](notebooks/case_studies/multi_strategy_investment_committee.ipynb) | A fund that combines trend following and WTI-Brent relative value, two uncorrelated strategies, earns a Sharpe ratio of 0.50 in 2013-2025. But the bootstrap interval runs from −0.09 to 1.07, the deflated Sharpe ratio is 0.31 after 184 research trials and the worst drawdown is 29%. Against criteria fixed in advance the decision is **no-go**, with the limits that a pilot would need. |
| [Currency style premia](notebooks/case_studies/fx_style_premia.ipynb) | Carry in nine G10 currencies against the euro earned 3.2% a year (Sharpe ratio 0.44), with crash risk (−11.2% in October 2008). Its Sharpe ratio fell from 0.66 through 2012 to 0.12 since; momentum lost money and value was flat. The best of 54 configurations in sample fell from 0.39 to 0.01 (PBO 0.35): **no-go** for carry and for the combination. |
| [WTI-Brent statistical arbitrage](notebooks/statistical_arbitrage/wti_brent_kalman_pairs.ipynb) | The best of 70 configurations in sample earns a Sharpe ratio of 0.18 out of sample, and −0.12 without April-May 2020. Frozen parameters leave the signal miscalibrated (standard deviation of z 2.4 instead of 1). Re-estimating them every year and rescaling z by its recent errors raises the Sharpe ratio to 0.42, or 0.30 without the 2020 episode. |
| [Multi-asset time-series momentum](notebooks/trend_following/multi_asset_time_series_momentum.ipynb) | On four currencies, three energy prices and a 10-year Treasury index, the 12-month rule earns a Sharpe ratio of 0.30 in 2013-2025, while the best of 104 rules in sample falls from 0.35 to 0.16 (PBO 0.33). A portfolio volatility target cuts the 10%-90% range of the ensemble's six-month volatility from 15 to 7 points, but overnight jumps pass through. |
| [Data snooping and multiple testing](notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) | None of the 228 configurations of the three grids survives the Reality Check, SPA and Romano-Wolf tests, in or out of sample (SPA p-values from 0.15 to 0.87). Each grid is worth only 5 to 9 independent trials. Without their best 20 days (momentum), 5 days (pairs) or 10 months (carry), the baseline rules earn nothing. |
| [Portfolio construction under estimation error](notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb) | No allocation rule is shown to beat 1/N on 11 futures-like assets. The best (maximum diversification, Sharpe ratio 0.43 against 0.25) has an SPA p-value of 0.053, and the best of 84 rule settings one of 0.14. Minimum variance puts 95% of its risk in levered Treasuries and lost 45% in 2022; 55% of the risk of 1/N comes from currencies. |
| [Bar strategies and NinjaTrader](notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb) | On the Nasdaq Composite since 1971 the turn-of-the-month rule, invested on 18% of the days, earned a Sharpe ratio of 0.90 through 2000 and 0.20 since. On simulated prices without trends, filling stop orders at the stop price gives the opening range breakout a spurious Sharpe ratio of 0.9, which one tick of slippage cuts to 0.1 and two ticks to −0.6: **the fill convention is part of the strategy**. |
| [Futures, rolls and carry](docs/learning/futures/futures_rolls_and_carry.md) (library) | Contract calendars, roll schedules decided from the calendar only and tradable excess returns that are robust to negative prices. A rolled position built with the real WTI calendar earns the closed-form risk premium of the Schwartz-Smith model within 4 standard errors. |
| [Engines and tests](scripts/backtest_engine/README.md) | Backtests, parameter grids, cross-validation and bootstraps in C++17, with results that do not depend on the number of threads; constrained portfolios solved exactly. Python tests check every signal, risk control and order plan for look-ahead, and the size and power of the statistical tests; 14,465 C++ checks run with warnings as errors and under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer. CI also executes every Python notebook offline. |

Energy spot proxies omit futures carry and roll yield, and the momentum results cover a small, energy-heavy universe. Reported Sharpe ratios are sample estimates: their uncertainty depends on the return process, the sample length and the number of configurations tested.

## Charts

The figures report historical backtests under the execution and cost assumptions in the linked notebooks. Energy spot prices are research proxies for futures, and index returns omit several costs of live execution. The charts use the data and the rules of the notebooks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fund_growth-dark.png">
  <img alt="Growth of 1 invested in January 2013 in the fund of two strategies and in each of them, after costs. The fund reaches 1.77 (Sharpe ratio 0.50, worst loss 29%), trend following 1.43 (0.31, 36%) and relative value 1.08 (0.21, 15%)." src="docs/figures/fund_growth-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/momentum_overfitting-dark.png">
  <img alt="Sharpe ratios of 104 momentum rules in 1999–2012 and 2013–2025, one period against the other and by look-back. The best rule in sample, with a look-back of 230 days, falls from 0.35 to 0.16; the 12-month rule, set in advance, earns 0.25 and 0.30." src="docs/figures/momentum_overfitting-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pairs_variants-dark.png">
  <img alt="Cumulative profit of four versions of the WTI-Brent pairs rule from 2010, out of sample and in USD per barrel, next to the part made in April 2020. The frozen model earns 44, of which 96% in April 2020; with the adaptive signal 22, of which 60%; the walk-forward model 42, of which 105%; with the adaptive signal 36, of which 36%, and the highest Sharpe ratio (0.42)." src="docs/figures/pairs_variants-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/volatility_target-dark.png">
  <img alt="Annualised six-month volatility of the momentum ensemble with and without a 10% portfolio target. With the target, volatility is within 2 points of 10% on 75% of the days instead of 49%, but it still peaks at 26% after the jump of the Henry Hub gas price in January 2024." src="docs/figures/volatility_target-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/portfolio_rules-dark.png">
  <img alt="Growth of 1 from October 2003 under five allocation rules with a 10% volatility target, after costs, next to the loss of each rule between 3 January and 14 October 2022. Maximum Sharpe reaches 2.78 (Sharpe ratio 0.49, loss 28%), maximum diversification 2.46 (0.43, 38%), 1/N 1.58 (0.25, 31%), risk parity 1.50 (0.22, 36%) and minimum variance 1.18 (0.12, 45%)." src="docs/figures/portfolio_rules-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/turn_of_month-dark.png">
  <img alt="Growth of 1 in the Nasdaq Composite since 1971 on a log scale. The days around the turn of the month, 18% of the total, reach 10 (Sharpe ratio 0.90 through 2000 and 0.20 since), all the other days 19 (0.40 and 0.39) and buy and hold 232 (0.72 and 0.50)." src="docs/figures/turn_of_month-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fx_styles-dark.png">
  <img alt="Growth of 1 in three currency style portfolios after costs, 1999–2025, one plot per style. Carry ends at 2.38, with a Sharpe ratio of 0.66 through 2012 and 0.12 since; momentum ends at 0.88 (0.05 and −0.21) and value at 1.11 (0.10 and 0.04)." src="docs/figures/fx_styles-light.png">
</picture>

The command `python -m backtest_engine.charts.readme` uses the research engine and saves light and dark PNGs in `docs/figures/`. The [source-data manifest](docs/figures/source-sha256.txt) records the inputs used for these figures.

[Figure generation and provenance](docs/figure-style.md#reproducing-the-figures)

## Catalogue

| Item | Question | Data |
| :--- | :--- | :--- |
| [`scripts/backtest_engine`](scripts/backtest_engine/README.md) (library) | Reusable C++/Python engines: Kalman filter, pairs and momentum backtests, parallel grids, CSCV/PBO, stationary bootstrap, walk-forward estimation, portfolio risk controls, VaR/ES and stress tests, futures contracts (calendars, rolls, tradable returns, carry), data-snooping tests (Reality Check, SPA, Romano-Wolf), break tests and purged cross-validation, portfolio construction (Ledoit-Wolf covariance, risk budgeting, minimum variance, maximum diversification and maximum Sharpe, Euler risk decomposition, walk-forward rebalancing with costs), bar engine with NinjaTrader's fill model and platform-ready strategies, NinjaTrader bridge (data files, trade lists, reconciliation, NinjaScript generation) | FRED (EIA, Federal Reserve, Nasdaq, S&P), ECB and EIA API loaders; NinjaTrader exports |
| [`scripts/ninjatrader_strategies`](scripts/ninjatrader_strategies/README.md) | NinjaScript (C#) strategies for NinjaTrader 8, rule for rule the order plans of `backtest_engine.bars`, with the installation, backtest and reconciliation procedure | NinjaTrader historical data |
| [Learning notes](docs/learning/README.md) | Teaching companion: intuition, derivations, code mapping, interview questions and exercises for each module: [futures, rolls and carry](docs/learning/futures/futures_rolls_and_carry.md); [data snooping and multiple testing](docs/learning/statistics/data_snooping_and_multiple_testing.md); [portfolio construction under estimation error](docs/learning/portfolio/portfolio_construction.md); [bar strategies and platform export](docs/learning/execution/bar_strategies_and_platform_export.md) | |
| [Investment committee review of a two-sleeve fund](notebooks/case_studies/multi_strategy_investment_committee.ipynb) | Should the committee launch a fund combining trend and relative value, at what size and under which limits? | ECB reference rates, EIA spot prices |
| [Currency style premia](notebooks/case_studies/fx_style_premia.ipynb) | Should a euro-based fund run a G10 carry, momentum and value overlay, and can risk management tame carry crashes? | ECB reference rates, OECD 3-month rates (FRED), VIX |
| [WTI-Brent statistical arbitrage](notebooks/statistical_arbitrage/wti_brent_kalman_pairs.ipynb) | Is the WTI-Brent spread a tradable mean-reversion opportunity after costs, and how much of the backtest survives out of sample? | EIA spot prices (FRED `DCOILWTICO`, `DCOILBRENTEU`) |
| [Multi-asset time-series momentum](notebooks/trend_following/multi_asset_time_series_momentum.ipynb) | Does trend following work on this universe, how sensitive is it to its parameters, and does an ensemble with a volatility target help? | ECB reference rates, EIA energy prices, Federal Reserve 10-year yield |
| [WTI-Brent cointegration in R](notebooks/r_crosschecks/wti_brent_cointegration_r.ipynb) (R) | Do R's cointegration tests (urca, tseries) confirm the Python Engle-Granger results, and what does the Johansen test add? | EIA spot prices (FRED) |
| [Data snooping and multiple testing](notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) | After accounting for every configuration tried, does any momentum, currency or pairs configuration have a positive expected return, which ones, and how much depends on single episodes? | Same sources as the three studies |
| [Portfolio construction under estimation error](notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb) | Does estimating risks, correlations or expected returns beat 1/N out of sample, after costs and at equal ex-ante risk, once every rule and setting tried is accounted for? Where does each rule put its risk, and why did all of them fail in 2022? | Federal Reserve H.15 (Treasury yields, T-bill) and H.10 (exchange rates), Nasdaq Composite, Nikkei 225, OECD 3-month rates, all via FRED; 1999-2025 |
| [Bar strategies and NinjaTrader](notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb) | Do breakout, mean-reversion, calendar and opening-range rules earn anything on bars under the platform's own fill model, what survives the search over their parameters, how much of an intraday result is the assumption that stops fill at their price, and does the exported NinjaScript trade the same way? | Nasdaq Composite and S&P 500 closes (FRED); the user's NinjaTrader exports (`data/ninjatrader/`), otherwise synthetic daily and 5-minute bars |

Each notebook states its rules, signal timing, costs and data sources, fixes its random seeds, separates in-sample from out-of-sample periods, counts the configurations tried and ends with an interpretation guide. Figures, tables and the committee memo are written to `outputs/`.

## Architecture

Research notebooks call the Python package. Computationally intensive methods are implemented in C++17 and exposed through pybind11.

```mermaid
flowchart TD
    N[Research notebooks] --> P[Python package]
    P --> C[C++17 numerical core]
    P --> R[Research outputs]
    T[Tests] -.-> P
    T -.-> C
    P --> E[NinjaTrader export]
```

| Component | Source | Responsibility |
| :--- | :--- | :--- |
| Data | [`data/`](scripts/backtest_engine/backtest_engine/data) | One loader for each source (FRED, ECB, EIA, exports of the platform) and synthetic stand-ins with the same functions. |
| Strategies | [`strategies/`](scripts/backtest_engine/backtest_engine/strategies), [`bars/`](scripts/backtest_engine/backtest_engine/bars) | Momentum, pairs trading, cointegration and currency styles; rules on open, high, low and close bars. |
| Futures | [`futures/`](scripts/backtest_engine/backtest_engine/futures) | Calendars, rolls, tradable returns, carry and profit of futures contracts. |
| Portfolio | [`portfolio/`](scripts/backtest_engine/backtest_engine/portfolio) | Covariance estimation, allocation rules, rebalancing, risk and its controls. |
| Evaluation | [`evaluation/`](scripts/backtest_engine/backtest_engine/evaluation) | Performance, tests against data snooping and overfitting, cross-validation. |
| Platform | [`ninjatrader/`](scripts/backtest_engine/backtest_engine/ninjatrader), [strategies in C#](scripts/ninjatrader_strategies/) | Files, trade lists and strategies of NinjaTrader 8. |
| Numerical core | [C++ source](scripts/backtest_engine/cpp/), [`reference/`](scripts/backtest_engine/backtest_engine/reference) | Numerical kernels and native bindings; the same engines in plain Python, for the tests. |
| Figures | [`charts/`](scripts/backtest_engine/backtest_engine/charts) | Style, shared elements, one module with the figures of each notebook, and the figures of this page. |
| Validation suite | [Python tests](tests/backtest_engine/), [C++ tests](scripts/backtest_engine/cpp/tests/), [benchmarks](scripts/backtest_engine/cpp/bench/) | Numerical and implementation checks, timings. |

Implementation and installation details: [package documentation](scripts/backtest_engine/README.md).

## Getting started

Requirements: Python 3.10 or later and a C++17 compiler (Visual Studio Build Tools on Windows, Xcode Command Line Tools on macOS, GCC or Clang on Linux). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/backtest_engine/requirements.txt
python -m pip install -e scripts/backtest_engine
python -m pytest tests/backtest_engine
```

For the exact versions used by CI, install `scripts/backtest_engine/requirements-lock.txt` instead of `requirements.txt`. The standalone C++ tests and sanitizer builds are described in the [library README](scripts/backtest_engine/README.md#c-unit-tests-and-sanitizers), with the [timings of the engines](scripts/backtest_engine/README.md#performance).

Open a notebook in Visual Studio Code (extensions *Python*, *Jupyter* and *C/C++*) and select the `.venv` environment as kernel. Official data are downloaded and cached on first use; set `BACKTEST_ENGINE_DATA_MODE=synthetic` to run offline on simulated data. Details, methods and the full validation table are in the [project README](scripts/backtest_engine/README.md).

The notebooks are stored with the outputs of a full run on official data (December 2026), so tables and charts can be read directly on GitHub; the bar-strategies notebook runs on official index closes and, for the bar sections, on the user's NinjaTrader exports or on labelled synthetic bars. The R notebooks in [`notebooks/r_crosschecks/`](notebooks/r_crosschecks/README.md) recompute the main results with independent R packages; they need R 4.2 or later: run `Rscript notebooks/r_crosschecks/install_packages.R` once and select the **R** kernel.

## Repository layout

```text
.
├── notebooks/                       one folder for each area of research, checks in R
├── scripts/backtest_engine/         package, C++ engine (cpp/), dependency files and documentation
│   └── backtest_engine/
│       ├── data/                    one loader for each source, synthetic data
│       ├── strategies/              momentum, pairs trading, cointegration, currency styles
│       ├── bars/                    order plans on bars and simulation of their fills
│       ├── ninjatrader/             files, trade lists and strategies of the platform
│       ├── futures/                 calendars, rolls, returns, positions, Schwartz-Smith model
│       ├── portfolio/               covariance, allocation, rebalancing, risk and its controls
│       ├── evaluation/              performance, overfitting, data snooping, cross-validation
│       ├── reference/               the engines in plain Python, for the tests
│       ├── charts/                  style, one module with the figures of each notebook, README figures
│       └── notebook.py              start of a notebook, timings
├── scripts/ninjatrader_strategies/  strategies in C# for NinjaTrader 8 and the reconciliation procedure
├── tests/backtest_engine/           one test file for each module, in the same folders
├── docs/                            learning notes (learning/), figure guide, templates, publishing workflow
├── data/                            download cache and exports of the platform (ignored by Git)
└── outputs/                         generated figures, tables and memos (ignored by Git)
```

## Roadmap

Rebuild the momentum and pairs studies on tradable futures returns with the new futures layer (the spot prices used so far ignore roll yield); risk budgeting by asset class and stressed-correlation tests for the allocation layer; non-linear transaction-cost and market-impact models; emerging-market currencies and a real-exchange-rate value signal; execution cost models calibrated on intraday data; regime detection for the pairs sleeve; live paper-trading monitor with the committee's limits; for the bar engine, NinjaTrader's High fill resolution (signals on one series, fills on a finer one), a Monte Carlo over intrabar paths consistent with each bar, and the parity check against a real Strategy Analyzer export.

## Conventions

- Each project documents its purpose, inputs, outputs and exact run command, following the [project README template](docs/script-template.md).
- Notebooks tell, modules compute: a cell takes one step, the calculations are in the module of the topic and the figures in the module of `charts/` with the name of the notebook.
- Signals use only information available at the decision time; execution lags and transaction costs are explicit parameters, and tests check the absence of look-ahead.
- Parameters are chosen in sample and evaluated out of sample; the number of configurations tried is reported together with overfitting diagnostics.
- Simulations and bootstraps use a fixed, documented random seed.
- Market data is committed only when its license allows redistribution; otherwise, the repository provides the code to download it.
- Paths are relative to the repository root, and no credentials or confidential data are ever committed.

## Development workflow

Changes follow the [publishing workflow](docs/publishing.md). Every pull request runs the [CI workflow](.github/workflows/ci.yml): layout and lint of the code (`ruff.toml`), the Python tests on Python 3.10-3.12, the C++ tests with GCC and Clang and under sanitizers, and every Python notebook offline on synthetic data. The [`CLAUDE.md`](CLAUDE.md) file provides project instructions for [Claude Code](https://claude.com/claude-code), so that AI-assisted contributions meet the same standards.

## Disclaimer

The code is for research and education. Backtested results are hypothetical, ignore many real-world frictions and are not investment advice.

## License

Released under the [MIT License](LICENSE).

</div>

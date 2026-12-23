# Backtest engine: C++ strategy simulation and overfitting diagnostics for Python

<div align="justify">

A C++17 library exposed to Python with pybind11, used by the notebooks of this repository to research systematic strategies without look-ahead bias. The C++ core runs the backtests, the parameter grids and the resampling tests in parallel; the Python package adds estimation, statistics, portfolio construction, loaders for official data and independent reference implementations, which the tests compare with the engines.

## Map

| Module | Content | Notebook |
| :--- | :--- | :--- |
| [`data`](backtest_engine/data) | `fred`, `ecb`, `eia` and `platform`: one loader for each source; `markets`, `currencies` and `multi_asset`: the tables of the studies; `synthetic`: random data with the same functions; `cache`: downloaded files and their vintages | all |
| [`strategies`](backtest_engine/strategies) | `momentum`: rules with one or several look-backs and volatility targets | [trend](../../notebooks/trend_following/multi_asset_time_series_momentum.ipynb), [fund](../../notebooks/case_studies/multi_strategy_investment_committee.ipynb), [data snooping](../../notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) |
| | `kalman`: hedge ratio that changes over time, estimated by maximum likelihood; `pairs`: rules on the forecast error; `cointegration`: unit-root and cointegration tests | [pairs](../../notebooks/statistical_arbitrage/wti_brent_kalman_pairs.ipynb), [fund](../../notebooks/case_studies/multi_strategy_investment_committee.ipynb), [data snooping](../../notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) |
| | `currency_styles`: carry, momentum and value portfolios, uncovered interest parity | [currencies](../../notebooks/case_studies/fx_style_premia.ipynb), [data snooping](../../notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) |
| [`bars`](backtest_engine/bars) | `instruments`, `sessions` and `indicators`: contracts, trading days, indicators of the platform; `plans`: orders of the four strategies; `engine`: their simulation; `simulation`: random bars; `studies`: rules on index closes, optimism of the fills | [bars](../../notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb) |
| [`ninjatrader`](backtest_engine/ninjatrader) | `files`: bars and trade lists; `reconciliation`: our trades against those of the platform; `scripts`: strategies in C# with the parameters of the research | [bars](../../notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb) |
| [`futures`](backtest_engine/futures) | `contracts`: calendars and last trade dates; `rolls`, `returns` and `positions`: the contract held, what it earns, profit and margin; `panels`: tables of prices and their checks; `schwartz_smith`: the model used by the tests | [learning note](../../docs/learning/futures/futures_rolls_and_carry.md) |
| [`portfolio`](backtest_engine/portfolio) | `covariance`, `optimizer` and `allocation`: estimators, constrained problems, rules; `rebalance`: walk-forward backtest with drift and costs | [allocation](../../notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb) |
| | `controls`: volatility targeting and drawdown control; `risk`: contributions, value at risk, expected shortfall, stress tests; `fund`: the fund of the case study | [fund](../../notebooks/case_studies/multi_strategy_investment_committee.ipynb), [allocation](../../notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb) |
| [`evaluation`](backtest_engine/evaluation) | `metrics`: performance and bootstrap of the Sharpe ratio; `dependence`: long-run variances and block length; `criteria`: checks of a decision | all |
| | `overfitting`: probability of overfitting, deflated Sharpe ratio, effective number of trials; `snooping`: Reality Check, SPA and Romano-Wolf tests; `stability`: breaks and single episodes; `cross_validation`: purged splits | [data snooping](../../notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) and every search |
| [`reference`](backtest_engine/reference) | The engines written loop by loop in plain Python and NumPy | tests |
| [`charts`](backtest_engine/charts) | `style`, `elements`, one module with the figures of each notebook, `readme` | all |
| [`notebook`](backtest_engine/notebook.py) | Style, output folder and source of the data, set at the start of a notebook; timing of a call | all |

The engines are in [`cpp/`](cpp): `kalman.hpp`, `pairs.hpp`, `momentum.hpp`, `bars.hpp` and `overfitting.hpp` (combinatorial cross-validation and stationary bootstrap), with the random numbers in `random.hpp` and the threads in `parallel.hpp`.

## Requirements

- Python 3.10 or later (developed and tested with Python 3.11).
- A C++17 compiler:
  - Windows: Visual Studio 2019 or later, or the free *Build Tools for Visual Studio* with the "Desktop development with C++" workload;
  - macOS: Xcode Command Line Tools (`xcode-select --install`);
  - Linux: GCC 9 or later, or Clang 10 or later.
- Python dependencies: [`requirements.txt`](requirements.txt) (NumPy, SciPy, pandas, Matplotlib, pybind11, pytest, ipykernel).
- Development tools: [`requirements-dev.txt`](requirements-dev.txt): ruff, nbconvert, and statsmodels and scikit-learn as reference implementations for cross-check tests, which are skipped without them.
- Exact versions: [`requirements-lock.txt`](requirements-lock.txt) pins the two files above to versions that pass the test suite and execute every notebook (Python 3.11, Linux). CI installs it on Python 3.11 and the unpinned files on 3.10 and 3.12.
- For the standalone C++ tests and benchmarks: CMake 3.16 or later (Ninja optional).

## Usage

### Set-up (from the repository root)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/backtest_engine/requirements.txt
python -m pip install -e scripts/backtest_engine
```

For the exact environment used by CI, install `requirements-lock.txt` instead of `requirements.txt`. The last command compiles `cpp/bindings.cpp` into `backtest_engine._core`. Run it again after editing any C++ file.

### Visual Studio Code

1. Install the *Python*, *Jupyter* and *C/C++* extensions.
2. Open the repository folder and select the `.venv` interpreter (*Python: Select Interpreter*).
3. Open a notebook and choose the same environment as kernel (*Select Kernel*).
4. For C++ IntelliSense, add the include folders printed by `python -m pybind11 --includes` to the C/C++ configuration.

### Tests and data

```bash
python -m pytest tests/backtest_engine                           # validation suite
ruff check . && ruff format --check .                            # lint and layout (ruff.toml)
python -m backtest_engine.data                                   # optional: pre-download the official data
python -m backtest_engine.data --manifest                        # cached files and their vintages
python -m backtest_engine.charts.readme                          # charts of the README

# Standalone C++ tests (strict warnings; add -DBT_SANITIZE=address,undefined or =thread) and benchmarks
cmake -S scripts/backtest_engine/cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/cpp && ctest --test-dir build/cpp --output-on-failure
cmake -S scripts/backtest_engine/cpp -B build/cpp-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-release && build/cpp-release/core_bench
```

### Notebooks

| Notebook | Content |
| :--- | :--- |
| [`notebooks/statistical_arbitrage/wti_brent_kalman_pairs.ipynb`](../../notebooks/statistical_arbitrage/wti_brent_kalman_pairs.ipynb) | Cointegration of WTI and Brent, Kalman hedge ratio with maximum-likelihood hyperparameters, in-sample grid search and out-of-sample test, costs and execution lag, PBO, deflated Sharpe ratio and bootstrap, walk-forward re-estimation and adaptive z-score. |
| [`notebooks/trend_following/multi_asset_time_series_momentum.ipynb`](../../notebooks/trend_following/multi_asset_time_series_momentum.ipynb) | Time-series momentum with volatility targeting on currencies, energy and Treasuries; look-back choice, robustness heat map, in-sample selection, PBO, deflated Sharpe ratio, costs, horizon ensemble with a portfolio volatility target. |
| [`notebooks/case_studies/fx_style_premia.ipynb`](../../notebooks/case_studies/fx_style_premia.ipynb) | Currency style premia for a euro investor: excess returns of nine G10 currencies, Fama UIP regressions, carry, momentum and value portfolios after costs, crash risk against the VIX, volatility-targeted, variance-managed and VIX-filtered carry, a risk-balanced combination, 54-configuration grid with PBO and deflated Sharpe ratios, and a decision against criteria fixed in advance. |
| [`notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb`](../../notebooks/strategy_validation/data_snooping_and_multiple_testing.ipynb) | Reality Check, SPA and Romano-Wolf on the 228 configurations of the momentum, currency and pairs grids (full sample, in and out of sample), effective number of trials and the deflated Sharpe ratio, Monte Carlo size check with the grid's own correlation, costs, break tests, dependence on single episodes, block-length and benchmark robustness. |
| [`notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb`](../../notebooks/portfolio_construction/portfolio_construction_under_estimation_error.ipynb) | Eight allocation rules on an 11-asset futures-like universe (Treasuries, equities, currencies), walk-forward with costs at 10% ex-ante volatility: shrinkage intensity, exposures and Euler risk shares by asset class, leverage, validation on real data (no look-ahead, volatility calibration), performance by subperiod, break-even costs, realised expected-shortfall decomposition, crisis windows, 96-configuration robustness grid with SPA and Romano-Wolf against 1/N, episode dependence and the 2022 failure. |
| [`notebooks/case_studies/multi_strategy_investment_committee.ipynb`](../../notebooks/case_studies/multi_strategy_investment_committee.ipynb) | Investment-committee review of a fund combining the two strategies: volatility budgets, fund volatility cap, drawdown control, VaR/ES and VaR backtest, stress tests, deflated Sharpe ratio over all research trials, go/pilot/no-go decision and limits, generated memo. |
| [`notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb`](../../notebooks/bar_strategies/bar_strategies_and_ninjatrader.ipynb) | Bar strategies with the platform's execution model: the intrabar fill rules on a worked example; Donchian breakout and RSI(2) on daily bars with grids, PBO, deflated Sharpe ratio, SPA and Romano-Wolf; the turn-of-the-month and RSI(2) rules on official index closes (Nasdaq Composite since 1971, S&P 500) with in- and out-of-sample periods; the opening range breakout on 5-minute bars and a measurement of the optimism of stop fills at the stop price on a martingale; export of every rule as a NinjaScript strategy and reconciliation of the platform's trade list. |

Official data are downloaded by default. Set `BACKTEST_ENGINE_DATA_MODE=synthetic` before starting Jupyter to run offline on simulated data.

## Inputs

| Name | Format | Description |
| :--- | :--- | :--- |
| FRED `DCOILWTICO`, `DCOILBRENTEU` | CSV (`fredgraph.csv`) | WTI and Brent spot prices, USD per barrel, daily; source EIA. |
| FRED `DHHNGSP` | CSV | Henry Hub natural gas spot price, USD per million Btu, daily; source EIA. |
| FRED `DGS10` | CSV | 10-year Treasury constant-maturity yield, percent, daily; source Federal Reserve H.15. |
| ECB euro reference rates | ZIP with CSV | Units of foreign currency per euro, daily since 1999. |
| FRED `IR3TIB01{CC}M156N` (EZ, US, JP, GB, CH, SE, NO, CA, AU, NZ) and `IRSTCI01JPM156N` | CSV | OECD Main Economic Indicators: 3-month interbank rates, percent per year, monthly averages; Japanese call-money rate used before April 2002. |
| FRED `VIXCLS` | CSV | CBOE Volatility Index, daily close. |
| EIA API v2, NYMEX contracts 1-4: `RCLC1`-`RCLC4` (WTI), `EER_EPD2F_PE1_Y35NY_DPG`-`PE4` (NY Harbor ULSD), `EER_EPMRR_PE1_Y35NY_DPG`-`PE4` (RBOB), `RNGC1`-`RNGC4` (Henry Hub) | JSON | Daily settlement prices of the four nearest contracts (`data.eia.nearby_prices`); needs a free API key in the environment variable `EIA_API_KEY`. The prices originate from CME Group: they are cached locally and never committed. The loader's parser is tested; the download has not yet been run from the development environment, where `api.eia.gov` was not reachable, so the series identifiers are to be confirmed on the first download. |
| FRED `DGS2`, `DGS30`, `DTB3`, `NASDAQCOM`, `NIKKEI225`, `DEXUSEU`, `DEXUSUK`, `DEXJPUS`, `DEXSZUS`, `DEXCAUS`, `DEXUSAL` | CSV | Multi-asset universe (`data.multi_asset`): 2- and 30-year Treasury yields and the 3-month T-bill (Federal Reserve H.15), Nasdaq Composite and Nikkei 225 price indices, noon exchange rates (Federal Reserve H.10). The two equity indices are copyrighted by their publishers: they are cached locally and never committed. |
| Contract CSV (optional) | CSV with columns `date`, `contract`, `settle` | Licensed contract-level settlements (for example exported from a broker); read by `futures.panels.read_csv`, never committed. |
| FRED `NASDAQCOM`, `SP500` | CSV | Nasdaq Composite (since 1971) and S&P 500 (last ten years) daily closes, used by the bar-strategies notebook for the calendar and RSI rules; the indices are copyrighted by their publishers, cached locally and never committed. |
| NinjaTrader historical data (optional) | Text, `yyyyMMdd;open;high;low;close;volume` (daily) or `yyyyMMdd HHmmss;...` (intraday), stamped at the bar's close | The platform's own bars (*Tools > Historical Data > Export*), read by `ninjatrader.files.read_bars`; the notebook uses `data/ninjatrader/daily.Last.txt` and `intraday.Last.txt` when present, synthetic bars otherwise. Vendor-licensed, never committed. |
| NinjaTrader Strategy Analyzer trade list (optional) | CSV (Trades tab, *Export*) | Read by `ninjatrader.files.read_trades` and matched with the Python trades by `ninjatrader.reconciliation.reconcile`. |

Downloads are cached in `data/raw/fred/`, `data/raw/ecb/` and `data/raw/eia/`, which Git ignores; `BACKTEST_ENGINE_DATA_DIR` changes the cache folder.

**Data vintages.** Official series are revised and extended after publication, so every download also writes `<file>.vintage.json` next to the cached file:

- retrieval time in UTC;
- source URL, with API keys and tokens replaced by `***`;
- size and SHA-256 of the bytes.

`data.manifest()` (or `python -m backtest_engine.data --manifest`) lists every cached file with its vintage. It flags files that no longer match their record, and files cached before vintages were recorded; for those it shows the file's modification time. EIA and Federal Reserve data are in the public domain and ECB statistics may be reused with acknowledgement; the data are downloaded rather than committed so that their source and vintage remain explicit.

## Outputs

| File | Description |
| :--- | :--- |
| `outputs/wti_brent_pairs/*.png` | Prices, rolling cointegration, hedge ratio, grid search, overfitting and robust-variant figures. |
| `outputs/time_series_momentum/*.png`, `variant_returns.csv` | Universe, baseline performance, robustness heat map, overfitting and ensemble figures; daily returns of the variants. |
| `outputs/fx_factors/*.png` | Cumulative style returns and the in-sample versus out-of-sample scatter of the configuration grid. |
| `outputs/strategy_validation/*.png` | Null distribution of the best t-statistic, sorted t-statistics with stepdown and Bonferroni thresholds, episode dependence. |
| `outputs/portfolio_construction/*.png` | Correlation matrix, stock-bond correlation and volatilities, shrinkage intensity, exposures and risk shares by asset class, leverage, growth of 1, drawdowns and the robustness grid. |
| `outputs/investment_committee/*.png`, `memo.md` | Fund performance figures and the committee memo generated from the results. |
| `outputs/bar_strategies/*.png` | Data, fill-path example, breakout baseline and grid, turn-of-month and opening-range figures of the bar-strategies notebook. |
| `outputs/ninjatrader/*.cs`, `*.Last.txt`, `*.csv` | NinjaScript strategies with the notebook's parameters, the bars used in the platform's import format and the Python trade list (their sources, with the defaults of the library, are in `scripts/ninjatrader_strategies/`). |
| `docs/figures/*-light.png`, `*-dark.png` | README charts drawn by `python -m backtest_engine.charts.readme` (official data; `--synthetic` offline); the only generated files committed. |

## Method

**Timing and look-ahead.** Every signal is computed from prices up to the close of day $t$. Positions decided at that close are held from the close of $t + \text{lag}$ (default lag 1), so the first return they earn is from $t + \text{lag}$ to $t + \text{lag} + 1$. Tests check that changing future prices never changes earlier signals, positions or returns.

**Kalman filter** (`cpp/kalman.hpp`): $y_t = \alpha_t + \beta_t x_t + e_t$, $(\alpha_t, \beta_t)$ a random walk with covariance $\delta/(1-\delta)\thinspace I$ (Chan, 2013), $e_t \sim N(0, V_e)$, diffuse start ($10^4 I$). Outputs the one-step-ahead forecast error $e_t$ and variance $S_t$, the filtered state and the Gaussian log-likelihood; $(\delta, V_e)$ are estimated by maximum likelihood (`strategies.kalman.fit`): the log-likelihood, a sum over the one-step forecast errors (Harvey, 1989, section 3.4), is differentiated along the recursion of the filter (Kitagawa, 2020), so that one pass gives its exact gradient in $\ln\frac{\delta}{1-\delta}$ and $\ln V_e$ and the expected information matrix. The matrix is the first metric of a BFGS search, which needs 10 to 15 passes on the WTI-Brent samples.

**Pairs trading** (`cpp/pairs.hpp`): signal $z_t = e_t/\sqrt{S_t}$; enter short (long) the spread when $z_t > \text{entry}$ ($z_t < -\text{entry}$), exit when $z$ returns within $\pm\text{exit}$, stop-loss at $|z| \ge \text{stop}$ (then no new entry until $|z| < \text{entry}$). A unit spread is +1 unit of $y$ and $-\beta$ units of $x$, with $\beta$ frozen at entry. P&L is in price units: $\text{pnl} _ t = u^y_{t-1}\Delta y_t + u^x_{t-1}\Delta x_t - c\thinspace(|\Delta u^y_t| + |\Delta u^x_t|)$ with $c$ the cost per unit traded.

**Time-series momentum** (`cpp/momentum.hpp`): $w_{t,i} = \operatorname{sign}(P_{t,i}/P_{t-L,i} - 1)\min(\sigma^\ast/\hat\sigma_{t,i}, \ell_{\max})/N_t$, with $\hat\sigma$ the square root of an exponentially weighted mean of squared daily returns, annualised with 252 days (centre of mass `com`, so that $\lambda = \text{com}/(\text{com}+1)$ per day); an asset needs $\max(L, 2\thinspace\text{com})$ returns of history. Portfolio return $R_t = \sum_i h_{t-1,i} r_{t,i} - c \sum_i |h_{t,i} - h_{t-1,i}|$ with proportional cost $c$. Missing or non-positive prices give a zero return (the notebooks carry prices forward over holidays for at most five days).

**Horizon ensemble and portfolio volatility target** (`cpp/momentum.hpp`, `strategies.momentum`): the signal of each asset is the average of the signs of its returns over several look-backs (a value in $[-1, 1]$), sized as above; an asset needs $\max(L_{\max}, 2\thinspace\text{com})$ returns. With a portfolio target $\sigma^\ast_p$, the weights decided at the close of $t$ are multiplied by $\min(\sigma^\ast_p/\hat\sigma_{p,t}, s_{\max})$, where $\hat\sigma_{p,t}$ is the EWMA volatility (centre of mass `portfolio_com`) of the unscaled portfolio return up to $t$ (factor 1 until twice `portfolio_com` observations are available); the scaled weights go through the same lag and cost accounting.

**Walk-forward Kalman and adaptive z-score** (`strategies.kalman`): for each calendar year $Y$ the hyperparameters are estimated by maximum likelihood on all data up to the end of $Y-1$ and the filter is run with them; only the signals of year $Y$ are kept. The adaptive z-score divides the forecast error by the square root of an EWMA of past squared errors (half-life 60 days, data up to $t-1$).

**Portfolio risk controls** (`portfolio.controls`, `portfolio.risk`): volatility targeting multiplies the return of day $t$ by $\sigma^\ast/\hat\sigma_{t-1}$ (optionally capped), with $\hat\sigma$ estimated on the stream itself or on the P&L of a permanently open unit position (for strategies that are often flat); drawdown control applies step multipliers when the drawdown at $t-1$, from the all-time or rolling peak of the controlled curve, exceeds given thresholds; historical VaR and ES use overlapping compounded $h$-day returns, normal VaR/ES the sample moments; the rolling one-day 99% historical VaR over 250 days is backtested with the Basel traffic light (green 0-4, yellow 5-9, red 10 or more exceptions in 250 days).

**CSCV and PBO** (`cpp/overfitting.hpp`): the $T \times N$ matrix of strategy returns is cut into $S$ blocks (the oldest observations that do not fill a block are dropped); for each of the $\binom{S}{S/2}$ choices of in-sample blocks, the best in-sample Sharpe ratio is located and its out-of-sample relative rank $\bar\omega$ (ties averaged) is turned into $\lambda = \ln(\bar\omega/(1-\bar\omega))$. PBO is the share of $\lambda \le 0$ (Bailey, Borwein, Lopez de Prado and Zhu, 2017). The sums over every subset of the first and of the last $S/2$ blocks are tabulated once, so that each combination costs one addition per moment and strategy, and the combinations run in parallel.

**Stationary bootstrap** (`cpp/overfitting.hpp`): blocks with geometric lengths (mean `mean_block`) starting at uniform positions, with wrap-around (Politis and Romano, 1994); each replicate has its own random stream, so results do not depend on the number of threads. The sum of a block is the difference of two rows of cumulative sums, taken of the deviations from the means so that no accuracy is lost: a replicate costs one subtraction per block and series instead of one addition per observation and series.

**Statistics** (`evaluation.overfitting`, `strategies.cointegration`): probabilistic and deflated Sharpe ratios (Bailey and Lopez de Prado, 2012, 2014) with the expected maximum Sharpe ratio of $N$ trials $\sqrt{V}\thinspace[(1-\gamma)\Phi^{-1}(1-1/N) + \gamma\Phi^{-1}(1-1/(Ne))]$; ADF test with AIC lag selection and Engle-Granger test with the critical values of MacKinnon (2010); AR(1) half-life. The 10-year Treasury total return index reprices a constant-maturity par bond daily and accrues its coupon over calendar days.

**Currency factors** (`strategies.currency_styles`): month-end ECB spot rates $S$ (euros per unit of currency) and OECD 3-month rates $i$; monthly log excess return $rx_{c,t+1} = \ln(1 + i_{c,t}/1200) - \ln(1 + i_{EUR,t}/1200) + \Delta\ln S_{c,t+1}$ (covered interest parity approximates a one-month forward). Signals known at the end of month $t$: interest differential (carry), cumulative excess return over $L$ months skipping $k$ (momentum), $\ln$ of the average spot rate around 60 months earlier minus $\ln S_t$ (value proxy, nominal). Euro-neutral portfolios, long the $n$ highest and short the $n$ lowest signals with equal or demeaned-rank weights, held over month $t+1$; costs proportional to turnover, entries included. Newey-West (Bartlett) standard errors; Fama regressions of $\Delta\ln S_{t+1}$ on $(i_{EUR} - i_c) _ t$ by currency and pooled with currency intercepts (standard errors clustered by month with Newey-West lags); volatility scaling by trailing volatility and variance management by the realised variance of daily spot returns in the previous month (Moreira and Muir, 2017).

**Futures contracts** (`futures`; learning note [`docs/learning/futures/futures_rolls_and_carry.md`](../../docs/learning/futures/futures_rolls_and_carry.md)):

- **Calendar:** last trade dates follow the NYMEX rules (CL: 3 business days before the 25th of the prior month, counted from the preceding business day when the 25th is a holiday or weekend; HO and RB: last business day of the prior month; NG: third-last business day), with a US exchange-holiday calendar (NYSE rules, Good Friday from the Gregorian Easter).
- **Roll schedule:** the contract held after the close of $t$ is the `nearby`-th contract whose roll date (`days_before` business days before its last trade date) is after $t$. It depends only on the calendar, so it cannot look ahead.
- **Returns and series:** the position held since $t-1$ earns $\Delta F_t = F^{c(t-1)} _ t - F^{c(t-1)} _ {t-1}$ and the excess return $r_t = \Delta F_t / F^{c(t-1)} _ {t-1}$ (NaN when the base price is not positive). Continuous series are unadjusted, difference-adjusted ($A_t = P_t + \sum_{s>t} g_s$) or ratio-adjusted ($R_t = P_t \prod_{s>t}\rho_s$), anchored at the end or, point in time, at the start. Their daily changes and ratios equal $\Delta F_t$ and $1 + r_t$ exactly.
- **Roll yield and carry:** the log return splits into the log change of the unadjusted series and the roll yield $-\ln\rho_s$. Carry is the annualised log slope between two nearby contracts.
- **P&L:** P&L of integer contract positions is marked to market daily, with a cost per contract traded (a roll trades twice).
- **Data validation:** structural checks of a contract panel, and a pooled test that a nearby panel switches contracts on the calendar dates.

**Schwartz-Smith model** (`futures.schwartz_smith`): $\ln S = \chi + \xi$, with an Ornstein-Uhlenbeck short-term factor and a Brownian long-term factor (Schwartz and Smith, 2000).

- It gives closed-form futures prices $\ln F = e^{-\kappa\tau}\chi + \xi + A(\tau)$, the Samuelson volatility term structure, and the expected excess return $e^{-\kappa\tau}\lambda_\chi + \lambda_\xi$ (exact also over finite horizons).
- Simulation is exact.
- It is used only to validate the futures layer, never as evidence about real markets.

**Strategy validation** (`evaluation`, `cpp/overfitting.hpp`; learning note [`docs/learning/statistics/data_snooping_and_multiple_testing.md`](../../docs/learning/statistics/data_snooping_and_multiple_testing.md)):

- **Setting:** for $K$ strategies with performance $d_{t,k}$ relative to a benchmark, the rows are resampled jointly by the stationary bootstrap (C++; stream $(seed, b)$ for replicate $b$), with the mean block length of Politis and White (2004, corrected 2009). $\hat\omega_k^2 = \hat\gamma_0 + 2\sum_i \kappa(T,i)\hat\gamma_i$ is the exact bootstrap variance of $\sqrt T \bar d_k$.
- **Reality Check (White, 2000):** $\max_k \sqrt T \bar d_k$ against $\max_k \sqrt T(\bar d^\ast_k - \bar d_k)$.
- **SPA (Hansen, 2005):** studentised and recentred, with lower, consistent and upper $p$-values.
- **Romano-Wolf stepdown:** adjusted $p$-values from the running maximum over $i$ of the share of replicates with $\max_{l \ge i} t^\ast_{(l)} \ge t_{(i)}$ (Romano and Wolf, 2005, 2016).
- **Effective number of trials:** the number of independent normal trials with the same expected maximum as the bootstrap $\max_k t^\ast_k$, used in the deflated Sharpe ratio next to the raw count.
- **Break test:** Andrews (1993) sup-Wald for a break in the mean with Newey-West variance and a simulated null.
- **Episode dependence:** Sharpe ratio after removing the best or worst periods.
- **Purged cross-validation:** purged and embargoed k-fold and combinatorial purged splits (Lopez de Prado, 2018).

**Portfolio construction** (`portfolio.covariance`, `portfolio.allocation`, `portfolio.rebalance`, `data.multi_asset`; learning note [`docs/learning/portfolio/portfolio_construction.md`](../../docs/learning/portfolio/portfolio_construction.md)):

- **Covariance:** sample; EWMA with a half-life; Ledoit-Wolf shrinkage towards the scaled identity (2004a, equal to scikit-learn's estimator) or the constant-correlation matrix (2004b), with the estimated optimal intensity $\delta = \max(0, \min(1, (\hat\pi - \hat\rho)/(\hat\gamma T)))$.
- **Rules** (fully invested, long only unless stated): 1/N; inverse volatility; risk budgeting and ERC by Spinu's (2013) convex problem, solved on the correlation matrix by damped then pure Newton steps; minimum variance, maximum diversification and maximum Sharpe; mean-variance with a budget multiplier; Bayes-Stein means (Jorion, 1986). Minimum variance, maximum diversification and maximum Sharpe maximise the same ratio $m'w/\sqrt{w'\Sigma w}$, with $m$ equal to one, to the volatilities $\sigma$ and to the expected returns $\mu$, and share one solver.
- **Exact solutions under constraints:** the closed form $\Sigma^{-1}m$ when no bound binds; long only, non-negative least squares, $\min_{z \ge 0}\Vert L'z\Vert^2 + (s'z - 1)^2$ with $C = LL'$ the correlation matrix and $s \propto m/\sigma$ (Lawson and Hanson, 1974), and cash when no $m_i$ is positive; with a weight cap or long-short bounds, the point of the mean-variance frontier where $x\thinspace m'w = w'\Sigma w$ ($x$ the risk tolerance), found by Newton steps kept in a bracket. Mean-variance problems with binding bounds are solved by an active-set method that stays within the bounds and never lowers the objective.
- **Risk decomposition:** Euler contributions to volatility, $w_i(\Sigma w) _ i/\sigma_p$, and to expected shortfall from scenarios, $-E[w_i r_i \mid \text{tail}]$ (Tasche, 2000); both sum exactly to the total.
- **Walk-forward rebalancing:** decisions on the last trading day of each complete period with the last $L$ returns, execution `lag` days later, weights drifting with returns between trades, cost $\sum_i c_i|\Delta w_i|$ per trade, optional ex-ante volatility target with a leverage cap, and the break-even cost multiple against a benchmark.
- **Universe:** daily excess returns of Treasury total-return proxies (from constant-maturity yields), two equity price indices and six currency forwards (spot return plus the interest differential known at the time: the interbank rates of the previous month), on the US business-day calendar.

**Bar engine and platform export** (`cpp/bars.hpp`, `bars`, `ninjatrader`; learning note [`docs/learning/execution/bar_strategies_and_platform_export.md`](../../docs/learning/execution/bar_strategies_and_platform_export.md)):

- **Order plan:** one row per bar decided at its close and working during the next bar: entry type (market, stop, limit), price and contracts per side, protective stop price, target price, stop offset from the fill (fixed at entry), and market-exit flags per side.
- **Fills** (NinjaTrader 8, `Calculate.OnBarClose`, Standard order fill resolution): market at the open; stop at the stop price when the range reaches it, at the open when the bar opens beyond it; limit and target at the limit price once the bar trades through it (on touch with `limit_on_touch`), at the open when it opens beyond it. Within the bar the price is assumed to move $O \to H \to L \to C$ when $H - O < O - L$ and $O \to L \to H \to C$ otherwise; on each segment the working orders whose prices lie ahead fill in order of distance, exits before entries at equal prices, and a bracket attached to an entry filled on the segment can fill on its remainder. Slippage in ticks applies to market and stop fills; commissions per contract and side; one entry per direction, an opposite entry reverses; optional exit at the close of the session's last bar.
- **Protective stop:** on the entry bar the offset stop when given (the platform attaches one setting at entry), else the price stop; afterwards the tighter of the two, as a NinjaScript that re-submits `SetStopLoss` each bar does.
- **Accounting:** $\text{pnl} _ t = m\thinspace(h_t C_t - h_{t-1} C_{t-1} - \sum_i q_i f_i) - c \sum_i |q_i|$ with $m$ the point value, $h$ the position, $(q_i, f_i)$ the signed contracts and prices of the fills of bar $t$ and $c$ the commission; the sum over closed trades equals the sum over bars. Trades carry entry and exit bars and prices, P&L, commission, exit reason and path-consistent MAE/MFE.
- **Strategies** (`bars.plans`): Donchian breakout (buy stop one tick above the $N$-bar highest high, sell stop one tick below the lowest low, stop $k$ ATR from the fill as an integer number of ticks, then the tighter of that stop and the $M$-bar channel, reversal on the opposite breakout, contracts sized to a currency risk at the stop); RSI(2) mean reversion (market entry when the close is above its 200-bar average and RSI(2) below a level, exit above the 5-bar average, optional short side); opening range breakout (first-bar direction, stop at the first bar's extreme, target as an R multiple of the close-to-stop distance, exit on session close); turn of the month (long from the open of the $b$-th weekday before the month end, found by counting weekdays, to the open after the $a$-th trading day of the new month). Indicators reproduce the platform's own (SMA, MAX and MIN with running windows during the warm-up, Wilder's ATR with an expanding average, RSI seeded with the simple average); order prices are rounded to the tick grid half away from zero and protective levels are kept one tick beyond the close.
- **NinjaTrader bridge:** readers and writers of the platform's historical-data text files (daily and intraday, stamped at the bar's close), a tolerant parser of the Strategy Analyzer trade list (separator sniffed, currency formatting and regional time formats), a reconciliation that matches trades by side and entry time within a tolerance and reports price, quantity and profit differences, and the NinjaScript (C#) strategies of `scripts/ninjatrader_strategies/`, written with the researched parameters as defaults.

**Random numbers**: xoshiro256** with SplitMix64 seeding (portable across compilers). The notebooks fix `SEED` for the bootstrap; the Schwartz-Smith simulations use NumPy's PCG64 with fixed seeds.

## Verification

Run `python -m pytest tests/backtest_engine` from the repository root (about 35 seconds). The tests are in the folders of the modules that they check. Main checks:

| Check | Tolerance and justification |
| :--- | :--- |
| Kalman filter C++ vs NumPy reference, including a missing observation | relative $10^{-9}$ (same recursion, rounding only) |
| Kalman filter with no state noise and diffuse prior vs OLS | relative $10^{-6}$ (recursive least squares) |
| Gradient of the Kalman log-likelihood vs finite differences, with a missing day; expected information vs the curvature | relative $10^{-5}$; 25% (sampling noise) |
| Maximum-likelihood hyperparameters: no change of 10% and no point of a 25 x 21 grid gives a higher likelihood, with and without missing days; prices without observation noise | exact; $\delta$ within 15% (standard error 4%) |
| Pairs backtest C++ vs Python reference for lags 0, 1, 3, with and without stop-loss | $10^{-12}$ |
| Hand-computed round trip; stop-loss re-arming; cost accounting identity | exact / relative $10^{-10}$ |
| Grid results equal single backtests | $10^{-12}$ |
| Momentum C++ vs Python reference with missing data, lags 0-2 | relative $10^{-12}$ |
| Constant-growth asset: leverage and return in closed form; leverage cap | relative $10^{-10}$ |
| Momentum ensemble C++ vs Python reference, with and without the portfolio volatility target | relative $10^{-11}$ |
| Ensemble with a single look-back and no portfolio target equals the single-horizon backtest | relative $10^{-12}$ |
| Portfolio volatility target: realised volatility of a 6-asset synthetic portfolio | within 20% of the 10% target (EWMA targeting is approximate) |
| Volatility targeting of a stream and of an intermittent strategy (unit-risk sizing) | within 15% and 10% of the target |
| Walk-forward Kalman: yearly estimates use only earlier years; adaptive z-score has unit dispersion | exact equality under future shocks; standard deviation within 10% of 1 |
| Drawdown control on hand-computed paths (all-time and rolling peak); VaR/ES on a uniform grid and on normal samples; rolling VaR window; traffic-light zones; stress-window returns | exact / $10^{-12}$; 1-1.5% for normal quantiles with 400,000 draws |
| Drawdown control vs its definition on 1,500 fat-tailed returns; 5-day VaR vs a loop over overlapping compounded returns | $10^{-12}$ |
| No look-ahead: shocking future prices leaves past signals, positions and returns unchanged (Kalman, pairs, momentum, ensemble with portfolio target, walk-forward, adaptive z, volatility targeting) | exact equality |
| CSCV C++ vs `itertools` reference | relative $10^{-12}$ |
| PBO without skill (40 noise datasets) | mean within $0.5 \pm 0.1$ (standard error about 0.027) |
| PBO with one dominant strategy | below 0.05 |
| Bootstrap Sharpe dispersion vs Lo (2002) i.i.d. formula | within 10% |
| Bootstrap and CSCV reproducibility with 1 and 4 threads | bitwise equality |
| Expected maximum Sharpe of 1,000 trials vs simulation | 0.05 |
| ADF and Engle-Granger statistics vs statsmodels (when installed) | relative $10^{-10}$ |
| ADF lag selection and statistic vs one regression per lag; the statistic does not depend on the level and the scale of the series | relative $10^{-8}$ |
| Currency excess returns and cross-sectional weights on hand-computed examples (sides, ties, missing signals, rank weights) | exact |
| Cross-sectional weights vs a loop over the dates, with ties and missing signals | exact / $10^{-12}$ |
| Currency signals and volatility scaling: future shocks leave earlier values unchanged; momentum skips the current month; value averages the intended window | exact equality |
| Currency portfolio timing (weights at $t$ earn month $t+1$) and cost accounting including entries | exact |
| Newey-West with zero lags equals White standard errors; coefficients equal OLS | relative $10^{-12}$ |
| Realised variance of daily spot returns under the previous month's weights; variance management uses the previous month | exact |
| Fama regression on simulated data where uncovered interest parity holds | pooled slope within 0.05 of 1 |
| MacKinnon critical values vs statsmodels (when installed) | relative $10^{-12}$ |
| Futures calendar: published last trade dates (WTI May 2020: 21 April; June 2020: 19 May, moved by Memorial Day), Good Friday, Juneteenth and weekend observance rules | exact |
| Nearby contracts and roll schedules on hand-checked dates (expiring contract kept on its last trade date; roll `days_before` business days earlier) | exact |
| Ratio-adjusted ratios equal tradable returns; difference-adjusted changes equal price changes; for both anchors; unadjusted series differs only on roll dates | $10^{-13}$ / $10^{-11}$ |
| Start-anchored series are point in time (appending data leaves history unchanged); end-anchored ones are not | relative $10^{-12}$ |
| No look-ahead: shocking future contract prices leaves earlier returns unchanged | exact equality |
| Log return = price move + roll yield; roll yield negative in contango | $10^{-14}$ |
| Without risk premia and uncertainty a rolled futures position earns exactly zero while the spot drifts | $10^{-13}$ |
| Negative prices: P&L defined, percentage return undefined; ratio adjustment refuses; P&L refuses to mark a position without a price; roll trades counted twice | exact |
| Daily P&L of integer contracts equals multiplier x difference-adjusted changes | $10^{-8}$ currency units |
| Nearby panel round trip; calendar-alignment test separates the true calendar from one shifted by a day | exact; $t > 5$ and $t < -5$ |
| Schwartz-Smith: exact transition moments; futures price = risk-neutral expectation of the spot; expected gross return and martingale property without premia; Samuelson volatility term structure | 4 Monte Carlo standard errors (Type I error about $6\times10^{-5}$); 1% for covariances and volatilities with 200,000-400,000 draws |
| Whole pipeline (CL calendar, roll schedule, tradable returns, 200 paths of four years) earns the closed-form risk premium of the contracts actually held | within 4 standard errors, with the premium more than 8 standard errors from zero (power check) |
| Joint bootstrap: means equal those of the returned index streams; identical with 1 and 4 threads; block starts at rate $1/L$; the refactored Sharpe bootstrap is bitwise unchanged | exact; 2% |
| Bootstrap variance formula vs 20,000 C++ replicates (AR(1), block lengths 1, 5, 25); i.i.d. case | 5%; exact |
| Politis-White block length on AR(1) vs the closed form $(2\rho/(1-\rho^2))^{2/3}T^{1/3}$ | 25% ($T$ = 20,000) |
| Size: 20 null strategies, naive test rejects in more than 45% of 150 samples, Reality Check and SPA below 10% (nominal 5%) | binomial s.d. 1.8% |
| Power: SPA detects one skilled strategy ($t \approx 4.5$) in more than 90% of samples; 50 poor, volatile strategies destroy the Reality Check's power but not SPA's | Monte Carlo |
| Romano-Wolf: family-wise error below 10% in 100 null samples; more discoveries than Bonferroni under correlation (84 vs 20 over 10 samples); monotone adjusted p-values | Monte Carlo |
| Effective trials: 1 for identical, $m$ for $m$ groups of identical, $K$ for independent trials; expected-maximum formula within 2% of the exact value; DSR with an effective count | 1-10% |
| Break test: simulated critical values vs Andrews (1993) (7.12, 8.68, 12.16); size; detection and dating of a planted break | 4%; below 12%; exact |
| Purged cross-validation: no training label overlaps a test label span, embargo respected, folds partition the sample, $C(N-1,k-1)$ test appearances and $\phi$ paths | exact |
| Ledoit-Wolf identity target vs scikit-learn; constant-correlation target vs a loop-by-loop transcription of the paper | relative $10^{-12}$ |
| Shrinkage lowers the Frobenius loss when the target suits the truth (paired over 200 samples of $T$ = 60, $N$ = 20); the intensity vanishes with $T$ = 20,000 | paired $t > 4$; below 20% of the small-sample mean |
| Minimum variance: closed form; long-only KKT conditions on a covariance whose unconstrained solution shorts | relative $10^{-12}$; $10^{-6}$ |
| ERC: equal risk contributions (also on a daily-scale covariance with a 0.95-correlated pair), budgets, scale invariance, ERC = inverse volatility for two assets or uncorrelated assets, $\sigma_{mv} \le \sigma_{ERC} \le \sigma_{1/N}$ | relative $10^{-9}$ to $10^{-10}$ |
| Maximum Sharpe: closed form and scale invariance; long-only KKT; not beaten by 50,000 random long-only portfolios; weight caps; cash without a positive mean | $10^{-12}$; $10^{-6}$; $10^{-9}$ |
| Maximum diversification beats 1/N, inverse volatility, ERC and minimum variance on the diversification ratio; mean-variance with infinite risk aversion is minimum variance; Bayes-Stein intensity limits | $10^{-10}$; $10^{-8}$; exact |
| Minimum variance, maximum diversification, maximum Sharpe and mean-variance vs the enumeration of every set of binding bounds: strongly correlated assets, long only and long-short, five caps | $10^{-9}$ |
| Mean-variance with 8, 20 and 40 assets: equal marginal utility between the bounds, lower at the lower bound, higher at the cap | relative $10^{-9}$ |
| Equal expected returns give minimum variance and returns proportional to volatility give maximum diversification; infeasible caps are rejected | $10^{-12}$ |
| Euler contributions sum to the total; Gaussian ES at 97.5% equals $2.338\sigma_p$ and its shares equal the volatility shares (40,000 scenarios) | relative $10^{-12}$; 3% |
| Walk-forward rebalancing: decision on the window ending at the decision date, trade at $d$ + lag, first return the day after, incomplete last month dropped; drift, turnover and per-asset costs; identical assets trade once; exact ex-ante volatility target and leverage cap; break-even multiple | exact; $10^{-12}$; $10^{-10}$ |
| Walk-forward rebalancing vs a plain daily recursion, for lags of 0, 1 and 30 days (overlapping decisions), with and without a volatility target; the first decision needs a full window | $10^{-13}$ |
| Multi-asset universe: every accrual uses the rate known at the time; simulated returns have plausible Sharpe ratios, volatilities and correlations; prices are carried over gaps of at most five days | $10^{-5}$ relative; exact |
| No look-ahead in rebalancing: shocking returns after a date leaves earlier targets and daily results unchanged (also on the real data in the notebook) | exact equality |
| Bar engine C++ vs Python reference on random order plans mixing every order type, bracket, offset, exit flag and session close, with and without fill on touch (P&L, positions, trades, MAE/MFE, fills) | $10^{-12}$; every exit reason occurs |
| Fill rules on hand-built bars: market fills at the next open with slippage; stop at its price or at a gapped open, unfilled when not reached; limit needs a trade through unless on touch; the open decides whether the stop or the target of the same bar fills; a target at the high fills only on touch; a held stop gapped at the open; offset stop on the entry bar, tighter stop afterwards; session close at the last bar's close; reversal at one fill; second entry in the same direction ignored | exact |
| Per-bar P&L identity: sum of trade P&L equals sum of bar P&L; commissions equal twice the contracts traded; MAE/MFE never below the realised loss/gain; parallel grid equals single runs and is thread invariant; argument validation | $10^{-6}$ currency; exact |
| NinjaTrader-exact indicators against their definitions (running SMA, MAX with the current bar, Wilder ATR recursion, RSI seed and smoothing, RSI 100 on monotone input); tick rounding half away from zero | exact / $10^{-12}$ |
| Sessions from close-stamped intraday bars, session start after midnight, regular-session filter, first bar of each session | exact |
| Sessions follow the wall clock across a change to daylight saving time; invalid bars are rejected; the turn-of-month plan vs a count of the weekdays day by day, with random holidays | exact |
| Plans without look-ahead: shocking bars after a date leaves earlier plan rows and P&L unchanged for all four strategies; breakout orders on the correct side of the close, on the tick grid, warm-up equal to the platform's `BarsRequiredToTrade`, losses at the ATR stop bounded by the offset plus slippage unless the exit bar gapped; RSI signals equal their definition, long only; turn-of-month entries at the last weekday's open (or the second bar after a holiday) and exits at the fourth trading day's open; opening range: one trade per session from the second bar's open, flat at the close, stop and target at the specified prices | exact |
| Power and fill optimism: breakout earns a Sharpe ratio above 1 on strongly trending synthetic bars and reverses when the exit channel is wider than the entry channel; opening range breakout detects a synthetic intraday momentum (Sharpe higher by more than 1); on a martingale its net profit falls with slippage and with a finer intrabar path | fixed seeds |
| NinjaTrader files: daily and intraday export round trip (formats, close stamps, duplicates, tick files rejected); currency parsing of profits; Strategy Analyzer trade list in the platform's format parsed and reconciled with our trades (all matched, one altered exit price detected, a dropped trade reported) | exact |
| NinjaScript strategies: every parameter of a plan has a property with the same default; other defaults, slippage and fill settings change only their lines; braces balanced | exact |
| Long-run variance of an AR(1) and its default lags; Newey-West error of a mean; pooled parity regression with errors clustered by month | 3%; relative $10^{-12}$ |
| Fund of the case study: volatility of the sleeves against their budget, cap that never raises the exposure, relative value that does not see the future | 20%; exact |
| Synthetic loaders: the same functions and arguments as the official ones | exact |
| Charts: palette (contrast, colour-vision deficiency), text that fits, labels that do not overlap, both modes at the published size; documentation: justified text, tables, and formulas that GitHub does not alter | exact |

## C++ unit tests and sanitizers

**Tests.** The engines are header-only, so [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt) also compiles them without Python. It uses `-Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast -Wnull-dereference -Wdouble-promotion -Werror` (`/W4 /WX` with MSVC) and bounds-checked standard containers outside Release builds. [`cpp/tests/test_core.cpp`](cpp/tests/test_core.cpp) runs 14,465 checks without any test framework:

| Check | Tolerance |
| :--- | :--- |
| SplitMix64 and xoshiro256** against the published reference outputs | exact |
| Uniform and normal variates: range, mean, variance, 5% two-sided tail frequency (10^6 draws) | 4 standard errors |
| `parallel_for`: same result for 1, 3 and 8 threads; an exception in a task is rethrown; zero tasks | exact |
| Kalman filter against the textbook 2 x 2 matrix recursion (predictions, errors, variances, filtered states, log-likelihood) | relative $10^{-9}$ |
| Kalman filter without state noise equals ordinary least squares; missing observations; argument validation | $10^{-6}$; exact |
| Kalman log-likelihood with gradient and expected information vs the filter and its central differences, with a missing day and a burn-in; argument validation | relative $10^{-10}$, $10^{-5}$, $10^{-6}$; exact |
| Pairs trading rules (entry, exit, stop-loss, block until \|z\| < entry), execution lag and P&L accounting with costs | exact; $10^{-12}$ |
| Pairs grid equals single backtests for every filter, threshold and lag; thread invariance | exact |
| Momentum: return = held weights x returns - cost x turnover, gross exposure within the leverage cap, lag shifts weights only, grid = single backtests | $10^{-12}$; exact |
| Momentum signal at its limits: zero trend, warm-up, missing price at the end and at the start of the look-back, leverage cap | exact |
| Stationary bootstrap: identical for 1 and 4 threads, replicate means = means of the index stream, block-start rate $1/L$, $L = 1$ i.i.d., huge $L$ circular | exact; 4 standard errors |
| CSCV: number of combinations, PBO 0 for a dominant strategy, thread invariance, argument validation | exact |
| CSCV vs its definition written out over all combinations, with ties, idle strategies and observations that do not fill a block | $10^{-12}$ |
| Bar engine: market, stop and limit fills with slippage and gaps, intrabar path (stop or target first), fill on touch, session close, side-specific market exits, trade and bar P&L identity and commissions on 2,000 random bars, parallel grid equal to single runs and thread invariant, argument validation | exact; $10^{-6}$ |

**Mutation check.** Deliberate bugs were injected one at a time, 45 in the C++ engines and 208 in the Python package, and each makes the tests fail:

- **Engines:** wrong terms in the gradient and in the information of the likelihood; a tenfold state noise; stops that do not block new entries, exits on the wrong side, costs charged on one leg; a look-back or a warm-up shorter by a day, a lag that is ignored, a cap that is not applied; bootstrap blocks that do not wrap around or do not restart; combinations, ties or strategies ranked wrongly in CSCV; bars skipped although a stop, a target or the end of the session is reached.
- **Python:** bounds that are not checked, assets that never leave a bound, a search along the wrong side of the frontier; weights that do not drift, decisions a day early or with tomorrow's return, costs on the target instead of the trade; wrong samples and signs in the unit-root test; indicators seeded with the wrong bars; sessions counted in elapsed instead of wall-clock time; maximum-likelihood searches that stop too early; a strategy in C# with other defaults, trades matched twice or on the wrong side; interest rates of the wrong month, an API key left in a record; a synthetic chart without its warning.

**Sanitizers.** The same tests pass under two sanitizer builds:

- AddressSanitizer with UndefinedBehaviorSanitizer (`-DBT_SANITIZE=address,undefined`): out-of-bounds access, use after free, signed overflow and similar;
- ThreadSanitizer (`-DBT_SANITIZE=thread`): data races in the parallel grids and bootstraps.

CI runs both, plus GCC and Clang builds with warnings as errors.

## Performance

[`core_bench`](cpp/bench/bench_core.cpp) times the kernels at the sizes used by the notebooks and prints a checksum of each result. Median times in milliseconds of the `Release` build (GCC 13, December 2026, 4 virtual cores), with one and four threads for the parallel kernels:

| Kernel | Problem | 1 thread | 4 threads |
| :--- | :--- | ---: | ---: |
| `kalman_regression` | 9,500 days | 0.21 | |
| `pairs_grid` | 9,500 days x 56 configurations | 2.3 | 1.6 |
| `tsmom_grid` | 6,700 days x 8 assets x 104 configurations | 20.5 | 7.9 |
| `stationary_bootstrap_means` | 6,692 days x 104 series, 5,000 replicates | 461 | 122 |
| `cscv` | 3,000 days x 104 strategies, 12,870 combinations | 5.1 | 1.9 |
| `bar_backtest` | 196,000 five-minute bars, breakout plan | 4.4 | |
| `bar_backtest_many` | 196,000 bars x 64 plans | 233 | 87 |

In December 2026 the engines and the Python code around them were rewritten to do less work for the same or more accurate results. On the same machine, through the Python interface where not stated otherwise and with four threads:

| Task | Before (ms) | After (ms) | Ratio |
| :--- | ---: | ---: | ---: |
| Joint bootstrap of 104 series, 5,000 replicates (C++) | 331 | 122 | 2.7 |
| CSCV of 104 strategies with 16 blocks (C++) | 7.4 | 1.9 | 3.8 |
| Maximum-likelihood hedge parameters, 8,221 days | 27 | 2.2 | 12 |
| Hedge re-estimated every year, 2010-2025 | 335 | 59 | 6 |
| Engle-Granger test with AIC lag selection, 8,221 days | 132 | 14 | 10 |
| Walk-forward minimum variance, 11 assets, 6,585 days | 1,080 | 51 | 21 |
| The 96 backtests of the portfolio study | 46,000 | 3,000 | 15 |
| The 54 currency configurations | 660 | 130 | 5 |
| Backtests of 32 order plans on 58,500 five-minute bars | 180 | 36 | 5 |
| Building a breakout plan on 196,560 five-minute bars | 166 | 61 | 2.7 |
| Building the turn-of-the-month plan on 13,844 days | 245 | 6 | 38 |

Where the time went:

- **Bootstrap and CSCV** use tables of partial sums, as described above, and process the series in groups that fit in a cache line. The gain of the bootstrap grows with the block length: at blocks of a single day, where cumulative sums save nothing, it is about 10% slower than before.
- **The momentum grid** is split along time, so that every task works on a few months of data that stay in the cache, and shares returns and volatilities among the configurations.
- **The bar engine** runs the intrabar simulation only on the bars where an order can fill, and reads the order plans in place. A bar costs about 20 ns: ten years of five-minute bars take 12 ms with the table of the trades, while their order plan takes 61 ms in pandas.
- **Estimation and allocation** replace a derivative-free simplex and a general-purpose optimiser with an exact gradient and with solvers made for the problem. The minimum-variance weights are also more accurate: the optimiser missed the exact solution by up to 0.25 percentage points per weight.

Results agree with those of the previous version to rounding error (at most $10^{-14}$ for the engines, with identical trades and fills). CI runs the benchmark with small inputs (`--quick`) as a smoke test, without checking times.

## Continuous integration

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) runs on every pull request and on pushes to `main`. It needs no credentials and downloads no market data. Its jobs:

1. **Layout and lint:** `ruff check` and `ruff format` with the settings of [`ruff.toml`](../../ruff.toml).
2. **Python:** the test suite, on Python 3.11 with the locked versions and on 3.10 and 3.12 with the newest allowed versions.
3. **C++:** the standalone tests with GCC and Clang (warnings as errors), and with GCC under ASan/UBSan and under TSan.
4. **Notebooks:** every Python notebook executed offline on synthetic data. The job checks that the data cache stays empty, i.e. that synthetic mode does not touch the network.

The notebook job has already found one bug: in synthetic mode a configuration that never trades has a constant return series. The dependence table of the data-snooping notebook then failed on a correlation matrix with NaN entries. Such configurations are now excluded, as `SnoopingTest` already did, and counted in a new "never traded" column (0 on official data, where every other output reproduced exactly).

## References

- Andrews, D. W. K. (1993). Tests for parameter instability and structural change with unknown change point. *Econometrica*, 61(4), 821-856.
- Asness, C. S., Moskowitz, T. J. and Pedersen, L. H. (2013). Value and momentum everywhere. *Journal of Finance*, 68(3), 929-985.
- Bailey, D. H. and Lopez de Prado, M. (2012). The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3-44.
- Bailey, D. H. and Lopez de Prado, M. (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management*, 40(5), 94-107.
- Bailey, D. H., Borwein, J., Lopez de Prado, M. and Zhu, Q. J. (2017). The probability of backtest overfitting. *Journal of Computational Finance*, 20(4), 39-69.
- Basel Committee on Banking Supervision (1996). Supervisory framework for the use of "backtesting" in conjunction with the internal models approach to market risk capital requirements.
- Blackman, D. and Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4). Public-domain reference code: https://prng.di.unimi.it/
- Brunnermeier, M. K., Nagel, S. and Pedersen, L. H. (2009). Carry trades and currency crashes. *NBER Macroeconomics Annual*, 23, 313-347.
- Chan, E. (2013). *Algorithmic Trading: Winning Strategies and Their Rationale*. Wiley.
- Choueifaty, Y. and Coignard, Y. (2008). Toward maximum diversification. *Journal of Portfolio Management*, 35(1), 40-51.
- Clenow, A. (2013). *Following the Trend: Diversified Managed Futures Trading*. Wiley.
- CME Group. Contract specifications for NYMEX CL, HO, RB and NG (https://www.cmegroup.com).
- Connors, L. and Alvarez, C. (2009). *Short Term Trading Strategies That Work*. TradingMarkets Publishing.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: representation, estimation, and testing. *Econometrica*, 55(2), 251-276.
- Erb, C. B. and Harvey, C. R. (2006). The strategic and tactical value of commodity futures. *Financial Analysts Journal*, 62(2), 69-97.
- Faith, C. (2007). *Way of the Turtle*. McGraw-Hill.
- Fama, E. F. (1984). Forward and spot exchange rates. *Journal of Monetary Economics*, 14(3), 319-338.
- Gorton, G. and Rouwenhorst, K. G. (2006). Facts and fantasies about commodity futures. *Financial Analysts Journal*, 62(2), 47-68.
- Hansen, P. R. (2005). A test for superior predictive ability. *Journal of Business and Economic Statistics*, 23(4), 365-380.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- Harvey, C. R. and Liu, Y. (2015). Backtesting. *Journal of Portfolio Management*, 42(1), 13-28.
- Jorion, P. (1986). Bayes-Stein estimation for portfolio analysis. *Journal of Financial and Quantitative Analysis*, 21(3), 279-292.
- Kitagawa, G. (2020). Computation of the gradient and the Hessian of the log-likelihood of the state-space model by the Kalman filter. arXiv:2011.09638.
- Koijen, R. S. J., Moskowitz, T. J., Pedersen, L. H. and Vrugt, E. B. (2018). Carry. *Journal of Financial Economics*, 127(2), 197-225.
- Lakonishok, J. and Smidt, S. (1988). Are seasonal anomalies real? A ninety-year perspective. *Review of Financial Studies*, 1(4), 403-425.
- Lawson, C. L. and Hanson, R. J. (1974). *Solving Least Squares Problems*. Prentice-Hall.
- Ledoit, O. and Wolf, M. (2004a). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Ledoit, O. and Wolf, M. (2004b). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*, 30(4), 110-119.
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36-52.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley.
- Lustig, H., Roussanov, N. and Verdelhan, A. (2011). Common risk factors in currency markets. *Review of Financial Studies*, 24(11), 3731-3777.
- MacKinnon, J. G. (2010). Critical values for cointegration tests. Queen's Economics Department Working Paper 1227.
- Maillard, S., Roncalli, T. and Teiletche, J. (2010). The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4), 60-70.
- McConnell, J. J. and Xu, W. (2008). Equity returns at the turn of the month. *Financial Analysts Journal*, 64(2), 49-64.
- Menkhoff, L., Sarno, L., Schmeling, M. and Schrimpf, A. (2012). Currency momentum strategies. *Journal of Financial Economics*, 106(3), 660-684.
- Menkhoff, L., Sarno, L., Schmeling, M. and Schrimpf, A. (2017). Currency value. *Review of Financial Studies*, 30(2), 416-441.
- Moreira, A. and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611-1644.
- Moskowitz, T. J., Ooi, Y. H. and Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics*, 104(2), 228-250.
- Newey, W. K. and West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703-708.
- NinjaTrader (2024). NinjaTrader 8 help guide: historical order backfill logic, order fill resolution, IsFillLimitOnTouch, historical data import and export (https://ninjatrader.com/support/helpGuides/nt8/).
- Patton, A., Politis, D. N. and White, H. (2009). Correction to "Automatic block-length selection for the dependent bootstrap". *Econometric Reviews*, 28(4), 372-375.
- Politis, D. N. and Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303-1313.
- Politis, D. N. and White, H. (2004). Automatic block-length selection for the dependent bootstrap. *Econometric Reviews*, 23(1), 53-70.
- Romano, J. P. and Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. *Econometrica*, 73(4), 1237-1282.
- Romano, J. P. and Wolf, M. (2016). Efficient computation of adjusted p-values for resampling-based stepdown multiple testing. *Statistics and Probability Letters*, 113, 38-40.
- Said, S. E. and Dickey, D. A. (1984). Testing for unit roots in autoregressive-moving average models of unknown order. *Biometrika*, 71(3), 599-607.
- Samuelson, P. A. (1965). Proof that properly anticipated prices fluctuate randomly. *Industrial Management Review*, 6(2), 41-49.
- Schwartz, E. S. and Smith, J. E. (2000). Short-term variations and long-term dynamics in commodity prices. *Management Science*, 46(7), 893-911.
- Spinu, F. (2013). An algorithm for computing risk parity weights. SSRN working paper 2297383.
- Tasche, D. (2000). Risk contributions and performance measurement. Working paper, Technische Universität München.
- White, H. (2000). A reality check for data snooping. *Econometrica*, 68(5), 1097-1126.
- Zarattini, C. and Aziz, A. (2023). Can day trading really be profitable? Evidence of sustainable long-term profits from opening range breakout day trading strategy vs. benchmark in the US stock market. SSRN working paper 4416622.
- Data: FRED, Federal Reserve Bank of St. Louis (https://fred.stlouisfed.org), including the Nasdaq Composite and S&P 500 indices; U.S. Energy Information Administration (https://www.eia.gov/opendata/); Board of Governors of the Federal Reserve System; OECD Main Economic Indicators; Chicago Board Options Exchange (VIX); European Central Bank.

</div>

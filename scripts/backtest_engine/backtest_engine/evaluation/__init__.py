"""What a backtest is worth: performance, uncertainty and the effect of the search.

- `metrics`: returns, volatility, Sharpe ratio, drawdown, and the bootstrap of the Sharpe ratio;
- `dependence`: autocovariances, Newey-West errors, block length of the bootstrap;
- `overfitting`: Sharpe ratio after a search, effective number of trials, probability of backtest
  overfitting;
- `snooping`: is the best of many strategies better than a benchmark?
- `stability`: breaks in the mean return and dependence on single episodes;
- `cross_validation`: splits without leakage for overlapping labels;
- `criteria`: thresholds of a decision, agreed in advance.
"""

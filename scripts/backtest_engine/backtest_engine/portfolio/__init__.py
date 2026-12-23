"""From estimates to weights, and from weights to a controlled fund.

- `covariance`: sample, exponentially weighted and shrinkage estimates;
- `optimizer`: quadratic programmes with bounds on the weights;
- `allocation`: equal weights, risk parity, minimum variance, maximum Sharpe ratio and the others;
- `rebalance`: walk-forward backtest with drifting weights, execution lag and costs;
- `controls`: volatility targeting and drawdown control;
- `risk`: contributions to risk, value at risk, expected shortfall and stress tests;
- `fund`: the fund of the case study, with a trend and a relative-value sleeve.
"""

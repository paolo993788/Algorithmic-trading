"""Rules that decide the positions, and the tests behind them.

- `momentum`: time-series momentum with volatility targeting, one horizon or an average of several;
- `cointegration`: unit-root and cointegration tests, half-life of a spread;
- `kalman`: hedge ratio that changes over time, and its estimation by maximum likelihood;
- `pairs`: pairs trading on the forecast errors of the Kalman filter;
- `currency_styles`: carry, momentum and value among the G10 currencies.

A signal computed at the close of day t uses prices up to t, included. With `lag=1` the trade is
executed at the close of t + 1 and earns returns from t + 2 onwards.
"""

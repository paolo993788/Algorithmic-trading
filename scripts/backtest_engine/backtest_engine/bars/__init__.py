"""Strategies on open, high, low and close bars, with the fills of a trading platform.

- `instruments`: contract specifications, costs and the grid of prices;
- `sessions`: checks of the bars, trading sessions and bars built from closes;
- `indicators`: moving average, channel, RSI and ATR as NinjaTrader computes them;
- `plans`: the orders of the four strategies;
- `engine`: simulation of the orders, statistics of the trades;
- `simulation`: simulated bars;
- `studies`: rules on index closes, and what a rule without skill earns from optimistic fills.
"""

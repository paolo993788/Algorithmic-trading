"""Bridge to NinjaTrader 8: data files, trade lists and strategies in NinjaScript.

- `files`: historical bars and trade lists in the formats of the platform;
- `reconciliation`: comparison of our trades with those of the platform;
- `scripts`: NinjaScript (C#) strategies with the rules of `backtest_engine.bars.plans`, to be
  compiled in the NinjaScript Editor.

The strategies use `Calculate.OnBarClose`, the Standard order fill resolution, `TimeInForce.Gtc` and
entry orders that live for one bar, so that the historical fills of the platform follow the rules of
`cpp/bars.hpp`. Commissions are not a property of a strategy in NinjaTrader: apply a commission
template to the account used by the Strategy Analyzer, with the same rate per contract and side as
the `Instrument` used in Python.
"""

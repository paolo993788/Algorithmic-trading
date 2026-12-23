"""Futures contracts: calendars, rolls, continuous series, returns, carry and profit.

A spot price is not an investable asset for a systematic fund: what can be held is a futures
contract with a fixed delivery month, which must be sold before expiry and replaced by a later one
(the *roll*). These modules turn the prices of the contracts into the quantities that a backtest
needs, with explicit timing.

- `contracts`: specifications, holidays of the exchange and last trade dates;
- `rolls`: which contract is nearby, which one is held and when it is replaced;
- `returns`: tradable returns, continuous series, roll yield and carry;
- `positions`: contracts held, profit and loss, size for a risk budget and margin;
- `panels`: tables of prices by contract, their conversion and their checks;
- `schwartz_smith`: two-factor model with known answers, to validate all of this.

Tables of prices have dates as rows. A contract panel has one column for each contract code
("CLK2020" is WTI crude oil for delivery in May 2020), NaN when it does not trade, ordered by last
trade date. A nearby panel has the columns 1 to K, where column k is the k-th contract by expiry
whose last trade date is on or after the date: the convention of the EIA series "Contract 1" to
"Contract 4", in which the expiring contract stays in position 1 up to its last trade date,
included.
"""

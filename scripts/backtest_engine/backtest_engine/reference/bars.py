"""Orders on price bars in plain Python: the rules of `cpp/bars.hpp`, one event at a time."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STOP, TARGET, MARKET_EXIT, SESSION_CLOSE, REVERSAL, END_OF_DATA = range(1, 7)  # reasons to close


def _sign(position: int) -> int:
    return int(position > 0) - int(position < 0)


@dataclass
class _Account:
    """The open position, the cash and the commissions of the bar, and the closed trades."""

    inst: dict
    bar: int = 0
    position: int = 0
    entry_price: float = 0.0
    entry_bar: int = 0
    offset: float = math.nan  # distance of the protective stop, fixed at entry
    worst: float = 0.0  # largest loss of the open trade, in points
    best: float = 0.0  # largest gain
    cash: float = 0.0
    commission: float = 0.0
    fills: int = 0
    trades: list = field(default_factory=list)

    def mark(self, price: float) -> None:
        """Update the largest gain and loss of the open trade."""
        if self.position:
            gain = _sign(self.position) * (price - self.entry_price)
            self.best, self.worst = max(self.best, gain), max(self.worst, -gain)

    def _fill(self, price: float, quantity: int) -> None:
        self.cash -= quantity * price
        self.commission += abs(quantity) * self.inst["commission"]
        self.fills += 1

    def close(self, price: float, reason: int) -> None:
        """Close the whole position."""
        self.mark(price)
        commission = 2.0 * abs(self.position) * self.inst["commission"]
        points = self.position * (price - self.entry_price)
        self.trades.append({
            "entry_bar": self.entry_bar,
            "exit_bar": self.bar,
            "side": _sign(self.position),
            "qty": abs(self.position),
            "entry_price": self.entry_price,
            "exit_price": price,
            "pnl": points * self.inst["point_value"] - commission,
            "commission": commission,
            "mae": self.worst,
            "mfe": self.best,
            "exit_reason": reason,
        })
        self._fill(price, -self.position)
        self.position, self.offset, self.worst, self.best = 0, math.nan, 0.0, 0.0

    def enter(self, price: float, side: int, quantity: int, offset: float) -> None:
        """Open a position after closing an opposite one; one entry for each direction."""
        if self.position and _sign(self.position) != side:
            self.close(price, REVERSAL)
        if self.position == 0:
            self.position, self.offset = side * quantity, offset
            self.entry_price, self.entry_bar = price, self.bar
            self._fill(price, self.position)


@dataclass
class _Entry:
    """An entry order that works during one bar."""

    side: int
    kind: int  # 0 none, 1 market, 2 stop, 3 limit
    price: float
    quantity: int
    offset: float

    def fills_at_open(self, price: float, on_touch: bool) -> bool:
        """Whether the order fills at the open, because of its type or of a gap."""
        beyond = self.side * (price - self.price)  # positive when the price rose for a buy order
        if self.kind == 3:
            return beyond <= 0 if on_touch else beyond < 0
        return self.kind == 1 or (self.kind == 2 and beyond >= 0)

    def met(self, end: float, up: bool, on_touch: bool) -> bool:
        """Whether a move that ends at a price meets the order."""
        beyond = self.side * (end - self.price)
        if self.kind == 2:
            return up == (self.side > 0) and beyond >= 0
        if self.kind == 3:
            return up != (self.side > 0) and (beyond <= 0 if on_touch else beyond < 0)
        return False


class _Bar:
    """One bar: protective levels, orders and fills, in the order that the platform assumes."""

    def __init__(self, account: _Account, prices: tuple, orders: dict):
        self.account, self.orders = account, orders
        self.open, self.high, self.low, self.close = prices
        self.slip = account.inst["slippage_ticks"] * account.inst["tick_size"]
        self.on_touch = account.inst["limit_on_touch"]
        self.entries = [
            _Entry(
                side,
                *(orders[f"{name}_{column}"] for column in ("type", "price", "qty", "stop_offset")),
            )
            for name, side in (("long", 1), ("short", -1))
        ]
        self.stop = self.target = math.nan

    def arm(self) -> None:
        """Set the protective levels of the open position."""
        self.stop = self.target = math.nan
        account, side = self.account, _sign(self.account.position)
        if not side:
            return
        name = "long" if side > 0 else "short"
        self.target, stop = self.orders[f"{name}_target"], self.orders[f"{name}_stop"]
        fixed = account.entry_price - side * account.offset
        if math.isnan(fixed):
            self.stop = stop
        elif account.entry_bar == account.bar or math.isnan(stop):
            self.stop = fixed
        else:
            self.stop = max(stop, fixed) if side > 0 else min(stop, fixed)

    def _protect_at_open(self) -> None:
        """Close at the open a position whose stop or target is already passed."""
        side = _sign(self.account.position)
        if not side:
            return
        beyond = side * (self.open - self.target)
        if side * (self.open - self.stop) <= 0:
            self.account.close(self.open - side * self.slip, STOP)
        elif beyond >= 0 if self.on_touch else beyond > 0:
            self.account.close(self.open, TARGET)

    def _fill_entry(self, entry: _Entry, price: float) -> None:
        """Fill an entry order: slippage applies to market and stop orders."""
        slip = 0.0 if entry.kind == 3 else entry.side * self.slip
        self.account.enter(price + slip, entry.side, entry.quantity, entry.offset)
        entry.kind = 0
        self.arm()

    def at_open(self) -> None:
        """Exits and entries at the open."""
        side = _sign(self.account.position)
        for entry in self.entries:
            if entry.side == side:  # one entry for each direction
                entry.kind = 0
        self.arm()
        if side and self.orders["long_exit" if side > 0 else "short_exit"]:
            self.account.close(self.open - side * self.slip, MARKET_EXIT)
        self._protect_at_open()
        self.account.mark(self.open)
        for entry in self.entries:
            if entry.fills_at_open(self.open, self.on_touch):
                self._fill_entry(entry, self.open)
                self._protect_at_open()

    def inside(self) -> None:
        """Fills along the assumed path: the extreme closer to the open comes first."""
        extremes = [self.high, self.low]
        if self.high - self.open >= self.open - self.low:
            extremes.reverse()
        start = self.open
        for end in (*extremes, self.close):
            if end != start:
                self._move(start, end)
            start = end

    def _move(self, price: float, end: float) -> None:
        """Fill the orders met between two prices, from the nearest one."""
        up = end > price
        while met := self._orders_met(price, end, up):
            _, order, level = min(met, key=lambda found: found[:2])
            side = _sign(self.account.position)
            if order == 0:
                self.account.close(level - side * self.slip, STOP)
            elif order == 1:
                self.account.close(level, TARGET)
            else:
                self._fill_entry(self.entries[order - 2], level)
            if order < 2:
                self.stop = self.target = math.nan
            price = level
            self.account.mark(price)
        self.account.mark(end)

    def _orders_met(self, price: float, end: float, up: bool) -> list:
        """Distance, order (0 stop, 1 target, 2 buy, 3 sell short) and level of the orders met."""
        side, met = _sign(self.account.position), []
        if side:
            beyond = side * (end - self.target)
            if up != (side > 0) and side * (end - self.stop) <= 0:
                met.append((0, self.stop))
            if up == (side > 0) and (beyond >= 0 if self.on_touch else beyond > 0):
                met.append((1, self.target))
        for k, entry in enumerate(self.entries):
            if entry.met(end, up, self.on_touch):
                met.append((2 + k, entry.price))
        ahead = 1 if up else -1
        found = [(ahead * (level - price), order, level) for order, level in met]
        return [item for item in found if item[0] >= 0]


def bar_backtest(open_, high, low, close, session, plan: dict, inst: dict) -> dict:
    """Simulate a plan; `plan` and `inst` are the dictionaries passed to the C++ engine."""
    prices = np.column_stack([open_, high, low, close]).tolist()
    n = len(prices)
    pnl, position = np.zeros(n), np.zeros(n, dtype=int)
    account = _Account(inst)
    for t in range(1, n):
        held = account.position
        account.bar, account.cash, account.commission = t, 0.0, 0.0
        bar = _Bar(account, prices[t], {name: values[t - 1] for name, values in plan.items()})
        bar.at_open()
        bar.inside()
        last_bar = t + 1 == n
        if account.position and last_bar:
            account.close(bar.close, END_OF_DATA)
        elif account.position and inst["exit_on_session_close"] and session[t + 1] != session[t]:
            account.close(bar.close - _sign(account.position) * bar.slip, SESSION_CLOSE)
        change = account.position * bar.close - held * prices[t - 1][3]
        pnl[t] = inst["point_value"] * (change + account.cash) - account.commission
        position[t] = account.position
    return {"pnl": pnl, "position": position, "trades": account.trades, "n_fills": account.fills}

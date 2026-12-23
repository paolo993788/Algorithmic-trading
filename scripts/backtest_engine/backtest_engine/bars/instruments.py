"""Contract specifications, costs and the grid of prices.

Rounding is half away from zero, the rule of the generated NinjaScript code.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Instrument:
    """Specification of a contract and assumed costs."""

    name: str = "instrument"
    point_value: float = 1.0
    tick_size: float = 0.01
    commission: float = 0.0  # per contract and side, as in NinjaTrader
    slippage_ticks: float = 0.0
    limit_on_touch: bool = False
    exit_on_session_close: bool = False

    def with_(self, **changes) -> Instrument:
        """A copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        """The fields that the engine needs, all but the name."""
        fields = dataclasses.asdict(self)
        del fields["name"]
        return fields


# Specifications of the CME Group; costs are assumptions, not fees of the exchange.
INSTRUMENTS = {
    "ES": Instrument("ES", 50.0, 0.25, commission=2.05, slippage_ticks=1.0),
    "MES": Instrument("MES", 5.0, 0.25, commission=0.62, slippage_ticks=1.0),
    "NQ": Instrument("NQ", 20.0, 0.25, commission=2.05, slippage_ticks=1.0),
    "MNQ": Instrument("MNQ", 2.0, 0.25, commission=0.62, slippage_ticks=1.0),
    "CL": Instrument("CL", 1000.0, 0.01, commission=2.05, slippage_ticks=1.0),
    "index": Instrument("index", 1.0, 0.01),
}


def round_to_tick(price, tick_size: float):
    """Prices on the tick grid; unchanged if the tick size is zero."""
    p = np.asarray(price, dtype=float)
    if tick_size <= 0:
        return p
    return np.sign(p) * np.floor(np.abs(p) / tick_size + 0.5 + 1e-9) * tick_size

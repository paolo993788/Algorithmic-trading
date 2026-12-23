"""NinjaScript (C#) strategies with the rules of `bars.plans`.

The sources are in `scripts/ninjatrader_strategies/`, with the defaults of the plans. `render` gives
the same source with other defaults: the researched parameters, and the slippage and the fill
settings of an instrument.
"""

from __future__ import annotations

import re
from pathlib import Path

from ..bars.instruments import Instrument
from ..data.cache import repository_root

# Class of each strategy, and its property for each argument of the plan.
STRATEGIES = {
    "donchian_breakout": (
        "BtDonchianBreakout",
        {
            "entry_period": "EntryPeriod",
            "exit_period": "ExitPeriod",
            "atr_period": "AtrPeriod",
            "stop_atr": "StopAtr",
            "qty": "Contracts",
            "risk_per_trade": "RiskPerTrade",
        },
    ),
    "rsi2": (
        "BtRsi2MeanReversion",
        {
            "rsi_period": "RsiPeriod",
            "entry_level": "EntryLevel",
            "exit_ma": "ExitPeriod",
            "trend_ma": "TrendPeriod",
            "qty": "Contracts",
            "short": "AllowShort",
        },
    ),
    "opening_range_breakout": (
        "BtOpeningRangeBreakout",
        {
            "r_multiple": "RMultiple",
            "min_range_ticks": "MinRangeTicks",
            "qty": "Contracts",
            "risk_per_trade": "RiskPerTrade",
        },
    ),
    "turn_of_month": (
        "BtTurnOfMonth",
        {"days_before": "DaysBefore", "days_after": "DaysAfter", "qty": "Contracts"},
    ),
}


def source_path(name: str) -> Path:
    """The source of a strategy."""
    return repository_root() / "scripts" / "ninjatrader_strategies" / f"{STRATEGIES[name][0]}.cs"


def default(source: str, name: str) -> bool | int | float:
    """The value that a source gives to a property in `SetDefaults`."""
    text = _assignment(name).search(source).group(2)
    if text in ("true", "false"):
        return text == "true"
    return float(text) if "." in text else int(text)


def _assignment(name: str) -> re.Pattern:
    """The line that sets the default of a property."""
    return re.compile(rf"^( +{name} = )([\w.]+)(;)$", flags=re.M)


def _with_default(source: str, name: str, value) -> str:
    """The source with another default, written in C# with the type of the old one."""
    kind = type(default(source, name))
    text = str(bool(value)).lower() if kind is bool else repr(kind(value))
    return _assignment(name).sub(rf"\g<1>{text}\g<3>", source)


def render(name: str, params: dict | None = None, inst: Instrument | None = None) -> str:
    """Source of a strategy with some arguments of its plan and an instrument as defaults."""
    source, properties = source_path(name).read_text(encoding="utf-8"), STRATEGIES[name][1]
    values = {properties[argument]: value for argument, value in (params or {}).items()}
    if inst is not None:
        values |= {"Slippage": inst.slippage_ticks, "IsFillLimitOnTouch": inst.limit_on_touch}
        if inst.exit_on_session_close:
            values["IsExitOnSessionCloseStrategy"] = True
    for key, value in values.items():
        source = _with_default(source, key, value)
    return source


def write(folder: Path, params: dict, inst: Instrument) -> list[Path]:
    """Write the strategies in `params`, which maps their names to the arguments of the plans."""
    paths = []
    for name, arguments in params.items():
        paths.append(folder / source_path(name).name)
        paths[-1].write_text(render(name, arguments, inst), encoding="utf-8", newline="\n")
    return paths

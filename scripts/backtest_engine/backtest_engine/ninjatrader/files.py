"""Historical bars and trade lists in the formats of NinjaTrader.

- Bars (Control Center > Tools > Historical Data > Export): one bar per line,
  `yyyyMMdd;open;high;low;close;volume` for daily bars and `yyyyMMdd
  HHmmss;open;high;low;close;volume` for intraday bars, stamped at their close in the local time of
  the platform. Tick files (`yyyyMMdd HHmmss fffffff;last;bid;ask;volume`) are rejected.
- Trades: the CSV written by right-clicking the Trades tab of the Strategy Analyzer and choosing
  Export. The reader is written from the documented list of columns and is tolerant: it finds the
  separator and removes the formatting of the currency. Check the first file exported from your
  version and language settings.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..bars.instruments import Instrument
from ..bars.sessions import PRICES, check_bars

STAMPS = {8: "%Y%m%d", 15: "%Y%m%d %H%M%S"}  # format of a time stamp by its length

# Our names of the columns of a trade list, whose headings are compared without spaces and signs.
TRADE_COLUMNS = {
    "marketpos": "side",
    "qty": "qty",
    "entryprice": "entry_price",
    "exitprice": "exit_price",
    "profit": "pnl",
    "commission": "commission",
    "mae": "mae",
    "mfe": "mfe",
    "cumnetprofit": "cum_pnl",
    "etd": "etd",
    "entrytime": "entry_time",
    "exittime": "exit_time",
    "entryname": "entry_name",
    "exitname": "exit_name",
    "instrument": "instrument",
    "strategy": "strategy",
    "bars": "bars",
}
TIME_FORMATS = (
    "%m/%d/%Y %I:%M:%S %p",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y %I:%M %p",
    "%m/%d/%Y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
)
TIME_FORMATS_DAY_FIRST = (
    "%d/%m/%Y %H:%M:%S",
    "%d.%m.%Y %H:%M:%S",
    "%d/%m/%Y %I:%M:%S %p",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d",
)


# --------------------------------------------------------------------------- historical bars


def read_bars(path, tz=None) -> pd.DataFrame:
    """Bars from an export, daily or intraday, sorted and without duplicates."""
    rows = []
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        rows.append(line.strip().split(";"))
        if len(rows[-1]) != 6:
            raise ValueError(f"{path}:{number}: expected 6 fields (tick files are not bars)")
        if len(rows[-1][0]) not in STAMPS:
            raise ValueError(f"{path}:{number}: unrecognised time stamp {rows[-1][0]!r}")
    stamps, *values = zip(*rows)
    index = pd.to_datetime(list(stamps), format=STAMPS[len(stamps[0])]).tz_localize(tz)
    columns = {name: np.array(v, dtype=float) for name, v in zip([*PRICES, "volume"], values)}
    frame = pd.DataFrame(columns, index=index)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame.attrs["source"] = f"NinjaTrader export {Path(path).name}"
    return check_bars(frame)


def write_bars(bars: pd.DataFrame, path) -> Path:
    """Write bars in the import format: daily when every stamp is at midnight, else intraday."""
    check_bars(bars)
    index = pd.DatetimeIndex(bars.index)
    form = STAMPS[8 if (index == index.normalize()).all() else 15]
    volume = bars["volume"] if "volume" in bars.columns else np.zeros(len(bars))
    columns = (bars[k] for k in PRICES)
    lines = [
        f"{t.strftime(form)};{o:.10g};{h:.10g};{low:.10g};{c:.10g};{int(v)}\n"
        for t, o, h, low, c, v in zip(index, *columns, volume)
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- trade lists


def _parse_money(value) -> float:
    """Number from a text such as "$1,234.50", "($329.10)" (negative) or "-329,10 \u20ac"."""
    s = re.sub(r"[^0-9.,\-()]", "", str(value))
    sign = -1.0 if s.startswith("(") and s.endswith(")") else 1.0
    s = s.strip("()")
    decimal = "," if s.rfind(",") > s.rfind(".") else "."
    if decimal == "," and "." not in s and len(s.split(",")[-1]) == 3:
        decimal = "."  # the comma separates the thousands
    s = s.replace("." if decimal == "," else ",", "").replace(decimal, ".")
    return sign * float(s) if s not in ("", "-") else np.nan


def _parse_times(values: pd.Series, day_first: bool) -> pd.Series:
    """Times in the regional format of the platform: the known ones in turn, then any other."""
    for form in TIME_FORMATS_DAY_FIRST if day_first else TIME_FORMATS:
        try:
            return pd.to_datetime(values, format=form)
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(values, dayfirst=day_first, format="mixed")


def read_trades(path, day_first: bool = False) -> pd.DataFrame:
    """Trade list exported from the Strategy Analyzer, by entry time.

    `side` is +1 for long and -1 for short, and `pnl` is net of the commission, as the platform
    reports it. `day_first` follows its date format: day/month/year in most of Europe.
    """
    raw = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    raw.columns = [re.sub(r"[^a-z0-9]", "", name.lower()) for name in raw.columns]
    columns = {}
    for heading, name in TRADE_COLUMNS.items():
        if heading not in raw:
            continue
        text = raw[heading].str.strip()
        if name.endswith("_time"):
            columns[name] = _parse_times(text, day_first)
        elif name == "side":
            columns[name] = text.str.lower().map({"long": 1, "short": -1}).fillna(0)
        elif name in ("entry_name", "exit_name", "instrument", "strategy"):
            columns[name] = text
        else:
            columns[name] = text.map(_parse_money)
    trades = pd.DataFrame(columns).astype({"side": int, "qty": int})
    if "trade" in raw:
        trades.index = raw["trade"].map(_parse_money).astype(int)
    return trades.sort_values("entry_time")


def write_trades(trades: pd.DataFrame, path, inst: Instrument, strategy: str) -> Path:
    """Write our trades as the platform exports them, with the US formats of dates and money."""

    def money(value):
        return f"(${-value:,.2f})" if value < 0 else f"${value:,.2f}"

    side = trades["side"].map({1: "Long", -1: "Short"})
    columns = {
        "Trade-#": trades.index,
        "Instrument": inst.name,
        "Account": "Backtest",
        "Strategy": strategy,
        "Market pos.": side,
        "Qty": trades["qty"],
        "Entry price": trades["entry_price"].map("{:.2f}".format),
        "Exit price": trades["exit_price"].map("{:.2f}".format),
        "Entry time": trades["entry_time"].dt.strftime(TIME_FORMATS[0]),
        "Exit time": trades["exit_time"].dt.strftime(TIME_FORMATS[0]),
        "Entry name": side,
        "Exit name": "Stop loss",
        "Profit": trades["pnl"].map(money),
        "Cum. net profit": "$0.00",
        "Commission": trades["commission"].map(money),
        "MAE": (trades["mae"] * inst.point_value).map(money),
        "MFE": (trades["mfe"] * inst.point_value).map(money),
        "ETD": "$0.00",
        "Bars": trades["bars"],
    }
    pd.DataFrame(columns).to_csv(path, index=False)
    return Path(path)

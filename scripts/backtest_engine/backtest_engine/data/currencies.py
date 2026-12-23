"""Exchange rates and interest rates of the currency styles, at the end of each month.

- Spot rates: ECB euro reference rates, last fixing of the month, in euros for one unit of foreign
  currency.
- Interest rates: 3-month interbank rates of the OECD via FRED, percent a year. They are monthly
  averages, so the one of month t is known at the end of month t.
"""

from __future__ import annotations

from . import ecb, fred

G10 = ("USD", "JPY", "GBP", "CHF", "SEK", "NOK", "CAD", "AUD", "NZD")


def fx_panel(currencies=G10, start="1999-01-01", end="2025-12-31") -> dict:
    """Month-end `spot` and `rates` (those of the euro included) and the `daily_spot` rates."""
    daily = 1.0 / ecb.fx_rates(currencies, start, end)
    spot = daily.resample("ME").last()
    rates = fred.interbank_rates(["EUR", *currencies])
    return {
        "spot": spot,
        "rates": rates.reindex(spot.index).ffill(limit=1),  # isolated gaps in the publication
        "daily_spot": daily,
        "source": "ECB euro reference rates; OECD 3-month interbank rates via FRED (call money "
        "rate for Japan before April 2002)",
    }

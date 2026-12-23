"""The fund of the case study: a trend sleeve, a relative-value sleeve and two risk controls.

- Trend: 12-month time-series momentum (Moskowitz, Ooi and Pedersen, 2012), the standard horizon of
  the literature, scaled to the risk budget of the sleeve with a one-day lag and full costs.
- Relative value: pairs trading between WTI and Brent with textbook thresholds. The parameters of
  the Kalman filter are estimated every January on all earlier data, and the z-score is adaptive.
- Controls: a cap on the volatility of the fund, then an exposure that is cut when the drawdown
  exceeds given thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..strategies import kalman, momentum, pairs
from .controls import drawdown_control, volatility_targeted

HALFLIFE = 60  # days, of every volatility estimate


@dataclass(frozen=True)
class Fund:
    """Settings of the fund. Returns are daily and on its capital."""

    first_year: int = 2010  # of the signals of the relative-value sleeve
    evaluation: str = "2013-01-01"  # the momentum rule was studied on the years before
    end: str = "2025-12-31"
    volatility: float = 0.10  # budget of each sleeve and cap of the fund, a year
    drawdown_levels: tuple = ((0.10, 0.5), (0.20, 0.25))  # exposure beyond each threshold
    drawdown_window: int = 252  # days of the peak, so that exposure is restored in the end

    def trend(self, universe: pd.DataFrame) -> pd.Series:
        """Returns of the trend sleeve."""
        return momentum.ensemble(
            universe,
            lookbacks=[252],
            com=60.0,
            target_vol=0.40,
            max_leverage=5.0,
            cost=0.0005,
            portfolio_target_vol=self.volatility,
            portfolio_com=60.0,
            max_scale=3.0,
        )["returns"]

    def relative_value(self, y: pd.Series, x: pd.Series) -> pd.DataFrame:
        """Returns of the relative-value sleeve, and whether it is `invested`."""
        signal, _ = kalman.walk_forward(y, x, self.first_year, burn_in=60)
        signal = signal.assign(z=kalman.adaptive_zscore(signal, HALFLIFE))
        trades = pairs.backtest(y, x, signal, 2.0, 0.5, 4.0, cost_per_unit=0.02, start=60)
        risk = pairs.unit_risk(y, x, signal)
        returns = volatility_targeted(trades["pnl"], self.volatility, HALFLIFE, risk)
        return pd.DataFrame({"returns": returns, "invested": trades["units_y"] != 0})

    def capped(self, sleeves: pd.DataFrame) -> pd.Series:
        """Returns of the sum of the sleeves, whose exposure falls when volatility is too high."""
        return volatility_targeted(sleeves.sum(axis=1), self.volatility, HALFLIFE, max_scale=1.0)

    def controlled(self, capped: pd.Series, window: int | None = None) -> pd.DataFrame:
        """Returns after the drawdown control, with the exposure and the drawdown.

        The peak is the one of the last `window` days, or of the whole period.
        """
        returns = capped.loc[self.evaluation :]
        return drawdown_control(returns, self.drawdown_levels, window)

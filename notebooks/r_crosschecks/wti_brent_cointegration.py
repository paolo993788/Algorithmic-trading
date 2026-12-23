"""Results of the Python package that wti_brent_cointegration_r.ipynb compares with R, as JSON."""

import json

from backtest_engine import data
from backtest_engine.strategies import cointegration

SAMPLES = {
    "1988-2009": ("1988", "2009"),
    "2010-2025": ("2010", "2025"),
    "1988-2025": ("1988", "2025"),
}
prices = data.wti_brent()
results = {}
for name, (first, last) in SAMPLES.items():
    sample = prices.loc[first:last]
    test = cointegration.engle_granger(sample["WTI"], sample["Brent"])
    results[name] = {
        "beta": test["beta"],
        "statistic": test["statistic"],
        "lags": test["lags"],
        "critical": test["critical_values"]["5%"],
        "half_life": cointegration.half_life(test["residuals"]),
    }
print(json.dumps(results))

"""Series of FRED: format, cache and interest rates of the currencies."""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.data import fred


@pytest.mark.parametrize("header", ["observation_date", "DATE"])
def test_parse_fred_csv(header):
    text = f"{header},DCOILWTICO\n2020-04-17,18.31\n2020-04-20,-36.98\n"
    text += "2020-04-21,.\n2020-04-22,13.78\n"
    s = fred.parse_csv(text)
    assert s.name == "DCOILWTICO"
    assert list(s.index.strftime("%Y-%m-%d")) == ["2020-04-17", "2020-04-20", "2020-04-22"]
    assert s.loc["2020-04-20"] == pytest.approx(-36.98)


def test_series_are_downloaded_once_unless_refreshed(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_DIR", str(tmp_path))
    asked = []

    def download(url, path):
        asked.append(url)
        path.write_text(f"DATE,X\n2024-01-02,{len(asked)}\n2024-01-03,2\n")

    monkeypatch.setattr(fred, "download", download)
    first = fred.series(["DGS10", "OTHER"], end="2024-01-02")
    assert list(first) == ["DGS10", "OTHER"] and first.shape == (1, 2)
    assert asked == [fred.FRED_URL.format(series=name) for name in ("DGS10", "OTHER")]
    assert fred.series(["DGS10"]).iloc[0, 0] == 1 and len(asked) == 2
    assert fred.series(["DGS10"], refresh=True).iloc[0, 0] == 3
    assert "Treasury" in first.attrs["source"] and "OTHER (FRED)" in first.attrs["source"]


def test_call_money_rate_fills_the_gap_of_japan(monkeypatch):
    days = pd.date_range("2002-02-01", periods=3, freq="MS")
    table = pd.DataFrame(
        {
            fred.INTERBANK["USD"]: [1.7, 1.8, 1.9],
            fred.INTERBANK["JPY"]: [np.nan, np.nan, 0.08],
            fred.JAPAN_CALL_MONEY: [0.01, 0.02, 0.03],
        },
        index=days,
    )
    monkeypatch.setattr(fred, "series", lambda names: table[names])
    rates = fred.interbank_rates(["USD", "JPY"])
    assert rates.index.tolist() == list(pd.date_range("2002-02-28", periods=3, freq="ME"))
    assert rates["JPY"].tolist() == [0.01, 0.02, 0.08] and rates["USD"].tolist() == [1.7, 1.8, 1.9]
    assert list(fred.interbank_rates(["USD"])) == ["USD"]

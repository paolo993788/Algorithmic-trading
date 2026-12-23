"""Reference rates of the European Central Bank."""

import zipfile

import numpy as np

from backtest_engine.data import ecb


def test_parse_ecb_fx_csv():
    frame = ecb.parse_fx_csv("Date,USD,JPY,\n2024-01-03,1.0919,155.13,\n2024-01-02,1.0956,N/A,\n")
    assert list(frame.columns) == ["USD", "JPY"]
    assert np.isnan(frame.loc["2024-01-02", "JPY"])


def test_rates_are_read_from_the_cached_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_DIR", str(tmp_path))
    (tmp_path / "ecb").mkdir()
    text = "Date,USD,JPY,\n2024-01-04,1.1,158,\n2024-01-03,N/A,N/A,\n2024-01-02,1.0,155,\n"
    with zipfile.ZipFile(tmp_path / "ecb" / "eurofxref-hist.zip", "w") as archive:
        archive.writestr("eurofxref-hist.csv", text)
    rates = ecb.fx_rates(["JPY", "USD"])
    assert list(rates) == ["JPY", "USD"] and rates["USD"].tolist() == [1.0, 1.1]
    assert ecb.fx_rates(["USD"], start="2024-01-03").shape == (1, 1)

"""Futures prices of the EIA: format, pages and the key, without a connection."""

import json
import urllib.parse

import pandas as pd
import pytest

from backtest_engine.data import cache, eia


def _response(records):
    rows = [{"period": day, "value": value} for day, value in records]
    return json.dumps({"response": {"data": rows}})


def test_records_become_a_series():
    records = [("2020-04-21", "10.01"), ("2020-04-20", -37.63), ("2020-04-22", None)]
    series = eia.parse_json(_response([*records, ("2020-04-21", "10.02")]))
    assert series.index.tolist() == [pd.Timestamp("2020-04-20"), pd.Timestamp("2020-04-21")]
    assert series.tolist() == [-37.63, 10.02]  # the last value of a repeated day


def test_download_reads_every_page_and_does_not_save_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EIA_API_KEY", "private")
    monkeypatch.setattr(eia, "PAGE", 2)
    prices = [("2024-01-02", "70"), ("2024-01-03", "71"), ("2024-01-04", "72")]
    asked = []

    def fetch(url):
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        asked.append((query["facets[series][]"], query["offset"], query["api_key"]))
        first = int(query["offset"])
        return _response(prices[first : first + int(query["length"])])

    monkeypatch.setattr(eia, "fetch", fetch)
    panel = eia.nearby_prices("CL")
    assert (
        panel.shape == (3, 4) and list(panel) == [1, 2, 3, 4] and panel[4].tolist() == [70, 71, 72]
    )
    assert asked[:3] == [
        ("RCLC1", "0", "private"),
        ("RCLC1", "2", "private"),
        ("RCLC2", "0", "private"),
    ]
    record = cache.vintage_path(tmp_path / "eia" / "RCLC1.json").read_text()
    assert "private" not in record and "RCLC1" in record
    monkeypatch.delenv("EIA_API_KEY")
    assert eia.nearby_prices("CL").equals(panel) and len(asked) == 8  # from the cache
    with pytest.raises(RuntimeError, match="EIA_API_KEY"):
        eia.nearby_prices("NG")

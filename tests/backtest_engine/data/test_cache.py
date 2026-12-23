"""Downloads, vintage records without secrets and the list of the cached files."""

import datetime as dt
import hashlib
import json

import pytest

from backtest_engine.data import cache


def test_downloads_record_their_vintage_without_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_DIR", str(tmp_path / "cache"))
    remote = tmp_path / "remote.csv"
    remote.write_text("DATE,X\n2024-01-02,1.5\n", encoding="utf-8")
    dest = cache.cache_dir("fred") / "X.csv"
    cache.download(remote.as_uri(), dest)
    record = json.loads(cache.vintage_path(dest).read_text(encoding="utf-8"))
    assert record["sha256"] == hashlib.sha256(remote.read_bytes()).hexdigest()
    assert record["bytes"] == len(remote.read_bytes()) and record["url"] == remote.as_uri()
    retrieved = dt.datetime.fromisoformat(record["retrieved_utc"])
    assert retrieved.utcoffset() == dt.timedelta(0)
    assert abs((dt.datetime.now(dt.timezone.utc) - retrieved).total_seconds()) < 60
    # Credentials in the query string are never written to disk.
    with_key = cache.record_vintage(
        dest, "https://api.eia.gov/v2/x/data/?api_key=SECRET123&frequency=daily"
    )
    assert (
        "SECRET123" not in json.dumps(with_key)
        and "SECRET123" not in cache.vintage_path(dest).read_text()
    )
    assert "api_key=***" in with_key["url"] and "frequency=daily" in with_key["url"]


def test_cache_manifest_flags_unrecorded_and_modified_files(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_ENGINE_DATA_DIR", str(tmp_path / "cache"))
    folder = cache.cache_dir("fred")
    recorded = folder / "NEW.csv"
    recorded.write_text("DATE,NEW\n2024-01-02,1\n", encoding="utf-8")
    cache.record_vintage(recorded, "https://fred.stlouisfed.org/graph/fredgraph.csv?id=NEW")
    (folder / "OLD.csv").write_text(
        "DATE,OLD\n2020-01-02,2\n", encoding="utf-8"
    )  # cached before vintages existed
    manifest = cache.manifest(("fred",)).set_index("file")
    assert sorted(manifest.index) == ["NEW.csv", "OLD.csv"]  # vintage files are not listed
    assert manifest.loc["NEW.csv", "recorded"] and manifest.loc["NEW.csv", "matches_record"]
    assert (
        not manifest.loc["OLD.csv", "recorded"]
        and manifest.loc["OLD.csv", "matches_record"] is None
    )
    recorded.write_text("DATE,NEW\n2024-01-02,999\n", encoding="utf-8")  # changed after download
    assert not cache.manifest(("fred",)).set_index("file").loc["NEW.csv", "matches_record"]


@pytest.mark.parametrize(
    "url, redacted",
    [
        ("https://a.b/c?Token=x&y=1", "https://a.b/c?Token=***&y=1"),
        ("https://a.b/c?key=&data[0]=v", "https://a.b/c?key=***&data[0]=v"),
        ("https://a.b/c", "https://a.b/c"),
    ],
)
def test_only_credentials_are_hidden(url, redacted):
    assert cache.redact_url(url) == redacted

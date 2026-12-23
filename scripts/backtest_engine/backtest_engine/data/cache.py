"""Folders, downloads and vintages of the data files.

Downloads are cached in `data/raw/`, which Git ignores; BACKTEST_ENGINE_DATA_DIR changes the folder.
Official series are revised and extended after publication, so every download also writes a record
next to the file, `<file>.vintage.json`: time in UTC, address without any API key, size and SHA-256
of the bytes. `manifest` lists the records, so that a result can be tied to the exact data it was
computed from.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

USER_AGENT = (
    "backtest-engine/0.1 (research scripts; https://github.com/paolo993788/Algorithmic-trading)"
)
SECRETS = {"api_key", "apikey", "key", "token", "access_token"}  # parameters never saved
VINTAGE = ".vintage.json"


def repository_root() -> Path:
    """The folder that contains scripts/backtest_engine."""
    for base in (Path.cwd(), *Path.cwd().parents):
        if (base / "scripts" / "backtest_engine").is_dir():
            return base
    return Path(__file__).resolve().parents[4]


def cache_dir(source: str) -> Path:
    """Folder of the files of one source, created if needed."""
    env = os.environ.get("BACKTEST_ENGINE_DATA_DIR")
    path = (Path(env) if env else repository_root() / "data" / "raw") / source
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch(url: str, timeout: float = 60.0) -> bytes:
    """Content of an address."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download(url: str, destination: Path) -> Path:
    """Save a file, which appears at its destination only when it is complete, and its vintage."""
    tmp = destination.with_suffix(destination.suffix + ".part")
    tmp.write_bytes(fetch(url))
    tmp.replace(destination)
    record_vintage(destination, url)
    return destination


# --------------------------------------------------------------------------- vintages


def redact_url(url: str) -> str:
    """The address with the values of credential-like parameters replaced by '***'."""
    parts = urllib.parse.urlsplit(url)
    query = [
        (name, "***" if name.lower() in SECRETS else value)
        for name, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    ]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query, safe="*[]")))


def vintage_path(path: Path) -> Path:
    """The record of a cached file."""
    return path.with_name(path.name + VINTAGE)


def record_vintage(path: Path, url: str) -> dict:
    """Write when and from where a file was downloaded, with its size and SHA-256."""
    payload = path.read_bytes()
    record = {
        "file": path.name,
        "url": redact_url(url),
        "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    vintage_path(path).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


def manifest(sources=("fred", "ecb", "eia")) -> pd.DataFrame:
    """One row for each cached file, with its vintage and whether the bytes still match the record.

    A file cached before the vintages were recorded shows the time of its last change instead.
    """
    rows = []
    for source in sources:
        for path in sorted(p for p in cache_dir(source).iterdir() if p.is_file()):
            if path.name.endswith((VINTAGE, ".part")):
                continue
            payload = path.read_bytes()
            size, digest = len(payload), hashlib.sha256(payload).hexdigest()
            recorded, matches = vintage_path(path).exists(), None
            if recorded:
                record = json.loads(vintage_path(path).read_text(encoding="utf-8"))
                retrieved, matches = record["retrieved_utc"], record["sha256"] == digest
            else:
                changed = dt.datetime.fromtimestamp(path.stat().st_mtime, dt.timezone.utc)
                retrieved = changed.isoformat(timespec="seconds")
            rows.append((source, path.name, retrieved, recorded, matches, size, digest[:16]))
    columns = "source file retrieved_utc recorded matches_record bytes sha256".split()
    return pd.DataFrame(rows, columns=columns)

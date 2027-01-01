"""FRED adapter tests: fake transports only, no network, no real keys."""

import io
import json
import urllib.error
from datetime import date

import pyarrow.parquet as pq
import pytest

from hft.ml import fred

KEY = "SECRET-FRED-KEY"


def _payload(*pairs):
    return json.dumps({"observations": [{"date": d, "value": v} for d, v in pairs]}).encode()


class Transport:
    def __init__(self, responses):
        self.responses, self.urls = list(responses), []

    def __call__(self, url):
        self.urls.append(url)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_download_series_schema_manifest_and_missing_values(tmp_path):
    transport = Transport([_payload(("2020-01-01", "."), ("2020-01-02", "1.5"))])
    logs: list[str] = []
    manifest = fred.download_series(
        fred.FredClient(KEY, transport=transport), ["DGS10"], tmp_path, log=logs.append
    )
    assert "series_id=DGS10" in transport.urls[0] and f"api_key={KEY}" in transport.urls[0]
    table = pq.read_table(tmp_path / "DGS10.parquet")
    assert table.schema == fred.SCHEMA
    assert table["value"].to_pylist() == [None, 1.5]
    entry = manifest["series"]["DGS10"]
    assert entry["rows"] == 2 and entry["non_null_rows"] == 1
    assert entry["first_date"] == entry["last_date"] == date(2020, 1, 2).isoformat()
    assert all(KEY not in line for line in logs)
    assert KEY not in (tmp_path / "manifest.json").read_text()


def test_key_never_in_errors_and_failure_is_recorded(tmp_path):
    url_error = urllib.error.HTTPError(
        f"https://api.stlouisfed.org/x?api_key={KEY}", 400, "bad", {}, io.BytesIO(b"")
    )
    transport = Transport([url_error, _payload(("2020-01-02", "2"))])
    client = fred.FredClient(KEY, transport=transport, sleep=lambda s: None)
    with pytest.raises(fred.FredError) as raised:
        client.observations("BAD")
    assert KEY not in str(raised.value) and KEY not in repr(client)
    assert raised.value.__cause__ is None and raised.value.__suppress_context__
    transport.responses.insert(0, url_error)
    manifest = fred.download_series(client, ["BAD", "DFF"], tmp_path)
    assert manifest["failed"] == {"BAD": {"status": 400}} and "DFF" in manifest["series"]


def test_retry_on_429_then_success():
    sleeps: list[float] = []
    busy = urllib.error.HTTPError("u", 429, "busy", {}, io.BytesIO(b""))
    transport = Transport([busy, busy, _payload(("2020-01-02", "2"))])
    client = fred.FredClient(KEY, transport=transport, sleep=sleeps.append)
    assert client.observations("DGS2")[0]["value"] == "2"
    assert sleeps == [5.0, 10.0]


def test_default_series():
    assert len(fred.DEFAULT_SERIES) == 10 and "VIXCLS" in fred.DEFAULT_SERIES


def test_key_appears_nowhere_after_retries(tmp_path):
    """429-then-success and connection-error-then-success leave no key in logs or files."""
    busy = urllib.error.HTTPError(f"https://x/?api_key={KEY}", 429, "busy", {}, io.BytesIO(b""))
    down = urllib.error.URLError(f"https://x/?api_key={KEY}")
    transport = Transport(
        [busy, _payload(("2020-01-02", "2")), down, _payload(("2020-01-02", "3"))]
    )
    client = fred.FredClient(KEY, transport=transport, sleep=lambda s: None)
    logs: list[str] = []
    manifest = fred.download_series(client, ["DGS10", "DFF"], tmp_path, log=logs.append)
    assert sorted(manifest["series"]) == ["DFF", "DGS10"] and logs
    errors = []
    for responses in ([busy] * 5, [down] * 5):
        failing = fred.FredClient(KEY, transport=Transport(responses), sleep=lambda s: None)
        with pytest.raises(fred.FredError) as raised:
            failing.observations("DGS10")
        errors.append(str(raised.value))
    assert KEY not in "\n".join(logs + errors + [repr(client)])
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and all(KEY.encode() not in p.read_bytes() for p in files)

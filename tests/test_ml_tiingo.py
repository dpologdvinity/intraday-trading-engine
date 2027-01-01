"""Tiingo adapter tests: fake transports only, no network, no real keys."""

import io
import json
import urllib.error
import zipfile
from datetime import date

import pyarrow.parquet as pq
import pytest

from hft.ml import tiingo

TOKEN = "SECRET-TOKEN-VALUE"


def _supported_zip(rows: list[tuple[str, ...]]) -> bytes:
    header = "ticker,exchange,assetType,priceCurrency,startDate,endDate\n"
    body = "".join(",".join(r) + "\n" for r in rows)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("supported_tickers.csv", header + body)
    return buffer.getvalue()


SUPPORTED_ROWS = [
    ("AAPL", "NASDAQ", "Stock", "USD", "1980-12-12", "2026-12-31"),
    ("BRK-B", "NYSE", "Stock", "USD", "1996-05-09", "2026-12-31"),
    ("LEH", "NYSE", "Stock", "USD", "1994-05-12", "2008-09-15"),
    ("SPY", "NYSE ARCA", "ETF", "USD", "1993-01-29", "2026-12-31"),
]


def _price_rows(days: list[str]) -> list[dict]:
    return [
        {
            "date": f"{d}T00:00:00.000Z",
            "close": 10.0 + i,
            "high": 11.0,
            "low": 9.0,
            "open": 10.0,
            "volume": 1000 + i,
            "adjClose": 5.0,
            "adjHigh": 5.5,
            "adjLow": 4.5,
            "adjOpen": 5.0,
            "adjVolume": 2000.0,
            "divCash": 0.0,
            "splitFactor": 1.0,
        }
        for i, d in enumerate(days)
    ]


def _http_error(code: int, body: bytes = b"too many") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://api.tiingo.com/x", code, "err", {}, io.BytesIO(body))


class FakeTransport:
    """Records (url, headers); answers from a queue of bytes or exceptions."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def _client(responses, rate=2.0):
    clock = Clock()
    transport = FakeTransport(responses)
    client = tiingo.TiingoClient(
        TOKEN, rate, transport=transport, clock=clock.time, sleep=clock.sleep
    )
    return client, transport, clock


def test_auth_header_only_on_api_host_and_never_in_errors():
    client, transport, _ = _client([b"[]", b"zip", _http_error(404, b"Not found")])
    client.get_json("/tiingo/daily/AAPL/prices", {"startDate": "1998-01-01"})
    client.get_bytes(tiingo.SUPPORTED_URL)
    assert transport.calls[0][1]["Authorization"] == f"Token {TOKEN}"
    assert "Authorization" not in transport.calls[1][1]
    with pytest.raises(tiingo.TiingoError) as raised:
        client.get_json("/tiingo/daily/NOPE/prices")
    assert raised.value.status == 404
    assert raised.value.body == "Not found"
    assert TOKEN not in str(raised.value) and TOKEN not in repr(client)
    with pytest.raises(tiingo.TiingoError):
        client.get_bytes("https://example.com/a")  # outside Tiingo's hosts


def test_rate_limiter_spaces_requests():
    client, _, clock = _client([b"[]"] * 3, rate=2.0)
    for _ in range(3):
        client.get_json("/a")
    assert clock.now == pytest.approx(1.0)  # 3 requests at 2/s: waits of 0.5 s twice
    assert clock.sleeps == [pytest.approx(0.5), pytest.approx(0.5)]


def test_retry_backoff_on_429_then_success():
    client, transport, clock = _client([_http_error(429), _http_error(503), b'[{"a": 1}]'])
    assert client.get_json("/a") == [{"a": 1}]
    assert len(transport.calls) == 3
    assert [s for s in clock.sleeps if s >= 5] == [5.0, 10.0]  # exponential from 5 s


def test_retry_gives_up_after_five_attempts_and_caps_backoff():
    client, transport, clock = _client([_http_error(429)] * 5)
    with pytest.raises(tiingo.TiingoError) as raised:
        client.get_json("/a")
    assert raised.value.status == 429 and len(transport.calls) == 5
    assert max(clock.sleeps) <= 60.0
    client, transport, _ = _client([urllib.error.URLError("down")] * 5)
    with pytest.raises(tiingo.TiingoError):
        client.get_json("/a")
    assert len(transport.calls) == 5


def test_non_retryable_status_fails_at_once():
    client, transport, _ = _client([_http_error(401, b"bad token")])
    with pytest.raises(tiingo.TiingoError) as raised:
        client.get_json("/a")
    assert raised.value.status == 401 and len(transport.calls) == 1


def test_supported_tickers_cached_with_sha(tmp_path):
    payload = _supported_zip(SUPPORTED_ROWS)
    client, transport, _ = _client([payload])
    table = tiingo.supported_tickers(client, tmp_path)
    assert table.num_rows == 4
    manifest = json.loads((tmp_path / "supported_tickers.json").read_text())
    assert manifest["rows"] == 4 and len(manifest["zip_sha256"]) == 64
    again = tiingo.supported_tickers(client, tmp_path)  # served from the cache: no 2nd call
    assert again.num_rows == 4 and len(transport.calls) == 1
    counts = tiingo.supported_counts(table)
    assert counts["by_assetType"] == {"Stock": 3, "ETF": 1}


def test_ticker_mapping_rule():
    parsed = tiingo.parse_supported(_supported_zip(SUPPORTED_ROWS))
    assert [r["ticker"] for r in parsed] == [r[0] for r in SUPPORTED_ROWS]
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    assert tiingo.tiingo_ticker("BRK.B", known) == "BRK-B"
    assert tiingo.tiingo_ticker("aapl", known) == "AAPL"
    assert tiingo.tiingo_ticker("LEH", known) == "LEH"  # delisted names resolve too
    assert tiingo.tiingo_ticker("NOPE", known) is None
    assert tiingo.tiingo_ticker("BF.B", None) == "BF-B"


def _table(rows):
    import pyarrow as pa

    return pa.table(
        {c: [r[i] for r in rows] for i, c in enumerate(tiingo.SUPPORTED_COLUMNS)},
    )


def test_download_writes_schema_manifest_and_is_idempotent(tmp_path):
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    client, transport, _ = _client(
        [
            json.dumps(_price_rows(["2020-01-03", "2020-01-02"])).encode(),
            json.dumps(_price_rows(["2008-09-12"])).encode(),
            _http_error(404, b"Not found"),
            _http_error(500),  # five attempts of 500 -> failed
            *([_http_error(500)] * 4),
        ]
    )
    symbols = ["BRK.B", "LEH", "SPY", "AAPL"]
    manifest = tiingo.download_daily(client, symbols, tmp_path, supported=known)
    assert sorted(manifest["symbols"]) == ["BRK.B", "LEH"]
    table = pq.read_table(tmp_path / "BRK.B.parquet")
    assert table.schema == tiingo.PRICE_SCHEMA
    assert table.column("date").to_pylist() == [date(2020, 1, 2), date(2020, 1, 3)]
    entry = manifest["symbols"]["BRK.B"]
    assert entry["ticker"] == "BRK-B" and entry["rows"] == 2
    assert entry["first_date"] == "2020-01-02" and len(entry["sha256"]) == 64
    assert manifest["symbols"]["LEH"]["supported_end"] == "2008-09-15"
    assert manifest["skipped"]["SPY"]["reason"] == "404 from Tiingo"
    assert manifest["failed"]["AAPL"]["status"] == 500
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["symbols"].keys() == manifest["symbols"].keys()
    # Second run: existing symbols are not requested again; the failed one is retried.
    before = len(transport.calls)
    client2, transport2, _ = _client(
        [_http_error(404, b"Not found"), json.dumps(_price_rows(["2021-01-04"])).encode()]
    )
    manifest = tiingo.download_daily(client2, symbols, tmp_path, supported=known)
    assert [c[0].split("/")[5] for c in transport2.calls] == ["SPY", "AAPL"]  # only the retries
    assert "AAPL" in manifest["symbols"] and "AAPL" not in manifest["failed"]
    assert before == len(transport.calls)


def test_token_appears_nowhere_after_retries_and_failures(tmp_path):
    """429-then-success, connection-error-then-success and a hard failure leak nothing."""
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    good = json.dumps(_price_rows(["2020-01-02", "2020-01-03"])).encode()
    client, _, _ = _client(
        [
            _http_error(429),
            good,  # AAPL
            urllib.error.URLError("connection reset"),
            good,  # BRK.B
            _http_error(401, b"bad token"),  # SPY: non-retryable
        ]
    )
    logs: list[str] = []
    manifest = tiingo.download_daily(
        client, ["AAPL", "BRK.B", "SPY"], tmp_path, supported=known, log=logs.append
    )
    assert sorted(manifest["symbols"]) == ["AAPL", "BRK.B"] and "SPY" in manifest["failed"]
    assert logs
    errors = []
    for responses in ([_http_error(429)] * 5, [urllib.error.URLError("down")] * 5):
        failing, _, _ = _client(responses)
        with pytest.raises(tiingo.TiingoError) as raised:
            failing.get_json("/tiingo/daily/AAPL/prices")
        errors.append(str(raised.value))
        assert raised.value.__cause__ is None
    blob = "\n".join(logs + errors + [repr(client)])
    assert TOKEN not in blob
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and all(TOKEN.encode() not in p.read_bytes() for p in files)


def test_short_history_is_flagged_suspect(tmp_path):
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    rows = json.dumps(_price_rows(["2025-11-05"])).encode()
    client, _, _ = _client([rows])
    manifest = tiingo.download_daily(client, ["LEH"], tmp_path, supported=known)
    assert manifest["symbols"]["LEH"]["suspect"] is True
    assert tiingo.MIN_ROWS == 5
    client, _, _ = _client(
        [json.dumps(_price_rows([f"2020-01-0{d}" for d in range(1, 6)])).encode()]
    )
    manifest = tiingo.download_daily(client, ["AAPL"], tmp_path, supported=known)
    assert manifest["symbols"]["AAPL"]["suspect"] is False
    summary = tiingo.coverage(tmp_path)["summary"]["suspect_short_history"]
    assert summary == {"count": 1, "symbols": ["LEH"], "min_rows": 5}


def test_unknown_symbol_skipped_without_a_request_and_locked_is_cache_only(tmp_path):
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    client, transport, _ = _client([])
    manifest = tiingo.download_daily(client, ["ZZZZ"], tmp_path, supported=known)
    assert manifest["skipped"]["ZZZZ"]["reason"] == "not in supported_tickers"
    assert transport.calls == []
    tiingo.download_daily(client, ["AAPL"], tmp_path / "other", supported=known, locked=True)
    assert transport.calls == [] and not (tmp_path / "other").exists()


def test_universe_readers(tmp_path):
    (tmp_path / "s.txt").write_text("# c\nAAPL\n\nbrk.b # x\n")
    assert tiingo.read_symbols_file(tmp_path / "s.txt") == ["AAPL", "BRK.B"]
    (tmp_path / "m.json").write_text(json.dumps({"intervals": {"B": [], "A": []}}))
    assert tiingo.membership_symbols(tmp_path / "m.json") == ["A", "B"]
    holdings = tmp_path / "h"
    holdings.mkdir()
    (holdings / "2001.csv").write_text('Company,Weight,Ticker\n"A, Inc",1.0,XOM\nB,2.0,GE\n')
    assert tiingo.holdings_symbols(holdings) == ["GE", "XOM"]
    assert tiingo.holdings_symbols(tmp_path / "missing") == []


def test_coverage_against_kaggle(tmp_path):
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    client, _, _ = _client(
        [
            json.dumps(_price_rows(["1999-12-01", "2020-01-02"])).encode(),
            json.dumps(_price_rows(["2008-09-12"])).encode(),
        ]
    )
    root = tmp_path / "tiingo"
    tiingo.download_daily(client, ["BRK.B", "LEH"], root, supported=known)
    kaggle = tmp_path / "kaggle"
    (kaggle / "Stocks").mkdir(parents=True)
    (kaggle / "Stocks" / "brk-b.us.txt").write_text(
        "Date,Open,High,Low,Close,Volume,OpenInt\n2000-01-03,1,1,1,1,1,0\n2017-11-10,1,1,1,1,1,0\n"
    )
    report = tiingo.coverage(root, kaggle)
    summary = report["summary"]
    assert summary["symbols"] == 2 and summary["in_kaggle"] == 1
    assert summary["history_from_2000_01_or_earlier"] == 1  # BRK-B only
    assert summary["tiingo_starts_earlier"] == 1 and summary["first_date_equal"] == 0
    assert summary["suspect_short_history"]["symbols"] == ["BRK.B", "LEH"]  # 2 and 1 rows
    assert summary["delisted_resolved"] == 1  # LEH ended 2008, BRK-B is current
    assert report["symbols"]["LEH"]["kaggle"] is None
    assert report["symbols"]["BRK.B"]["kaggle"] == {
        "first_date": "2000-01-03",
        "last_date": "2017-11-10",
        "rows": 2,
    }


def test_entries_record_their_requested_window_and_older_entries_are_backfilled(tmp_path):
    """The manifest's global start/end describe only the latest run, so each entry keeps its own.

    Entries written before per-entry windows existed inherit the global values they were
    downloaded with, before a run with another start overwrites those globals.
    """
    known = tiingo.supported_index(_table(SUPPORTED_ROWS))
    client, _, _ = _client([json.dumps(_price_rows(["2020-01-02"])).encode()])
    manifest = tiingo.download_daily(client, ["AAPL"], tmp_path, supported=known)
    entry = manifest["symbols"]["AAPL"]
    assert (entry["requested_start"], entry["requested_end"]) == (tiingo.DEFAULT_START, None)
    saved = json.loads((tmp_path / "manifest.json").read_text())
    for key in ("requested_start", "requested_end"):  # an entry from before this field
        del saved["symbols"]["AAPL"][key]
    (tmp_path / "manifest.json").write_text(json.dumps(saved))
    client, _, _ = _client([json.dumps(_price_rows(["1993-01-29", "1993-02-01"])).encode()])
    manifest = tiingo.download_daily(client, ["SPY"], tmp_path, start="1993-01-01", supported=known)
    assert manifest["start"] == "1993-01-01"
    assert manifest["symbols"]["SPY"]["requested_start"] == "1993-01-01"
    assert manifest["symbols"]["SPY"]["requested_end"] is None
    assert manifest["symbols"]["AAPL"]["requested_start"] == tiingo.DEFAULT_START
    assert manifest["symbols"]["AAPL"]["requested_end"] is None
    saved = json.loads((tmp_path / "manifest.json").read_text())
    assert saved["symbols"]["AAPL"]["requested_start"] == tiingo.DEFAULT_START


def test_fetch_metadata_caches_names_and_failures(tmp_path):
    meta = json.dumps(
        {
            "ticker": "brk-b",
            "name": "Berkshire Hathaway Inc",
            "exchangeCode": "NYSE",
            "startDate": "1996-05-09",
            "endDate": "2026-12-31",
            "description": "long text",
        }
    ).encode()
    client, transport, _ = _client([meta, _http_error(404, b"Not found")])
    supported = {"BRK-B": {"ticker": "BRK-B"}, "OLD": {"ticker": "OLD"}}
    path = tmp_path / "meta.json"
    cache = tiingo.fetch_metadata(client, ["BRK.B", "OLD", "ZZZZ"], path, supported=supported)
    assert cache["symbols"]["BRK.B"]["name"] == "Berkshire Hathaway Inc"
    assert "description" not in cache["symbols"]["BRK.B"]
    assert transport.calls[0][0].endswith("/tiingo/daily/BRK-B")
    assert cache["failed"]["OLD"]["status"] == 404
    assert cache["failed"]["ZZZZ"]["reason"] == "not in supported_tickers"
    assert TOKEN not in path.read_text()
    again, transport2, _ = _client([])
    tiingo.fetch_metadata(again, ["BRK.B"], path, supported=supported)
    assert transport2.calls == []  # cached: no request

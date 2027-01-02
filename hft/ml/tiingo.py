"""Tiingo end-of-day adapter: supported-ticker list, daily bars, manifest and coverage.

Data acquisition only: nothing here computes returns, statistics or signals. Tiingo's
daily endpoint returns split/dividend-adjusted and raw OHLCV per date; this module
stores the response untouched (one parquet per symbol) and records provenance.

* `TiingoClient`: GET-only JSON client for `api.tiingo.com` (token in the
  `Authorization` header) with a spacing rate limiter (default 2 requests per second, far
  below the Power plan's 10,000 per hour) and bounded retries with back-off on 429, 5xx and
  connection errors. The token is only ever placed in a request header: it never appears in
  an exception message, a log line or a file.
* `supported_tickers`: the public `supported_tickers.zip` list (ticker, exchange,
  assetType, priceCurrency, startDate, endDate), cached with its sha256. Tiingo keeps
  delisted and renamed tickers with an `endDate`, so exact ticker matches against this list
  resolve names that left the index.
* `tiingo_ticker`: maps our dotted symbols (Wikipedia style, `BRK.B`) to Tiingo's form.
  Rule: an exact match in the supported list wins; otherwise `.` becomes `-` (`BRK-B`,
  `BF-B`; checked 2026-12-31: Tiingo lists `BRK-B` and `BF-B`, not the dotted forms).
* `download_daily`: per-symbol parquet `root/<SYMBOL>.parquet` named by OUR symbol (the
  repo convention, e.g. `BRK.B`) plus `root/manifest.json`; idempotent.
* `coverage`: per-symbol first/last date and row counts of Tiingo versus the Kaggle price
  archive (counts and dates only; never prices).
* `fetch_metadata`: the per-ticker metadata (`GET /tiingo/daily/<ticker>`: ticker, name,
  exchange, start and end date) cached in one JSON file; the company name identifies the
  entity behind a ticker's bars (family J identity checks). No prices.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from hft.ml.wave2 import write_json_atomic

API_HOST = "api.tiingo.com"
MEDIA_HOST = "apimedia.tiingo.com"
ALLOWED_HOSTS = frozenset({API_HOST, MEDIA_HOST})
SUPPORTED_URL = f"https://{MEDIA_HOST}/docs/tiingo/daily/supported_tickers.zip"
ATTEMPTS = 5  # per request, including the first
BACKOFF_FIRST = 5.0  # seconds before the first retry; doubles up to BACKOFF_MAX
BACKOFF_MAX = 60.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
DEFAULT_START = "1998-01-01"
MIN_ROWS = 5  # a symbol with fewer daily rows than this is a suspect (junk) history
MANIFEST_EVERY = 25  # symbols between manifest flushes (a final flush always happens)
SYMBOL_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9.\-_]{0,14}$")  # also a safe file name
SUPPORTED_COLUMNS = ("ticker", "exchange", "assetType", "priceCurrency", "startDate", "endDate")

# Daily-price columns in the stored parquet, in order; `date` is date32, the rest float64.
PRICE_COLUMNS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "adjOpen",
    "adjHigh",
    "adjLow",
    "adjClose",
    "adjVolume",
    "divCash",
    "splitFactor",
)
PRICE_SCHEMA = pa.schema(
    [pa.field("date", pa.date32())] + [pa.field(name, pa.float64()) for name in PRICE_COLUMNS]
)

Transport = Callable[[str, dict[str, str]], bytes]


class TiingoError(RuntimeError):
    """A failed Tiingo request: `status` (0 for connection errors) and a body prefix."""

    def __init__(self, message: str, status: int = 0, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the Authorization header is never re-sent to another host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the 3xx then surfaces as an HTTPError


_OPENER = urllib.request.build_opener(_NoRedirect)


def _transport(url: str, headers: dict[str, str]) -> bytes:
    """GET `url` with `headers` (no redirects); raises `urllib.error.HTTPError` on non-2xx."""
    request = urllib.request.Request(url, headers=headers)
    with _OPENER.open(request, timeout=60) as response:
        body = response.read()
        if response.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        return body


class TiingoClient:
    """Rate-limited, GET-only client restricted to Tiingo's hosts.

    The token is sent only to `api.tiingo.com`, as `Authorization: Token <token>`; the
    public media host (supported tickers) is fetched without credentials. Requests are
    spaced at least `1 / rate_per_second` seconds apart (a token bucket of capacity one).
    """

    def __init__(
        self,
        token: str,
        rate_per_second: float = 2.0,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not token:
            raise TiingoError("a Tiingo token is required (set TIINGO_API_KEY)")
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be positive")
        self._token = token
        self._interval = 1.0 / rate_per_second
        self._transport = transport or _transport
        self._clock, self._sleep = clock, sleep
        self._last = -1e9

    def __repr__(self) -> str:  # never expose the token through a repr or a traceback
        return f"TiingoClient(interval={self._interval:.3f}s)"

    def get_json(self, path: str, params: dict[str, str] | None = None):
        """Parsed JSON of `https://api.tiingo.com<path>?<params>` (authenticated)."""
        query = f"?{urllib.parse.urlencode(params)}" if params else ""
        body = self._fetch(f"https://{API_HOST}{path}{query}", authenticated=True)
        try:
            return json.loads(body)
        except ValueError:
            raise TiingoError(
                f"undecodable JSON from {path}", 200, body[:120].decode("utf-8", "replace")
            ) from None

    def get_bytes(self, url: str) -> bytes:
        """Raw body of a public Tiingo URL (no credentials are sent)."""
        return self._fetch(url, authenticated=False)

    def _fetch(self, url: str, *, authenticated: bool) -> bytes:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme != "https" or parts.netloc not in ALLOWED_HOSTS:
            raise TiingoError(f"refusing a request outside Tiingo: {parts.netloc}")
        if authenticated and parts.netloc != API_HOST:
            raise TiingoError("the token is only sent to the API host")
        headers = {"Accept-Encoding": "gzip", "User-Agent": "hft-research"}
        if authenticated:
            headers["Authorization"] = f"Token {self._token}"
        label = parts.path  # log/raise the path only
        for attempt in range(ATTEMPTS):
            wait = self._last + self._interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            last = attempt == ATTEMPTS - 1
            delay = min(BACKOFF_FIRST * 2**attempt, BACKOFF_MAX)
            try:
                return self._transport(url, headers)
            except urllib.error.HTTPError as error:
                body = _body_prefix(error)
                if error.code not in RETRY_STATUS or last:
                    raise TiingoError(
                        f"Tiingo answered {error.code} for {label}: {body}", error.code, body
                    ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if last:
                    raise TiingoError(
                        f"network error for {label}: {type(error).__name__}"
                    ) from None
            self._sleep(delay)
        raise TiingoError(f"no answer from {label}")  # pragma: no cover - loop always returns


def _body_prefix(error: urllib.error.HTTPError, limit: int = 160) -> str:
    """First `limit` characters of an HTTP error body (never any request header)."""
    try:
        return error.read()[:limit].decode("utf-8", "replace")
    except (OSError, ValueError):  # an unreadable body is not worth masking the status
        return ""


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file, streamed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# -- supported tickers ---------------------------------------------------------------------


def parse_supported(payload: bytes) -> list[dict[str, str]]:
    """Rows of `supported_tickers.zip` (one CSV) as dicts with `SUPPORTED_COLUMNS` keys."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise TiingoError(f"expected one CSV in the supported-tickers zip, got {names}")
        text = archive.read(names[0]).decode("utf-8")
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in SUPPORTED_COLUMNS if c not in (reader.fieldnames or ())]
    if missing:
        raise TiingoError(f"supported-tickers CSV lacks columns {missing}")
    return [{c: (row.get(c) or "").strip() for c in SUPPORTED_COLUMNS} for row in reader]


def supported_tickers(client: TiingoClient, cache_dir: Path, *, refresh: bool = False):
    """Tiingo's supported-ticker list as a pyarrow Table (all-string columns).

    Cached as `cache_dir/supported_tickers.parquet` with `supported_tickers.json` holding
    the sha256 of the downloaded zip and of the parquet, the row count and the fetch time.
    """
    cache_dir = Path(cache_dir)
    parquet = cache_dir / "supported_tickers.parquet"
    if parquet.exists() and not refresh:
        return pq.read_table(parquet)
    payload = client.get_bytes(SUPPORTED_URL)
    rows = parse_supported(payload)
    table = pa.table({c: pa.array([r[c] for r in rows], pa.string()) for c in SUPPORTED_COLUMNS})
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, parquet)
    write_json_atomic(
        cache_dir / "supported_tickers.json",
        {
            "url": SUPPORTED_URL,
            "rows": table.num_rows,
            "zip_sha256": hashlib.sha256(payload).hexdigest(),
            "parquet_sha256": sha256_file(parquet),
            "fetched_at": _now(),
        },
        indent=2,
        sort_keys=True,
    )
    return table


def supported_index(table) -> dict[str, dict[str, str]]:
    """Ticker -> one supported row. A ticker listed twice keeps the row with the latest end."""
    index: dict[str, dict[str, str]] = {}
    for row in table.to_pylist():
        ticker = row["ticker"].upper()
        old = index.get(ticker)
        if old is None or (row["endDate"], row["startDate"]) > (old["endDate"], old["startDate"]):
            index[ticker] = row
    return index


def supported_counts(table) -> dict:
    """Counts of the supported list by assetType and exchange (for the `tickers` command)."""
    rows = table.to_pylist()
    return {
        "rows": len(rows),
        "by_assetType": dict(Counter(r["assetType"] or "?" for r in rows).most_common()),
        "by_exchange": dict(Counter(r["exchange"] or "?" for r in rows).most_common()),
    }


def tiingo_ticker(symbol: str, known: dict[str, dict[str, str]] | None) -> str | None:
    """Tiingo's ticker for our `symbol`, or None when `known` has neither form.

    Exact match first, then dots to dashes (`BRK.B` -> `BRK-B`). With `known` None (no
    supported list) the dash form is returned without a check.
    """
    symbol = symbol.strip().upper()
    dashed = symbol.replace(".", "-")
    if known is None:
        return dashed
    for candidate in (symbol, dashed):
        if candidate in known:
            return candidate
    return None


# -- daily bars ----------------------------------------------------------------------------


def rows_to_table(rows: Sequence[dict]):
    """The `/daily/<t>/prices` JSON rows as a table with `PRICE_SCHEMA`, one row per date.

    The API stamps dates as `2020-01-02T00:00:00.000Z`; only the date is kept. Duplicate
    dates (not expected) keep the last row. Missing numeric fields become nulls.
    """
    by_date: dict[date, dict] = {}
    for row in rows:
        by_date[date.fromisoformat(str(row["date"])[:10])] = row
    days = sorted(by_date)
    columns: dict[str, pa.Array] = {"date": pa.array(days, pa.date32())}
    for name in PRICE_COLUMNS:
        columns[name] = pa.array(
            [None if by_date[d].get(name) is None else float(by_date[d][name]) for d in days],
            pa.float64(),
        )
    return pa.table(columns, schema=PRICE_SCHEMA)


def _entry(
    table,
    path: Path,
    ticker: str,
    info: dict[str, str] | None,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """One manifest entry; `start`/`end` are the request window this symbol was fetched with."""
    dates = table.column("date")
    entry = {
        "ticker": ticker,
        "file": path.name,
        "requested_start": start,
        "requested_end": end,
        "rows": table.num_rows,
        "suspect": table.num_rows < MIN_ROWS,
        "first_date": dates[0].as_py().isoformat() if table.num_rows else None,
        "last_date": dates[-1].as_py().isoformat() if table.num_rows else None,
        "sha256": sha256_file(path),
        "fetched_at": _now(),
    }
    if info:
        entry["exchange"] = info["exchange"]
        entry["assetType"] = info["assetType"]
        entry["supported_start"] = info["startDate"]
        entry["supported_end"] = info["endDate"]
    return entry


def load_manifest(root: Path) -> dict:
    """The saved manifest, or an empty one."""
    path = Path(root) / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    return {"symbols": {}, "skipped": {}, "failed": {}}


def download_daily(
    client: TiingoClient,
    symbols: Iterable[str],
    root: Path,
    *,
    start: str = DEFAULT_START,
    end: str | None = None,
    locked: bool = False,
    refresh: bool = False,
    supported: dict[str, dict[str, str]] | None = None,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Download daily bars for `symbols` into `root` and return the manifest.

    * `symbols` are OUR symbols (`BRK.B`); each is mapped with `tiingo_ticker`. A symbol
      absent from `supported` (when given), or answered 404 by the API, goes to
      `manifest["skipped"]` with the reason; any other failure goes to `manifest["failed"]`
      with the error class and status, and does not stop the run.
    * Idempotent: a symbol with a manifest entry and an existing file is skipped without a
      request unless `refresh`. Skipped and failed symbols are retried on the next run.
    * `locked=True` is cache-only mode: no network request is made, nothing is written,
      and symbols missing from the cache are left out of the manifest.
    * The manifest is flushed every `MANIFEST_EVERY` symbols and at the end (also when a
      KeyboardInterrupt or other error aborts the loop), so a rerun resumes.
    * The global `start`/`end` describe only the latest run, so every entry records its own
      `requested_start`/`requested_end`. Entries written before that field existed inherit
      the global values they were downloaded with, before this run overwrites them.
    """
    root = Path(root)
    manifest = load_manifest(root)
    if "start" in manifest:
        for old in manifest["symbols"].values():
            old.setdefault("requested_start", manifest["start"])
            old.setdefault("requested_end", manifest.get("end"))
    manifest.update({"start": start, "end": end, "source": f"https://{API_HOST}/tiingo/daily"})
    done = 0
    try:
        for symbol in dict.fromkeys(s.strip().upper() for s in symbols):
            path = root / f"{symbol}.parquet"
            if not SYMBOL_PATTERN.match(symbol):
                manifest["failed"][symbol] = {"error": "InvalidSymbol", "status": 0}
                continue
            if symbol in manifest["symbols"] and path.exists() and not refresh:
                continue
            if locked:
                continue
            ticker = tiingo_ticker(symbol, supported)
            if ticker is None:
                manifest["skipped"][symbol] = {"reason": "not in supported_tickers"}
                manifest["failed"].pop(symbol, None)
                continue
            params = {"startDate": start, "format": "json"}
            if end:
                params["endDate"] = end
            try:
                rows = client.get_json(f"/tiingo/daily/{urllib.parse.quote(ticker)}/prices", params)
            except TiingoError as error:
                if error.status == 404:
                    manifest["skipped"][symbol] = {"reason": "404 from Tiingo", "ticker": ticker}
                    manifest["failed"].pop(symbol, None)
                else:
                    manifest["failed"][symbol] = {
                        "error": type(error).__name__,
                        "status": error.status,
                        "ticker": ticker,
                    }
                log(f"{symbol}: {error.status or 'error'}")
                continue
            if not isinstance(rows, list) or not rows:
                manifest["skipped"][symbol] = {"reason": "no rows", "ticker": ticker}
                manifest["failed"].pop(symbol, None)
                continue
            table = rows_to_table(rows)
            root.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f".{path.name}.tmp")
            pq.write_table(table, temp)
            temp.replace(path)
            info = (supported or {}).get(ticker)
            manifest["symbols"][symbol] = _entry(table, path, ticker, info, start, end)
            manifest["skipped"].pop(symbol, None)
            manifest["failed"].pop(symbol, None)
            done += 1
            log(f"{symbol}: {table.num_rows} rows")
            if done % MANIFEST_EVERY == 0:
                _flush(root, manifest)
    finally:
        if not locked and (done or not (root / "manifest.json").exists()):
            _flush(root, manifest)
    return manifest


def _flush(root: Path, manifest: dict) -> None:
    manifest["updated_at"] = _now()
    write_json_atomic(Path(root) / "manifest.json", manifest, indent=1, sort_keys=True)


# -- metadata ------------------------------------------------------------------------------

META_FIELDS = ("ticker", "name", "exchangeCode", "startDate", "endDate")


def fetch_metadata(
    client: TiingoClient,
    symbols: Iterable[str],
    path: Path,
    *,
    supported: dict[str, dict[str, str]] | None = None,
    refresh: bool = False,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Metadata of OUR `symbols` from `/tiingo/daily/<ticker>`, cached in `path` (JSON).

    The cache is `{"symbols": {symbol: {META_FIELDS..., "fetched_at"}}, "failed": {...}}`;
    the long `description` field is not kept. A cached symbol is not requested again unless
    `refresh`. A symbol absent from `supported` (when given) or answered with an error goes
    to `failed` with the reason or status and is retried on the next run. The file is
    flushed every `MANIFEST_EVERY` symbols and at the end (also on an abort).
    """
    path = Path(path)
    cache = json.loads(path.read_text()) if path.exists() else {}
    cache.setdefault("symbols", {})
    cache.setdefault("failed", {})
    done = 0
    try:
        for symbol in dict.fromkeys(s.strip().upper() for s in symbols):
            if symbol in cache["symbols"] and not refresh:
                continue
            ticker = tiingo_ticker(symbol, supported)
            if ticker is None:
                cache["failed"][symbol] = {"reason": "not in supported_tickers"}
                continue
            try:
                payload = client.get_json(f"/tiingo/daily/{urllib.parse.quote(ticker)}")
            except TiingoError as error:
                cache["failed"][symbol] = {"status": error.status, "ticker": ticker}
                log(f"{symbol}: {error.status or 'error'}")
                continue
            if not isinstance(payload, dict) or not payload.get("name"):
                cache["failed"][symbol] = {"reason": "no name in the answer", "ticker": ticker}
                continue
            cache["symbols"][symbol] = {k: payload.get(k) for k in META_FIELDS} | {
                "fetched_at": _now()
            }
            cache["failed"].pop(symbol, None)
            done += 1
            if done % MANIFEST_EVERY == 0:
                write_json_atomic(path, cache, indent=1, sort_keys=True)
    finally:
        if done or not path.exists():
            write_json_atomic(path, cache, indent=1, sort_keys=True)
    return cache


# -- universe ------------------------------------------------------------------------------


def read_symbols_file(path: Path) -> list[str]:
    """One symbol per line; blank lines and `#` comments ignored."""
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            out.append(line.upper())
    return out


def membership_symbols(path: Path) -> list[str]:
    """Every symbol with an interval in `membership.json` (key `intervals`)."""
    return sorted(json.loads(Path(path).read_text())["intervals"])


def holdings_symbols(directory: Path) -> list[str]:
    """Every ticker in the yearly `*.csv` holdings files (Company, Weight, Ticker)."""
    found: set[str] = set()
    for csv_path in sorted(Path(directory).rglob("*.csv")):
        with csv_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                ticker = (row.get("Ticker") or "").strip().upper()
                if ticker and SYMBOL_PATTERN.match(ticker):
                    found.add(ticker)
    return sorted(found)


# -- coverage ------------------------------------------------------------------------------


def kaggle_file(kaggle_root: Path, symbol: str) -> Path | None:
    """The Kaggle price file for `symbol` (lower case, dots to dashes), Stocks then ETFs."""
    name = f"{symbol.lower().replace('.', '-')}.us.txt"
    for folder in ("Stocks", "ETFs"):
        path = Path(kaggle_root) / folder / name
        if path.exists():
            return path
    return None


def kaggle_span(path: Path) -> dict:
    """First/last date and row count of a Kaggle `Date,Open,...` file (dates and counts only)."""
    first = last = None
    rows = 0
    with path.open() as handle:
        next(handle, None)  # header
        for line in handle:
            stamp = line.split(",", 1)[0].strip()
            if not stamp:
                continue
            first = first or stamp
            last = stamp
            rows += 1
    return {"first_date": first, "last_date": last, "rows": rows}


def coverage(root: Path, kaggle_root: Path | None = None) -> dict:
    """Per-symbol Tiingo span (from the manifest) versus Kaggle's, plus summary counts."""
    manifest = load_manifest(root)
    per_symbol: dict[str, dict] = {}
    for symbol, entry in sorted(manifest["symbols"].items()):
        row = {
            "tiingo": {k: entry[k] for k in ("first_date", "last_date", "rows")},
            "supported_end": entry.get("supported_end"),
        }
        if kaggle_root is not None:
            path = kaggle_file(kaggle_root, symbol)
            row["kaggle"] = kaggle_span(path) if path else None
        per_symbol[symbol] = row
    cutoff = _delisted_cutoff(per_symbol)
    suspects = sorted(s for s, r in per_symbol.items() if r["tiingo"]["rows"] < MIN_ROWS)
    summary = {
        "symbols": len(per_symbol),
        "skipped": len(manifest["skipped"]),
        "failed": len(manifest["failed"]),
        "history_from_2000_01_or_earlier": sum(
            1 for r in per_symbol.values() if (r["tiingo"]["first_date"] or "9") <= "2000-01-31"
        ),
        "suspect_short_history": {
            "count": len(suspects),
            "symbols": suspects,
            "min_rows": MIN_ROWS,
        },
        "delisted_resolved": sum(
            1 for r in per_symbol.values() if r["supported_end"] and r["supported_end"] < cutoff
        ),
    }
    if kaggle_root is not None:
        both = [r for r in per_symbol.values() if r["kaggle"]]
        summary["in_kaggle"] = len(both)
        summary["first_date_equal"] = sum(
            1 for r in both if r["tiingo"]["first_date"] == r["kaggle"]["first_date"]
        )
        summary["tiingo_starts_earlier"] = sum(
            1 for r in both if r["tiingo"]["first_date"] < r["kaggle"]["first_date"]
        )
        summary["tiingo_starts_later"] = sum(
            1 for r in both if r["tiingo"]["first_date"] > r["kaggle"]["first_date"]
        )
        summary["tiingo_more_rows"] = sum(
            1 for r in both if r["tiingo"]["rows"] > r["kaggle"]["rows"]
        )
    return {"summary": summary, "symbols": per_symbol}


def _delisted_cutoff(per_symbol: dict[str, dict]) -> str:
    """ISO date 30 days before the latest supported end date: names ending earlier are delisted."""
    ends = [r["supported_end"] for r in per_symbol.values() if r["supported_end"]]
    if not ends:
        return ""
    return (date.fromisoformat(max(ends)) - timedelta(days=30)).isoformat()

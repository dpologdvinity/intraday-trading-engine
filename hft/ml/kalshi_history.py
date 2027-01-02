"""Kalshi public-API history cache for the family N maker replay (development window only).

Pre-registration: docs/specs/2027-01-02-kalshi-maker-preregistration.md. No key, no account,
no orders: every request is an unauthenticated GET against the public trade API
(`BASE`). The cache lives under `data/kalshi/history/` (never committed):

    manifest.json              window, historical cutoff, request and row counts, timestamps
    cutoff.json                GET /historical/cutoff
    series.json                GET /series (every series: ticker, title, category, tags, fees)
    trades/<YYYY>/<date>.jsonl.gz   every trade printed on that UTC day (newest first as served)
    trades/_state/<date>.json  cursor and row count of a day that is still being paged
    trades/_state/<date>.part.jsonl rows of that unfinished day (appended page by page)
    markets.jsonl              one trimmed `/historical/markets` row per traded market
    events.jsonl               one trimmed `/events` row per event of those markets

Design choices (disclosed in docs/kalshi-maker-results.md):

- Trades are pulled for the whole exchange by UTC day with `min_ts`/`max_ts`, not per
  market: about 4,000 prints a day in 2021-2024 makes that about 5,000 requests for the
  window, against one or more requests for each of the ~10^5 markets. The universe filter
  is applied afterwards, in the replay.
- The market universe is the set of markets with at least one print in the window (a market
  without prints can never trigger a decision or a fill). Markets and their events are then
  fetched in batches of `BATCH` tickers.
- The window guard (`DEV_START`..`DEV_END`, UTC) refuses any trade request outside the
  development window. A market that trades in the window but closes after `DEV_END` keeps
  only its identity and times on disk: `result` and the settlement fields are dropped
  before the row is written, so no outcome from the validation window reaches the cache.
- Pacing: at most `MAX_RATE` requests per second, and the server's token bucket
  (`x-ratelimit-remaining`, `x-ratelimit-cost`, `x-ratelimit-reset` headers) is honoured,
  because other local processes (the forward order-book recorder) share the same bucket.
  429 and 5xx answers and network errors back off exponentially (capped) and retry.
"""

from __future__ import annotations

import gzip
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

BASE = "https://api.elections.kalshi.com/trade-api/v2"
DEV_START = date(2021, 7, 1)
DEV_END = date(2024, 6, 30)  # inclusive, UTC
MAX_RATE = 2.0  # requests per second
PAGE = 1000
BATCH = 100
MAX_RETRIES = 10
MAX_BACKOFF = 120.0
RETRY_CODES = frozenset({429, 500, 502, 503, 504})

MARKET_FIELDS = (
    "ticker",
    "event_ticker",
    "market_type",
    "title",
    "yes_sub_title",
    "open_time",
    "close_time",
    "expected_expiration_time",
    "settlement_ts",
    "result",
    "settlement_value_dollars",
    "status",
    "volume_fp",
    "price_level_structure",
    "strike_type",
    "can_close_early",
    "mve_collection_ticker",
)
OUTCOME_FIELDS = ("result", "settlement_ts", "settlement_value_dollars", "status")
EVENT_FIELDS = (
    "event_ticker",
    "series_ticker",
    "category",
    "title",
    "sub_title",
    "mutually_exclusive",
    "strike_date",
)
TRADE_FIELDS = (
    "trade_id",
    "ticker",
    "created_time",
    "yes_price_dollars",
    "no_price_dollars",
    "count_fp",
    "taker_side",
    "is_block_trade",
)


class WindowError(ValueError):
    """A request would read data outside the development window."""


def window_end_ts() -> int:
    """Last second of the development window (UTC), as a Unix timestamp."""
    return day_bounds(DEV_END)[1]


def day_bounds(day: date) -> tuple[int, int]:
    """`(min_ts, max_ts)` of one UTC day, both inclusive, as Unix seconds."""
    start = int(datetime(day.year, day.month, day.day, tzinfo=UTC).timestamp())
    return start, start + 86_399


def check_window(min_ts: int, max_ts: int) -> None:
    """Raise `WindowError` unless `[min_ts, max_ts]` lies inside the development window."""
    lo, hi = day_bounds(DEV_START)[0], window_end_ts()
    if min_ts < lo or max_ts > hi or min_ts > max_ts:
        raise WindowError(
            f"trade request {min_ts}..{max_ts} outside the development window {lo}..{hi}"
        )


def parse_ts(text: str | None) -> float | None:
    """Unix seconds of an API timestamp such as `2022-06-01T20:30:00Z` (None stays None)."""
    if not text:
        return None
    return datetime.fromisoformat(text).timestamp()


Opener = Callable[[urllib.request.Request, float], Any]


def _default_open(request: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(request, timeout=timeout)


@dataclass
class Client:
    """Paced, retrying GET client for the public API. `opener` is injectable for tests."""

    base: str = BASE
    max_rate: float = MAX_RATE
    opener: Opener = _default_open
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    timeout: float = 60.0
    requests: int = 0
    retries: int = 0
    _last: float = field(default=-1e18, repr=False)
    _bucket_wait: float = field(default=0.0, repr=False)

    def _pace(self) -> None:
        gap = 1.0 / self.max_rate
        wait = max(self._last + gap - self.clock(), self._bucket_wait)
        if wait > 0:
            self.sleep(wait)
        self._bucket_wait = 0.0
        self._last = self.clock()

    def _note_bucket(self, headers) -> None:
        """Wait for the bucket to refill before the next request when it is nearly empty."""
        try:
            remaining = float(headers.get("x-ratelimit-remaining"))
            cost = float(headers.get("x-ratelimit-cost"))
            reset = float(headers.get("x-ratelimit-reset"))
        except (TypeError, ValueError):
            return
        if remaining < cost:
            self._bucket_wait = max(reset, 0.0) + 0.05

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict:
        """Decoded JSON of `GET base + path?params`; retries 429/5xx and network errors."""
        query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v != ""})
        url = self.base + path + (f"?{query}" if query else "")
        request = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "hft-research/1.0"}
        )
        delay = 1.0
        for attempt in range(MAX_RETRIES + 1):
            self._pace()
            self.requests += 1
            try:
                with self.opener(request, self.timeout) as response:
                    body = response.read()
                    self._note_bucket(response.headers)
                return json.loads(body)
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_CODES or attempt == MAX_RETRIES:
                    raise
                reset = error.headers.get("x-ratelimit-reset") if error.headers else None
                wait = float(reset) + 0.1 if reset else delay
            except (
                urllib.error.URLError,
                http.client.HTTPException,  # IncompleteRead: a truncated chunked body
                OSError,  # connection resets and socket timeouts
                json.JSONDecodeError,  # a truncated body that still closed cleanly
            ):
                if attempt == MAX_RETRIES:
                    raise
                wait = delay
            self.retries += 1
            self.sleep(min(wait, MAX_BACKOFF))
            delay = min(delay * 2, MAX_BACKOFF)
        raise RuntimeError("unreachable")

    def pages(self, path: str, key: str, params: dict[str, Any], cursor: str = "") -> Iterator:
        """Yield `(rows, next_cursor)` for each page of a cursor-paged listing."""
        while True:
            page = self.get(path, {**params, "cursor": cursor})
            cursor = page.get("cursor") or ""
            yield page.get(key) or [], cursor
            if not cursor:
                return


# -- cache helpers ---------------------------------------------------------------------------


def write_json(path: Path, value: Any) -> None:
    """Write JSON atomically (temporary file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True))
    os.replace(tmp, path)


def read_json(path: Path, default: Any = None) -> Any:
    """Decoded JSON of `path`, or `default` when the file does not exist."""
    return json.loads(path.read_text()) if path.exists() else default


def trim(row: dict, fields: Iterable[str]) -> dict:
    """`row` restricted to `fields` (missing keys become None)."""
    return {k: row.get(k) for k in fields}


def day_path(root: Path, day: date) -> Path:
    """Cache path of one complete UTC day of trades."""
    return root / "trades" / f"{day.year}" / f"{day.isoformat()}.jsonl.gz"


def days(start: date = DEV_START, end: date = DEV_END) -> list[date]:
    """Every date from `start` to `end`; `WindowError` outside the development window."""
    if start < DEV_START or end > DEV_END:
        raise WindowError(f"days {start}..{end} outside {DEV_START}..{DEV_END}")
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def read_day(root: Path, day: date) -> list[dict]:
    """The cached trades of one UTC day (empty if the day is not complete)."""
    path = day_path(root, day)
    if not path.exists():
        return []
    with gzip.open(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def download_day(client: Client, root: Path, day: date) -> int:
    """Page one UTC day of trades into the cache; resumes from a saved cursor. Row count."""
    final = day_path(root, day)
    if final.exists():
        return -1
    lo, hi = day_bounds(day)
    check_window(lo, hi)
    state_dir = root / "trades" / "_state"
    state_path = state_dir / f"{day.isoformat()}.json"
    part = state_dir / f"{day.isoformat()}.part.jsonl"
    state = read_json(state_path, {"cursor": "", "rows": 0, "pages": 0})
    if not state["cursor"] and part.exists():
        part.unlink()  # a day with no saved cursor restarts from its first page
        state = {"cursor": "", "rows": 0, "pages": 0}
    state_dir.mkdir(parents=True, exist_ok=True)
    params = {"min_ts": lo, "max_ts": hi, "limit": PAGE}
    for rows, cursor in client.pages("/historical/trades", "trades", params, state["cursor"]):
        with part.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(trim(row, TRADE_FIELDS)) + "\n")
        state = {"cursor": cursor, "rows": state["rows"] + len(rows), "pages": state["pages"] + 1}
        if cursor:
            write_json(state_path, state)
    final.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    tmp = final.with_suffix(".tmp")
    count = 0
    with part.open() if part.exists() else open(os.devnull) as src, gzip.open(tmp, "wt") as dst:
        for line in src:
            trade = json.loads(line)
            if trade["trade_id"] in seen:  # a page repeated after a resume
                continue
            seen.add(trade["trade_id"])
            dst.write(line)
            count += 1
    os.replace(tmp, final)
    for path in (part, state_path):
        if path.exists():
            path.unlink()
    return count


def traded_tickers(root: Path) -> dict[str, tuple[float, float, int]]:
    """`ticker -> (first print ts, last print ts, prints)` over every cached day."""
    out: dict[str, list] = {}
    for day in days():
        for t in read_day(root, day):
            ts = parse_ts(t["created_time"])
            if ts is None:  # every served trade has a timestamp; skip a malformed row
                continue
            cur = out.get(t["ticker"])
            if cur is None:
                out[t["ticker"]] = [ts, ts, 1]
            else:
                cur[0], cur[1], cur[2] = min(cur[0], ts), max(cur[1], ts), cur[2] + 1
    return {k: (v[0], v[1], v[2]) for k, v in out.items()}


def scrub_outcome(row: dict, end_ts: float) -> dict:
    """Drop outcome fields of a market that closes after the development window."""
    close = parse_ts(row.get("close_time"))
    if close is None or close > end_ts:
        row = dict(row)
        for key in OUTCOME_FIELDS:
            row[key] = None
        row["after_window"] = True
    else:
        row = dict(row)
        row["after_window"] = False
    return row


def _jsonl_keys(path: Path, key: str) -> set[str]:
    if not path.exists():
        return set()
    with path.open() as handle:
        return {json.loads(line)[key] for line in handle if line.strip()}


def _one_market(client: Client, ticker: str) -> list[dict]:
    """The market row of one ticker by path (tickers with commas cannot be batched)."""
    try:
        row = client.get("/historical/markets/" + urllib.parse.quote(ticker, safe=""))
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return []
        raise
    return [row["market"]] if row.get("market") else []


def download_markets(client: Client, root: Path, tickers: Iterable[str]) -> int:
    """Fetch trimmed historical market rows for `tickers` in batches; resumable. New rows.

    Tickers that contain a comma (for example `CASED-22JUN01-T160,000`) would split the
    comma-separated `tickers` filter, so each is fetched alone by path.
    """
    path = root / "markets.jsonl"
    have = _jsonl_keys(path, "ticker")
    todo = sorted(set(tickers) - have)
    single = [t for t in todo if "," in t]
    todo = [t for t in todo if "," not in t]
    end_ts = float(window_end_ts())
    added = 0
    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)] + [[t] for t in single]
    for batch in batches:
        rows: list[dict] = []
        if len(batch) == 1 and "," in batch[0]:
            rows = _one_market(client, batch[0])
        else:
            for page, _ in client.pages(
                "/historical/markets", "markets", {"tickers": ",".join(batch), "limit": PAGE}
            ):
                rows.extend(page)
        found = {r["ticker"] for r in rows}
        with path.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(scrub_outcome(trim(row, MARKET_FIELDS), end_ts)) + "\n")
            for missing in sorted(set(batch) - found):  # recorded so a resume skips them
                handle.write(json.dumps({"ticker": missing, "missing": True}) + "\n")
        added += len(batch)
    return added


def download_events(client: Client, root: Path, event_tickers: Iterable[str]) -> int:
    """Fetch trimmed `/events` rows for `event_tickers` in batches; resumable. New rows."""
    path = root / "events.jsonl"
    have = _jsonl_keys(path, "event_ticker")
    todo = sorted(set(event_tickers) - have)
    added = 0
    for i in range(0, len(todo), BATCH):
        batch = todo[i : i + BATCH]
        rows = []
        for page, _ in client.pages(
            "/events", "events", {"tickers": ",".join(batch), "limit": 200}
        ):
            rows.extend(page)
        found = {r["event_ticker"] for r in rows}
        with path.open("a") as handle:
            for row in rows:
                handle.write(json.dumps(trim(row, EVENT_FIELDS)) + "\n")
            for missing in sorted(set(batch) - found):
                handle.write(json.dumps({"event_ticker": missing, "missing": True}) + "\n")
        added += len(batch)
    return added


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSON-lines file (empty when it does not exist)."""
    if not path.exists():
        return []
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def update_manifest(root: Path, client: Client, **extra: Any) -> dict:
    """Merge counts into `manifest.json` (requests accumulate across runs)."""
    path = root / "manifest.json"
    manifest = read_json(path, {})
    manifest.update(extra)
    manifest["window"] = [DEV_START.isoformat(), DEV_END.isoformat()]
    manifest["base"] = client.base
    manifest["requests"] = manifest.get("requests", 0) + client.requests
    manifest["retries"] = manifest.get("retries", 0) + client.retries
    manifest["updated"] = datetime.now(UTC).isoformat(timespec="seconds")
    client.requests = client.retries = 0
    write_json(path, manifest)
    return manifest

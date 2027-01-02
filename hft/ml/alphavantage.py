"""Alpha Vantage `LISTING_STATUS` adapter: point-in-time listing snapshots, cached as CSV.

Data acquisition only. `LISTING_STATUS` returns the US stocks and ETFs that were listed
(`state=active`) on a past `date`, or that have been delisted (`state=delisted`), with the
exchange, asset type, IPO date and delisting date. The all-US panel uses year-end
snapshots as point-in-time evidence of which names were listed when.

* The free tier allows 25 requests per day, so every request is recorded in a persistent
  `RequestLedger` (`requests.json`) BEFORE it is sent, and the client refuses to go past a
  rolling 24-hour cap of 20. A cached CSV is never requested again.
* The API key is a query parameter (that is how Alpha Vantage authenticates), so URLs are
  built here and never printed, logged or placed in an exception: errors carry the
  request description (state and date) and at most a scrubbed message prefix.
* The API answers HTTP 200 with a JSON message instead of CSV when a limit is reached or a
  parameter is rejected; `get_csv` turns that into `AlphaVantageError`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from hft.ml import httpget
from hft.ml.wave2 import write_json_atomic

HOST = "www.alphavantage.co"
PATH = "/query"
LISTING_COLUMNS = ("symbol", "name", "exchange", "assetType", "ipoDate", "delistingDate", "status")
DAILY_CAP = 20  # our own ceiling per rolling 24 hours; the free tier allows 25
MIN_INTERVAL = 15.0  # seconds between request starts (the free tier also limits per minute)
CONNECTION_ATTEMPTS = 2  # one retry after a connection error; each attempt is ledgered
Transport = Callable[[str, dict[str, str]], bytes]


class AlphaVantageError(RuntimeError):
    """A failed or data-less Alpha Vantage answer; `rejected` marks a refused parameter."""

    def __init__(self, message: str, *, rejected: bool = False, limited: bool = False):
        super().__init__(message)
        self.rejected = rejected  # the API said the request itself is invalid
        self.limited = limited  # the API said a quota or rate limit was reached


class BudgetExhausted(AlphaVantageError):
    """The local rolling 24-hour request cap is used up (no request was sent)."""


def _now() -> datetime:
    return datetime.now(UTC)


class RequestLedger:
    """Persistent record of requests sent, used to enforce a rolling 24-hour cap.

    `requests.json` holds a list of `{"at": ISO time, "what": description}`. `reserve` writes
    the entry before the caller sends the request, so a crash mid-request still counts.
    """

    def __init__(self, path: Path, cap: int = DAILY_CAP, *, now: Callable[[], datetime] = _now):
        self.path = Path(path)
        self.cap = cap
        self._now = now

    def _entries(self) -> list[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def used(self) -> int:
        """Requests recorded in the last 24 hours."""
        cutoff = (self._now() - timedelta(hours=24)).isoformat()
        return sum(1 for e in self._entries() if e["at"] > cutoff)

    def remaining(self) -> int:
        return max(0, self.cap - self.used())

    def total(self) -> int:
        """Every request ever recorded in this ledger."""
        return len(self._entries())

    def reserve(self, what: str) -> None:
        """Record one request, or raise `BudgetExhausted` when the cap is reached."""
        if self.remaining() <= 0:
            raise BudgetExhausted(f"daily request cap of {self.cap} reached; not sending {what}")
        entries = self._entries()
        entries.append({"at": self._now().isoformat(), "what": what})
        write_json_atomic(self.path, entries, indent=1)


def _scrub(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def _describe(params: dict[str, str]) -> str:
    """Request description without the key (`state=active date=2010-12-31`)."""
    return " ".join(f"{k}={v}" for k, v in params.items() if k not in ("apikey", "function"))


class AlphaVantageClient:
    """Budgeted, rate-limited client for `LISTING_STATUS` CSV downloads."""

    def __init__(
        self,
        token: str,
        ledger: RequestLedger,
        min_interval: float = MIN_INTERVAL,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not token:
            raise AlphaVantageError("an Alpha Vantage key is required (set ALPHAVANTAGE_API_KEY)")
        self._token = token
        self.ledger = ledger
        self._interval = min_interval
        self._transport = transport or httpget.get
        self._clock, self._sleep = clock, sleep
        self._last = -1e9

    def __repr__(self) -> str:  # never expose the key through a repr or a traceback
        return f"AlphaVantageClient(interval={self._interval:.1f}s, cap={self.ledger.cap})"

    def get_csv(self, state: str, date: str | None = None) -> str:
        """CSV text of `LISTING_STATUS` for `state` (`active` or `delisted`) and optional `date`."""
        params = {"function": "LISTING_STATUS", "state": state}
        if date:
            params["date"] = date
        label = _describe(params)
        url = f"https://{HOST}{PATH}?{urllib.parse.urlencode({**params, 'apikey': self._token})}"
        headers = {"Accept-Encoding": "gzip", "User-Agent": "hft-research"}
        for attempt in range(CONNECTION_ATTEMPTS):
            self.ledger.reserve(label)
            wait = self._last + self._interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            try:
                body = self._transport(url, headers)
            except urllib.error.HTTPError as error:
                raise AlphaVantageError(
                    f"Alpha Vantage answered HTTP {error.code} for {label}"
                ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == CONNECTION_ATTEMPTS - 1:
                    raise AlphaVantageError(
                        f"network error for {label}: {type(error).__name__}"
                    ) from None
                self._sleep(self._interval)
                continue
            return self._checked_csv(body, label)
        raise AlphaVantageError(f"no answer for {label}")  # pragma: no cover

    def _checked_csv(self, body: bytes, label: str) -> str:
        """`body` as CSV text, or `AlphaVantageError` carrying the API's own message.

        The API answers HTTP 200 with a JSON object instead of CSV: an `Error Message` key
        (or a plain-text line starting "Invalid") means the request itself is invalid
        (`rejected`); a `Note` or `Information` key is a quota, frequency or premium notice
        (`limited`, so the caller stops asking). Any other body stops the caller too.
        """
        text = body.decode("utf-8-sig", "replace")
        first = text.splitlines()[0].strip() if text.strip() else ""
        if first == ",".join(LISTING_COLUMNS):
            return text
        try:
            parsed = json.loads(text)
        except ValueError:
            parsed = None
        message = ""
        if isinstance(parsed, dict):
            message = next((str(v) for v in parsed.values() if isinstance(v, str)), "")
        message = _scrub(message or text[:4096], self._token).strip()[:160]
        # an invalid parameter arrives as a JSON `Error Message` or, for a date before the
        # supported range, as a plain-text "Invalid data parameter" line
        rejected = (isinstance(parsed, dict) and "Error Message" in parsed) or (
            parsed is None and message.lower().startswith("invalid")
        )
        limited = isinstance(parsed, dict) and not rejected
        raise AlphaVantageError(
            f"Alpha Vantage sent no CSV for {label}: {message}", rejected=rejected, limited=limited
        )


def parse_listing(text: str) -> list[dict[str, str]]:
    """Rows of a `LISTING_STATUS` CSV as dicts; the literal `null` becomes an empty string."""
    reader = csv.DictReader(io.StringIO(text))
    missing = [c for c in LISTING_COLUMNS if c not in (reader.fieldnames or ())]
    if missing:
        raise AlphaVantageError(f"listing CSV lacks columns {missing}")
    rows = []
    for row in reader:
        clean = {c: (row.get(c) or "").strip() for c in LISTING_COLUMNS}
        rows.append({c: ("" if v.lower() == "null" else v) for c, v in clean.items()})
    return rows


IGNORED_DATE_SHARE = 0.05  # more IPO-after-date rows than this means the date was ignored


def ipo_after_date(rows: list[dict[str, str]], date: str) -> int:
    """Rows whose IPO date is after `date` (impossible in a true snapshot as of `date`)."""
    return sum(1 for r in rows if r["ipoDate"] and r["ipoDate"] > date)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` through a temp file and `os.replace` (no half-written CSV)."""
    temp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temp.write_text(text)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def listing_file(state: str, date: str | None) -> str:
    """Cache file name for a request: `listing-active-2010-12-31.csv`, `listing-delisted.csv`."""
    return f"listing-{state}-{date}.csv" if date else f"listing-{state}.csv"


def fetch_listings(
    client: AlphaVantageClient,
    cache_dir: Path,
    dates: Iterable[str],
    *,
    include_delisted: bool = True,
    log: Callable[[str], None] = lambda message: None,
) -> dict[str, str]:
    """Download the missing listing CSVs into `cache_dir` and return `file -> outcome`.

    The delisted list comes first, then the active snapshots in the order given. Outcomes:
    `cached` (already on disk, no request), `fetched`, `rejected: ...` (the API refused the
    parameters; remembered in `rejected.json` so it is not asked again) or `stopped: ...`
    (a quota or the local cap ended the run; later files are not attempted).
    """
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    rejected_path = cache_dir / "rejected.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    rejected = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
    wanted = ([("delisted", None)] if include_delisted else []) + [("active", d) for d in dates]
    outcomes: dict[str, str] = {}
    for state, date in wanted:
        name = listing_file(state, date)
        if (cache_dir / name).exists():
            outcomes[name] = "cached"
            continue
        if name in rejected:
            outcomes[name] = f"rejected: {rejected[name]}"
            continue
        try:
            text = client.get_csv(state, date)
        except AlphaVantageError as error:
            if error.rejected:
                rejected[name] = str(error)
                write_json_atomic(rejected_path, rejected, indent=1, sort_keys=True)
                outcomes[name] = f"rejected: {error}"
                log(f"{name}: rejected")
                continue
            outcomes[name] = f"stopped: {error}"
            log(f"{name}: stopped ({error})")
            break
        rows = parse_listing(text)
        if not rows:  # a header with no rows is a hiccup, not a list: do not cache it
            outcomes[name] = "stopped: the CSV has a header and no rows"
            log(f"{name}: no rows; not cached")
            break
        later = ipo_after_date(rows, date) if state == "active" and date else 0
        cache_dir.mkdir(parents=True, exist_ok=True)
        if rows and later / len(rows) > IGNORED_DATE_SHARE:
            # the API most likely ignored `date` and sent today's list: keep it for
            # inspection under another name, and do not ask for this date again
            _write_text_atomic(cache_dir / f"{name}.ignored-date", text)
            rejected[name] = f"{later} of {len(rows)} rows have an IPO date after {date}"
            write_json_atomic(rejected_path, rejected, indent=1, sort_keys=True)
            outcomes[name] = f"rejected: {rejected[name]}"
            log(f"{name}: rejected ({rejected[name]})")
            continue
        _write_text_atomic(cache_dir / name, text)
        manifest[name] = {
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "rows": len(rows),
            "ipo_after_date": later,
            "fetched_at": _now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "state": state,
            "date": date,
        }
        write_json_atomic(manifest_path, manifest, indent=1, sort_keys=True)
        outcomes[name] = "fetched"
        log(f"{name}: {manifest[name]['rows']} rows")
    return outcomes


def load_snapshots(cache_dir: Path) -> tuple[dict[str, list[dict]], list[dict]]:
    """Cached `(active snapshots by date, delisted rows)`; a missing delisted file gives []."""
    cache_dir = Path(cache_dir)
    snapshots: dict[str, list[dict]] = {}
    for path in sorted(cache_dir.glob("listing-active-*.csv")):
        date = path.stem.removeprefix("listing-active-")
        snapshots[date] = parse_listing(path.read_text())
    delisted_path = cache_dir / "listing-delisted.csv"
    delisted = parse_listing(delisted_path.read_text()) if delisted_path.exists() else []
    return snapshots, delisted

"""Massive (formerly Polygon.io) reference adapter: ticker lists and security types, cached.

Data acquisition only: nothing here computes returns or signals. The all-US panel uses
the reference data to classify securities (common stock versus ETF, warrant, preferred,
ADR and so on), to read CIK / composite FIGI identities and to date delistings.

* `MassiveClient`: GET-only JSON client for `api.massive.com`. The key travels only in the
  `Authorization: Bearer` header and never appears in an exception, a log line or a file.
  The free tier allows 5 requests per minute, so requests are spaced 12 s apart; a 429
  waits out the minute and retries, 5xx and connection errors back off exponentially.
* `fetch_tickers`: pages `/v3/reference/tickers?market=stocks&active=...&limit=1000`
  through `next_url` (the cursor URL carries no key, so the header is sent again) and
  checkpoints after every page, so an interrupted pull resumes from the last cursor.
  The finished list is cached as `tickers-active.json` / `tickers-delisted.json`.
* `fetch_types`: the security-type codes (`CS`, `ETF`, ...) as `ticker-types.json`.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from hft.ml import httpget
from hft.ml.wave2 import write_json_atomic

API_HOST = "api.massive.com"
ALIAS_HOSTS = frozenset({"api.polygon.io"})  # the pre-rename host; rewritten, never called
TICKERS_PATH = "/v3/reference/tickers"
TYPES_PATH = "/v3/reference/tickers/types"
PAGE_LIMIT = 1000  # the documented maximum
MIN_INTERVAL = 12.0  # seconds between request starts: 5 per minute on the free tier
RATE_WAIT = 65.0  # seconds to wait after a 429 so the per-minute window resets
ATTEMPTS = 6  # per request, including the first
BACKOFF_FIRST = 5.0
BACKOFF_MAX = 60.0
RETRY_STATUS = frozenset({500, 502, 503, 504})

Transport = Callable[[str, dict[str, str]], bytes]


class MassiveError(RuntimeError):
    """A failed Massive request: `status` (0 for connection errors) and a body prefix."""

    def __init__(self, message: str, status: int = 0, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub(text: str, secret: str) -> str:
    """`text` with every occurrence of `secret` masked (a server may echo its own input)."""
    return text.replace(secret, "***") if secret else text


def normalize_url(url: str) -> str:
    """`url` restricted to https on the Massive host; the alias host is rewritten to it.

    A `next_url` comes from a server response, so it is checked before the bearer token is
    sent to it. Any other host raises `MassiveError`.
    """
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or parts.netloc not in ({API_HOST} | ALIAS_HOSTS):
        raise MassiveError(f"refusing a request outside Massive: {parts.netloc or 'no host'}")
    return urllib.parse.urlunsplit(("https", API_HOST, parts.path, parts.query, ""))


class MassiveClient:
    """Rate-limited, GET-only client restricted to the Massive API host."""

    def __init__(
        self,
        token: str,
        min_interval: float = MIN_INTERVAL,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not token:
            raise MassiveError("a Massive key is required (set MASSIVE_API_KEY)")
        if min_interval < 0:
            raise ValueError("min_interval must not be negative")
        self._token = token
        self._interval = min_interval
        self._transport = transport or httpget.get
        self._clock, self._sleep = clock, sleep
        self._last = -1e9

    def __repr__(self) -> str:  # never expose the key through a repr or a traceback
        return f"MassiveClient(interval={self._interval:.1f}s)"

    def get_json(self, url: str) -> dict:
        """Parsed JSON object of `url` (a Massive URL or a `next_url` cursor)."""
        url = normalize_url(url)
        label = urllib.parse.urlsplit(url).path  # log and raise the path only
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept-Encoding": "gzip",
            "User-Agent": "hft-research",
        }
        for attempt in range(ATTEMPTS):
            wait = self._last + self._interval - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            last = attempt == ATTEMPTS - 1
            delay = min(BACKOFF_FIRST * 2**attempt, BACKOFF_MAX)
            try:
                body = self._transport(url, headers)
            except urllib.error.HTTPError as error:
                text = _body_prefix(error, self._token)
                if error.code == 429 and not last:
                    delay = RATE_WAIT
                elif error.code not in RETRY_STATUS or last:
                    raise MassiveError(
                        f"Massive answered {error.code} for {label}: {text}", error.code, text
                    ) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if last:
                    raise MassiveError(
                        f"network error for {label}: {type(error).__name__}"
                    ) from None
            else:
                try:
                    parsed = json.loads(body)
                except ValueError:
                    raise MassiveError(f"undecodable JSON from {label}", 200) from None
                if not isinstance(parsed, dict):
                    raise MassiveError(f"unexpected JSON shape from {label}", 200)
                return parsed
            self._sleep(delay)
        raise MassiveError(f"no answer from {label}")  # pragma: no cover - loop always returns


def _body_prefix(error: urllib.error.HTTPError, secret: str = "", limit: int = 160) -> str:
    """First `limit` characters of an HTTP error body with `secret` masked (never a header).

    The mask is applied to up to 4,096 bytes before cutting, so a key that straddles the cut
    cannot leak as a fragment.
    """
    try:
        text = error.read()[:4096].decode("utf-8", "replace")
    except (OSError, ValueError):  # an unreadable body is not worth masking the status
        return ""
    return _scrub(text, secret)[:limit]


def tickers_url(*, active: bool, limit: int = PAGE_LIMIT) -> str:
    """First-page URL of the stock ticker list (`active=true` listed now, `false` delisted)."""
    query = urllib.parse.urlencode(
        {"market": "stocks", "active": "true" if active else "false", "limit": str(limit)}
    )
    return f"https://{API_HOST}{TICKERS_PATH}?{query}"


def fetch_tickers(
    client: MassiveClient,
    cache_dir: Path,
    *,
    active: bool,
    refresh: bool = False,
    limit: int = PAGE_LIMIT,
    max_pages: int | None = None,
    log: Callable[[str], None] = lambda message: None,
) -> dict:
    """Page the stock ticker list into `cache_dir/tickers-{active,delisted}.json`.

    Returns the cached document `{query, fetched_at, pages, count, sha256?, results}`. An
    existing final file is reused unless `refresh`. Progress is checkpointed to
    `<name>.partial.json` after every page, so a rerun continues from the saved cursor.
    `max_pages` stops early without writing the final file (a probe or a test).
    """
    cache_dir = Path(cache_dir)
    name = "tickers-active" if active else "tickers-delisted"
    final, partial = cache_dir / f"{name}.json", cache_dir / f"{name}.partial.json"
    if final.exists() and not refresh:
        return json.loads(final.read_text())
    first = tickers_url(active=active, limit=limit)
    state = {"query": first, "pages": 0, "next_url": first, "results": []}
    if partial.exists() and not refresh:
        saved = json.loads(partial.read_text())
        if saved.get("query") == first:
            state = saved
            log(f"{name}: resuming after page {state['pages']} ({len(state['results'])} records)")
    while state["next_url"]:
        if max_pages is not None and state["pages"] >= max_pages:
            return state
        body = client.get_json(state["next_url"])
        results = body.get("results") or []
        state["results"].extend(results)
        state["pages"] += 1
        state["next_url"] = body.get("next_url") or None
        write_json_atomic(partial, state)
        log(f"{name}: page {state['pages']} +{len(results)} = {len(state['results'])}")
    document = {
        "query": first,
        "fetched_at": _now(),
        "pages": state["pages"],
        "count": len(state["results"]),
        "results": state["results"],
    }
    write_json_atomic(final, document, separators=(",", ":"))
    _record_file(cache_dir, final.name, document)
    partial.unlink(missing_ok=True)
    return document


def _record_file(cache_dir: Path, name: str, document: dict) -> None:
    """Add the finished file's sha256, record count and fetch time to `manifest.json`."""
    path = cache_dir / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[name] = {
        "sha256": hashlib.sha256((cache_dir / name).read_bytes()).hexdigest(),
        "count": document["count"],
        "pages": document["pages"],
        "fetched_at": document["fetched_at"],
        "query": document["query"],
    }
    write_json_atomic(path, manifest, indent=1, sort_keys=True)


def fetch_types(client: MassiveClient, cache_dir: Path, *, refresh: bool = False) -> list[dict]:
    """Security-type codes (`{code, description, asset_class, locale}`) cached as JSON."""
    path = Path(cache_dir) / "ticker-types.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())["results"]
    body = client.get_json(f"https://{API_HOST}{TYPES_PATH}")
    results = list(body.get("results") or [])
    write_json_atomic(path, {"fetched_at": _now(), "results": results}, indent=1)
    return results


def load_records(cache_dir: Path) -> list[dict]:
    """Active records then delisted records from the cache (each keeps its own `active` flag).

    Raises `FileNotFoundError` when either final file is missing (the pull is incomplete).
    """
    records: list[dict] = []
    for name in ("tickers-active", "tickers-delisted"):
        document = json.loads((Path(cache_dir) / f"{name}.json").read_text())
        records.extend(document["results"])
    return records

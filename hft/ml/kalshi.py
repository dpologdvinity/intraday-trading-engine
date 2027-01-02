"""Read-only client and parsers for the Kalshi public trading API (v2).

Groundwork for a future pre-registered maker-side study (see
docs/research/2027-01-02-kalshi-cef-feasibility.md, section A). Trades, settlements and
candles are historical on Kalshi, but order books are not, so a forward recorder
(`scripts/kalshi_record.py`) has to snapshot them. Everything here uses unauthenticated GETs
against the public endpoints: no account, no key, no orders, no real money.

Endpoints used (all under `BASE_URL`):

* `GET /events?status=open` - events carry the category; markets do not. Paged with a
  cursor (about 100 pages of 200 events). Nesting the markets makes each page ten times
  slower, so markets come from `GET /markets?event_ticker=...&status=open` per event.
* `GET /markets/{ticker}/orderbook` - current book only: a yes bid ladder and a no bid
  ladder, ascending by price (`orderbook_fp.yes_dollars` / `no_dollars`, `[price, size]`).
* `GET /markets/trades?ticker=&min_ts=&limit=&cursor=` - newest first, cursor paging.
* `GET /markets?tickers=A,B,...` - batched market lookup for settlement outcomes
  (`status`, `result`, `settlement_ts`, `settlement_value_dollars`).

A yes bid at price p is equivalent to a no ask at 1 - p, so the best yes ask is
`1 - best no bid` and vice versa. Prices and sizes arrive as decimal strings and are kept as
floats rounded to four decimals in the parsed records.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from hft.ml import httpget

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"
USER_AGENT = "hft-research-recorder/0.1 (public read-only data)"

# Event categories worth recording: economics, finance (indices, rates) and weather. Sports,
# politics, elections, entertainment and the rest are out of scope for the maker-side study.
ELIGIBLE_CATEGORIES = frozenset({"Economics", "Financials", "Climate and Weather"})
# Defensive text filter for "mention" markets (what a speaker will say), which Kalshi files
# under other categories today but could move.
EXCLUDED_TEXT = ("mention",)
# Market statuses that carry a final outcome.
SETTLED_STATUSES = frozenset({"determined", "finalized", "settled", "amended"})
BOOK_DEPTH = 5
# Stop a cycle's requests after this many consecutive requests that exhausted their retries.
MAX_CONSECUTIVE_GIVE_UPS = 3


class KalshiError(RuntimeError):
    """A request failed for good (non-retriable status or retries exhausted)."""


@dataclass
class KalshiClient:
    """Rate-limited, retrying GET client.

    At most one request per `min_interval` seconds (default 0.5, i.e. 2 per second). HTTP
    429, 5xx and network errors are retried with exponential backoff (`backoff_base` ** n,
    capped at `backoff_cap`, or the server's `Retry-After` when longer). Other 4xx raise
    `KalshiError` immediately. `fetch`, `sleep` and `clock` are injectable for tests.
    """

    base_url: str = BASE_URL
    min_interval: float = 0.5
    timeout: float = 20.0
    max_retries: int = 5
    backoff_base: float = 2.0
    backoff_cap: float = 60.0
    fetch: Callable[..., bytes] = httpget.get
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    requests: int = 0
    retries: int = 0
    errors: list[str] = field(default_factory=list)
    # `clock()` value after which every request is refused (a cycle's wall-time budget).
    deadline: float | None = None
    consecutive_give_ups: int = 0
    _last: float | None = field(default=None, repr=False)

    def _throttle(self) -> None:
        """Sleep so that consecutive requests are at least `min_interval` apart."""
        if self._last is not None:
            wait = self._last + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    @property
    def aborted(self) -> str:
        """Why further requests are refused ("" while the client is usable)."""
        if self.deadline is not None and self.clock() > self.deadline:
            return "cycle deadline"
        if self.consecutive_give_ups >= MAX_CONSECUTIVE_GIVE_UPS:
            return f"{self.consecutive_give_ups} consecutive failed requests"
        return ""

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Decoded JSON object of `GET base_url + path` with retries; raises `KalshiError`."""
        query = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        url = self.base_url + path + ("?" + urllib.parse.urlencode(query) if query else "")
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        last_error = ""
        if reason := self.aborted:
            raise KalshiError(f"aborted: {reason}")
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.requests += 1
            retry_after = 0.0
            try:
                body = self.fetch(url, headers, timeout=self.timeout)
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise KalshiError(f"{path}: expected a JSON object")
                self.consecutive_give_ups = 0
                return payload
            except urllib.error.HTTPError as err:
                last_error = f"HTTP {err.code} {path}"
                if err.code != 429 and not 500 <= err.code < 600:
                    self.errors.append(last_error)
                    raise KalshiError(last_error) from err
                retry_after = _retry_after(err)
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as err:
                last_error = f"{type(err).__name__} {path}"
            except ValueError as err:
                self.errors.append(f"bad JSON {path}")
                raise KalshiError(f"bad JSON {path}") from err
            if attempt < self.max_retries:
                self.retries += 1
                self.sleep(min(max(self.backoff_base**attempt, retry_after), self.backoff_cap))
        self.consecutive_give_ups += 1
        self.errors.append(f"gave up: {last_error}")
        raise KalshiError(f"gave up after {self.max_retries + 1} attempts: {last_error}")


def _retry_after(err: urllib.error.HTTPError) -> float:
    """Seconds from a numeric `Retry-After` header, else 0."""
    try:
        return max(0.0, float(err.headers.get("Retry-After", 0)))
    except (TypeError, ValueError, AttributeError):
        return 0.0


def paginate(
    client: KalshiClient,
    path: str,
    key: str,
    params: dict[str, Any] | None = None,
    max_pages: int = 100,
    info: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield the items under `key` page by page, following the response `cursor`.

    If `max_pages` ends the walk while a cursor is still pending, `info["truncated"]` is set.
    """
    cursor = ""
    for _ in range(max_pages):
        page = client.get_json(path, {**(params or {}), "cursor": cursor})
        yield from page.get(key) or []
        cursor = page.get("cursor") or ""
        if not cursor:
            return
    if info is not None:
        info["truncated"] = True


def is_eligible_event(event: dict[str, Any]) -> bool:
    """True for economics, finance and weather events that are not "mention" markets."""
    if event.get("category") not in ELIGIBLE_CATEGORIES:
        return False
    text = f"{event.get('series_ticker', '')} {event.get('title', '')}".lower()
    return not any(word in text for word in EXCLUDED_TEXT)


def num(value: Any) -> float:
    """Float of a decimal string or number; 0.0 for missing or malformed values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def market_record(market: dict[str, Any], event: dict[str, Any]) -> dict[str, Any]:
    """Compact metadata row for a market and its event (stored once, when first seen)."""
    return {
        "ticker": market["ticker"],
        "event_ticker": market.get("event_ticker") or event.get("event_ticker"),
        "series_ticker": event.get("series_ticker"),
        "category": event.get("category"),
        "title": market.get("title"),
        "yes_sub_title": market.get("yes_sub_title"),
        "market_type": market.get("market_type"),
        "open_time": market.get("open_time"),
        "close_time": market.get("close_time"),
        "expected_expiration_time": market.get("expected_expiration_time"),
        "price_level_structure": market.get("price_level_structure"),
    }


def list_eligible_events(
    client: KalshiClient, max_pages: int = 400, info: dict[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Open events in the eligible categories, by event ticker (no nested markets).

    Listing every open event takes about 100 cheap pages; nesting the markets instead makes
    each page about ten times slower, so markets are fetched per event later.
    """
    events: dict[str, dict[str, Any]] = {}
    params = {"status": "open", "limit": 200}
    for event in paginate(client, "/events", "events", params, max_pages, info):
        if is_eligible_event(event) and event.get("event_ticker"):
            events[event["event_ticker"]] = {
                "event_ticker": event["event_ticker"],
                "series_ticker": event.get("series_ticker"),
                "category": event.get("category"),
                "title": event.get("title"),
            }
    return events


def fetch_event_markets(client: KalshiClient, event_ticker: str) -> list[dict[str, Any]]:
    """Active open markets of one event."""
    params = {"event_ticker": event_ticker, "status": "open", "limit": 1000}
    rows = paginate(client, "/markets", "markets", params, max_pages=10)
    return [m for m in rows if m.get("status") == "active" and m.get("ticker")]


def _market_stats(market: dict[str, Any], event_ticker: str, now_ts: int) -> dict[str, Any]:
    return {
        "event": event_ticker,
        "volume_24h": num(market.get("volume_24h_fp")),
        "open_interest": num(market.get("open_interest_fp")),
        "ts": now_ts,
    }


def new_universe() -> dict[str, Any]:
    """Empty cached universe of eligible events and their markets."""
    return {"events_ts": 0, "events": {}, "order": [], "next": 0, "passes": 0, "markets": {}}


def refresh_event_list(client: KalshiClient, universe: dict[str, Any], now_ts: int) -> None:
    """Re-list eligible events; new events are queued at the rotation's next slot.

    New events take the next slots (not the front of the list) so an hourly re-list cannot
    restart the rotation and starve the tail. Events that are gone drop out together with
    their markets. `universe["events_truncated"]` says whether the page limit cut the list.
    """
    info: dict[str, Any] = {}
    events = list_eligible_events(client, info=info)
    known = set(universe["order"])
    fresh = [e for e in sorted(events) if e not in known]
    kept = [e for e in universe["order"] if e in events]
    removed_before = sum(1 for e in universe["order"][: universe["next"]] if e not in events)
    position = max(0, universe["next"] - removed_before)
    universe["order"] = kept[:position] + fresh + kept[position:]
    universe["next"] = position if universe["order"] else 0
    universe["events"] = events
    universe["events_ts"] = now_ts
    universe["events_truncated"] = bool(info.get("truncated"))
    universe["markets"] = {t: m for t, m in universe["markets"].items() if m["event"] in events}


def refresh_markets(
    client: KalshiClient, universe: dict[str, Any], now_ts: int, count: int
) -> tuple[int, list[str]]:
    """Re-fetch the markets of the next `count` events in the rotation.

    Returns (events refreshed, errors). A full rotation increments `passes`. A failed event
    keeps its previous markets and is skipped until the next rotation.
    """
    order = universe["order"]
    errors: list[str] = []
    if not order:
        return 0, errors
    done = 0
    for _ in range(min(count, len(order))):
        if client.aborted:
            errors.append(f"event refresh stopped: {client.aborted}")
            break
        position = universe["next"] % len(order)
        event_ticker = order[position]
        universe["next"] = position + 1
        if universe["next"] >= len(order):
            universe["next"] = 0
            universe["passes"] += 1
        try:
            markets = fetch_event_markets(client, event_ticker)
        except KalshiError as err:
            errors.append(f"event {event_ticker}: {err}")
            continue
        stale = [t for t, m in universe["markets"].items() if m["event"] == event_ticker]
        for ticker in stale:
            del universe["markets"][ticker]
        for market in markets:
            universe["markets"][market["ticker"]] = _market_stats(market, event_ticker, now_ts)
        done += 1
    return done, errors


def select_markets(
    client: KalshiClient, universe: dict[str, Any], max_markets: int, now_ts: int
) -> list[dict[str, Any]]:
    """The `max_markets` most traded active markets, with volumes re-read just now.

    The cached volumes can be hours old, so the top 1.5x candidates are looked up again in
    batches, inactive ones dropped and the survivors re-ranked by 24 h volume, open
    interest, ticker (deterministic). Each row is a market dict with its event under
    `_event`.
    """
    if max_markets <= 0:
        return []
    cached = sorted(
        universe["markets"].items(),
        key=lambda kv: (-kv[1]["volume_24h"], -kv[1]["open_interest"], kv[0]),
    )
    pool = [t for t, _ in cached[: max_markets + max_markets // 2]]
    fresh = fetch_markets(client, pool)
    rows: list[dict[str, Any]] = []
    universe["missing_on_lookup"] = 0
    for ticker in pool:
        market = fresh.get(ticker)
        if market is None or market.get("status") != "active":
            # A ticker absent from one lookup is dropped until its event is refreshed.
            universe["missing_on_lookup"] += market is None
            universe["markets"].pop(ticker, None)
            continue
        event_ticker = universe["markets"][ticker]["event"]
        universe["markets"][ticker] = _market_stats(market, event_ticker, now_ts)
        rows.append({**market, "_event": universe["events"].get(event_ticker, {})})
    rows.sort(
        key=lambda m: (-num(m.get("volume_24h_fp")), -num(m.get("open_interest_fp")), m["ticker"])
    )
    return rows[:max_markets]


def _levels(raw: Any, depth: int) -> list[list[float]]:
    """Top `depth` bid levels, best (highest price) first, as `[price, size]` floats."""
    levels = sorted(
        ([round(num(p), 4), round(num(s), 2)] for p, s in (raw or [])),
        key=lambda level: -level[0],
    )
    return levels[:depth]


def parse_orderbook(raw: dict[str, Any], depth: int = BOOK_DEPTH) -> dict[str, Any]:
    """Top-of-book summary of an order-book response.

    Returns `yes_bids` and `no_bids` (top `depth` levels each, best first), the best bid on
    each side and the implied asks (`yes_ask = 1 - best no bid`), plus the full level counts
    so a shallow snapshot still shows how deep the book was.
    """
    book = raw.get("orderbook_fp") or raw.get("orderbook") or {}
    yes_all = book.get("yes_dollars") or []
    no_all = book.get("no_dollars") or []
    yes_bids = _levels(yes_all, depth)
    no_bids = _levels(no_all, depth)
    best_yes_bid = yes_bids[0][0] if yes_bids else None
    best_no_bid = no_bids[0][0] if no_bids else None
    return {
        "yes_bids": yes_bids,
        "no_bids": no_bids,
        "best_yes_bid": best_yes_bid,
        "best_yes_ask": round(1 - best_no_bid, 4) if best_no_bid is not None else None,
        "best_no_bid": best_no_bid,
        "best_no_ask": round(1 - best_yes_bid, 4) if best_yes_bid is not None else None,
        "yes_levels_total": len(yes_all),
        "no_levels_total": len(no_all),
    }


def fetch_orderbook(client: KalshiClient, ticker: str, depth: int = BOOK_DEPTH) -> dict[str, Any]:
    """Current top-of-book summary for one market (see `parse_orderbook`)."""
    path = f"/markets/{urllib.parse.quote(ticker, safe='')}/orderbook"
    return parse_orderbook(client.get_json(path), depth)


def trade_record(trade: dict[str, Any]) -> dict[str, Any]:
    """Normalized trade row (price and count as floats, taker side as reported)."""
    return {
        "trade_id": trade["trade_id"],
        "ticker": trade.get("ticker"),
        "created_time": trade.get("created_time"),
        "yes_price": round(num(trade.get("yes_price_dollars")), 4),
        "no_price": round(num(trade.get("no_price_dollars")), 4),
        "count": num(trade.get("count_fp")),
        "taker_side": trade.get("taker_side"),
        "taker_book_side": trade.get("taker_book_side"),
        "is_block_trade": bool(trade.get("is_block_trade")),
    }


def fetch_trades(
    client: KalshiClient,
    ticker: str,
    min_ts: int | None = None,
    max_pages: int = 3,
    max_ts: int | None = None,
    page_limit: int = 1000,
) -> list[dict[str, Any]]:
    """Trades of one market between `min_ts` and `max_ts` (unix seconds), newest first.

    Follows the cursor for up to `max_pages` pages of `page_limit` trades. Rows are
    normalized by `trade_record`; callers dedupe on `trade_id`.
    """
    params = {"ticker": ticker, "min_ts": min_ts, "max_ts": max_ts, "limit": page_limit}
    rows = paginate(client, "/markets/trades", "trades", params, max_pages)
    return [trade_record(t) for t in rows if t.get("trade_id")]


def settlement_record(market: dict[str, Any]) -> dict[str, Any] | None:
    """Outcome row for a market that has settled, else None (still open or undecided)."""
    result = market.get("result") or ""
    if market.get("status") not in SETTLED_STATUSES or not result:
        return None
    return {
        "ticker": market.get("ticker"),
        "status": market.get("status"),
        "result": result,
        "settlement_ts": market.get("settlement_ts"),
        "settlement_value": num(market.get("settlement_value_dollars")),
        "close_time": market.get("close_time"),
    }


def fetch_markets(
    client: KalshiClient, tickers: list[str], batch: int = 100
) -> dict[str, dict[str, Any]]:
    """Market dicts by ticker, looked up `batch` tickers per request."""
    out: dict[str, dict[str, Any]] = {}
    for start in range(0, len(tickers), batch):
        chunk = tickers[start : start + batch]
        page = client.get_json("/markets", {"tickers": ",".join(chunk), "limit": len(chunk)})
        for market in page.get("markets") or []:
            out[market["ticker"]] = market
    return out

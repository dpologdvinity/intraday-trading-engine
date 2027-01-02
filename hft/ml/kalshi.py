"""Read-only client and parsers for the Kalshi public trading API (v2).

Groundwork for a future pre-registered maker-side study (see
docs/research/2027-01-02-kalshi-cef-feasibility.md, section A). Trades, settlements and
candles are historical on Kalshi, but order books are not, so a forward recorder
(`scripts/kalshi_record.py`) has to snapshot them. Everything here uses unauthenticated GETs
against the public endpoints: no account, no key, no orders, no real money.

Endpoints used (all under `BASE_URL`):

* `GET /events?status=open&with_nested_markets=true` - events carry the category; markets do
  not. Paged with a cursor.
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
SETTLED_STATUSES = frozenset({"determined", "finalized", "settled"})
BOOK_DEPTH = 5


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
    _last: float | None = field(default=None, repr=False)

    def _throttle(self) -> None:
        """Sleep so that consecutive requests are at least `min_interval` apart."""
        if self._last is not None:
            wait = self._last + self.min_interval - self.clock()
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def get_json(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Decoded JSON object of `GET base_url + path` with retries; raises `KalshiError`."""
        query = {k: v for k, v in (params or {}).items() if v is not None and v != ""}
        url = self.base_url + path + ("?" + urllib.parse.urlencode(query) if query else "")
        headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
        last_error = ""
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.requests += 1
            retry_after = 0.0
            try:
                body = self.fetch(url, headers, timeout=self.timeout)
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise KalshiError(f"{path}: expected a JSON object")
                return payload
            except urllib.error.HTTPError as err:
                last_error = f"HTTP {err.code} {path}"
                if err.code != 429 and not 500 <= err.code < 600:
                    self.errors.append(last_error)
                    raise KalshiError(last_error) from err
                retry_after = _retry_after(err)
            except (urllib.error.URLError, TimeoutError, OSError) as err:
                last_error = f"{type(err).__name__} {path}"
            except ValueError as err:
                self.errors.append(f"bad JSON {path}")
                raise KalshiError(f"bad JSON {path}") from err
            if attempt < self.max_retries:
                self.retries += 1
                self.sleep(min(max(self.backoff_base**attempt, retry_after), self.backoff_cap))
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
) -> Iterator[dict[str, Any]]:
    """Yield the items under `key` page by page, following the response `cursor`."""
    cursor = ""
    for _ in range(max_pages):
        page = client.get_json(path, {**(params or {}), "cursor": cursor})
        yield from page.get(key) or []
        cursor = page.get("cursor") or ""
        if not cursor:
            return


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


def all_eligible_markets(client: KalshiClient, max_pages: int = 100) -> list[dict[str, Any]]:
    """Every active, eligible open market, most traded first.

    Each row is a market dict with its event under `_event`. Ranking is 24 h volume then
    open interest then ticker, so the order is deterministic and favours markets where a
    maker would actually be filled.
    """
    found: list[dict[str, Any]] = []
    params = {"status": "open", "with_nested_markets": "true", "limit": 200}
    for event in paginate(client, "/events", "events", params, max_pages):
        if not is_eligible_event(event):
            continue
        for market in event.get("markets") or []:
            if market.get("status") == "active" and market.get("ticker"):
                meta = {k: v for k, v in event.items() if k != "markets"}
                found.append({**market, "_event": meta})
    found.sort(
        key=lambda m: (-num(m.get("volume_24h_fp")), -num(m.get("open_interest_fp")), m["ticker"])
    )
    return found


def eligible_markets(
    client: KalshiClient, max_markets: int, max_pages: int = 100
) -> list[dict[str, Any]]:
    """The `max_markets` most traded markets of `all_eligible_markets`."""
    return all_eligible_markets(client, max_pages)[: max(0, max_markets)]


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
        "is_block_trade": bool(trade.get("is_block_trade")),
    }


def fetch_trades(
    client: KalshiClient,
    ticker: str,
    min_ts: int | None = None,
    max_pages: int = 3,
    page_limit: int = 1000,
) -> list[dict[str, Any]]:
    """Trades of one market at or after `min_ts` (unix seconds), newest first.

    Follows the cursor for up to `max_pages` pages of `page_limit` trades. Rows are
    normalized by `trade_record`; callers dedupe on `trade_id`.
    """
    params = {"ticker": ticker, "min_ts": min_ts, "limit": page_limit}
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

#!/usr/bin/env python3
"""One recording cycle of Kalshi public market data (read-only, no key, no orders).

    .venv/bin/python scripts/kalshi_record.py [--max-markets 200] [--root data/kalshi]
    .venv/bin/python scripts/kalshi_record.py --dry-run

Each invocation is one cycle, meant to run every 15 minutes from cron or
`tmp/start-kalshi-recorder.sh`:

1. Pick the `--max-markets` most traded open economics, finance and weather markets
   (`hft.ml.kalshi`). Listing every market each cycle is too slow (the open-event list has
   tens of thousands of markets), so `universe.json` caches the eligible events (re-listed
   daily) and their markets, refreshed a slice of events per cycle; the chosen candidates
   get fresh volumes each cycle.
2. Append a top-5 order-book snapshot per market to `snapshots/YYYY-MM-DD.jsonl`.
3. Append trades newer than the per-market cursor to `trades/YYYY-MM-DD.jsonl` (by trade
   day), deduplicated on `trade_id`, so re-running a cycle never repeats a trade.
4. Look up markets seen before and not yet settled; append outcomes to
   `settlements/YYYY-MM-DD.jsonl`.
5. Append one line to `manifest.jsonl` (counts, request counts, errors).

Everything lives under `data/kalshi/` (git-ignored); `state.json` holds the cursors and
`universe.json` the market cache. SIGTERM saves state before exiting, a 13 minute budget
stops a slow cycle, and three consecutive failed requests end it early.
A lock file stops overlapping cycles. A failed request is recorded in the manifest and the
cycle carries on; nothing is ever written outside the root.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import signal
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from hft.ml import kalshi

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
DEFAULT_ROOT = REPO / "data" / "kalshi"
STATE_VERSION = 1
# A market's new trades are fetched in at most this many pages of `TRADE_PAGE_LIMIT` per
# cycle. A busy market that outruns that keeps the newest trades and records the skipped
# time span as a gap in its state entry; later cycles backfill gaps (trades are historical).
TRADE_PAGES = 3
TRADE_PAGE_LIMIT = 1000
MAX_GAPS = 50
GAPS_PER_MARKET = 1
# Market lookups for settlement, at most this many requests per cycle, least recently
# checked first.
SETTLEMENT_REQUESTS = 20
# Eligible events are re-listed when the cached list is older than this (seconds). Daily
# events (weather highs, index ranges) appear about a day ahead, so the list is kept fresh.
EVENTS_TTL = 3600
# Wall-time budget of one cycle (seconds); later requests are refused so a slow API or an
# outage cannot hold the lock into the next cycle.
CYCLE_SECONDS = 780
# A market missing from this many consecutive settlement lookups is dropped from the list.
SETTLEMENT_MISS_LIMIT = 5
# Manifest lines keep at most this many error strings (the total is recorded too).
MAX_ERRORS = 30
# Events whose markets are re-fetched per cycle: a big slice until one full rotation is done.
COLD_BATCH = 300
WARM_BATCH = 100
# Buffered rows and cursors are written every this many markets.
SAVE_EVERY = 1
# Trades are kept from this long before the first sighting of a market (seconds).
FIRST_SEEN_LOOKBACK = 3600


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(timestamp: str | None, fallback: datetime) -> str:
    """UTC date (YYYY-MM-DD) of an ISO timestamp string, else of `fallback`.

    The date becomes part of a file name, so anything that is not a plain date from the API
    falls back to the cycle's date.
    """
    if timestamp and DATE.fullmatch(timestamp[:10]):
        return timestamp[:10]
    return fallback.strftime("%Y-%m-%d")


def _epoch(timestamp: str | None) -> int | None:
    """Unix seconds of an ISO-8601 UTC timestamp, or None if it does not parse."""
    if not timestamp:
        return None
    try:
        return int(datetime.fromisoformat(timestamp).timestamp())
    except ValueError:
        return None


def _append(root: Path, kind: str, day: str, rows: list[dict[str, Any]]) -> None:
    """Append `rows` as JSON lines to `root/kind/day.jsonl`."""
    if not rows:
        return
    path = root / kind / f"{day}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")


def load_state(root: Path) -> dict[str, Any]:
    """Recorder state (`markets`: ticker -> cursors and settlement flag)."""
    path = root / "state.json"
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
        if state.get("version") == STATE_VERSION:
            return state
    return {"version": STATE_VERSION, "markets": {}}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a JSON file."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def save_state(root: Path, state: dict[str, Any]) -> None:
    """Atomically replace `state.json`."""
    _write_json(root / "state.json", state)


def load_universe(root: Path) -> dict[str, Any]:
    """Cached eligible events and markets (`universe.json`), empty when absent."""
    path = root / "universe.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return kalshi.new_universe()


def save_universe(root: Path, universe: dict[str, Any]) -> None:
    """Atomically replace `universe.json`."""
    _write_json(root / "universe.json", universe)


def choose_markets(
    client: kalshi.KalshiClient,
    universe: dict[str, Any],
    max_markets: int,
    now: datetime,
    manifest: dict[str, Any],
) -> list[dict[str, Any]]:
    """Refresh the cached universe as needed and return this cycle's markets.

    A failure at any step is recorded in `manifest["errors"]` and the cycle uses whatever
    the cache still holds.
    """
    now_ts = int(now.timestamp())
    try:
        if now_ts - universe["events_ts"] > EVENTS_TTL:
            kalshi.refresh_event_list(client, universe, now_ts)
            manifest["events_relisted"] = True
    except kalshi.KalshiError as err:
        manifest["errors"].append(f"event list: {err}")
    count = COLD_BATCH if universe["passes"] == 0 else WARM_BATCH
    refreshed, errors = kalshi.refresh_markets(client, universe, now_ts, count)
    manifest["errors"].extend(errors[:10])
    manifest["events_refreshed"] = refreshed
    manifest["eligible_events"] = len(universe["events"])
    manifest["universe_markets"] = len(universe["markets"])
    manifest["universe_passes"] = universe["passes"]
    try:
        return kalshi.select_markets(client, universe, max_markets, now_ts)
    except kalshi.KalshiError as err:
        manifest["errors"].append(f"market selection: {err}")
        return []


@contextmanager
def locked(root: Path) -> Iterator[None]:
    """Exclusive non-blocking lock on `root/.lock`; SystemExit(75) if another cycle runs."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(75) from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def deferred_sigterm() -> Iterator[None]:
    """Hold SIGTERM until the block ends, so a write and its cursor update stay together."""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def install_sigterm_handler() -> None:
    """Turn SIGTERM (for example from `timeout`) into a normal exit so state is saved."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))


def _write_trades(
    root: Path, rows: list[dict[str, Any]], seen: set[str], now: datetime
) -> list[dict[str, Any]]:
    """Append rows whose id is not in `seen`, by trade day; returns the rows written."""
    fresh = [r for r in rows if r["trade_id"] not in seen]
    by_day: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(fresh, key=lambda r: r["created_time"] or ""):
        by_day.setdefault(_day(row["created_time"], now), []).append(row)
    for day, day_rows in by_day.items():
        _append(root, "trades", day, day_rows)
    return fresh


def _ids_at(rows: list[dict[str, Any]], second: int) -> list[str]:
    """Ids of the rows in `second` and the next one (a gap's `max_ts` is `second + 1`)."""
    return sorted(r["trade_id"] for r in rows if _epoch(r["created_time"]) in (second, second + 1))


def _newest_ids(rows: list[dict[str, Any]], second: int) -> list[str]:
    return sorted(r["trade_id"] for r in rows if _epoch(r["created_time"]) == second)


def record_trades(
    client: kalshi.KalshiClient,
    root: Path,
    entry: dict[str, Any],
    ticker: str,
    now: datetime,
) -> tuple[int, bool]:
    """Append new trades of one market; returns (rows written, hit the page cap).

    The cursor is the newest trade second seen plus the ids seen in that second, so a
    second-granular `min_ts` re-fetch never duplicates a trade, and it never moves
    backwards. When the page cap cuts the window, the skipped span `[min_ts, oldest seen]`
    is stored in `entry["gaps"]` (with the ids of its boundary second) for `backfill_gaps`.
    The append and the cursor update are not interruptible by SIGTERM.
    """
    last_ts = entry.get("last_trade_ts")
    min_ts = last_ts if last_ts is not None else int(now.timestamp()) - FIRST_SEEN_LOOKBACK
    rows = kalshi.fetch_trades(
        client, ticker, min_ts=min_ts, max_pages=TRADE_PAGES, page_limit=TRADE_PAGE_LIMIT
    )
    capped = len(rows) >= TRADE_PAGES * TRADE_PAGE_LIMIT
    seen = set(entry.get("last_trade_ids", []))
    with deferred_sigterm():
        fresh = _write_trades(root, rows, seen, now)
        epochs = [e for r in rows if (e := _epoch(r["created_time"])) is not None]
        if epochs:
            newest = max(max(epochs), last_ts or 0)
            ids = _newest_ids(rows, newest)
            if newest == last_ts:
                ids = sorted(seen | set(ids))
            entry["last_trade_ts"] = newest
            entry["last_trade_ids"] = ids
        elif last_ts is None:
            entry["last_trade_ts"] = min_ts
            entry["last_trade_ids"] = []
        if capped and epochs and min(epochs) > min_ts and len(entry.get("gaps", [])) < MAX_GAPS:
            oldest = min(epochs)
            gap = {"from": min_ts, "to": oldest, "ids": _ids_at(rows, oldest)}
            entry.setdefault("gaps", []).append(gap)
    return len(fresh), capped


def backfill_gaps(
    client: kalshi.KalshiClient,
    root: Path,
    entry: dict[str, Any],
    ticker: str,
    now: datetime,
    limit: int = GAPS_PER_MARKET,
) -> int:
    """Fetch the trades of up to `limit` recorded gaps; returns rows written.

    A gap is refetched between its bounds (newest first); a gap that still does not fit the
    page cap shrinks to the part below the oldest row fetched, otherwise it is closed.
    """
    written = 0
    for gap in list(entry.get("gaps", []))[:limit]:
        rows = kalshi.fetch_trades(
            client,
            ticker,
            min_ts=gap["from"],
            max_ts=gap["to"] + 1,  # the API compares the exact time, so include all of `to`
            max_pages=TRADE_PAGES,
            page_limit=TRADE_PAGE_LIMIT,
        )
        with deferred_sigterm():
            written += len(_write_trades(root, rows, set(gap["ids"]), now))
            epochs = [e for r in rows if (e := _epoch(r["created_time"])) is not None]
            more = len(rows) >= TRADE_PAGES * TRADE_PAGE_LIMIT and epochs
            if more and min(epochs) >= gap["to"]:
                # A full page of boundary rows only: no progress is possible, so give up
                # on the rest of this gap instead of retrying it forever.
                entry["gaps_abandoned"] = entry.get("gaps_abandoned", 0) + 1
                entry["gaps"].remove(gap)
            elif more and min(epochs) > gap["from"]:
                gap["to"] = min(epochs)
                gap["ids"] = _ids_at(rows, gap["to"])
            else:
                entry["gaps"].remove(gap)
            if not entry["gaps"]:
                del entry["gaps"]
    return written


def record_settlements(
    client: kalshi.KalshiClient,
    root: Path,
    state: dict[str, Any],
    now: datetime,
    manifest: dict[str, Any],
) -> tuple[int, int]:
    """Look up unsettled seen markets; returns (settlements written, markets checked).

    Each batch of 100 tickers is its own request, so one failed batch loses only itself.
    "amended" counts as settled. A ticker missing from `SETTLEMENT_MISS_LIMIT` consecutive
    lookups is dropped (`manifest["settlement_dropped"]`). When a market is first seen
    settled its remaining trades (and gaps) are fetched once more, since trades stay
    available after the market has left the open list.
    """
    pending = sorted(
        (t for t, e in state["markets"].items() if not e.get("settled")),
        key=lambda t: (state["markets"][t].get("settle_checked", ""), t),
    )[: SETTLEMENT_REQUESTS * 100]
    written = checked = dropped = 0
    by_day: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(pending), 100):
        chunk = pending[start : start + 100]
        try:
            found = kalshi.fetch_markets(client, chunk)
        except kalshi.KalshiError as err:
            manifest["errors"].append(f"settlements batch: {err}")
            if client.aborted:
                break
            continue
        checked += len(chunk)
        for ticker in chunk:
            entry = state["markets"][ticker]
            entry["settle_checked"] = _iso(now)
            market = found.get(ticker)
            record = kalshi.settlement_record(market) if market else None
            if market is None:
                entry["settle_misses"] = entry.get("settle_misses", 0) + 1
                if entry["settle_misses"] >= SETTLEMENT_MISS_LIMIT:
                    entry["settled"] = entry["dropped"] = True
                    dropped += 1
                continue
            entry["settle_misses"] = 0
            if record is None:
                continue
            entry["settled"] = True
            by_day.setdefault(_day(record.get("settlement_ts"), now), []).append(record)
            written += 1
            try:
                record_trades(client, root, entry, ticker, now)
                for _ in range(MAX_GAPS):
                    if not entry.get("gaps"):
                        break
                    backfill_gaps(client, root, entry, ticker, now)
            except kalshi.KalshiError as err:
                manifest["errors"].append(f"final trades {ticker}: {err}")
    with deferred_sigterm():
        for day, rows in by_day.items():
            _append(root, "settlements", day, rows)
    manifest["settlement_dropped"] = dropped
    return written, checked


def run_cycle(
    client: kalshi.KalshiClient, root: Path, max_markets: int, now: datetime | None = None
) -> dict[str, Any]:
    """One recording cycle under `root`; returns the manifest row it appended."""
    now = now or _now()
    root.mkdir(parents=True, exist_ok=True)
    started = _iso(now)
    client.deadline = client.clock() + CYCLE_SECONDS
    state = load_state(root)
    universe = load_universe(root)
    tracked_before = len(state["markets"])
    manifest: dict[str, Any] = {"started": started, "errors": []}
    snapshots = trades_written = capped = backfilled = 0
    settled = checked = 0
    new_meta: list[dict[str, Any]] = []
    snap_rows: list[dict[str, Any]] = []
    markets: list[dict[str, Any]] = []

    def flush() -> None:
        """Write buffered metadata and snapshots, then the cursors (safe to call often)."""
        with deferred_sigterm():
            _append(root, "markets", _day(started, now), new_meta)
            by_day: dict[str, list[dict[str, Any]]] = {}
            for row in snap_rows:
                by_day.setdefault(_day(row["ts"], now), []).append(row)
            for day, rows in by_day.items():
                _append(root, "snapshots", day, rows)
            new_meta.clear()
            snap_rows.clear()
            save_state(root, state)

    try:
        markets = choose_markets(client, universe, max_markets, now, manifest)
        save_universe(root, universe)
        manifest["eligible_markets"] = len(markets)
        for index, market in enumerate(markets):
            if client.aborted:
                break
            ticker = market["ticker"]
            entry = state["markets"].get(ticker)
            if entry is None:
                entry = state["markets"][ticker] = {"first_seen": started}
                new_meta.append(kalshi.market_record(market, market["_event"]))
            try:
                book = kalshi.fetch_orderbook(client, ticker)
                snap_rows.append(
                    {
                        "ts": _iso(_now()),
                        "ticker": ticker,
                        "volume_24h": kalshi.num(market.get("volume_24h_fp")),
                        "open_interest": kalshi.num(market.get("open_interest_fp")),
                        **book,
                    }
                )
                snapshots += 1
            except kalshi.KalshiError as err:
                manifest["errors"].append(f"book {ticker}: {err}")
            try:
                count, hit_cap = record_trades(client, root, entry, ticker, now)
                trades_written += count
                capped += int(hit_cap)
                backfilled += backfill_gaps(client, root, entry, ticker, now)
            except kalshi.KalshiError as err:
                manifest["errors"].append(f"trades {ticker}: {err}")
            if (index + 1) % SAVE_EVERY == 0:
                flush()
        flush()
        settled, checked = record_settlements(client, root, state, now, manifest)
    finally:
        flush()
    errors = manifest["errors"]
    manifest.update(
        {
            "finished": _iso(_now()),
            "snapshots": snapshots,
            "new_markets": len(state["markets"]) - tracked_before,
            "trades": trades_written,
            "trade_page_caps": capped,
            "trades_backfilled": backfilled,
            "open_gaps": sum(len(e.get("gaps", [])) for e in state["markets"].values()),
            "gaps_abandoned": sum(e.get("gaps_abandoned", 0) for e in state["markets"].values()),
            "settlements": settled,
            "settlement_checked": checked,
            "requests": client.requests,
            "retries": client.retries,
            "client_errors": client.errors[-20:],
            "tracked_markets": len(state["markets"]),
            "events_truncated": bool(universe.get("events_truncated")),
            "missing_on_lookup": universe.get("missing_on_lookup", 0),
            "aborted": client.aborted,
            "errors_total": len(errors),
            "errors": errors[:MAX_ERRORS],
        }
    )
    _append(root, ".", "manifest", [manifest])
    return manifest


def dry_run(client: kalshi.KalshiClient) -> None:
    """Fetch one eligible market, its book and trades; print the shapes, write nothing."""
    cursor = ""
    market: dict[str, Any] | None = None
    event: dict[str, Any] = {}
    for _ in range(5):
        page = client.get_json("/events", {"status": "open", "limit": 200, "cursor": cursor})
        for candidate in page.get("events") or []:
            if kalshi.is_eligible_event(candidate):
                markets = kalshi.fetch_event_markets(client, candidate["event_ticker"])
                if markets:
                    market, event = markets[0], candidate
                    break
        cursor = page.get("cursor") or ""
        if market or not cursor:
            break
    if market is None:
        print("no eligible open market found in the first pages")
        return
    ticker = market["ticker"]
    print("market", ticker, event.get("category"), sorted(market)[:12], "...")
    print("metadata", json.dumps(kalshi.market_record(market, event))[:400])
    print("book", json.dumps(kalshi.fetch_orderbook(client, ticker)))
    trades = kalshi.fetch_trades(client, ticker, max_pages=1, page_limit=3)
    print("trades", json.dumps(trades[:2]))
    print("requests", client.requests)


def main(argv: list[str] | None = None, client: kalshi.KalshiClient | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="output directory")
    parser.add_argument("--max-markets", type=int, default=200, help="markets per cycle")
    parser.add_argument("--dry-run", action="store_true", help="print shapes, write nothing")
    args = parser.parse_args(argv)
    client = client or kalshi.KalshiClient()
    if args.dry_run:
        dry_run(client)
        return 0
    install_sigterm_handler()
    with locked(args.root):
        manifest = run_cycle(client, args.root, args.max_markets)
    errors = manifest["errors"]
    summary = {k: v for k, v in manifest.items() if k not in ("errors", "client_errors")}
    print(json.dumps(summary), f"errors={len(errors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

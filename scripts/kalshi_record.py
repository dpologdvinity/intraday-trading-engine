#!/usr/bin/env python3
"""One recording cycle of Kalshi public market data (read-only, no key, no orders).

    .venv/bin/python scripts/kalshi_record.py [--max-markets 200] [--root data/kalshi]
    .venv/bin/python scripts/kalshi_record.py --dry-run

Each invocation is one cycle, meant to run every 15 minutes from cron or
`tmp/start-kalshi-recorder.sh`:

1. List open economics, finance and weather markets (`hft.ml.kalshi`), keep the
   `--max-markets` most traded ones.
2. Append a top-5 order-book snapshot per market to `snapshots/YYYY-MM-DD.jsonl`.
3. Append trades newer than the per-market cursor to `trades/YYYY-MM-DD.jsonl` (by trade
   day), deduplicated on `trade_id`, so re-running a cycle never repeats a trade.
4. Look up markets seen before and not yet settled; append outcomes to
   `settlements/YYYY-MM-DD.jsonl`.
5. Append one line to `manifest.jsonl` (counts, request counts, errors).

Everything lives under `data/kalshi/` (git-ignored); `state.json` there holds the cursors.
A lock file stops overlapping cycles. A failed request is recorded in the manifest and the
cycle carries on; nothing is ever written outside the root.
"""

from __future__ import annotations

import argparse
import fcntl
import json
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

DEFAULT_ROOT = REPO / "data" / "kalshi"
STATE_VERSION = 1
# A market's trade history is followed for at most this many pages per cycle; a busy market
# that outruns it is caught up over the next cycles only from its newest trades, so the gap
# is counted in the manifest (`trade_page_caps`).
TRADE_PAGES = 3
# Market lookups for settlement, at most this many requests per cycle, least recently
# checked first.
SETTLEMENT_REQUESTS = 20
# Trades are kept from this long before the first sighting of a market (seconds).
FIRST_SEEN_LOOKBACK = 3600


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _day(timestamp: str | None, fallback: datetime) -> str:
    """UTC date (YYYY-MM-DD) of an ISO timestamp string, else of `fallback`."""
    if timestamp and len(timestamp) >= 10:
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


def save_state(root: Path, state: dict[str, Any]) -> None:
    """Atomically replace `state.json`."""
    path = root / "state.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    tmp.replace(path)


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


def record_trades(
    client: kalshi.KalshiClient,
    root: Path,
    entry: dict[str, Any],
    ticker: str,
    now: datetime,
) -> tuple[int, bool]:
    """Append new trades of one market; returns (rows written, hit the page cap).

    The cursor is the newest trade second seen plus the ids seen in that second, so a
    second-granular `min_ts` re-fetch never duplicates a trade.
    """
    last_ts = entry.get("last_trade_ts")
    min_ts = last_ts if last_ts is not None else int(now.timestamp()) - FIRST_SEEN_LOOKBACK
    seen = set(entry.get("last_trade_ids", []))
    rows = kalshi.fetch_trades(client, ticker, min_ts=min_ts, max_pages=TRADE_PAGES)
    capped = len(rows) >= TRADE_PAGES * 1000
    fresh = [r for r in rows if r["trade_id"] not in seen]
    by_day: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(fresh, key=lambda r: r["created_time"] or ""):
        by_day.setdefault(_day(row["created_time"], now), []).append(row)
    for day, day_rows in by_day.items():
        _append(root, "trades", day, day_rows)
    if fresh:
        newest = max(_epoch(r["created_time"]) or 0 for r in fresh)
        ids = [r["trade_id"] for r in rows if (_epoch(r["created_time"]) or 0) == newest]
        if last_ts is not None and newest == last_ts:
            ids = sorted(seen | set(ids))
        entry["last_trade_ts"] = newest
        entry["last_trade_ids"] = ids
    elif last_ts is None:
        entry["last_trade_ts"] = min_ts
        entry["last_trade_ids"] = []
    return len(fresh), capped


def record_settlements(
    client: kalshi.KalshiClient, root: Path, state: dict[str, Any], now: datetime
) -> tuple[int, int]:
    """Look up unsettled seen markets; returns (settlements written, markets checked)."""
    pending = sorted(
        (t for t, e in state["markets"].items() if not e.get("settled")),
        key=lambda t: (state["markets"][t].get("settle_checked", ""), t),
    )[: SETTLEMENT_REQUESTS * 100]
    written = 0
    by_day: dict[str, list[dict[str, Any]]] = {}
    found = kalshi.fetch_markets(client, pending) if pending else {}
    for ticker in pending:
        entry = state["markets"][ticker]
        entry["settle_checked"] = _iso(now)
        record = kalshi.settlement_record(found[ticker]) if ticker in found else None
        if record is not None:
            entry["settled"] = True
            by_day.setdefault(_day(record.get("settlement_ts"), now), []).append(record)
            written += 1
    for day, rows in by_day.items():
        _append(root, "settlements", day, rows)
    return written, len(pending)


def run_cycle(
    client: kalshi.KalshiClient, root: Path, max_markets: int, now: datetime | None = None
) -> dict[str, Any]:
    """One recording cycle under `root`; returns the manifest row it appended."""
    now = now or _now()
    root.mkdir(parents=True, exist_ok=True)
    started = _iso(now)
    state = load_state(root)
    manifest: dict[str, Any] = {"started": started, "errors": []}
    snapshots = trades_written = capped = 0
    try:
        everything = kalshi.all_eligible_markets(client)
        markets = everything[: max(0, max_markets)]
    except kalshi.KalshiError as err:
        markets, everything = [], []
        manifest["errors"].append(f"market list: {err}")
    manifest["eligible_total"] = len(everything)
    manifest["eligible_markets"] = len(markets)
    new_meta = []
    snap_rows = []
    try:
        for market in markets:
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
            except kalshi.KalshiError as err:
                manifest["errors"].append(f"trades {ticker}: {err}")
        _append(root, "markets", _day(started, now), new_meta)
        _append(root, "snapshots", _day(started, now), snap_rows)
        try:
            settled, checked = record_settlements(client, root, state, now)
        except kalshi.KalshiError as err:
            settled = checked = 0
            manifest["errors"].append(f"settlements: {err}")
    finally:
        save_state(root, state)
    manifest.update(
        {
            "finished": _iso(_now()),
            "snapshots": snapshots,
            "new_markets": len(new_meta),
            "trades": trades_written,
            "trade_page_caps": capped,
            "settlements": settled,
            "settlement_checked": checked,
            "requests": client.requests,
            "retries": client.retries,
            "client_errors": client.errors[-20:],
            "tracked_markets": len(state["markets"]),
        }
    )
    _append(root, ".", "manifest", [manifest])
    return manifest


def dry_run(client: kalshi.KalshiClient) -> None:
    """Fetch one eligible market, its book and trades; print the shapes, write nothing."""
    markets = kalshi.eligible_markets(client, 1, max_pages=3)
    if not markets:
        print("no eligible open market found in the first pages")
        return
    market = markets[0]
    ticker = market["ticker"]
    print("market", ticker, market["_event"].get("category"), sorted(market)[:12], "...")
    print("metadata", json.dumps(kalshi.market_record(market, market["_event"]))[:400])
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
    with locked(args.root):
        manifest = run_cycle(client, args.root, args.max_markets)
    errors = manifest["errors"]
    summary = {k: v for k, v in manifest.items() if k not in ("errors", "client_errors")}
    print(json.dumps(summary), f"errors={len(errors)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Tests for the Kalshi public-data recorder (`hft/ml/kalshi.py`, `scripts/kalshi_record.py`).

All HTTP is synthetic: a routing fake replaces the transport, so no test touches the network.
"""

from __future__ import annotations

import http.client
import importlib.util
import io
import json
import os
import signal
import urllib.error
import urllib.parse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from hft.ml import kalshi

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kalshi_record.py"
NOW = datetime(2027, 1, 2, 0, 30, 0, tzinfo=UTC)


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("kalshi_record", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def market(ticker: str, volume: str = "10", status: str = "active", **extra: Any) -> dict:
    return {
        "ticker": ticker,
        "status": status,
        "volume_24h_fp": volume,
        "open_interest_fp": "5",
        "close_time": "2027-01-03T00:00:00Z",
        **extra,
    }


def event(ticker: str, category: str, markets: list[dict], title: str = "An event") -> dict:
    return {
        "event_ticker": ticker,
        "series_ticker": ticker.split("-")[0],
        "category": category,
        "title": title,
        "markets": markets,
    }


def trade(trade_id: str, ticker: str, created: str, price: str = "0.40") -> dict:
    return {
        "trade_id": trade_id,
        "ticker": ticker,
        "created_time": created,
        "yes_price_dollars": price,
        "no_price_dollars": f"{1 - float(price):.4f}",
        "count_fp": "3.00",
        "taker_side": "yes",
        "is_block_trade": False,
    }


def epoch_of(text: str) -> float | None:
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


class FakeKalshi:
    """Routes `fetch(url, headers, timeout=)` calls to synthetic JSON, with a request log."""

    def __init__(self) -> None:
        self.event_pages: list[dict] = []
        self.books: dict[str, dict] = {}
        self.trades: dict[str, list[dict]] = {}
        self.markets: dict[str, dict] = {}
        self.calls: list[str] = []
        self.fail: dict[str, list[Exception]] = {}

    def __call__(self, url: str, headers: dict, timeout: float = 0) -> bytes:
        assert timeout == 20.0
        self.calls.append(url)
        parsed = urllib.parse.urlparse(url)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}
        path = parsed.path.removeprefix("/trade-api/v2")
        for key, errors in self.fail.items():
            if path.startswith(key) and errors:
                failure = errors.pop(0)
                if callable(failure):
                    failure()
                else:
                    raise failure
        if path == "/events":
            index = int(query.get("cursor") or 0)
            cursor = str(index + 1) if index + 1 < len(self.event_pages) else ""
            events = [
                {k: v for k, v in e.items() if k != "markets"} for e in self.event_pages[index]
            ]
            body = {"events": events, "cursor": cursor}
        elif path.endswith("/orderbook"):
            ticker = path.split("/")[2]
            body = {"orderbook_fp": self.books.get(ticker, {})}
        elif path == "/markets/trades":
            rows = self.trades.get(query["ticker"], [])
            min_ts = int(query.get("min_ts") or 0)
            max_ts = int(query.get("max_ts") or 10**12)
            rows = [
                r
                for r in rows
                if epoch_of(r["created_time"]) is None
                or min_ts <= epoch_of(r["created_time"]) <= max_ts
            ]
            rows.sort(key=lambda r: r["created_time"], reverse=True)
            limit = int(query["limit"])
            start = int(query.get("cursor") or 0)
            page = rows[start : start + limit]
            more = start + limit < len(rows)
            body = {"trades": page, "cursor": str(start + limit) if more else ""}
        elif path == "/markets" and "event_ticker" in query:
            found = [
                m
                for page in self.event_pages
                for e in page
                if e["event_ticker"] == query["event_ticker"]
                for m in e["markets"]
                if m["status"] == "active"
            ]
            body = {"markets": found, "cursor": ""}
        elif path == "/markets":
            known = {m["ticker"]: m for p in self.event_pages for e in p for m in e["markets"]}
            known.update(self.markets)
            wanted = query["tickers"].split(",")
            body = {"markets": [known[t] for t in wanted if t in known]}
        else:
            raise AssertionError(f"unexpected {url}")
        return json.dumps(body).encode()


def client_for(fake: FakeKalshi, sleeps: list[float] | None = None, **kw: Any):
    log = sleeps if sleeps is not None else []
    return kalshi.KalshiClient(fetch=fake, sleep=log.append, min_interval=0.0, **kw)


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("u", code, "x", headers, io.BytesIO(b""))  # type: ignore[arg-type]


# --- client ---


def fresh_universe(fake: FakeKalshi, events_batch: int = 100) -> tuple[dict, kalshi.KalshiClient]:
    client = client_for(fake)
    universe = kalshi.new_universe()
    kalshi.refresh_event_list(client, universe, 1_000)
    kalshi.refresh_markets(client, universe, 1_000, events_batch)
    return universe, client


def test_category_filter_keeps_economics_finance_weather_only():
    fake = FakeKalshi()
    fake.event_pages = [
        [
            event("KXCPI-27JAN", "Economics", [market("KXCPI-27JAN-T1", "50")]),
            event("KXINX-27JAN", "Financials", [market("KXINX-27JAN-T1", "70")]),
            event("KXHIGHNY-27JAN", "Climate and Weather", [market("KXHIGHNY-T1", "60")]),
            event("KXNBA-27JAN", "Sports", [market("KXNBA-T1", "999")]),
            event("KXPOL-27JAN", "Politics", [market("KXPOL-T1", "999")]),
            event("KXEARN-27JAN", "Entertainment", [market("KXEARN-T1", "999")]),
            event("KXMENTION-27JAN", "Economics", [market("KXMENTION-T1", "999")], "Fed mentions"),
        ]
    ]
    events = kalshi.list_eligible_events(client_for(fake))
    assert sorted(events) == ["KXCPI-27JAN", "KXHIGHNY-27JAN", "KXINX-27JAN"]
    assert events["KXINX-27JAN"]["category"] == "Financials"
    assert "markets" not in events["KXINX-27JAN"]
    universe, client = fresh_universe(fake)
    rows = kalshi.select_markets(client, universe, 10, 1_000)
    assert [m["ticker"] for m in rows] == ["KXINX-27JAN-T1", "KXHIGHNY-T1", "KXCPI-27JAN-T1"]
    assert rows[0]["_event"]["category"] == "Financials"


def test_select_markets_skips_inactive_and_honours_cap():
    fake = FakeKalshi()
    fake.event_pages = [
        [
            event(
                "KXCPI-27JAN",
                "Economics",
                [
                    market("A", "1"),
                    market("B", "3"),
                    market("C", "2"),
                    market("D", "9", status="finalized"),
                ],
            )
        ]
    ]
    universe, client = fresh_universe(fake)
    assert sorted(universe["markets"]) == ["A", "B", "C"]
    rows = kalshi.select_markets(client, universe, 2, 1_000)
    assert [m["ticker"] for m in rows] == ["B", "C"]


def test_select_markets_rereads_volumes_and_drops_closed_markets():
    fake = FakeKalshi()
    fake.event_pages = [
        [event("KXCPI-27JAN", "Economics", [market("A", "5"), market("B", "4"), market("C", "1")])]
    ]
    universe, client = fresh_universe(fake)
    fake.markets = {"B": market("B", "50"), "A": market("A", "5", status="closed")}
    rows = kalshi.select_markets(client, universe, 2, 2_000)
    assert [m["ticker"] for m in rows] == ["B", "C"]
    assert "A" not in universe["markets"]
    assert universe["markets"]["B"]["volume_24h"] == 50.0


def test_event_list_pagination_follows_cursor():
    fake = FakeKalshi()
    fake.event_pages = [
        [event("KXA-1", "Economics", [market("A")])],
        [event("KXB-1", "Economics", [market("B")])],
        [event("KXC-1", "Economics", [market("C")])],
    ]
    client = client_for(fake)
    assert sorted(kalshi.list_eligible_events(client)) == ["KXA-1", "KXB-1", "KXC-1"]
    assert client.requests == 3


def test_market_refresh_rotates_through_events_in_slices():
    fake = FakeKalshi()
    fake.event_pages = [
        [event(f"KXE{n}-1", "Economics", [market(f"M{n}", str(n))]) for n in range(5)]
    ]
    universe, client = fresh_universe(fake, events_batch=2)
    assert len(universe["markets"]) == 2 and universe["passes"] == 0
    kalshi.refresh_markets(client, universe, 1_100, 2)
    assert len(universe["markets"]) == 4 and universe["passes"] == 0
    kalshi.refresh_markets(client, universe, 1_200, 2)  # wraps: one event twice
    assert len(universe["markets"]) == 5 and universe["passes"] == 1


def test_event_relist_drops_gone_events_and_queues_new_ones_first():
    fake = FakeKalshi()
    fake.event_pages = [
        [event("KXA-1", "Economics", [market("A")]), event("KXB-1", "Economics", [market("B")])]
    ]
    universe, client = fresh_universe(fake)
    fake.event_pages = [
        [event("KXB-1", "Economics", [market("B")]), event("KXC-1", "Economics", [market("C")])]
    ]
    kalshi.refresh_event_list(client, universe, 2_000)
    assert universe["order"] == ["KXC-1", "KXB-1"] and universe["next"] == 0
    assert sorted(universe["markets"]) == ["B"]


def test_orderbook_snapshot_shape_implied_asks_and_depth():
    fake = FakeKalshi()
    fake.books["T"] = {
        "yes_dollars": [[f"0.{n:02d}00", "10.00"] for n in range(10, 17)],
        "no_dollars": [["0.2000", "5.50"], ["0.2500", "7.00"]],
    }
    book = kalshi.fetch_orderbook(client_for(fake), "T")
    assert len(book["yes_bids"]) == 5 and len(book["no_bids"]) == 2
    assert book["yes_bids"][0] == [0.16, 10.0]  # best (highest) first
    assert book["best_yes_bid"] == 0.16 and book["best_no_bid"] == 0.25
    assert book["best_yes_ask"] == 0.75 and book["best_no_ask"] == 0.84
    assert book["yes_levels_total"] == 7 and book["no_levels_total"] == 2


def test_orderbook_empty_side_has_no_implied_price():
    fake = FakeKalshi()
    fake.books["T"] = {"yes_dollars": [["0.3000", "1.00"]], "no_dollars": []}
    book = kalshi.fetch_orderbook(client_for(fake), "T")
    assert book["best_yes_ask"] is None and book["best_no_ask"] == 0.7


def test_trades_pagination_follows_cursor_and_normalizes():
    fake = FakeKalshi()
    fake.trades["T"] = [trade(f"id{n}", "T", f"2027-01-02T10:00:{n:02d}Z") for n in range(5)]
    rows = kalshi.fetch_trades(client_for(fake), "T", page_limit=2, max_pages=5)
    assert [r["trade_id"] for r in rows] == ["id4", "id3", "id2", "id1", "id0"]
    assert rows[0]["yes_price"] == 0.4 and rows[0]["count"] == 3.0
    capped = kalshi.fetch_trades(client_for(fake), "T", page_limit=2, max_pages=2)
    assert len(capped) == 4


def test_settlement_record_only_for_decided_markets():
    assert kalshi.settlement_record({"ticker": "T", "status": "active", "result": ""}) is None
    assert kalshi.settlement_record({"ticker": "T", "status": "closed", "result": ""}) is None
    row = kalshi.settlement_record(
        {
            "ticker": "T",
            "status": "finalized",
            "result": "yes",
            "settlement_ts": "2027-01-02T09:00:00Z",
            "settlement_value_dollars": "1.0000",
        }
    )
    assert row is not None and row["result"] == "yes" and row["settlement_value"] == 1.0


def test_backoff_on_429_and_5xx_is_exponential_and_honours_retry_after():
    fake = FakeKalshi()
    fake.event_pages = [[]]
    fake.fail["/events"] = [http_error(429, "7"), http_error(503), network_error()]
    sleeps: list[float] = []
    client = client_for(fake, sleeps)
    assert client.get_json("/events") == {"events": [], "cursor": ""}
    assert sleeps == [7.0, 2.0, 4.0]
    assert client.requests == 4 and client.retries == 3


def test_backoff_gives_up_after_max_retries():
    fake = FakeKalshi()
    fake.fail["/events"] = [http_error(500)] * 10
    sleeps: list[float] = []
    client = client_for(fake, sleeps, max_retries=2, backoff_cap=3.0)
    with pytest.raises(kalshi.KalshiError, match="gave up"):
        client.get_json("/events")
    assert client.requests == 3 and sleeps == [1.0, 2.0]


def test_client_error_is_not_retried():
    fake = FakeKalshi()
    fake.fail["/events"] = [http_error(404)]
    client = client_for(fake)
    with pytest.raises(kalshi.KalshiError, match="404"):
        client.get_json("/events")
    assert client.requests == 1


def test_throttle_spaces_requests_by_min_interval():
    fake = FakeKalshi()
    fake.event_pages = [[]]
    now = [100.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    client = kalshi.KalshiClient(fetch=fake, sleep=sleep, clock=lambda: now[0], min_interval=0.5)
    client.get_json("/events")
    client.get_json("/events")
    assert sleeps == [0.5]


def network_error() -> urllib.error.URLError:
    return urllib.error.URLError("dns")


# --- recorder cycle ---


def seeded_fake() -> FakeKalshi:
    fake = FakeKalshi()
    fake.event_pages = [
        [
            event("KXCPI-27JAN", "Economics", [market("KXCPI-T1", "50")]),
            event("KXINX-27JAN", "Financials", [market("KXINX-T1", "70")]),
            event("KXNBA-27JAN", "Sports", [market("KXNBA-T1", "999")]),
        ]
    ]
    for ticker in ("KXCPI-T1", "KXINX-T1"):
        fake.books[ticker] = {
            "yes_dollars": [["0.4000", "10.00"]],
            "no_dollars": [["0.5500", "20.00"]],
        }
    fake.trades["KXCPI-T1"] = [
        trade("a", "KXCPI-T1", "2027-01-02T00:10:00Z"),
        trade("b", "KXCPI-T1", "2027-01-02T00:20:00Z"),
        trade("c", "KXCPI-T1", "2027-01-01T23:59:59Z"),
    ]
    return fake


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_cycle_writes_snapshots_trades_metadata_and_manifest(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    manifest = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert manifest["eligible_markets"] == 2 and manifest["universe_markets"] == 2
    assert manifest["eligible_events"] == 2 and manifest["events_refreshed"] == 2
    assert manifest["snapshots"] == 2
    assert manifest["trades"] == 3 and manifest["errors"] == []
    snaps = read_lines(next((root / "snapshots").glob("*.jsonl")))
    assert {s["ticker"] for s in snaps} == {"KXCPI-T1", "KXINX-T1"}
    assert snaps[0]["yes_bids"] == [[0.4, 10.0]] and snaps[0]["best_yes_ask"] == 0.45
    assert [p.stem for p in sorted((root / "trades").glob("*.jsonl"))] == [
        "2027-01-01",
        "2027-01-02",
    ]
    meta = read_lines(next((root / "markets").glob("*.jsonl")))
    assert {m["category"] for m in meta} == {"Economics", "Financials"}
    assert len(read_lines(root / "manifest.jsonl")) == 1


def test_first_sighting_skips_trades_older_than_the_lookback(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.trades["KXCPI-T1"].append(trade("old", "KXCPI-T1", "2027-01-01T20:00:00Z"))
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    ids = [r["trade_id"] for p in (root / "trades").glob("*.jsonl") for r in read_lines(p)]
    assert "old" not in ids and sorted(ids) == ["a", "b", "c"]


def test_trade_appends_are_idempotent_across_cycles(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    again = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert again["trades"] == 0
    fake.trades["KXCPI-T1"].append(trade("d", "KXCPI-T1", "2027-01-02T00:20:00Z"))  # same second
    fake.trades["KXCPI-T1"].append(trade("e", "KXCPI-T1", "2027-01-02T00:25:00Z"))
    third = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert third["trades"] == 2
    ids = [r["trade_id"] for p in (root / "trades").glob("*.jsonl") for r in read_lines(p)]
    assert sorted(ids) == ["a", "b", "c", "d", "e"]
    assert len(read_lines(root / "manifest.jsonl")) == 3


def test_metadata_written_once_per_market(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    meta = [r for p in (root / "markets").glob("*.jsonl") for r in read_lines(p)]
    assert len(meta) == 2


def test_settlements_recorded_once_for_markets_seen_before(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.markets = {"KXCPI-T1": market("KXCPI-T1"), "KXINX-T1": market("KXINX-T1")}
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert not (root / "settlements").exists()
    fake.markets["KXCPI-T1"] = market(
        "KXCPI-T1",
        status="finalized",
        result="no",
        settlement_ts="2027-01-03T01:00:00Z",
        settlement_value_dollars="0.0000",
    )
    fake.event_pages = [[]]  # the settled market has left the open list
    script.save_universe(root, kalshi.new_universe())
    second = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    third = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert second["settlements"] == 1 and third["settlements"] == 0
    rows = read_lines(root / "settlements" / "2027-01-03.jsonl")
    assert [(r["ticker"], r["result"]) for r in rows] == [("KXCPI-T1", "no")]


def test_request_errors_are_recorded_and_the_cycle_continues(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.fail["/markets/KXCPI-T1/orderbook"] = [http_error(404)]
    manifest = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert manifest["snapshots"] == 1 and len(manifest["errors"]) == 1
    assert "book KXCPI-T1" in manifest["errors"][0]
    assert manifest["trades"] == 3


def test_market_list_failure_is_recorded_not_raised(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.fail["/events"] = [http_error(404)]
    manifest = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert manifest["eligible_markets"] == 0 and "event list" in manifest["errors"][0]


def test_interrupted_cycle_keeps_written_trades_and_cursors(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.trades["KXINX-T1"] = [trade("x", "KXINX-T1", "2027-01-02T00:15:00Z")]
    fake.fail["/markets/KXCPI-T1/orderbook"] = [KeyboardInterrupt()]  # second market
    with pytest.raises(KeyboardInterrupt):
        script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    again = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    ids = [r["trade_id"] for p in (root / "trades").glob("*.jsonl") for r in read_lines(p)]
    assert sorted(ids) == ["a", "b", "c", "x"] and again["trades"] == 3
    assert len(read_lines(next((root / "snapshots").glob("*.jsonl")))) == 3


def test_cycle_writes_nothing_outside_its_root(script, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.markets = {"KXCPI-T1": market("KXCPI-T1")}
    script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and all(root in p.parents for p in files)


def test_main_dry_run_writes_nothing(script, tmp_path, capsys):
    fake = seeded_fake()
    assert script.main(["--dry-run", "--root", str(tmp_path / "out")], client_for(fake)) == 0
    out = capsys.readouterr().out
    assert "KXCPI-T1" in out and "book" in out and "trades" in out
    assert not (tmp_path / "out").exists()


def test_lock_refuses_a_second_cycle(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    with script.locked(root), pytest.raises(SystemExit) as caught, script.locked(root):
        pass
    assert caught.value.code == 75


# --- second review round: robustness ---


def one_market_fake(trades: list[dict], ticker: str = "KXCPI-T1") -> FakeKalshi:
    fake = FakeKalshi()
    fake.event_pages = [[event("KXCPI-27JAN", "Economics", [market(ticker, "50")])]]
    fake.books[ticker] = {"yes_dollars": [["0.4000", "1.00"]], "no_dollars": [["0.5000", "1.00"]]}
    fake.trades[ticker] = trades
    return fake


def all_trade_ids(root: Path) -> list[str]:
    return sorted(r["trade_id"] for p in (root / "trades").glob("*.jsonl") for r in read_lines(p))


def test_sigterm_saves_cursors_and_never_duplicates_trades(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = seeded_fake()
    fake.trades["KXINX-T1"] = [trade("x", "KXINX-T1", "2027-01-02T00:15:00Z")]
    fake.fail["/markets/KXCPI-T1/orderbook"] = [lambda: os.kill(os.getpid(), signal.SIGTERM)]
    previous = signal.getsignal(signal.SIGTERM)
    script.install_sigterm_handler()
    try:
        with pytest.raises(SystemExit) as caught:
            script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    finally:
        signal.signal(signal.SIGTERM, previous)
    assert caught.value.code == 143
    assert json.loads((root / "state.json").read_text())["markets"]["KXINX-T1"]["last_trade_ids"]
    again = script.run_cycle(client_for(fake), root, max_markets=10, now=NOW)
    assert all_trade_ids(root) == ["a", "b", "c", "x"] and again["trades"] == 3


def test_cursor_never_moves_backwards_and_bad_dates_cannot_escape_the_root(
    script, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "data" / "kalshi"
    fake = one_market_fake([trade("a", "KXCPI-T1", "2027-01-02T00:20:00Z")])
    script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    before = json.loads((root / "state.json").read_text())["markets"]["KXCPI-T1"]
    fake.trades["KXCPI-T1"] += [
        trade("bad", "KXCPI-T1", "garbage"),
        trade("evil", "KXCPI-T1", "../../../evil-xyz"),
    ]
    script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    after = json.loads((root / "state.json").read_text())["markets"]["KXCPI-T1"]
    assert after["last_trade_ts"] == before["last_trade_ts"]
    assert after["last_trade_ids"] == before["last_trade_ids"]
    assert all_trade_ids(root) == ["a", "bad", "evil"]
    assert all(root in p.parents for p in tmp_path.rglob("*") if p.is_file())


def test_page_cap_gaps_are_recorded_and_backfilled_without_duplicates(
    script, tmp_path, monkeypatch
):
    monkeypatch.setattr(script, "TRADE_PAGES", 1)
    monkeypatch.setattr(script, "TRADE_PAGE_LIMIT", 3)
    root = tmp_path / "data" / "kalshi"
    rows = [trade(f"t{n}", "KXCPI-T1", f"2027-01-02T00:10:0{n}Z") for n in range(1, 6)]
    fake = one_market_fake(rows)
    first = script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    assert first["trade_page_caps"] == 1 and first["trades"] == 3
    assert first["trades_backfilled"] == 1 and first["open_gaps"] == 1
    for _ in range(5):
        last = script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    assert all_trade_ids(root) == ["t1", "t2", "t3", "t4", "t5"]
    assert last["open_gaps"] == 0


def test_http_exception_is_retried():
    fake = FakeKalshi()
    fake.event_pages = [[]]
    fake.fail["/events"] = [http.client.IncompleteRead(b"")]
    client = client_for(fake)
    assert client.get_json("/events")["events"] == []
    assert client.retries == 1


def test_client_aborts_after_consecutive_give_ups_and_after_the_deadline():
    fake = FakeKalshi()
    fake.fail["/events"] = [http_error(500)] * 20
    client = client_for(fake, max_retries=0)
    for _ in range(kalshi.MAX_CONSECUTIVE_GIVE_UPS):
        with pytest.raises(kalshi.KalshiError, match="gave up"):
            client.get_json("/events")
    with pytest.raises(kalshi.KalshiError, match="aborted: 3 consecutive"):
        client.get_json("/events")
    assert client.requests == 3
    late = client_for(FakeKalshi())
    late.deadline = late.clock() - 1
    with pytest.raises(kalshi.KalshiError, match="cycle deadline"):
        late.get_json("/events")
    assert late.requests == 0


def test_outage_cycle_stops_early_and_still_writes_a_manifest(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = FakeKalshi()
    fake.event_pages = [
        [event("KXCPI-27JAN", "Economics", [market(f"M{n}", str(n)) for n in range(8)])]
    ]
    fake.fail["/markets/"] = [http_error(500)] * 200
    manifest = script.run_cycle(client_for(fake, max_retries=0), root, max_markets=8, now=NOW)
    assert "consecutive" in manifest["aborted"] and manifest["snapshots"] == 0
    assert manifest["requests"] < 20 and manifest["errors_total"] >= 3
    assert len(read_lines(root / "manifest.jsonl")) == 1


def test_event_list_truncation_is_flagged():
    fake = FakeKalshi()
    fake.event_pages = [
        [event("KXA-1", "Economics", [market("A")])],
        [event("KXB-1", "Economics", [market("B")])],
    ]
    info: dict = {}
    events = kalshi.list_eligible_events(client_for(fake), max_pages=1, info=info)
    assert list(events) == ["KXA-1"] and info["truncated"] is True
    info = {}
    kalshi.list_eligible_events(client_for(fake), max_pages=5, info=info)
    assert "truncated" not in info


def test_event_relist_queues_new_events_at_the_next_rotation_slot():
    fake = FakeKalshi()
    names = ["KXA-1", "KXB-1", "KXC-1", "KXD-1", "KXNEW-1"]
    fake.event_pages = [[event(n, "Economics", [market(n)]) for n in names]]
    universe = kalshi.new_universe()
    universe["order"] = ["KXA-1", "KXB-1", "KXC-1", "KXD-1"]
    universe["next"] = 2
    kalshi.refresh_event_list(client_for(fake), universe, 5_000)
    assert universe["order"] == ["KXA-1", "KXB-1", "KXNEW-1", "KXC-1", "KXD-1"]
    assert universe["next"] == 2 and universe["events_truncated"] is False


def test_amended_counts_as_settled_and_a_failed_batch_loses_only_itself(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    tickers = [f"T{n:03d}" for n in range(101)]
    state = {"version": 1, "markets": {t: {} for t in tickers}}
    fake = FakeKalshi()
    fake.markets = {
        "T100": market("T100", status="amended", result="yes", settlement_ts="2027-01-03T02:00:00Z")
    }
    fake.fail["/markets"] = [http_error(404)]  # the first batch of 100
    manifest: dict = {"errors": []}
    written, checked = script.record_settlements(client_for(fake), root, state, NOW, manifest)
    assert (written, checked) == (1, 1) and len(manifest["errors"]) == 1
    assert state["markets"]["T100"]["settled"] is True
    assert "settled" not in state["markets"]["T000"]


def test_markets_missing_from_lookups_are_dropped_after_repeated_misses(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    state = {"version": 1, "markets": {"GONE": {}}}
    manifest: dict = {"errors": []}
    for _ in range(script.SETTLEMENT_MISS_LIMIT):
        script.record_settlements(client_for(FakeKalshi()), root, state, NOW, manifest)
    assert state["markets"]["GONE"]["settled"] and state["markets"]["GONE"]["dropped"]
    assert manifest["settlement_dropped"] == 1  # the fifth lookup dropped it
    script.record_settlements(client_for(FakeKalshi()), root, state, NOW, manifest)
    assert manifest["settlement_dropped"] == 0


def test_settled_market_gets_a_final_trade_fetch(script, tmp_path):
    root = tmp_path / "data" / "kalshi"
    fake = one_market_fake([trade("a", "KXCPI-T1", "2027-01-02T00:10:00Z")])
    script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    fake.trades["KXCPI-T1"].append(trade("z", "KXCPI-T1", "2027-01-02T00:28:00Z"))
    fake.event_pages = [[]]  # closed and settled: gone from the open list
    fake.markets = {
        "KXCPI-T1": market(
            "KXCPI-T1", status="finalized", result="yes", settlement_ts="2027-01-02T00:29:00Z"
        )
    }
    script.save_universe(root, kalshi.new_universe())
    later = script.run_cycle(client_for(fake), root, max_markets=5, now=NOW)
    assert later["settlements"] == 1
    assert all_trade_ids(root) == ["a", "z"]

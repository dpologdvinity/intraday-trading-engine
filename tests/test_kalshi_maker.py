"""Family N (Kalshi maker replay): fees, fill models, policy, budget and the history cache.

All inputs are synthetic; no request leaves the process.
"""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import urllib.error
from datetime import UTC, date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from hft.ml import kalshi_history as kh
from hft.ml import kalshi_maker as km

NY = ZoneInfo("America/New_York")


def ts(y, mo, d, h=0, mi=0, tz=NY) -> float:
    return datetime(y, mo, d, h, mi, tzinfo=tz).timestamp()


def market(
    prints, *, open_ts=None, close_ts=None, value=1.0, mult=0.0, ticker="AAA-1", event="AAA"
):
    """A Market from `[(ts, yes price dollars, size)]`."""
    arr = np.array([(t, round(p * km.CC), s) for t, p, s in prints], float)
    return km.Market(
        ticker,
        event,
        "AAA",
        "econ",
        arr[0, 0] - 7200 if open_ts is None else open_ts,
        arr[-1, 0] + 60 if close_ts is None else close_ts,
        arr[-1, 0] + 3600,
        value,
        mult,
        arr[:, 0].copy(),
        arr[:, 1].astype(np.int64),
        arr[:, 2].copy(),
    )


# -- fees ------------------------------------------------------------------------------------


def test_fee_rounds_up_to_a_centicent():
    assert km.fee(10, 0.5, km.MAKER_RATE, 1.0) == pytest.approx(0.0438)  # 0.04375 up
    assert km.fee(100, 0.5, km.TAKER_RATE) == pytest.approx(1.75)
    assert km.fee(1, 0.01, km.TAKER_RATE) == pytest.approx(0.0007)  # 0.000693 up
    assert km.fee(10, 0.7, km.MAKER_RATE, 0.0) == 0.0  # series not listed
    assert km.fee(0, 0.7, km.TAKER_RATE) == 0.0


def test_maker_multiplier_matches_old_tickers_through_kx_prefix():
    fees = {"series": {"KXFED": {"maker_multiplier": 1.0}, "KXINX": {"maker_multiplier": 0.0}}}
    assert km.maker_multiplier(fees, "KXFED", "FED-22JUN-T1.50") == 1.0
    assert km.maker_multiplier(fees, "", "FED-22JUN-T1.50") == 1.0  # prefix FED -> KXFED
    assert km.maker_multiplier(fees, "KXINX", "INXD-22JUN02-B4175") == 0.0
    assert km.maker_multiplier(fees, "KXHIGHNY", "HIGHNY-22JUN01-B80") == 0.0


# -- fill models -----------------------------------------------------------------------------


def _q(prices):
    return np.array([round(p * km.CC) for p in prices], np.int64)


def test_fill_models_on_prints_at_and_below_the_bid():
    q = _q([0.70, 0.69, 0.69, 0.68])
    size = np.array([50.0, 4.0, 2.0, 1.0])
    t = np.arange(4.0)
    bid = round(0.69 * km.CC)
    assert km.simulate_fills(q, size, t, bid, "optimistic") == [(1.0, 10.0)]
    # base: at-bid prints fill half their size, the strictly lower print fills the rest
    assert km.simulate_fills(q, size, t, bid, "base") == [(1.0, 2.0), (2.0, 1.0), (3.0, 7.0)]
    # pessimistic: at-bid prints never fill; a lower print fills 25% of its size
    assert km.simulate_fills(q, size, t, bid, "pessimistic") == [(3.0, 0.25)]


def test_fills_never_exceed_the_lot():
    q = _q([0.50] * 30)
    size = np.full(30, 100.0)
    fills = km.simulate_fills(q, size, np.arange(30.0), round(0.55 * km.CC), "pessimistic")
    assert fills == [(0.0, km.LOT)]  # 25% of 100 exceeds the lot: capped at 10


def test_no_fill_above_the_bid():
    q = _q([0.71, 0.72])
    for model in km.MODELS:
        assert km.simulate_fills(q, np.ones(2), np.arange(2.0), round(0.70 * km.CC), model) == []


# -- policy ----------------------------------------------------------------------------------


def test_decision_points_first_hour_then_afternoon_prints():
    open_ts = ts(2022, 6, 1, 9, 0)
    prints = [
        (ts(2022, 6, 1, 9, 30), 0.6, 1),  # inside the first hour: not a decision
        (ts(2022, 6, 1, 10, 5), 0.6, 1),  # first print after the first hour
        (ts(2022, 6, 1, 14, 30), 0.6, 1),  # same day: no second decision
        (ts(2022, 6, 2, 13, 0), 0.6, 1),  # before 14:00
        (ts(2022, 6, 2, 14, 1), 0.6, 1),  # decision
        (ts(2022, 6, 2, 15, 0), 0.6, 1),
        (ts(2022, 6, 3, 11, 0), 0.6, 1),  # no afternoon print on June 3: no decision
        (ts(2022, 6, 4, 16, 0), 0.6, 1),  # decision
    ]
    m = market(prints, open_ts=open_ts)
    assert km.decision_indices(m).tolist() == [1, 4, 7]


def test_candidate_bids_pick_the_in_band_side_one_cent_below():
    open_ts = ts(2022, 6, 1, 9, 0)
    prints = [
        (ts(2022, 6, 1, 10, 30), 0.30, 5),  # yes 0.30 -> no at 0.70 is in band: bid no 0.69
        (ts(2022, 6, 1, 12, 0), 0.32, 5),  # no price 0.68 < 0.69: fills the no bid
        (ts(2022, 6, 2, 14, 30), 0.97, 5),  # yes 0.97 / no 0.03: neither in band, no bid
        (ts(2022, 6, 3, 14, 30), 0.50, 5),  # both 0.50: yes first, bid 0.49
    ]
    m = market(prints, open_ts=open_ts, value=0.0)
    bids = km.candidate_bids([m], 0.50, 0.95)
    assert [(b.side, b.bid_cc) for b in bids] == [(-1, 6900), (1, 4900)]
    first = bids[0]
    # the first bid rests up to and including the next decision print (index 2)
    assert first.end_ts == m.ts[2]
    assert first.fills["base"] == [(m.ts[1], 10.0)]
    # one resting bid per market: lifetimes do not overlap
    assert bids[1].start_ts >= first.end_ts
    narrow = km.candidate_bids([m], 0.70, 0.90)
    assert [(b.side, b.bid_cc) for b in narrow] == [(-1, 6900)]
    lots = km.lots_of([m], bids, [0], "base")
    # no bid on a market that settled no: payoff 1 per contract, cost 0.69
    assert lots.payoff.sum() == pytest.approx(10.0)
    assert lots.cost.sum() == pytest.approx(6.9)
    assert lots.net().sum() == pytest.approx(3.1)


def _bid(i, day, start, end, price, listing):
    return km.Bid(
        i, (listing, f"T{i}"), day, start, end, 1, round(price * km.CC), {m: [] for m in km.MODELS}
    )


def test_budget_day_cap_keeps_the_earliest_listed_markets():
    # 60 bids at 0.90 x 10 = $9 each on one day: $500 admits 55, the earliest listed
    bids = [_bid(i, 1, 100.0 + (59 - i), 10_000.0, 0.90, listing=i) for i in range(60)]
    picks = km.admit(bids, "base")
    assert len(picks) == 55
    assert sorted(bids[i].listing[0] for i in picks) == list(range(55))


def test_budget_total_cap_counts_unfilled_resting_notional():
    bids = [_bid(i, i, float(i), 1e9, 0.90, listing=i) for i in range(600)]
    picks = km.admit(bids, "base")
    assert len(picks) == 555  # 555 x $9 = $4,995 resting; the next would exceed $5,000
    # a fully filled bid no longer rests, so capacity returns
    for b in bids:
        b.fills["base"] = [(b.start_ts, km.LOT)]
    assert len(km.admit(bids, "base")) == 600


# -- statistics ------------------------------------------------------------------------------


def _lots(events, net, contracts=None):
    n = len(events)
    contracts = np.ones(n) if contracts is None else np.asarray(contracts, float)
    cost = np.full(n, 0.5) * contracts
    return km.Lots(
        np.array(events, dtype=object),
        np.arange(n, dtype=float),
        contracts,
        cost,
        cost + np.asarray(net, float),
        np.zeros(n),
        np.zeros(n),
    )


def test_cluster_interval_of_a_constant_is_the_constant():
    lots = _lots([f"e{i // 2}" for i in range(40)], np.full(40, 0.02))
    low, high, block = km.cluster_block_interval(lots, lots.net(), np.random.default_rng(0))
    assert low == pytest.approx(0.02) and high == pytest.approx(0.02)
    assert block == 3  # ceil(20 ** (1/3))


def test_lot_stats_and_blocks():
    lots = _lots(["a", "a", "b"], [0.1, -0.1, 0.3])
    s = km.lot_stats(lots, np.random.default_rng(0))
    assert s["mean_c"] == pytest.approx(10.0)
    assert s["events"] == 2
    assert s["kish_events"] == pytest.approx(9 / 5)


def test_pass_rule_needs_all_three_conditions():
    base = {"ci_low_c": 0.1, "mean_c": 1.0}
    pess = {"mean_c": 0.2}
    blocks = {"2021-22": 1.0, "2023": -1.0, "2024H1": 0.5}
    assert km.passes({"base": base, "pessimistic": pess}, blocks)
    assert not km.passes({"base": {**base, "ci_low_c": -0.1}, "pessimistic": pess}, blocks)
    assert not km.passes({"base": base, "pessimistic": {"mean_c": -0.1}}, blocks)
    assert not km.passes({"base": base, "pessimistic": pess}, {**blocks, "2024H1": -0.1})


# -- history cache ---------------------------------------------------------------------------


class FakeResponse(io.BytesIO):
    def __init__(self, payload, headers=None):
        super().__init__(json.dumps(payload).encode())
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_client(routes):
    """Client whose opener answers from `routes(url) -> payload | HTTPError`."""
    calls = []

    def opener(request, timeout):
        calls.append(request.full_url)
        answer = routes(request.full_url)
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(answer)

    client = kh.Client(opener=opener, sleep=lambda s: None, clock=lambda: 0.0)
    return client, calls


def test_window_guard_refuses_trades_outside_the_development_window(tmp_path):
    with pytest.raises(kh.WindowError):
        kh.check_window(*kh.day_bounds(date(2024, 7, 1)))
    with pytest.raises(kh.WindowError):
        kh.check_window(*kh.day_bounds(date(2021, 6, 30)))
    with pytest.raises(kh.WindowError):
        kh.days(date(2024, 6, 1), date(2024, 7, 2))
    client, calls = fake_client(lambda url: {"trades": [], "cursor": ""})
    with pytest.raises(kh.WindowError):
        kh.download_day(client, tmp_path, date(2025, 1, 1))
    assert calls == []


def test_cursor_paging_and_resume(tmp_path):
    day = date(2022, 6, 1)
    pages = {
        "": {
            "trades": [{"trade_id": "1", "ticker": "A"}, {"trade_id": "2", "ticker": "A"}],
            "cursor": "c1",
        },
        "c1": {"trades": [{"trade_id": "3", "ticker": "B"}], "cursor": ""},
    }

    def routes(url):
        cursor = url.split("cursor=")[1].split("&")[0] if "cursor=" in url else ""
        assert "min_ts=" in url and "max_ts=" in url
        return pages[cursor]

    client, calls = fake_client(routes)
    assert kh.download_day(client, tmp_path, day) == 3
    assert len(calls) == 2
    assert [t["trade_id"] for t in kh.read_day(tmp_path, day)] == ["1", "2", "3"]
    assert kh.download_day(client, tmp_path, day) == -1  # complete day is not fetched again
    assert len(calls) == 2


def test_resume_from_saved_cursor(tmp_path):
    day = date(2022, 6, 2)
    state = tmp_path / "trades" / "_state"
    state.mkdir(parents=True)
    (state / f"{day}.json").write_text(json.dumps({"cursor": "c1", "rows": 1, "pages": 1}))
    (state / f"{day}.part.jsonl").write_text(json.dumps({"trade_id": "1", "ticker": "A"}) + "\n")
    client, calls = fake_client(
        lambda url: {"trades": [{"trade_id": "2", "ticker": "A"}], "cursor": ""}
    )
    assert kh.download_day(client, tmp_path, day) == 2
    assert "cursor=c1" in calls[0]
    assert not (state / f"{day}.json").exists()


def test_client_retries_429_then_succeeds():
    answers = [
        urllib.error.HTTPError("u", 429, "slow", {"x-ratelimit-reset": "0.5"}, None),
        {"ok": 1},
    ]
    client, calls = fake_client(lambda url: answers.pop(0))
    assert client.get("/x") == {"ok": 1}
    assert client.retries == 1 and len(calls) == 2


def test_client_retries_truncated_bodies():
    import http.client

    answers = [http.client.IncompleteRead(b"partial"), {"ok": 2}]
    client, calls = fake_client(lambda url: answers.pop(0))
    assert client.get("/x") == {"ok": 2}
    assert client.retries == 1 and len(calls) == 2


def test_market_outcomes_after_the_window_are_dropped(tmp_path):
    inside = {"ticker": "A-1", "close_time": "2024-06-30T20:00:00Z", "result": "yes"}
    after = {
        "ticker": "A-2",
        "close_time": "2024-07-01T20:00:00Z",
        "result": "yes",
        "settlement_value_dollars": "1.0000",
    }
    end = float(kh.window_end_ts())
    assert kh.scrub_outcome(inside, end)["result"] == "yes"
    scrubbed = kh.scrub_outcome(after, end)
    assert scrubbed["result"] is None and scrubbed["settlement_value_dollars"] is None
    assert scrubbed["after_window"] is True


def test_comma_tickers_are_fetched_alone(tmp_path):
    def routes(url):
        if "/historical/markets/" in url:
            assert "CASED-22JUN01-T160%2C000" in url
            return {
                "market": {"ticker": "CASED-22JUN01-T160,000", "close_time": "2022-06-02T00:00:00Z"}
            }
        assert "tickers=A-1" in url
        return {"markets": [{"ticker": "A-1", "close_time": "2022-06-02T00:00:00Z"}], "cursor": ""}

    client, _ = fake_client(routes)
    kh.download_markets(client, tmp_path, ["A-1", "CASED-22JUN01-T160,000"])
    rows = kh.read_jsonl(tmp_path / "markets.jsonl")
    assert sorted(r["ticker"] for r in rows) == ["A-1", "CASED-22JUN01-T160,000"]
    assert not any(r.get("missing") for r in rows)


def test_universe_filters_window_and_categories(tmp_path):
    root = tmp_path
    (root / "series.json").write_text(
        json.dumps(
            [
                {"ticker": "KXFED", "category": "Economics"},
                {"ticker": "KXNFL", "category": "Sports"},
            ]
        )
    )
    events = [
        {"event_ticker": "FED-22", "series_ticker": "KXFED"},
        {"event_ticker": "NFL-22", "series_ticker": "KXNFL"},
    ]
    (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    rows = [
        {
            "ticker": "FED-22-T1",
            "event_ticker": "FED-22",
            "market_type": "binary",
            "open_time": "2022-01-01T00:00:00Z",
            "close_time": "2022-03-01T00:00:00Z",
            "settlement_ts": "2022-03-01T01:00:00Z",
            "result": "yes",
            "settlement_value_dollars": "1.0000",
            "after_window": False,
        },
        {
            "ticker": "FED-22-T2",
            "event_ticker": "FED-22",
            "market_type": "binary",
            "open_time": "2021-06-01T00:00:00Z",
            "close_time": "2022-03-01T00:00:00Z",
            "result": "no",
            "settlement_value_dollars": "0.0000",
            "after_window": False,
        },
        {
            "ticker": "NFL-22-X",
            "event_ticker": "NFL-22",
            "market_type": "binary",
            "open_time": "2024-06-01T00:00:00Z",
            "close_time": "2024-08-01T00:00:00Z",
            "result": None,
            "after_window": True,
        },
    ]
    (root / "markets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    fees = {"series": {"KXFED": {"maker_multiplier": 1.0}}}
    u = km.load_universe(root, fees)
    assert u["FED-22-T1"]["reason"] == "" and u["FED-22-T1"]["group"] == "econ"
    assert u["FED-22-T1"]["maker_mult"] == 1.0
    assert u["FED-22-T2"]["reason"] == "opens before the window"
    assert u["NFL-22-X"]["reason"] == "closes after the window"
    counts = km.universe_counts(u)
    assert counts["categories"]["Economics"]["2022"] == {"markets": 1, "events": 1}
    # prints are read from the day files only for eligible markets of the asked groups
    day = date(2022, 2, 1)
    path = kh.day_path(root, day)
    path.parent.mkdir(parents=True)
    trades = [
        {
            "ticker": "FED-22-T1",
            "created_time": "2022-02-01T15:00:00Z",
            "yes_price_dollars": "0.6000",
            "count_fp": "3.00",
        },
        {
            "ticker": "FED-22-T2",
            "created_time": "2022-02-01T15:00:00Z",
            "yes_price_dollars": "0.6000",
            "count_fp": "3.00",
        },
    ]
    with gzip.open(path, "wt") as handle:
        handle.writelines(json.dumps(t) + "\n" for t in trades)
    markets = km.load_markets(root, u, {"econ"})
    assert [m.ticker for m in markets] == ["FED-22-T1"]
    assert markets[0].yes_cc.tolist() == [6000]
    assert datetime.fromtimestamp(markets[0].ts[0], UTC).hour == 15


def test_monthly_returns_and_dsr_pair():
    lots = _lots(["a", "b"], [0.05, -0.02])
    lots.settle_ts[:] = [ts(2021, 7, 15, tz=UTC), ts(2021, 9, 15, tz=UTC)]
    series = km.monthly_returns(lots, lots.net())
    assert series.shape == (km.N_MONTHS,) and km.N_MONTHS == 36
    assert series[0] == pytest.approx(0.1) and np.isnan(series[1])
    assert series[2] == pytest.approx(-0.04)
    full, normal = km.dsr_pair(series, 400)
    assert 0.0 <= full <= 1.0 and 0.0 <= normal <= 1.0


def test_days_stay_inside_the_window():
    assert kh.days()[0] == kh.DEV_START and kh.days()[-1] == kh.DEV_END
    assert len(kh.days()) == (kh.DEV_END - kh.DEV_START).days + 1


# -- script end to end (synthetic cache) ------------------------------------------------------


def _synthetic_cache(root: Path) -> Path:
    """Three primary categories and sports, a few markets each, prints on June 2022 days."""
    series = [
        {"ticker": "KXECO", "category": "Economics"},
        {"ticker": "KXFIN", "category": "Financials"},
        {"ticker": "KXWX", "category": "Climate and Weather"},
        {"ticker": "KXSPT", "category": "Sports"},
    ]
    kh.write_json(root / "series.json", series)
    rng = np.random.default_rng(1)
    events, markets, by_day = [], [], {}
    for s in series:
        prefix = s["ticker"][2:]
        for e in range(6):
            ev = f"{prefix}-22JUN{e + 1:02d}"
            events.append({"event_ticker": ev, "series_ticker": s["ticker"]})
            for k in range(2):
                ticker = f"{ev}-M{k}"
                open_ts = ts(2022, 6, 1 + e, 9, 0)
                markets.append(
                    {
                        "ticker": ticker,
                        "event_ticker": ev,
                        "market_type": "binary",
                        "open_time": datetime.fromtimestamp(open_ts, UTC).isoformat(),
                        "close_time": datetime.fromtimestamp(open_ts + 4 * 86400, UTC).isoformat(),
                        "settlement_ts": datetime.fromtimestamp(
                            open_ts + 5 * 86400, UTC
                        ).isoformat(),
                        "result": "yes" if k == 0 else "no",
                        "settlement_value_dollars": "1.0000" if k == 0 else "0.0000",
                        "after_window": False,
                    }
                )
                for d in range(4):
                    for h in (10, 12, 15, 16):
                        t = open_ts + d * 86400 + (h - 9) * 3600
                        p = float(np.clip(0.75 + rng.normal(0, 0.05), 0.05, 0.95))
                        day = datetime.fromtimestamp(t, UTC).date()
                        by_day.setdefault(day, []).append(
                            {
                                "ticker": ticker,
                                "created_time": datetime.fromtimestamp(t, UTC).isoformat(),
                                "yes_price_dollars": f"{round(p, 2):.4f}",
                                "count_fp": "20.00",
                            }
                        )
    (root / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (root / "markets.jsonl").write_text("".join(json.dumps(m) + "\n" for m in markets))
    for day, rows in by_day.items():
        path = kh.day_path(root, day)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in rows)
    fees = root / "fees.json"
    fees.write_text(json.dumps({"series": {"KXECO": {"maker_multiplier": 1.0}}}))
    return fees


def test_script_run_summarize_and_idempotent_record(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "kalshi_maker_script", Path(__file__).resolve().parents[1] / "scripts" / "kalshi_maker.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    history, out = tmp_path / "history", tmp_path / "out"
    fees = _synthetic_cache(history)
    assert (
        script.main(["universe", "--history", str(history), "--out", str(out), "--fees", str(fees)])
        == 0
    )
    assert (
        script.main(["run", "--history", str(history), "--out", str(out), "--fees", str(fees)]) == 0
    )
    summary = json.loads((out / "summary.json").read_text())
    assert len(summary["variants"]) == 5 and len(summary["controls"]) == 1
    for s in summary["variants"].values():
        assert set(s["models"]) == set(km.MODELS)
        assert s["models"]["base"]["stats"]["lots"] > 0
    ledger = tmp_path / "ledger.md"
    for _ in range(2):
        assert (
            script.main(
                ["summarize", "--out", str(out), "--expected", "5", "--record", str(ledger)]
            )
            == 0
        )
    rows = [line for line in ledger.read_text().splitlines() if line.startswith("| 20")]
    assert len(rows) == 5  # controls never recorded; a second --record adds nothing
    assert all("| kalshi " in r and "c/contract" in r for r in rows)


def test_single_name_series_by_tags():
    meta = [
        {"ticker": "KXTESLA", "tags": ["Tesla", "Company metrics"]},
        {"ticker": "KXINX", "tags": ["S&P 500", "Indices"]},
        {"ticker": "KXWEALTH", "tags": ["CEOs"]},
        {"ticker": "KXNONE", "tags": None},
    ]
    assert km.single_name_series(meta) == frozenset({"KXTESLA", "KXWEALTH"})


def test_price_matched_random_bids_use_a_side_near_the_original_price():
    t0 = ts(2022, 6, 1, 9, 0)
    prints = [(t0 + 4000 + 60 * i, 0.30, 5) for i in range(5)]  # no side trades at 0.70
    near = market(prints, open_ts=t0, ticker="NEAR-1", event="NEAR")
    far = market([(t0 + 4000 + 60 * i, 0.95, 5) for i in range(5)], open_ts=t0, ticker="FAR-1")
    bid = km.Bid(0, (t0, "X"), 1, t0 + 4100, t0 + 4400, 1, 6900, {})
    rng = np.random.default_rng(0)
    pseudo, _ = km.random_fills([near, far], [bid] * 20, range(20), "base", rng, matched=True)
    assert pseudo and all(p.market == 0 and p.side == -1 and p.bid_cc == 6900 for p in pseudo)
    literal, _ = km.random_fills([near, far], [bid] * 20, range(20), "base", rng)
    assert {p.market for p in literal} == {0, 1} and all(p.bid_cc == 6900 for p in literal)


def test_a_sweep_at_the_decision_instant_cannot_fill_the_new_bid():
    t0 = ts(2022, 6, 1, 9, 0)
    t1 = t0 + 4000
    # one no-buying taker sweeps at t1 (yes 0.30 and 0.25, no 0.70 and 0.75); ties carry no
    # sequence, so the load order below is arbitrary. The old code took the first print as
    # the decision (bid no 0.74) and let the 0.30 print (no 0.70) of the same sweep fill it.
    prints = [(t1, 0.25, 5), (t1, 0.30, 5), (t1 + 60, 0.40, 5), (t1 + 120, 0.24, 3)]
    m = market(prints, open_ts=t0, value=0.0)
    m.taker_yes = np.array([False, False, False, True])
    assert km.decision_price(m, 0) == 2500  # the sweep ends at its lowest yes price
    bids = km.candidate_bids([m], 0.50, 0.95)
    assert [(b.side, b.bid_cc) for b in bids] == [(-1, 7400)]  # no at 0.75, bid 0.74
    # the same-instant print at no 0.75 is not a fill; yes 0.40 (no 0.60) strictly below is
    assert bids[0].fills["base"] == [(t1 + 60, 10.0)]


def test_the_old_bid_sees_the_whole_sweep_at_the_next_decision():
    open_ts = ts(2022, 6, 1, 9, 0)
    day2 = ts(2022, 6, 2, 14, 30)
    prints = [
        (ts(2022, 6, 1, 10, 30), 0.60, 5),  # decision: yes 0.60, bid 0.59
        (day2, 0.60, 5),  # next decision instant, first print in load order
        (day2, 0.58, 4),  # same instant, below the old bid: fills it
    ]
    m = market(prints, open_ts=open_ts)
    bids = km.candidate_bids([m], 0.50, 0.95)
    assert bids[0].end_ts == day2
    assert bids[0].fills["base"] == [(day2, 10.0)]


def test_new_york_days_across_daylight_saving_changes():
    # 2022-03-13 02:00 EST -> 03:00 EDT; 2022-11-06 02:00 EDT -> 01:00 EST
    stamps = np.array(
        [
            ts(2022, 3, 12, 14, 30),
            ts(2022, 3, 13, 14, 30),
            ts(2022, 11, 5, 14, 30),
            ts(2022, 11, 6, 14, 30),
        ]
    )
    day, seconds = km.et_day_and_seconds(stamps)
    assert np.diff(day).tolist() == [1, 237, 1]
    assert np.allclose(seconds, 14.5 * 3600)


def test_cluster_interval_with_unequal_events_brackets_the_ratio():
    rng = np.random.default_rng(3)
    events = [f"e{i}" for i in range(60) for _ in range(1 + i % 4)]
    net = rng.normal(0.01, 0.2, len(events))
    contracts = rng.uniform(1, 10, len(events))
    lots = _lots(events, net, contracts)
    low, high, block = km.cluster_block_interval(lots, lots.net(), np.random.default_rng(0))
    ratio = lots.net().sum() / lots.contracts.sum()
    assert low < ratio < high and block == 4  # ceil(60 ** (1/3))

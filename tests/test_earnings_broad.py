"""Earnings-drift event pipeline: day 0/day 1 timing, rules A and B, controls, folds."""

import json
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pytest

from hft.ideas.signals import Bars
from hft.ml.earnings import SCHEMA
from hft.ml.earnings_broad import (
    Sessions,
    announcement_returns,
    control_picks,
    day0_index,
    evaluate_variant,
    resolve_sessions,
    rule_a_picks,
    rule_b_picks,
    tercile_report,
)
from hft.ml.earnings_sue import SueEvent

NY = ZoneInfo("America/New_York")
NS = 10**9
SYMBOLS = ("A", "B", "C", "D", "E", "F")


def _sessions(days: int = 300) -> Sessions:
    day = date(2016, 1, 4)
    dates, opens, closes = [], [], []
    while len(dates) < days:
        if day.weekday() < 5:
            dates.append(day.isoformat())
            for stamp, hour, minute in ((opens, 9, 30), (closes, 16, 0)):
                moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY)
                stamp.append(int(moment.timestamp()) * NS)
        day += timedelta(days=1)
    return Sessions(np.array(dates), np.array(opens, np.int64), np.array(closes, np.int64))


def _bars(sessions: Sessions, seed: int = 0) -> Bars:
    rng = np.random.default_rng(seed)
    shape = (len(sessions.dates), len(SYMBOLS))
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, shape), axis=0))
    opens = closes * (1 + rng.normal(0, 0.002, shape))
    return Bars(sessions.dates, opens, opens, opens, closes, np.ones(shape), SYMBOLS, None)


def _ns(text: str, zone=NY) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=zone).timestamp()) * NS


def _filings(rows: list[tuple]) -> pa.Table:
    """Rows of (symbol, accession, form, acceptance_ns)."""
    return pa.Table.from_pylist(
        [
            {
                "symbol": s,
                "cik": 1,
                "accession": acc,
                "form": form,
                "items": "2.02" if form == "8-K" else "",
                "acceptance_ns": ns,
                "filing_date": "2016-01-01",
            }
            for s, acc, form, ns in rows
        ],
        schema=SCHEMA,
    )


def test_day0_after_close_and_weekend():
    s = _sessions()
    i = list(s.dates).index("2016-01-12")  # Tuesday
    assert day0_index(_ns("2016-01-12T10:00:00"), s) == i
    assert day0_index(_ns("2016-01-12T09:30:00"), s) == i  # at the open: still day 0
    assert day0_index(_ns("2016-01-12T16:30:00"), s) == i + 1
    assert day0_index(_ns("2016-01-12T16:00:00"), s) == i + 1  # at the close: strictly after
    friday = list(s.dates).index("2016-07-15")  # 20:30Z is 16:30 EDT
    assert s.dates[day0_index(_ns("2016-07-15T20:30:00", UTC), s)] == "2016-07-18"  # Monday
    assert day0_index(_ns("2016-07-15T20:30:00", UTC), s) == friday + 1
    assert day0_index(int(s.close_ns[-1]) + 1, s) is None


def test_announcement_return_is_demeaned():
    s = _sessions()
    bars = _bars(s)
    i = list(s.dates).index("2016-03-02")
    f = _filings([("A", "1", "8-K", _ns("2016-03-02T10:00:00"))])
    ann = announcement_returns(f, bars, s)
    raw = bars.closes[i] / bars.closes[i - 1] - 1
    assert ann[i, 0] == pytest.approx(raw[0] - raw.mean())
    assert np.isnan(ann).sum() == ann.size - 1


def test_rule_a_entry_is_day1_open():
    s = _sessions()
    bars = _bars(s)
    i = list(s.dates).index("2016-03-02")
    ann = np.full(bars.opens.shape, np.nan)
    ann[i, 0], ann[i, 1], ann[i, 2] = 0.03, 0.01, -0.02
    p0 = rule_a_picks(ann, 0.0)
    assert p0[i + 1].tolist() == [True, True, False, False, False, False]
    assert p0.sum() == 2
    p2 = rule_a_picks(ann, 0.02)
    assert p2[i + 1, 0] and p2.sum() == 1
    last = np.full(bars.opens.shape, np.nan)
    last[-1, 0] = 0.5
    assert rule_a_picks(last, 0.0).sum() == 0  # day1 beyond the data is dropped


def test_same_entry_duplicates_collapse():
    s = _sessions()
    bars = _bars(s)
    # 10:00 and 15:00 the same day, and a 16:30 filing the day before: all day1 = same row
    f = _filings(
        [
            ("A", "1", "8-K", _ns("2016-03-02T10:00:00")),
            ("A", "2", "8-K", _ns("2016-03-02T15:00:00")),
            ("A", "3", "8-K", _ns("2016-03-01T16:30:00")),
        ]
    )
    picks = control_picks(f, bars, s)
    assert picks.sum() == 1
    ann = announcement_returns(f, bars, s)
    assert np.isfinite(ann).sum() == 1  # all three share day 0 = 03-02


def test_missing_symbol_skipped():
    s = _sessions()
    bars = _bars(s)
    f = _filings(
        [
            ("ZZZ", "1", "8-K", _ns("2016-03-02T10:00:00")),
            ("B", "2", "8-K", _ns("2016-03-03T10:00:00")),
        ]
    )
    counts: dict = {}
    picks = control_picks(f, bars, s, counts)
    assert picks.sum() == 1 and picks[:, 1].sum() == 1
    assert counts["skipped_symbols"] == 1
    counts = {}
    announcement_returns(f, bars, s, counts)
    assert counts["skipped_symbols"] == 1
    counts = {}
    ev = {"ZZZ": [SueEvent("2016-03-31", 1, "a", 1.0, 2.0)] * 2}
    rule_b_picks(ev, f, bars, s, 1.0, counters=counts)
    assert counts["skipped_symbols"] == 2  # per event


def test_rule_b_matches_first_8k_after_quarter_end():
    s = _sessions()
    bars = _bars(s)
    f = _filings(
        [
            ("A", "k1", "8-K", _ns("2016-02-01T10:00:00")),  # before quarter end: ignored
            ("A", "k2", "8-K", _ns("2016-04-20T16:30:00")),  # first after end: day0 = 04-21
            ("A", "k3", "8-K", _ns("2016-05-02T10:00:00")),  # later: ignored
            ("A", "q1", "10-Q", _ns("2016-05-05T17:00:00")),
        ]
    )
    filed = _ns("2016-05-05T00:00:00", UTC)
    ev = {"A": [SueEvent("2016-03-31", filed, "q1", 10.0, 2.5)]}
    i = list(s.dates).index("2016-04-21")
    picks = rule_b_picks(ev, f, bars, s, 1.0)
    assert picks.sum() == 1 and picks[i + 1, 0]
    assert rule_b_picks(ev, f, bars, s, 3.0).sum() == 0  # z below threshold
    # 10-Q entry: acceptance 2016-05-05 17:00 ET -> day0 = 05-06
    counts: dict = {}
    p10 = rule_b_picks(ev, f, bars, s, 1.0, entry="10q", counters=counts)
    j = list(s.dates).index("2016-05-06")
    assert p10.sum() == 1 and p10[j + 1, 0]
    assert counts.get("fallback_10q", 0) == 0
    ev2 = {"A": [SueEvent("2016-03-31", filed, "missing", 10.0, 2.5)]}
    counts = {}
    p = rule_b_picks(ev2, f, bars, s, 1.0, entry="10q", counters=counts)
    assert p.sum() == 1 and counts["fallback_10q"] == 1
    # no 8-K inside the window -> no trade in 8k mode
    ev3 = {"A": [SueEvent("2016-07-31", _ns("2016-08-05T00:00:00", UTC), "x", 1.0, 5.0)]}
    assert rule_b_picks(ev3, f, bars, s, 1.0).sum() == 0


def test_control_picks_every_event():
    s = _sessions()
    bars = _bars(s)
    f = _filings(
        [
            ("A", "1", "8-K", _ns("2016-03-02T10:00:00")),
            ("B", "2", "8-K", _ns("2016-03-02T17:00:00")),
            ("C", "3", "10-Q", _ns("2016-03-02T10:00:00")),  # not an 8-K event
        ]
    )
    picks = control_picks(f, bars, s)
    i = list(s.dates).index("2016-03-02")
    assert picks[i + 1, 0] and picks[i + 2, 1] and picks.sum() == 2


def test_evaluate_variant_folds_by_year_and_drops_late_exits():
    s = _sessions()
    bars = _bars(s)
    spreads = np.full(len(SYMBOLS), 2.0)
    picks = np.zeros(bars.opens.shape, bool)
    y16 = list(s.dates).index("2016-06-01")
    y17 = list(s.dates).index("2017-01-03")
    picks[y16, 0] = picks[y16, 1] = True
    picks[y17, 2] = True
    picks[len(s.dates) - 2, 3] = True  # exit beyond the data
    folds, daily, dates = evaluate_variant(bars, spreads, picks, hold=5)
    assert sorted(folds) == [2016, 2017]
    f16, f17 = folds[2016], folds[2017]
    assert f16.extra["trades"] == 2 and f16.trades.shape == (2,)
    assert f17.extra["trades"] == 1 and f17.extra["late_exits"] == 1
    assert f16.active.sum() == 1 and f17.active.sum() == 1
    assert len(daily) == len(dates) == len(f16.daily) + len(f17.daily)
    exp = bars.opens[y16 + 5, :2] / bars.opens[y16, :2] - 1
    assert f16.trades.mean() == pytest.approx(exp.mean(), abs=2e-3)
    assert f16.net_3x[y16] < f16.daily[y16]  # higher costs
    assert f16.holding.shape == f16.daily.shape


def test_tercile_report():
    values = np.arange(9, dtype=float)
    excess = np.array([-1, -1, -1, 0, 0, 0, 1, 1, 1]) * 1e-4
    r = tercile_report(values, excess)
    assert r["mean_excess_bp"] == pytest.approx([-1.0, 0.0, 1.0])
    assert r["counts"] == [3, 3, 3]
    assert len(r["edges"]) == 2


def test_evaluate_variant_refuses_bars_past_development():
    s = _sessions(1900)
    assert s.dates[-1] > "2022-12-31"
    bars = _bars(s)
    with pytest.raises(ValueError, match="development bars only"):
        evaluate_variant(bars, np.full(len(SYMBOLS), 2.0), np.zeros(bars.opens.shape, bool), hold=5)


def _write_calendar(root, sessions, close_shift=0):
    root.mkdir(parents=True, exist_ok=True)
    rows = [
        {"session_id": str(d), "open_ns": int(o), "close_ns": int(c) + close_shift}
        for d, o, c in zip(sessions.dates, sessions.open_ns, sessions.close_ns, strict=True)
    ]
    (root / "calendar.json").write_text(json.dumps(rows))


def test_resolve_sessions_accepts_identical_calendars_and_rejects_a_mismatch(tmp_path):
    sessions = _sessions(30)
    bars = _bars(sessions)
    _write_calendar(tmp_path / "ml", sessions)
    _write_calendar(tmp_path / "broad", sessions)
    resolved = resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)
    assert list(resolved.dates) == list(sessions.dates)
    _write_calendar(tmp_path / "broad", sessions, close_shift=1)
    with pytest.raises(ValueError, match="calendar mismatch"):
        resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)
    (tmp_path / "broad" / "calendar.json").unlink()  # no second calendar: nothing to compare
    resolve_sessions(tmp_path / "ml", tmp_path / "broad", bars)

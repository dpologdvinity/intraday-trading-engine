"""Tests for hft/ml/sprint_events.py and scripts/sprint_events.py (synthetic, no network/data)."""

import gzip
import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from test_earnings_broad import _bars, _ns, _sessions

from hft.ml.earnings import earnings_filings
from hft.ml.sprint_events import (
    Filing,
    eap_picks,
    filing_lag_days,
    has_item,
    is_early_filer,
    mentions_repurchase,
    parse_items,
    predicted_session,
    quarter_end_before,
    repurchase_candidates,
    repurchase_events,
    strip_markup,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_events.py"
spec = importlib.util.spec_from_file_location("sprint_events_script", SCRIPT)
script = importlib.util.module_from_spec(spec)
sys.modules["sprint_events_script"] = script
spec.loader.exec_module(script)


def _filing(accession="0001-16-000001", form="8-K", items="2.02", at="2016-01-12T10:00:00", **kw):
    return Filing(
        symbol=kw.pop("symbol", "A"),
        accession=accession,
        form=form,
        items=items,
        acceptance_ns=_ns(at),
        filing_date=at[:10],
        **kw,
    )


def test_predicted_session_is_nearest_to_364_days_later():
    s = _sessions(400)
    # 2016-01-12 + 364 days = 2017-01-10 (a Tuesday session)
    row = predicted_session(_ns("2016-01-12T10:00:00"), s)
    assert str(s.dates[row]) == "2017-01-10"
    # 2016-01-09 (Sat) + 364 = 2017-01-07 (Sat): Friday is 1 day away, Monday is 2
    row = predicted_session(_ns("2016-01-09T12:00:00"), s)
    assert str(s.dates[row]) == "2017-01-06"
    # 2016-01-10 (Sun) + 364 = 2017-01-08 (Sun): Monday is nearer
    row = predicted_session(_ns("2016-01-10T12:00:00"), s)
    assert str(s.dates[row]) == "2017-01-09"


def test_predicted_session_none_past_the_data():
    s = _sessions(100)
    assert predicted_session(_ns("2016-01-12T10:00:00"), s) is None


def test_eap_entry_is_window_sessions_before_and_duplicates_collapse():
    s = _sessions(400)
    bars = _bars(s)
    target = list(s.dates).index("2017-01-10")
    rows = [_filing("a1"), _filing("a2", at="2016-01-12T16:30:00"), _filing("b1", symbol="B")]
    counters: dict = {}
    picks = eap_picks(rows, bars, s, window=5, counters=counters)
    assert picks.sum() == 2  # same name, same predicted session: one pick
    assert picks[target - 5, 0] and picks[target - 5, 1]
    assert eap_picks(rows, bars, s, window=2)[target - 2, 0]
    far = eap_picks([_filing("z", symbol="Z")], bars, s, window=5, counters=counters)
    assert not far.any() and counters["skipped_symbols"] == 1


def test_eap_counts_events_without_a_predicted_session():
    s = _sessions(300)
    counters: dict = {}
    late = _filing("late", at="2017-03-01T10:00:00")  # + 364 days is past 300 sessions
    assert not eap_picks([late], _bars(s), s, window=5, counters=counters).any()
    assert counters["no_predicted_session"] == 1


def test_quarter_end_before():
    assert quarter_end_before(date(2016, 5, 3)) == date(2016, 3, 31)
    assert quarter_end_before(date(2016, 4, 1)) == date(2016, 3, 31)
    assert quarter_end_before(date(2016, 3, 31)) == date(2015, 12, 31)
    assert quarter_end_before(date(2016, 1, 5)) == date(2015, 12, 31)


def test_filing_lag_uses_report_date_else_calendar_quarter():
    stored = _filing(form="10-Q", items="", at="2016-10-20T10:00:00", report_date="2016-09-24")
    assert filing_lag_days(stored) == 26 and is_early_filer(stored)
    fiscal = _filing(form="10-Q", items="", at="2016-10-20T10:00:00", report_date="2016-08-31")
    assert filing_lag_days(fiscal) == 50 and not is_early_filer(fiscal)
    fallback = _filing(form="10-Q", items="", at="2016-04-25T10:00:00")  # quarter end Mar 31
    assert filing_lag_days(fallback) == 25 and is_early_filer(fallback)
    boundary = _filing(form="10-Q", items="", at="2016-05-01T10:00:00", report_date="2016-04-01")
    assert filing_lag_days(boundary) == 30 and is_early_filer(boundary)
    late = _filing(form="10-Q", items="", at="2016-05-10T10:00:00")
    assert not is_early_filer(late)
    assert not is_early_filer(_filing(form="10-K", items="", at="2016-02-10T10:00:00"))


def test_item_parsing():
    assert parse_items("2.02, 9.01") == {"2.02", "9.01"}
    assert parse_items("") == frozenset() and parse_items(None) == frozenset()
    assert has_item(_filing(items="5.02,8.01")) and has_item(_filing(items="7.01"))
    assert not has_item(_filing(items="2.02,9.01"))
    assert not has_item(_filing(items="8.011"))


def test_repurchase_keyword_match_ignores_markup():
    assert mentions_repurchase("The Board authorized a Share REPURCHASE program")
    assert mentions_repurchase("announced a buyback of $1 billion")
    assert not mentions_repurchase("dividend declared")
    assert not mentions_repurchase(strip_markup('<a href="repurchase.htm">link</a> hello'))


def test_repurchase_candidates_order_cap_and_events(tmp_path):
    rows = [
        _filing(
            f"0001-16-00000{i}", items="8.01", at=f"2016-02-0{i + 1}T10:00:00", symbol="AB"[i % 2]
        )
        for i in range(4)
    ]
    rows[1] = _filing("0001-16-000001", items="2.02", at="2016-02-02T10:00:00")  # no 8.01
    rows = [f.__class__(**{**f.__dict__, "primary_document": "d.htm"}) for f in rows]
    cands, total = repurchase_candidates(rows[::-1], until_ns=_ns("2016-03-01T00:00:00"), cap=2)
    assert [f.accession for f in cands] == ["0001-16-000000", "0001-16-000002"] and total == 3
    cands, _ = repurchase_candidates(rows, until_ns=_ns("2016-02-02T00:00:00"))
    assert [f.accession for f in cands] == ["0001-16-000000"]
    for accession, text in (("0001-16-000000", "<p>share repurchase</p>"), ("0001-16-000002", "x")):
        (tmp_path / f"{accession}.txt.gz").write_bytes(gzip.compress(text.encode()))
    hits = repurchase_events(rows, tmp_path, until_ns=_ns("2016-03-01T00:00:00"))
    assert [f.accession for f in hits] == ["0001-16-000000"]  # 000003 never fetched: no match


def test_detail_rows_keep_items_report_date_and_document():
    block = {
        "accessionNumber": ["a", "b", "c", "d"],
        "form": ["8-K", "10-Q", "10-K", "4"],
        "items": ["8.01,9.01", "", "", ""],
        "acceptanceDateTime": ["2016-02-01T21:00:00.000Z"] * 4,
        "filingDate": ["2016-02-01"] * 4,
        "reportDate": ["2016-02-01", "2015-12-31", "2015-12-31", ""],
        "primaryDocument": ["x.htm", "q.htm", "k.htm", "f.xml"],
    }
    rows = earnings_filings("A", 1, [block], detail=True)
    assert [r["accession"] for r in rows] == ["a", "b"]
    assert rows[0]["items"] == "8.01,9.01" and rows[1]["report_date"] == "2015-12-31"
    assert rows[1]["primary_document"] == "q.htm"
    assert [r["accession"] for r in earnings_filings("A", 1, [block])] == []  # 2.02 rule unchanged


def _args(tmp_path, **kw):
    ns = script.build_parser().parse_args(
        [
            "run",
            "--symbols-file",
            str(tmp_path / "s.txt"),
            "--earnings-root",
            str(tmp_path / "e"),
            "--out",
            str(tmp_path / "out"),
        ]
    )
    for key, value in kw.items():
        setattr(ns, key, value)
    return ns


def test_run_refuses_without_counts(tmp_path, capsys):
    assert script.run(_args(tmp_path)) == 2
    assert "run `counts` first" in capsys.readouterr().out


def test_run_refuses_counts_from_other_inputs(tmp_path, capsys):
    args = _args(tmp_path)
    args.out.mkdir()
    (args.out / "counts.json").write_text(
        json.dumps({"inputs": {"items_cache_sha256": "x"}, "repurchase_docs": {"complete": True}})
    )
    assert script.run(args) == 2
    assert "different" in capsys.readouterr().out


def test_variant_plan_has_five_trials():
    plan = script.variant_plan()
    assert len(plan) == 5 and len({n for n, _ in plan}) == 5
    assert {c["method"] for _, c in plan} == {"sprint_events"}
    assert [c.get("window") for _, c in plan[:2]] == [5, 2]
    assert np.all([c["hold"] for _, c in plan[2:]] == [21, 21, 21])


@pytest.mark.parametrize("window", [5, 2])
def test_eap_pick_rows_are_nonnegative(window):
    s = _sessions(400)
    picks = eap_picks([_filing()], _bars(s), s, window=window)
    assert picks.shape == (400, 6) and picks.any(axis=1).nonzero()[0].min() >= 0

"""Insider purchase rules A, B, C, controls and pick matrices (synthetic data only)."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa

from hft.ml.earnings_broad import Sessions, day0_index
from hft.ml.insider import EVENT_SCHEMA, TRADE_SCHEMA
from hft.ml.insider_rules import (
    Event,
    control_any4,
    control_sales,
    events_with_timing,
    picks_matrix,
    routine_counts,
    rule_a,
    rule_b,
    rule_c_cluster,
    rule_c_value,
)

NY = ZoneInfo("America/New_York")
NS = 10**9
CIKS = {100: "AAA", 200: "BBB"}


def _sessions(days: int = 60, start: date = date(2019, 1, 2)) -> Sessions:
    day, dates, opens, closes = start, [], [], []
    while len(dates) < days:
        if day.weekday() < 5:
            dates.append(day.isoformat())
            for stamp, hour, minute in ((opens, 9, 30), (closes, 16, 0)):
                moment = datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY)
                stamp.append(int(moment.timestamp()) * NS)
        day += timedelta(days=1)
    return Sessions(np.array(dates), np.array(opens, np.int64), np.array(closes, np.int64))


def _ns(text: str) -> int:
    return int(datetime.fromisoformat(text).replace(tzinfo=NY).timestamp()) * NS


def _row(acc, cik=100, filed="2019-01-10", owners=(1,), value=50_000.0, buy=True, sale=False):
    return {
        "accession": acc,
        "issuer_cik": cik,
        "filing_date": filed,
        "document_type": "4",
        "owners": list(owners),
        "all_owners": list(owners),
        "purchase_value": value,
        "has_purchase": buy,
        "has_sale": sale,
    }


def _table(rows) -> pa.Table:
    return pa.Table.from_pylist(rows, schema=EVENT_SCHEMA)


def _trades(rows) -> pa.Table:
    """Rows of (accession, issuer, owner, code, trans_date[, filing_date[, qualifying]]).

    The filing date defaults to the trade date (reported at once) and `qualifying` to
    "is a P line".
    """
    keys = ("accession", "issuer_cik", "owner_cik", "code", "trans_date", "filing_date")
    out = []
    for r in rows:
        row = dict(zip(keys, (*r[:5], r[5] if len(r) > 5 else r[4]), strict=True))
        row["qualifying"] = r[6] if len(r) > 6 else r[3] == "P"
        out.append(row)
    return pa.Table.from_pylist(out, schema=TRADE_SCHEMA)


def _event(acc, day1, owners=(1,), filed="2019-06-10", value=0.0, symbol="AAA", cik=100):
    return Event(acc, symbol, cik, 0, day1, tuple(owners), value, filed)


def test_entry_timing_matches_earnings_convention():
    s = _sessions()
    acceptance = {"x1": _ns("2019-01-10T12:00"), "x2": _ns("2019-01-10T17:00")}
    events = events_with_timing(_table([_row("x1"), _row("x2")]), acceptance, CIKS, s, counters={})
    by = {e.accession: e.day1 for e in events}
    assert by["x1"] == day0_index(acceptance["x1"], s) + 1
    assert s.dates[by["x1"]] == "2019-01-11"
    assert s.dates[by["x2"]] == "2019-01-14"
    assert events[0].owners == (1,) and events[0].symbol == "AAA"


def test_missing_acceptance_dropped_and_counted():
    s = _sessions()
    rows = [_row("a"), _row("b"), _row("c", cik=999), _row("d", buy=False), _row("e")]
    acceptance = {
        "a": _ns("2019-01-10T12:00"),
        "c": _ns("2019-01-10T12:00"),
        "e": _ns("2025-01-10T12:00"),
    }
    counters: dict = {}
    events = events_with_timing(_table(rows), acceptance, CIKS, s, counters=counters)
    assert [e.accession for e in events] == ["a"]
    assert counters["missing_acceptance"] == 1
    assert counters["unknown_issuer"] == 1
    assert counters["past_data"] == 1
    assert counters["qualifying"] == 3


def test_routine_uses_only_prior_years():
    years = ("2016", "2017", "2018")
    routine = [("h", 100, 1, "P", f"{y}-06-15") for y in years]
    off_month = [("h", 100, 2, "S", f"{y}-03-15") for y in years]
    own = [("e", 100, 1, "P", "2019-06-05"), ("e", 100, 2, "P", "2019-06-05")]
    trades = _trades(routine + off_month + own)
    event = _event("e", 5, owners=(1, 2), filed="2019-06-10")
    counts = routine_counts([event], trades)
    assert counts["routine"] == 1 and counts["opportunistic"] == 1
    assert rule_b([event], trades) == [event]
    # Only owner 1 (routine) on the filing: not in B.
    solo = _event("e", 5, owners=(1,), filed="2019-06-10")
    assert rule_b([solo], trades) == []
    # Trades on/after the filing date (current year) never count toward the history.
    late = _trades(
        [
            ("z", 100, 3, "P", "2019-06-12"),
            ("z", 100, 3, "S", "2018-06-01"),
            ("z", 100, 3, "S", "2017-06-01"),
        ]
    )
    assert routine_counts([_event("e", 5, owners=(3,))], late)["unclassifiable"] == 1


def test_unclassifiable_excluded_from_b():
    trades = _trades(
        [
            ("h", 100, 1, "P", "2016-02-01"),
            ("h", 100, 1, "S", "2018-02-01"),
            ("h", 200, 1, "S", "2017-02-01"),
        ]
    )  # 2017 trade is at another issuer
    event = _event("e", 5, owners=(1,), filed="2019-06-10")
    assert rule_b([event], trades) == []
    counts = routine_counts([event], trades)
    assert counts["unclassifiable"] == 1 and counts["classifiable"] == 0


def test_cluster_needs_two_filings():
    joint = _event("j", 10, owners=(1, 2))
    assert rule_c_cluster([joint]) == []
    same_owner = [_event("a", 10, owners=(1,)), _event("b", 12, owners=(1,))]
    assert rule_c_cluster(same_owner) == []
    pair = [_event("a", 10, owners=(1,)), _event("b", 15, owners=(2,))]
    assert [(e.accession, e.day1) for e in rule_c_cluster(pair)] == [("b", 15)]
    far = [_event("a", 10, owners=(1,)), _event("b", 16, owners=(2,))]
    assert rule_c_cluster(far) == []
    other_issuer = [_event("a", 10, owners=(1,)), _event("b", 11, (2,), symbol="BBB", cik=200)]
    assert rule_c_cluster(other_issuer) == []
    three = pair + [_event("c", 15, owners=(3,))]
    assert [e.day1 for e in rule_c_cluster(three)] == [15]


def test_value_filter_sums_per_filing():
    s = _sessions()
    rows = [_row("a", value=60_000.0), _row("b", value=60_000.0), _row("c", value=100_000.0)]
    acc = {k: _ns("2019-01-10T12:00") for k in "abc"}
    events = events_with_timing(_table(rows), acc, CIKS, s, counters={})
    assert [e.accession for e in rule_c_value(rule_a(events))] == ["c"]


def test_picks_collapse_same_day():
    events = [_event("a", 3), _event("b", 3), _event("c", 4, symbol="BBB", cik=200)]
    picks = picks_matrix(events, ("AAA", "BBB", "CCC"), 6)
    assert picks.dtype == bool and picks.shape == (6, 3)
    assert picks.sum() == 2 and picks[3, 0] and picks[4, 1]


def test_controls_use_all_rows_and_sales():
    s = _sessions()
    rows = [_row("a"), _row("b", buy=False, sale=True), _row("c", buy=False)]
    acc = {k: _ns("2019-01-10T12:00") for k in "abc"}
    assert [e.accession for e in control_any4(_table(rows), acc, CIKS, s, counters={})] == [
        "a",
        "b",
        "c",
    ]
    assert [e.accession for e in control_sales(_table(rows), acc, CIKS, s, counters={})] == ["b"]


def test_own_filing_trade_not_in_history():
    # Anchor = own P 2019-01-05 -> window 2016-2018. The own filing's S line (2018-06-01)
    # lies inside the window and before the filing date; only the accession filter keeps
    # it out. Fixed code: 2018 missing -> unclassifiable. Code without the filter:
    # 2016, 2017 and 2018 present -> classifiable.
    trades = _trades(
        [
            ("h1", 100, 1, "S", "2016-06-01"),
            ("h2", 100, 1, "S", "2017-06-01"),
            ("e", 100, 1, "P", "2019-01-05"),
            ("e", 100, 1, "S", "2018-06-01"),
        ]
    )
    event = _event("e", 5, owners=(1,), filed="2019-01-10")
    assert routine_counts([event], trades)["unclassifiable"] == 1


def test_window_anchors_on_purchase_year():
    # December purchase (own P 2018-12-20) filed 2019-01-10; history in 2015-2017 only.
    # Purchase-year window (fixed code): 2015-2017, all present -> classifiable, and March
    # trades miss December -> opportunistic. Filing-year window (2016-2018) with the
    # own filing excluded lacks 2018 -> unclassifiable. (Fully old code counted the own
    # P in 2018 and also called it opportunistic; the own-filing test pins that leak.)
    trades = _trades(
        [(f"h{y}", 100, 1, "S", f"{y}-03-01") for y in (2015, 2016, 2017)]
        + [("e", 100, 1, "P", "2018-12-20")]
    )
    event = _event("e", 5, owners=(1,), filed="2019-01-10")
    counts = routine_counts([event], trades)
    assert counts["classifiable"] == 1 and counts["opportunistic"] == 1
    assert rule_b([event], trades) == [event]


def test_window_needs_the_three_preceding_years():
    trades = _trades([(f"h{y}", 100, 1, "S", f"{y}-06-01") for y in (2015, 2016, 2017)])
    event = _event("e", 5, owners=(1,), filed="2019-06-10")
    assert routine_counts([event], trades)["unclassifiable"] == 1


def test_joint_then_solo_filing_clusters():
    events = [_event("a", 10, owners=(1, 2)), _event("b", 12, owners=(1,))]
    assert [e.accession for e in rule_c_cluster(events)] == ["b"]


def test_acceptance_before_first_session_dropped_and_counted():
    s = _sessions()  # first session 2019-01-02
    acceptance = {"early": _ns("2019-01-01T12:00"), "same": _ns("2019-01-02T08:00")}
    counters: dict = {}
    events = events_with_timing(
        _table([_row("early"), _row("same")]), acceptance, CIKS, s, counters=counters
    )
    assert [e.accession for e in events] == ["same"]
    assert counters["before_window"] == 1 and counters["missing_acceptance"] == 0


def test_before_window_uses_the_new_york_date():
    s = _sessions(start=date(2016, 1, 4))  # first session Monday 2016-01-04

    def utc(text: str) -> int:
        return int(datetime.fromisoformat(text).timestamp()) * NS

    acceptance = {
        "late_sunday": utc("2016-01-04T00:30:00+00:00"),  # 2016-01-03 19:30 ET
        "monday": utc("2016-01-04T05:30:00+00:00"),  # 2016-01-04 00:30 ET
    }
    rows = [_row("late_sunday"), _row("monday")]
    counters: dict = {}
    events = events_with_timing(_table(rows), acceptance, CIKS, s, counters=counters)
    assert [e.accession for e in events] == ["monday"]
    assert counters["before_window"] == 1


def test_history_only_counts_filings_made_before_the_event():
    # Owner 1 has the 2016 and 2017 history in earlier filings; the 2018 trade happened in
    # 2018 but was only reported after the event (filing_date 2019-07-01 > 2019-06-10).
    early = [("h16", 100, 1, "S", "2016-03-01"), ("h17", 100, 1, "S", "2017-03-01")]
    event = _event("e", 5, owners=(1,), filed="2019-06-10")
    own = ("e", 100, 1, "P", "2019-06-05", "2019-06-10")
    after = _trades([*early, ("h18", 100, 1, "S", "2018-03-01", "2019-07-01"), own])
    assert routine_counts([event], after)["unclassifiable"] == 1
    assert rule_b([event], after) == []
    before = _trades([*early, ("h18", 100, 1, "S", "2018-03-01", "2019-06-09"), own])
    assert routine_counts([event], before)["opportunistic"] == 1
    assert rule_b([event], before) == [event]
    same_day = _trades([*early, ("h18", 100, 1, "S", "2018-03-01", "2019-06-10"), own])
    assert routine_counts([event], same_day)["unclassifiable"] == 1  # strictly before


def test_anchor_uses_the_earliest_qualifying_purchase_line():
    # The non-qualifying (stale) P line of 2018-12-20 must not set the anchor: with it the
    # window would be 2015-2017; the qualifying line of 2019-01-05 gives 2016-2018.
    hist = [(f"h{y}", 100, 1, "S", f"{y}-03-01") for y in (2016, 2017, 2018)]
    trades = _trades(
        [
            *hist,
            ("e", 100, 1, "P", "2018-12-20", "2019-01-10", False),
            ("e", 100, 1, "P", "2019-01-05", "2019-01-10", True),
        ]
    )
    event = _event("e", 5, owners=(1,), filed="2019-01-10")
    assert routine_counts([event], trades)["opportunistic"] == 1
    # Without any qualifying own line the filing date is the anchor (also 2016-2018).
    none = _trades([*hist, ("e", 100, 1, "P", "2018-12-20", "2019-01-10", False)])
    assert routine_counts([event], none)["opportunistic"] == 1


def test_controls_keep_the_callers_empty_counters():
    s = _sessions()
    rows = [_row("a"), _row("b", buy=False, sale=True)]
    acc = {k: _ns("2019-01-10T12:00") for k in "ab"}
    for control in (control_any4, control_sales):
        counters: dict = {}
        control(_table(rows), acc, CIKS, s, counters=counters)
        assert counters["qualifying"] > 0

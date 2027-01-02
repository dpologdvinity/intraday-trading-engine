"""Tests for `hft.ml.membership` and the PIT holding restriction (sprint 2, Family H).

Synthetic Wikipedia-style HTML and bars only: interval parsing (add, remove, re-add),
the point-in-time mask by date, the ticker-reuse exclusion rule, coverage, and the holding
benchmark restricted to members in `hft.ml.earnings_broad.evaluate_variant`.
"""

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.membership import (
    INCEPTION,
    MANUAL_OVERRIDES,
    Change,
    Constituent,
    Interval,
    build_intervals,
    coverage,
    dead_bar_mask,
    html_tables,
    is_member,
    load_membership,
    member_mask,
    parse_changes,
    parse_constituents,
    parse_date,
    pit_mask,
    save_membership,
    ticker_reuse_suspects,
    zero_volume_stretches,
)

CURRENT = """
<html><body>
<table class="wikitable sortable" id="constituents">
<tbody>
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th><th>Founded</th></tr>
<tr><td><a href="#">AAA</a></td><td>Alpha<sup>[1]</sup></td><td>Tech</td>
    <td>2018-05-01</td><td>1990</td></tr>
<tr><td>BBB</td><td>Beta</td><td>Energy</td><td></td><td>1950</td></tr>
<tr><td>CCC</td><td>Gamma</td><td>Energy</td><td>2020-06-22</td><td>2001</td></tr>
</tbody></table>
<table class="navbox"><tr><td>ignored</td></tr></table>
</body></html>
"""

HISTORY = """
<table class="wikitable sortable" id="changes">
<tbody>
<tr><th rowspan="2">Effective Date</th><th colspan="2">Added</th><th colspan="2">Removed</th>
    <th rowspan="2">Reason</th></tr>
<tr><th>Ticker</th><th>Security</th><th>Ticker</th><th>Security</th></tr>
<tr><td rowspan="2">June 22, 2020</td><td>CCC</td><td>Gamma</td><td>DDD</td><td>Delta</td>
    <td>Market cap.<sup>[2]</sup></td></tr>
<tr><td></td><td></td><td>EEE</td><td>Epsilon</td><td>Acquired.</td></tr>
<tr><td>March 1, 2019</td><td>CCC</td><td>Gamma</td><td>FFF</td><td>Phi</td><td>x</td></tr>
<tr><td>March 3, 2017</td><td>DDD</td><td>Delta</td><td>CCC</td><td>Gamma</td><td>x</td></tr>
<tr><td>not a date</td><td>ZZZ</td><td>Zeta</td><td></td><td></td><td>x</td></tr>
</tbody></table>
"""


def test_parse_date_formats():
    assert parse_date("December 21, 2026") == "2026-12-21"
    assert parse_date("1957-03-04") == "1957-03-04"
    assert parse_date("June 2, 1986[3]") == "1986-06-02"
    assert parse_date("") is None
    assert parse_date("soon") is None


def test_html_tables_expand_rowspan_and_colspan():
    grid = html_tables(HISTORY, ["changes"])["changes"]
    assert [text for text, _ in grid[0]] == [
        "Effective Date",
        "Added",
        "Added",
        "Removed",
        "Removed",
        "Reason",
    ]
    # the second header row is shifted past the spanned date column
    assert grid[1][0] == ("Effective Date", True)
    assert grid[3][0][0] == "June 22, 2020"  # rowspan date repeated on the next row
    assert grid[3][3][0] == "EEE"


def test_parse_constituents_skips_footnotes_and_reads_dates():
    rows = parse_constituents(CURRENT)
    assert rows == [
        Constituent("AAA", "Alpha", "2018-05-01"),
        Constituent("BBB", "Beta", None),
        Constituent("CCC", "Gamma", "2020-06-22"),
    ]


def test_parse_constituents_requires_the_table():
    with pytest.raises(ValueError, match="constituents"):
        parse_constituents("<table id='other'><tr><td>x</td></tr></table>")


def test_parse_changes_counts_unparsed_dates():
    changes, unparsed = parse_changes(HISTORY)
    assert unparsed == 1
    assert changes == [
        Change("2020-06-22", "CCC", "DDD"),
        Change("2020-06-22", None, "EEE"),
        Change("2019-03-01", "CCC", "FFF"),
        Change("2017-03-03", "DDD", "CCC"),
    ]


def test_intervals_add_remove_readd_and_assumed_starts():
    changes, _ = parse_changes(HISTORY)
    intervals, counts = build_intervals(parse_constituents(CURRENT), changes)
    # CCC: removed 2017 with no earlier addition (assumed start), re-added 2019, the table
    # repeats the 2020 addition (duplicate), and today's "Date added" (2020-06-22) wins.
    assert intervals["CCC"] == [
        Interval(INCEPTION, "2017-03-03", assumed=True),
        Interval("2020-06-22", None),
    ]
    assert counts["date_added_conflicts"] == ["CCC"]
    # DDD: added 2017, removed 2020 -> one closed interval
    assert intervals["DDD"] == [Interval("2017-03-03", "2020-06-22")]
    # EEE: removal only -> closed interval from the inception, flagged
    assert intervals["EEE"] == [Interval(INCEPTION, "2020-06-22", assumed=True)]
    # AAA: current, no change rows -> its date added, open-ended
    assert intervals["AAA"] == [Interval("2018-05-01", None)]
    # BBB: current with no date anywhere -> assumed inception
    assert intervals["BBB"] == [Interval(INCEPTION, None, assumed=True)]
    assert counts["constituents"] == 3 and counts["changes"] == 4
    assert counts["removals_without_addition"] == 3  # EEE, FFF, CCC in 2017
    assert counts["open_not_current"] == []
    # AAA's 2018 "Date added" has no change-table addition near it; CCC's has one
    assert counts["date_added_unverified"] == ["AAA"]
    assert counts["overrides"] == sorted(MANUAL_OVERRIDES)


def test_symbol_added_but_not_current_is_flagged():
    intervals, counts = build_intervals([], [Change("2015-01-02", "OLD", None)])
    assert intervals["OLD"] == [Interval("2015-01-02", None)]
    assert counts["open_not_current"] == ["OLD"]


def test_same_day_remove_and_readd_keeps_membership():
    changes = [Change("2010-01-04", "X", None), Change("2012-01-03", "X", "X")]
    intervals, _ = build_intervals([], changes)
    assert intervals["X"] == [Interval("2010-01-04", "2012-01-03"), Interval("2012-01-03", None)]
    assert is_member(intervals["X"], "2012-01-03")


def test_save_and_load_round_trip(tmp_path):
    intervals = {"A": [Interval("2016-01-04", "2018-01-02"), Interval("2019-01-02", None)]}
    path = tmp_path / "membership.json"
    save_membership(path, intervals, fetched="2026-12-31", source="test", counts={"n": 1})
    assert load_membership(path) == intervals


def _bars(dates, closes, volumes, symbols, factors=None):
    closes = np.asarray(closes, float)
    return Bars(
        np.asarray(dates),
        closes,
        closes,
        closes,
        closes,
        np.asarray(volumes, float),
        tuple(symbols),
        factors,
    )


DATES = ["2016-12-30", "2017-01-03", "2017-01-04", "2017-01-05"]


def test_member_mask_is_half_open_by_date():
    intervals = {
        "A": [Interval("2017-01-03", "2017-01-05")],
        "B": [Interval(INCEPTION, None)],
    }
    mask = member_mask(intervals, ("A", "B", "C"), DATES)
    assert mask[:, 0].tolist() == [False, True, True, False]  # removed on 2017-01-05
    assert mask[:, 1].all()
    assert not mask[:, 2].any()  # unknown symbol is never a member


def test_pit_mask_drops_excluded_names_on_every_session():
    bars = _bars(DATES, np.full((4, 2), 50.0), np.full((4, 2), 1e6), ("A", "B"))
    intervals = {"A": [Interval(INCEPTION, None)], "B": [Interval(INCEPTION, None)]}
    mask = pit_mask(intervals, bars, excluded=["B"])
    assert mask[:, 0].all() and not mask[:, 1].any()


def test_ticker_reuse_suspects_zero_volume_run_and_penny_close():
    days = 30
    dates = [f"2016-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(days)]
    closes = np.full((days, 4), 40.0)
    volumes = np.full((days, 4), 1e6)
    volumes[2:22, 0] = 0  # 20 consecutive zero-volume sessions: suspect
    volumes[2:21, 1] = 0  # 19: fine
    closes[5, 2] = 0.5  # traded close below $1: suspect
    closes[:, 3] = 0.5  # adjusted close below $1 but traded at $5 (split-adjusted): fine
    factors = np.ones((days, 4))
    factors[:, 3] = 10.0
    volumes[:3, 1] = np.nan  # missing bars are not zero volume
    bars = _bars(dates, closes, volumes, ("Z", "N", "P", "S"), factors)
    suspects = ticker_reuse_suspects(bars)
    assert sorted(suspects) == ["P", "Z"]
    assert suspects["Z"]["zero_volume_run"] == 20
    assert suspects["P"]["min_traded_close"] == pytest.approx(0.5)


def test_coverage_counts_members_per_year_and_skips_renames():
    intervals = {
        "A": [Interval(INCEPTION, None)],
        "B": [Interval("2016-03-01", "2017-02-01")],  # member 2016 and 2017
        "C": [Interval("2018-01-02", None)],
        "OLD": [Interval("2010-01-04", None)],  # renamed: skipped
    }
    rows = coverage(intervals, (2016, 2017, 2018), ["A", "C"], skip=["OLD"])
    assert rows["2016"]["members"] == 2 and rows["2016"]["in_data"] == 1
    assert rows["2016"]["missing"] == ["B"] and rows["2016"]["skipped"] == 1
    assert rows["2018"]["members"] == 2 and rows["2018"]["share"] == 1.0


def test_evaluate_variant_restricts_holding_to_the_universe():
    days = 40
    dates = np.array(
        [str(np.datetime64("2016-01-04") + np.timedelta64(i, "D")) for i in range(days)]
    )
    opens = np.empty((days, 2))
    opens[:, 0] = 100.0 * 1.01 ** np.arange(days)  # A rises 1% a session
    opens[:, 1] = 100.0  # B is flat
    bars = Bars(dates, opens, opens, opens, opens, np.ones((days, 2)), ("A", "B"), None)
    spreads = np.zeros(2)
    picks = np.zeros((days, 2), bool)
    picks[:, 1] = True
    universe = np.zeros((days, 2), bool)
    universe[:, 1] = True  # only B is a member
    full, _, _ = evaluate_variant(bars, spreads, picks, hold=5)
    pit, _, _ = evaluate_variant(bars, spreads, picks, hold=5, universe=universe)
    gain = 1.01**5 - 1
    assert full[2016].holding[0] == pytest.approx(gain / 2)  # A and B held
    assert pit[2016].holding[0] == pytest.approx(0.0)  # only B held
    # the picks' own returns are unchanged by the universe
    np.testing.assert_allclose(full[2016].daily, pit[2016].daily)
    with pytest.raises(ValueError, match="shape"):
        evaluate_variant(bars, spreads, picks, hold=5, universe=universe[:, :1])


def test_date_added_override_replaces_the_parsed_interval():
    current = [Constituent("D", "Dominion", "2016-11-30"), Constituent("T", "Tee", "2018-01-02")]
    changes = [Change("2017-12-26", "T", None)]  # within 10 days of T's date added
    parsed, counts = build_intervals(current, changes, overrides={})
    assert parsed["D"] == [Interval("2016-11-30", None)]
    assert counts["date_added_unverified"] == ["D"]  # kept as parsed, but listed
    fixed, counts = build_intervals(current, changes)
    assert fixed["D"] == [Interval(INCEPTION, None, assumed=True)]
    assert is_member(fixed["D"], "2016-01-04") and is_member(fixed["DD"], "2018-06-01")
    assert counts["overrides"] == ["D", "DD", "SRE"]
    assert fixed["T"] == [Interval("2018-01-02", None)]  # verified, untouched


def test_rename_keeps_the_current_ticker_membership():
    # FB was added in 2013 and renamed META in 2022 with no change-table row; Wikipedia
    # lists META with FB's date added, so META is a member from 2013-12-23 on.
    current = [Constituent("META", "Meta Platforms", "2013-12-23")]
    changes = [Change("2013-12-23", "FB", "TRIP")]
    intervals, counts = build_intervals(current, changes, overrides={})
    assert intervals["META"] == [Interval("2013-12-23", None)]
    assert is_member(intervals["META"], "2016-01-04")
    assert counts["open_not_current"] == ["FB"]  # left out of coverage member counts
    rows = coverage(intervals, (2016,), ["META"], skip=counts["open_not_current"])
    assert rows["2016"] == {
        "members": 1,
        "skipped": 1,
        "missing": [],
        "in_data": 1,
        "share": 1.0,
    }


def test_dead_bar_mask_covers_only_the_stretch_and_buffer():
    days = 60
    dates = [str(np.datetime64("2016-01-04") + np.timedelta64(i, "D")) for i in range(days)]
    volumes = np.full((days, 2), 1e6)
    volumes[5:30, 0] = 0  # 25-session dead stretch, then a live company
    volumes[40:50, 1] = 0  # 10 sessions: too short to count
    bars = _bars(dates, np.full((days, 2), 50.0), volumes, ("DOW", "X"))
    assert zero_volume_stretches(bars) == {"DOW": [(5, 29)]}
    dead = dead_bar_mask(bars, buffer=20)
    assert not dead[:5, 0].any() and dead[5:50, 0].all() and not dead[50:, 0].any()
    assert not dead[:, 1].any()
    intervals = {"DOW": [Interval(INCEPTION, None)], "X": [Interval(INCEPTION, None)]}
    mask = pit_mask(intervals, bars, dead=dead)
    assert mask[50:, 0].all() and not mask[5:50, 0].any()  # stays in after the stretch
    with pytest.raises(ValueError, match="shape"):
        pit_mask(intervals, bars, dead=dead[:, :1])

"""Tests for hft/ml/issuance.py (synthetic companyfacts rows and sessions, no network)."""

import math
from datetime import date, timedelta

import numpy as np

from hft.ml.issuance import (
    SharesFact,
    has_year_pair,
    issuance_matrix,
    shares_facts,
    split_adjust,
)


def _row(end, val, filed, accn, form="10-Q"):
    return {"end": end, "val": val, "filed": filed, "accn": accn, "form": form}


def _payload(dei=(), gaap=()):
    return {
        "facts": {
            "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": list(dei)}}},
            "us-gaap": {"CommonStockSharesOutstanding": {"units": {"shares": list(gaap)}}},
        }
    }


def _sessions(start="2020-01-01", n=900):
    first = date.fromisoformat(start)
    days = []
    d = first
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += timedelta(days=1)
    return np.array(days)


def _fact(end, filed, val):
    return SharesFact(end, filed, float(val), "dei", f"a-{end}")


def test_first_filed_value_wins_per_period_end():
    rows = [
        _row("2020-03-31", 120, "2020-05-10", "late"),
        _row("2020-03-31", 100, "2020-05-01", "early"),
        _row("2020-03-31", 999, "2020-05-02", "amend", form="10-Q/A"),
    ]
    facts = shares_facts(_payload(dei=rows))
    assert [(f.val, f.accession) for f in facts] == [(100.0, "early")]


def test_gaap_fallback_only_when_no_cover_fact_nearby():
    dei = [_row("2020-04-20", 100, "2020-04-25", "d1")]
    gaap = [
        _row("2020-03-31", 99, "2020-04-25", "g1"),  # 20 days from the cover date: dropped
        _row("2019-12-31", 90, "2020-02-20", "g0", form="10-K"),  # kept
    ]
    facts = shares_facts(_payload(dei=dei, gaap=gaap))
    assert [(f.end, f.source) for f in facts] == [("2019-12-31", "gaap"), ("2020-04-20", "dei")]


def test_second_session_usability_and_no_lookahead():
    dates = _sessions(n=600)
    facts = [
        _fact("2020-04-15", "2020-04-16", 100),
        _fact("2021-04-15", dates[300], 90),  # filed on a session: usable two sessions on
    ]
    score = issuance_matrix({"A": facts}, ("A",), dates)[:, 0]
    index = 300
    assert np.isnan(score[: index + 1]).all()  # not usable on the filing day or the next
    assert np.isnan(score[index + 1])
    assert math.isclose(score[index + 2], 0.10)  # second session after filing
    # appending a later fact never changes an earlier session's score
    longer = [*facts, _fact("2021-07-15", dates[400], 50)]
    other = issuance_matrix({"A": longer}, ("A",), dates)[:, 0]
    assert np.allclose(score[:400], other[:400], equal_nan=True)
    assert not math.isclose(other[405], score[405])


def test_year_ago_window_and_unranked_without_it():
    dates = _sessions(n=700)
    # 365 +/- 45 days: 441 days earlier is outside the window, 331 days earlier inside
    far = [_fact("2019-12-01", "2019-12-02", 100), _fact("2021-02-14", "2021-02-15", 80)]
    near = [_fact("2020-03-20", "2020-03-21", 100), _fact("2021-02-14", "2021-02-15", 80)]
    assert np.isnan(issuance_matrix({"A": far}, ("A",), dates)[400, 0])
    assert math.isclose(issuance_matrix({"A": near}, ("A",), dates)[400, 0], 0.20)
    assert has_year_pair(near) and not has_year_pair(far)


def test_score_sign_buybacks_rank_first():
    dates = _sessions(n=700)
    series = {
        "BUY": [_fact("2020-03-31", "2020-04-02", 100), _fact("2021-03-31", "2021-04-02", 90)],
        "DIL": [_fact("2020-03-31", "2020-04-02", 100), _fact("2021-03-31", "2021-04-02", 120)],
        "FLAT": [_fact("2020-03-31", "2020-04-02", 100), _fact("2021-03-31", "2021-04-02", 100)],
    }
    row = issuance_matrix(series, ("BUY", "DIL", "FLAT"), dates)[-1]
    assert math.isclose(row[0], 0.10) and math.isclose(row[1], -0.20) and row[2] == 0.0
    assert row[0] > row[2] > row[1]


def test_stale_latest_value_is_unranked():
    dates = _sessions(n=1200)
    series = {"A": [_fact("2020-03-31", "2020-04-02", 100), _fact("2021-03-31", "2021-04-02", 90)]}
    row = issuance_matrix(series, ("A",), dates)[:, 0]
    assert np.isfinite(row[600]) and np.isnan(row[-1])


def _factor(table):
    return lambda day: table.get(day, math.nan)


def test_split_rescale_when_factor_matches():
    facts = [
        _fact("2020-03-31", "x", 100),
        _fact("2020-06-30", "x", 100),
        _fact("2020-09-30", "x", 205),
    ]
    # raw/adjusted factor was 2 before the split and 1 after
    factors = _factor({"2020-03-31": 2.0, "2020-06-30": 2.0, "2020-09-30": 1.0})
    adjusted, stats = split_adjust(facts, factors)
    assert (stats.adjusted, stats.kept, stats.unverified) == (1, 0, 0)
    assert [round(f.val) for f in adjusted] == [200, 200, 205]


def test_split_not_rescaled_when_factor_unchanged_or_missing():
    facts = [_fact("2020-03-31", "x", 100), _fact("2020-06-30", "x", 205)]
    adjusted, stats = split_adjust(facts, _factor({"2020-03-31": 1.0, "2020-06-30": 1.0}))
    assert (stats.adjusted, stats.kept, stats.unverified) == (0, 1, 0)
    assert [f.val for f in adjusted] == [100.0, 205.0]
    adjusted, stats = split_adjust(facts, _factor({}))
    assert (stats.adjusted, stats.kept, stats.unverified) == (0, 0, 1)
    assert [f.val for f in adjusted] == [100.0, 205.0]


def test_reverse_split_and_two_splits_accumulate():
    facts = [
        _fact("2020-03-31", "x", 100),
        _fact("2020-06-30", "x", 200),
        _fact("2020-09-30", "x", 20),
    ]
    factors = _factor({"2020-03-31": 0.2, "2020-06-30": 0.1, "2020-09-30": 1.0})
    adjusted, stats = split_adjust(facts, factors)
    assert stats.adjusted == 2
    # reverse 1:10 at the end scales the earlier values by 0.1; the earlier 2:1 doubles the first
    assert [round(f.val, 6) for f in adjusted] == [20.0, 20.0, 20.0]


def test_split_matched_on_filing_dates_when_period_ends_do_not_show_it():
    facts = [
        SharesFact("2022-03-31", "2022-04-26", 100.0, "gaap", "a"),
        SharesFact("2022-06-30", "2022-07-27", 2000.0, "gaap", "b"),
    ]
    # split on July 15: invisible between the period ends, visible between the filing dates
    table = {"2022-03-31": 20.0, "2022-06-30": 20.0, "2022-04-26": 20.0, "2022-07-27": 1.0}
    adjusted, stats = split_adjust(facts, _factor(table))
    assert stats.adjusted == 1 and [round(f.val) for f in adjusted] == [2000, 2000]


def test_extreme_unmatched_ratio_is_kept_and_counted():
    facts = [_fact("2020-03-31", "2020-04-01", 100), _fact("2020-06-30", "2020-07-01", 0.1)]
    table = {"2020-03-31": 1.0, "2020-06-30": 1.0, "2020-04-01": 1.0, "2020-07-01": 1.0}
    adjusted, stats = split_adjust(facts, _factor(table))
    assert (stats.adjusted, stats.kept, stats.extreme) == (0, 1, 1)
    assert [f.val for f in adjusted] == [100.0, 0.1]

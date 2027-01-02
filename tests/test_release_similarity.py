"""Tests for hft/ml/release_similarity.py and scripts/sprint_release_similarity.py (synthetic)."""

import gzip
import importlib.util
import math
import sys
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_earnings_broad import SYMBOLS, _bars, _ns, _sessions

from hft.ml.earnings import EdgarError
from hft.ml.release_similarity import (
    MIN_WINDOW,
    WINDOW_SESSIONS,
    Scored,
    cosine,
    day1_matrix,
    fetch_one,
    is_missing_error,
    release_candidates,
    releases,
    score_releases,
    term_frequency,
    tokens,
    trailing_selection,
)
from hft.ml.sprint_events import Filing, doc_path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_release_similarity.py"
spec = importlib.util.spec_from_file_location("sprint_release_similarity_script", SCRIPT)
script = importlib.util.module_from_spec(spec)
sys.modules["sprint_release_similarity_script"] = script
spec.loader.exec_module(script)


def _filing(accession, at, symbol="A", items="2.02", doc="x.htm"):
    return Filing(
        symbol=symbol,
        accession=accession,
        form="8-K",
        items=items,
        acceptance_ns=_ns(at),
        filing_date=at[:10],
        primary_document=doc,
        cik=5,
    )


def test_tokens_strip_markup_entities_numbers_and_short_words():
    raw = "<p>Revenue&nbsp;rose&amp;fell 12.5% in Q3; EPS is $1.20 &#169; 2024</p>"
    assert tokens(raw) == ["revenue", "rose", "fell", "eps"]


def test_term_frequency_counts_repeats():
    assert term_frequency("<b>Gain gain GAIN loss</b>") == Counter({"gain": 3, "loss": 1})


def test_cosine_on_hand_built_texts():
    a = term_frequency("alpha alpha beta")
    assert cosine(a, a) == pytest.approx(1.0)
    assert cosine(a, term_frequency("gamma delta")) == 0.0
    # (alpha:2, beta:1) . (alpha:1, beta:1) = 3 ; norms sqrt(5) * sqrt(2)
    assert cosine(a, term_frequency("alpha beta")) == pytest.approx(3 / math.sqrt(10))
    assert math.isnan(cosine(a, Counter()))


def test_candidates_are_item_202_unique_in_window_and_capped():
    rows = [
        _filing("0001-15-000001", "2015-05-01T10:00:00"),  # before the window
        _filing("0001-16-000002", "2016-01-12T10:00:00"),
        _filing("0001-16-000002", "2016-01-12T10:00:00", symbol="B"),  # same accession
        _filing("0001-16-000003", "2016-02-12T10:00:00", items="5.02"),  # other item
        _filing("0001-16-000004", "2016-03-12T10:00:00", doc=""),  # no document
        _filing("0001-16-000005", "2016-04-12T10:00:00", items="2.02, 9.01"),
        _filing("0001-16-000006", "2016-05-12T10:00:00"),
    ]
    lo, hi = _ns("2015-06-01T00:00:00"), _ns("2016-12-31T00:00:00")
    chosen, total = release_candidates(rows, until_ns=hi, start_ns=lo)
    assert [f.accession for f in chosen] == ["0001-16-000002", "0001-16-000005", "0001-16-000006"]
    assert total == 3
    chosen, total = release_candidates(rows, until_ns=hi, start_ns=lo, cap=2)
    assert len(chosen) == 2 and total == 3
    # both symbols of the shared accession are kept as releases
    assert len(releases(rows, {"0001-16-000002"})) == 2


def _reader(texts):
    return lambda _dir, acc: texts.get(acc)


def test_previous_release_pairing_per_name_and_unscored_cases():
    rows = [
        _filing("1-1", "2016-01-10T10:00:00", symbol="A"),
        _filing("2-1", "2016-01-11T10:00:00", symbol="B"),
        _filing("1-2", "2016-04-10T10:00:00", symbol="A"),
        _filing("2-2", "2016-04-11T10:00:00", symbol="B"),
        _filing("1-3", "2016-07-10T10:00:00", symbol="A"),
        _filing("2-3", "2016-07-11T10:00:00", symbol="B"),
    ]
    texts = {
        "1-1": "alpha beta gamma",
        "1-2": "alpha beta gamma",
        "1-3": "delta epsilon zeta",
        "2-1": "one two three",
        "2-2": None,  # missing document: neither it nor the next release is scored
        "2-3": "one two three",
    }
    counters: dict = {}
    scored = score_releases(rows, Path("."), counters, reader=_reader(texts))
    by = {s.accession: s.similarity for s in scored}
    assert by == {"1-2": pytest.approx(1.0), "1-3": 0.0}
    assert counters["first_release"] == 2
    assert counters["missing_doc"] == 1
    assert counters["unpaired_missing_or_empty"] == 2  # 2-2 itself and 2-3 (previous missing)


def test_trailing_window_uses_only_earlier_releases_within_63_sessions():
    sessions = _sessions(300)
    day = 86_400 * 10**9
    base = _ns("2016-05-02T10:00:00")
    recent = [
        Scored("A", f"recent-{i}", _ns("2016-03-01T10:00:00") + i * 60 * 10**9, 0.1)
        for i in range(MIN_WINDOW + 5)
    ]  # inside the 63-session window, low similarity
    ancient = [
        Scored("A", f"ancient-{i}", _ns("2016-01-05T10:00:00") + i * 60 * 10**9, 1.0)
        for i in range(MIN_WINDOW + 10)
    ]  # older than 63 sessions: must not count
    later = [Scored("B", f"late-{i}", base + 5 * day + i, 0.9) for i in range(40)]
    me = Scored("C", "me", base, 0.5)
    # 0.5 beats the 75th percentile of the recent 0.1s; ancient 1.0s or later 0.9s would
    # push that percentile above 0.5 if either leaked into the window
    assert me in trailing_selection(recent + ancient + later + [me], sessions, pct=0.25)


def test_window_drops_releases_older_than_63_sessions_and_thin_windows():
    sessions = _sessions(400)
    start = _ns("2016-01-05T10:00:00")
    stale = [Scored("A", f"s{i}", start + i, 1.0) for i in range(MIN_WINDOW + 5)]
    far = _ns("2016-01-05T10:00:00") + (WINDOW_SESSIONS + 10) * 7 // 5 * 86_400 * 10**9
    me = Scored("B", "me", far, 0.2)
    counters: dict = {}
    picked = trailing_selection(stale + [me], sessions, pct=0.5, counters=counters)
    assert me not in picked  # stale releases left the window -> thin window, no pick
    assert counters["thin_window"] >= 1


def test_top_and_bottom_percentile_selection():
    sessions = _sessions(300)
    t0 = _ns("2016-02-01T10:00:00")
    window = [Scored("A", f"w{i}", t0 + i * 60 * 10**9, i / 100) for i in range(40)]
    hi = Scored("B", "hi", _ns("2016-02-02T10:00:00"), 0.95)
    lo = Scored("C", "lo", _ns("2016-02-03T10:00:00"), 0.0)
    mid = Scored("D", "mid", _ns("2016-02-04T10:00:00"), 0.25)
    pool = window + [hi, lo, mid]
    top25 = {s.accession for s in trailing_selection(pool, sessions, pct=0.25)}
    top50 = {s.accession for s in trailing_selection(pool, sessions, pct=0.5)}
    bottom = {s.accession for s in trailing_selection(pool, sessions, pct=0.25, side="bottom")}
    assert "hi" in top25 and "lo" not in top25 and "mid" not in top25
    assert "hi" in top50 and "mid" in top50 and "lo" not in top50
    assert "lo" in bottom and "hi" not in bottom


def test_pick_timing_is_day_one_and_pre_window_releases_are_dropped():
    sessions = _sessions(60)
    bars = _bars(sessions)
    symbol = SYMBOLS[0]
    # accepted 10:00 ET Tue 2016-01-05: day 0 is that session (row 1), entry row 2
    during = Scored(symbol, "a", _ns("2016-01-05T10:00:00"), 0.9)
    # accepted 17:00 ET: day 0 is the next session (row 2), entry row 3
    after = Scored(symbol, "b", _ns("2016-01-05T17:00:00"), 0.9)
    early = Scored(symbol, "c", _ns("2015-12-30T10:00:00"), 0.9)
    other = Scored("ZZZ", "d", _ns("2016-01-05T10:00:00"), 0.9)
    counters: dict = {}
    picks = day1_matrix([during, after, early, other], bars, sessions, counters)
    col = list(bars.symbols).index(symbol)
    assert np.flatnonzero(picks[:, col]).tolist() == [2, 3]
    assert picks.sum() == 2
    assert counters == {"before_window": 1, "skipped_symbols": 1}


class _Client:
    def __init__(self, error=None, text="<p>ok</p>"):
        self.error, self.text, self.calls = error, text, 0

    def get_text(self, url):
        self.calls += 1
        if self.error:
            raise self.error
        return self.text


def _edgar_error(code):
    http = urllib.error.HTTPError("https://www.sec.gov/x", code, "x", {}, None)
    error = EdgarError(f"EDGAR answered {code}")
    error.__cause__ = http
    return error


def test_missing_marker_only_for_404_and_403(tmp_path):
    f = _filing("0001-16-000009", "2016-01-12T10:00:00")
    for code in (404, 403):
        folder = tmp_path / str(code)
        folder.mkdir()
        assert fetch_one(_Client(_edgar_error(code)), folder, f) == "missing"
        assert doc_path(folder, f.accession).with_suffix(".missing").exists()
        client = _Client(_edgar_error(code))
        assert fetch_one(client, folder, f) == "cached" and client.calls == 0
    for error in (_edgar_error(500), _edgar_error(429), EdgarError("network error for x")):
        folder = tmp_path / "transient"
        folder.mkdir(exist_ok=True)
        assert not is_missing_error(error)
        with pytest.raises(EdgarError):
            fetch_one(_Client(error), folder, f)
        assert not doc_path(folder, f.accession).with_suffix(".missing").exists()


def test_fetch_writes_gzip_atomically(tmp_path):
    f = _filing("0001-16-000010", "2016-01-12T10:00:00")
    assert fetch_one(_Client(text="<p>hello</p>"), tmp_path, f) == "fetched"
    path = doc_path(tmp_path, f.accession)
    assert gzip.decompress(path.read_bytes()).decode() == "<p>hello</p>"
    assert not list(tmp_path.glob("*.tmp"))


def test_variant_plan_is_the_four_registered_trials():
    plan = script.variant_plan()
    assert [n for n, _ in plan] == [
        "sim-top25pct-h21",
        "sim-top50pct-h21",
        "sim-top25pct-h63",
        "sim-top50pct-h63",
    ]
    assert all(c["method"] == "release_sim" and c["universe"] == "broad" for _, c in plan)

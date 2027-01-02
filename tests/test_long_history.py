"""Synthetic checks of the long-history panel (hft.ml.long_history) and its script.

Covers the stitching rule and overlap check (pass and fail), snapshot membership by year
(successor mappings, duplicates, non-tickers), interval merging, mask application, the
session calendar union, the fold-year guard and the causality of the momentum lookback
on a stitched panel.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from hft.ideas.harness import load_bars
from hft.ideas.signals import Bars, momentum
from hft.ml.earnings_broad import evaluate_variant
from hft.ml.long_history import (
    Series,
    _table,
    best_match,
    kaggle_ticker,
    low_price_member_mask,
    membership_intervals,
    overlap_check,
    overlap_matrix,
    read_kaggle,
    read_sip,
    same_company,
    session_dates,
    snapshot_membership,
    stitch,
    write_symbol,
)
from hft.ml.membership import Interval, member_mask, pit_mask

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_long_history.py"
spec = importlib.util.spec_from_file_location("sprint_long_history", SCRIPT)
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)


def _weekdays(first: str, last: str) -> np.ndarray:
    days = np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))
    return np.array([str(d) for d in days if np.is_busday(d)], dtype="U10")


def _series(dates: np.ndarray, closes: np.ndarray, volume: float = 1e6) -> Series:
    closes = np.asarray(closes, float)
    return Series(dates, closes, closes * 1.01, closes * 0.99, closes, np.full(len(dates), volume))


def _walk(n: int, seed: int, start: float = 50.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return start * np.exp(np.cumsum(rng.normal(0, 0.02, n)))


# overlap check and stitching -----------------------------------------------------------


def test_overlap_check_passes_a_constant_ratio_and_fails_another_company():
    dates = _weekdays("2016-01-04", "2017-11-10")
    kaggle = _series(dates, _walk(len(dates), 1))
    same = _series(
        dates, kaggle.c * 1.37 * (1 + np.random.default_rng(2).normal(0, 0.002, len(dates)))
    )
    result = overlap_check(kaggle, same)
    assert result.passed and abs(result.scale - 1.37) < 0.01 and result.share_within > 0.99
    other = _series(dates, _walk(len(dates), 3))
    assert not overlap_check(kaggle, other).passed


def test_overlap_check_fails_a_drift_and_too_short_an_overlap():
    dates = _weekdays("2016-01-04", "2017-11-10")
    kaggle = _series(dates, _walk(len(dates), 4))
    drift = kaggle.c * np.linspace(1.0, 1.05, len(dates))  # a missing dividend adjustment
    result = overlap_check(kaggle, _series(dates, drift))
    assert result.steps == 0 and not result.passed
    short = _series(dates[-50:], kaggle.c[-50:])
    result = overlap_check(kaggle, short)
    assert result.sessions == 50 and result.share_within == 1.0 and not result.passed


def test_stitch_uses_kaggle_through_2015_and_sip_from_2016_with_continuous_levels():
    k_dates = _weekdays("2015-12-01", "2017-11-10")
    kaggle = _series(k_dates, _walk(len(k_dates), 5))
    s_dates = _weekdays("2016-01-04", "2017-12-29")
    scale = 2.0
    on = np.isin(k_dates, s_dates)
    sip_c = np.concatenate([kaggle.c[on] * scale, np.full(len(s_dates) - on.sum(), 99.0)])
    sip = _series(s_dates, sip_c)
    sip_raw = _series(s_dates, sip_c * 3.0)
    out = stitch(kaggle, sip, sip_raw, scale)
    assert out.adjusted.dates[0] == "2015-12-01" and "2016-01-01" not in out.adjusted.dates
    last_k = int(np.flatnonzero(out.adjusted.dates == "2015-12-31")[0])
    assert out.adjusted.dates[last_k + 1] == "2016-01-04"
    # Kaggle rows are scaled; the seam return equals the Kaggle return.
    k_last = kaggle.c[k_dates == "2015-12-31"][0]
    k_next = kaggle.c[k_dates == "2016-01-04"][0]
    seam = out.adjusted.c[last_k + 1] / out.adjusted.c[last_k]
    assert seam == pytest.approx(k_next / k_last)
    # Raw rows: unscaled Kaggle before 2016, SIP raw after.
    assert out.raw.c[last_k] == pytest.approx(k_last)
    assert out.raw.c[last_k + 1] == pytest.approx(sip_c[0] * 3.0)
    assert out.adjusted.dates[-1] == "2017-12-29"
    assert out.sources == {
        "kaggle": ["2015-12-01", "2015-12-31"],
        "sip": ["2016-01-04", "2017-12-29"],
    }


def test_written_root_loads_with_factors_and_never_copies_reserved_years(tmp_path):
    sip_root = tmp_path / "sip"
    s_dates = _weekdays("2016-01-04", "2016-03-31")
    sip = _series(s_dates, np.full(len(s_dates), 40.0))
    for folder, mult in (("1Day", 1.0), ("1DayRaw", 2.0)):
        target = sip_root / folder / "XYZ"
        target.mkdir(parents=True)
        pq.write_table(_table(_series(s_dates, sip.c * mult)), target / "2016.parquet")
        pq.write_table(_table(_series(s_dates, sip.c * mult)), target / "2023.parquet")
    adj, raw = read_sip(sip_root, "XYZ")
    assert adj.dates[-1] == "2016-03-31"  # the 2023 file is never read
    k_dates = _weekdays("2015-10-01", "2015-12-31")
    kaggle = _series(k_dates, np.full(len(k_dates), 10.0))
    root = tmp_path / "long"
    write_symbol(root, "XYZ", stitch(kaggle, adj, raw, 4.0), sip_root)
    assert sorted(p.name for p in (root / "1Day" / "XYZ").iterdir()) == [
        "2015.parquet",
        "2016.parquet",
    ]
    bars = load_bars(root, ["XYZ"], "development")
    early = bars.dates < "2016-01-01"
    assert np.allclose(bars.closes[early, 0], 40.0)  # 10 x scale 4
    assert np.allclose(bars.factors[early, 0], 0.25)  # traded = Kaggle close 10
    assert np.allclose(bars.factors[~early, 0], 2.0)


def test_read_kaggle_drops_bad_rows(tmp_path):
    path = tmp_path / "abc.us.txt"
    path.write_text(
        "Date,Open,High,Low,Close,Volume,OpenInt\n"
        "2005-01-03,1,2,0.5,1.5,100,0\n2005-01-04,0,2,0.5,1.5,100,0\n"
        "2005-01-05,1,x,0.5,1.5,100,0\n2005-01-06,1,2,0.5,1.7,0,0\n"
    )
    series = read_kaggle(path)
    assert series.dates.tolist() == ["2005-01-03", "2005-01-06"]
    assert series.v.tolist() == [100.0, 0.0]
    assert kaggle_ticker("BRK.B") == "brk-b"


def test_best_match_finds_a_renamed_file():
    dates = _weekdays("2016-01-04", "2017-11-10")
    files = {f"f{i}": _series(dates, _walk(len(dates), 10 + i)) for i in range(5)}
    stems, matrix = overlap_matrix(files, dates)
    target = files["f3"].c * 0.8
    assert best_match(target, stems, matrix) == ("f3", 1.0)
    assert best_match(_walk(len(dates), 99), stems, matrix) == (None, 0.0)


# membership ------------------------------------------------------------------------------


def test_snapshot_membership_by_year_rejects_successor_mappings():
    snaps = {
        2000: [
            ("Alpha Corp", "ALP"),
            ("Beta Inc", "BIG"),
            ("Old Target Co", "BIG"),
            ("Gone", "DELISTED"),
        ],
        2001: [("Alpha Corp", "ALP"), ("Widget Makers Inc", "ACQ")],
        2002: [("Alpha Corporation", "ALP")],
        2016: [("Zenith Telecom Holdings", "ACQ"), ("Beta, Inc.", "BIG")],
    }
    result = snapshot_membership(snaps, years=(2000, 2001, 2002), anchors=(2016,))
    assert result.years["ALP"] == {2000, 2001, 2002}
    assert result.years["BIG"] == {2000}  # duplicate ticker: Beta's own row makes it a member
    assert "ACQ" not in result.years  # Widget Makers mapped to its acquirer's ticker
    reasons = {(r["ticker"], r["reason"]) for r in result.rejected[2000]}
    assert ("DELISTED", "no ticker") in reasons and ("BIG", "successor mapping") not in reasons
    assert [r["ticker"] for r in result.rejected[2001]] == ["ACQ"]
    assert result.rows_per_year == {2000: 4, 2001: 2, 2002: 1}


def test_same_company_tolerates_legal_forms_but_not_other_names():
    assert same_company("Wal-Mart Stores, Inc", "Walmart Inc.")
    assert same_company("Exxon Mobil Corp", "Exxon Mobil Corporation")
    assert not same_company("Time Warner Cable, Inc", "Charter Communications, Inc. Class A")


def test_membership_intervals_merge_years_and_clip_later_spells():
    later = {
        "ALP": [Interval("1957-03-04", None, assumed=True)],
        "NEW": [Interval("2018-06-01", "2020-01-02")],
        "OLD": [Interval("1990-01-01", "2010-05-01")],
    }
    out = membership_intervals({"ALP": {2014, 2015}, "GAP": {2003, 2005}}, later)
    assert out["ALP"] == [Interval("2014-01-01", None)]
    assert out["GAP"] == [
        Interval("2003-01-01", "2004-01-01"),
        Interval("2005-01-01", "2006-01-01"),
    ]
    assert out["NEW"] == [Interval("2018-06-01", "2020-01-02")]
    assert "OLD" not in out  # pre-2016 Wikipedia spells are replaced by the snapshots
    mask = member_mask(out, ["GAP"], ["2003-12-31", "2004-06-01", "2005-01-03"])
    assert mask[:, 0].tolist() == [True, False, True]


def test_mask_application_drops_low_price_member_sessions_and_excluded_names():
    dates = ["2015-12-30", "2015-12-31", "2016-01-04"]
    closes = np.array([[0.9, 20.0], [1.1, 20.0], [0.5, 20.0]])
    membership = {"A": [Interval("2015-01-01", None)], "B": [Interval("2015-01-01", None)]}
    opens = closes.copy()
    bars = Bars(np.array(dates), opens, opens, opens, closes, np.ones_like(opens), ("A", "B"), None)
    member = member_mask(membership, bars.symbols, bars.dates)
    low = low_price_member_mask(closes, dates, member)
    assert low[:, 0].tolist() == [True, False, False]  # the 2016 row is judged by SIP rules
    mask = pit_mask(membership, bars, excluded=["B"], dead=low)
    assert mask.tolist() == [[False, False], [True, False], [True, False]]


# calendar --------------------------------------------------------------------------------


def test_session_dates_drop_weekends_and_stray_holiday_rows():
    days = _weekdays("2004-06-01", "2004-07-15")
    counts = {d: 100 for d in days}
    counts["2004-06-11"] = 2  # Reagan funeral closure: two stray rows
    counts["2004-07-05"] = 1  # Independence Day observed
    counts["2004-06-12"] = 3  # a Saturday row
    kept = session_dates(counts)
    assert "2004-06-11" not in kept and "2004-07-05" not in kept and "2004-06-12" not in kept
    assert len(kept) == len(days) - 2


# fold years and causality ----------------------------------------------------------------


def test_fold_years_after_2022_are_refused():
    dates = _weekdays("2021-01-04", "2022-03-31")
    opens = np.full((len(dates), 2), 10.0)
    bars = Bars(dates, opens, opens, opens, opens, opens, ("A", "B"), None)
    picks = np.zeros(opens.shape, bool)
    with pytest.raises(ValueError, match="fold years"):
        evaluate_variant(bars, np.array([5.0, 5.0]), picks, hold=21, years=(2022, 2023))
    folds, _, _ = evaluate_variant(bars, np.array([5.0, 5.0]), picks, hold=21, years=(2021,))
    assert list(folds) == [2021]


def test_momentum_on_the_stitched_panel_never_reads_future_closes():
    dates = _weekdays("2015-01-02", "2016-06-30")
    closes = np.column_stack([_walk(len(dates), s) for s in range(12)])
    bars = Bars(
        dates, closes, closes, closes, closes, np.ones_like(closes), tuple("ABCDEFGHIJKL"), None
    )
    params = {"lookback": 126, "skip": 21, "top": 3}
    base = momentum(bars, params)
    cut = int(np.flatnonzero(dates == "2016-01-04")[0])
    changed = closes.copy()
    changed[cut:] *= np.random.default_rng(7).uniform(0.5, 2.0, changed[cut:].shape)
    moved = momentum(bars._replace(closes=changed), params)
    assert np.array_equal(base[: cut + 1], moved[: cut + 1])  # row d uses closes up to d-1


def test_plan_has_two_trials_with_the_preregistered_configs():
    plan = script.variant_plan()
    trials = [config for _, config, _, _ in plan if not config.get("control")]
    assert trials == [
        {
            "method": "long_history",
            "rule": "momentum-126-21-top10-h21-pit-long",
            "top": 10,
            "hold": 21,
            "universe": "sp500-pit-2001-2022",
        },
        {
            "method": "long_history",
            "rule": "momentum-126-21-top25-h63-pit-long",
            "top": 25,
            "hold": 63,
            "universe": "sp500-pit-2001-2022",
        },
    ]
    assert len(trials) == script.EXPECTED
    assert len({name for name, _, _, _ in plan}) == len(plan)
    years = {name: y for name, _, _, y in plan}
    assert years["control-2001-2015-momentum-126-21-top10-h21-pit-long"] == tuple(range(2001, 2016))
    assert script.build_parser().parse_args(["summarize"]).record is None


def test_manifest_is_json_serialisable():
    json.dumps({"licence": script.LICENCE})


def test_overlap_check_aligns_a_spin_off_step_and_stitches_at_the_seam_ratio():
    dates = _weekdays("2016-01-04", "2017-11-10")
    kaggle = _series(dates, _walk(len(dates), 21))
    ratio = np.where(dates < "2016-07-05", 0.63, 0.83)  # DHR-like Fortive spin-off step
    result = overlap_check(kaggle, _series(dates, kaggle.c * ratio))
    assert result.passed and result.steps == 1 and result.scale == pytest.approx(0.63)
    glitch = kaggle.c * 2.0
    glitch[100] *= 1.3  # a one-day bad print: two steps, the day counts as outside
    result = overlap_check(kaggle, _series(dates, glitch))
    assert result.passed and result.steps == 2 and result.share_within < 1.0
    wobble = kaggle.c * np.exp(np.random.default_rng(5).normal(0, 0.02, len(dates)))
    result = overlap_check(kaggle, _series(dates, wobble))
    assert not result.passed and result.steps > 3

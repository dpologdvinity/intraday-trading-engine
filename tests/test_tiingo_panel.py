"""Tests for `hft.ml.tiingo_panel`: filtered Tiingo reads, seam ratio, stitching, and the
traded-price factor that `load_bars` derives from the stitched `1DayRaw` rows (synthetic)."""

from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ideas.harness import load_bars
from hft.ml import tiingo_panel as tp
from hft.ml.long_history import OverlapResult, Series, write_symbol
from hft.ml.tiingo import PRICE_SCHEMA


def _tiingo_file(path, days, raw_close, adj_close):
    n = len(days)
    cols = {"date": pa.array([date.fromisoformat(d) for d in days], pa.date32())}
    for name, value in (("open", raw_close), ("high", raw_close), ("low", raw_close)):
        cols[name] = pa.array(np.asarray(value, float))
    cols["close"] = pa.array(np.asarray(raw_close, float))
    cols["volume"] = pa.array(np.full(n, 1000.0))
    for name in ("adjOpen", "adjHigh", "adjLow", "adjClose"):
        cols[name] = pa.array(np.asarray(adj_close, float))
    cols["adjVolume"] = pa.array(np.full(n, 2000.0))
    cols["divCash"] = pa.array(np.zeros(n))
    cols["splitFactor"] = pa.array(np.ones(n))
    pq.write_table(pa.table(cols, schema=PRICE_SCHEMA), path)


def test_read_tiingo_filters_dates_and_bad_rows(tmp_path):
    path = tmp_path / "X.parquet"
    days = ["2015-12-30", "2015-12-31", "2016-01-04", "2023-01-03"]
    _tiingo_file(path, days, [10.0, -1.0, 11.0, 99.0], [5.0, 5.0, 5.5, 50.0])
    adj, raw = tp.read_tiingo(path, "2015-01-01", tp.DEV_END)
    assert adj.dates.tolist() == ["2015-12-30", "2016-01-04"]  # negative raw row dropped
    assert raw.c.tolist() == [10.0, 11.0] and adj.c.tolist() == [5.0, 5.5]
    assert adj.v.tolist() == [2000.0, 2000.0] and raw.v.tolist() == [1000.0, 1000.0]
    with pytest.raises(ValueError):
        tp.read_tiingo(path, "2015-01-01", "2023-12-31")


def _series(days, close, scale=1.0):
    c = np.asarray(close, float) * scale
    return Series(np.array(days, "U10"), c, c, c, c, np.full(len(days), 100.0))


def test_seam_ratio_uses_the_first_common_sessions():
    days = [f"2016-01-{d:02d}" for d in range(4, 30)]
    tiingo = _series(days, np.full(len(days), 10.0))
    sip = _series(days, np.r_[np.full(20, 20.0), np.full(len(days) - 20, 30.0)])
    assert tp.seam_ratio(tiingo, sip) == 2.0
    assert np.isnan(tp.seam_ratio(tiingo, _series([], [])))


def test_stitch_scales_adjusted_keeps_raw_and_appends_sip():
    early = ["2015-12-30", "2015-12-31"]
    adj, raw = _series(early, [5.0, 6.0]), _series(early, [10.0, 12.0])
    sip = _series(["2016-01-04", "2016-01-05"], [13.0, 14.0])
    sip_raw = _series(["2016-01-05"], [28.0])
    out = tp.stitch_tiingo(adj, raw, sip, sip_raw, scale=2.0)
    assert out.adjusted.dates.tolist() == [*early, "2016-01-04", "2016-01-05"]
    assert out.adjusted.c.tolist() == [10.0, 12.0, 13.0, 14.0]
    assert out.raw.c[:2].tolist() == [10.0, 12.0]
    assert np.isnan(out.raw.c[2]) and out.raw.c[3] == 28.0
    assert out.sources == {"tiingo": early, "sip": ["2016-01-04", "2016-01-05"]}
    only = tp.stitch_tiingo(adj, raw, None, None, scale=1.0)
    assert only.adjusted.dates.tolist() == early and "sip" not in only.sources


def test_load_bars_recovers_the_raw_traded_price(tmp_path):
    early = ["2015-12-30", "2015-12-31"]
    adj, raw = _series(early, [5.0, 6.0]), _series(early, [10.0, 12.0])
    stitched = tp.stitch_tiingo(adj, raw, None, None, scale=1.5)
    write_symbol(tmp_path, "XYZ", stitched, None)
    bars = load_bars(tmp_path, ["XYZ"], "development")
    traded = bars.opens[:, 0] * bars.factors[:, 0]
    assert np.allclose(bars.opens[:, 0], [7.5, 9.0])  # adjusted x seam ratio
    assert np.allclose(traded, [10.0, 12.0])  # the raw Tiingo price


def test_on_sessions_drops_stray_rows():
    s = _series(["2015-12-24", "2015-12-25", "2015-12-28"], [1.0, 2.0, 3.0])
    kept = tp.on_sessions(s, np.array(["2015-12-24", "2015-12-28"]))
    assert kept.dates.tolist() == ["2015-12-24", "2015-12-28"]


def test_overlap_rule_ignores_the_step_count():
    assert tp.overlap_passes(OverlapResult(1762, 0.998, 1.0, False, steps=6))
    assert not tp.overlap_passes(OverlapResult(1762, 0.90, 1.0, True, steps=1))
    assert not tp.overlap_passes(OverlapResult(99, 1.0, 1.0, True, steps=0))


def test_seam_check_flags_an_unstable_seam():
    days = [f"2016-01-{d:02d}" for d in range(4, 30)]
    tiingo = _series(days, np.full(len(days), 10.0))
    # No level holds a majority of the 20 seam sessions (APTV-like): not established.
    bad = np.r_[np.full(6, 36.0), np.full(6, 20.0), np.full(len(days) - 12, 8.5)]
    ratio, share = tp.seam_check(tiingo, _series(days, bad))
    assert ratio == 2.0 and share == 0.3 and share < tp.SEAM_MAJORITY
    noisy = np.r_[np.full(4, 30.0), np.full(len(days) - 4, 10.0)]  # 4 outliers of 20
    ratio, share = tp.seam_check(tiingo, _series(days, noisy))
    assert ratio == 1.0 and share == 0.8

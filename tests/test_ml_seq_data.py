"""Tests for `hft.ml.seq_data`: minute inputs, round-trip costs, net targets, windows."""

import json
from datetime import UTC, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml import seq_data
from hft.ml.download import SCHEMA
from hft.ml.fills import SLIPPAGE_BPS, half_spread_bps
from hft.ml.seq_data import (
    SymbolMinutes,
    decision_minutes,
    gather_windows,
    load_symbol_minutes,
    net_target,
    sample_training_points,
    session_rows,
)
from hft.ml.sleeve_search import universe_half_spreads, universe_symbols

NS = 1_000_000_000
MINUTES = 390


def _synthetic(rt_cost=4.0):
    """3 sessions x 390 minutes; the open of minute m is 100 + m / 10 (rising)."""
    opens = np.tile(100 + np.arange(MINUTES) / 10, (3, 1)).astype(np.float32)
    channels = np.zeros((3, MINUTES, 5), np.float32)
    for r in range(3):
        channels[r] = r + 1  # session r is filled with the value r + 1
    last_minute = np.full(3, 380)
    return SymbolMinutes(
        "AAA",
        np.array(["2019-01-02", "2019-01-03", "2020-01-02"]),
        opens,
        channels,
        last_minute,
        np.full(3, rt_cost, np.float32),
    )


def test_load_symbol_minutes_refuses_holdout_and_reserved_sessions(tmp_path, monkeypatch):
    symbol = universe_symbols()[0]
    days = [("2022-12-29", 2022), ("2023-01-03", 2023)]
    calendar, rows = [], []
    for day, _ in days:
        y, m, d = map(int, day.split("-"))
        open_ns = int(datetime(y, m, d, 14, 30, tzinfo=UTC).timestamp()) * NS
        calendar.append(
            {"session_id": day, "open_ns": open_ns, "close_ns": open_ns + 390 * 60 * NS}
        )
        for minute in range(5):
            price = 50.0 + minute
            rows.append(
                {
                    "t": open_ns + minute * 60 * NS,
                    "o": price,
                    "h": price,
                    "l": price,
                    "c": price,
                    "v": 1000.0,
                    "vw": price,
                    "n": 1,
                }
            )
    (tmp_path / "calendar.json").write_text(json.dumps(calendar))
    for day, year in days:
        part = [r for r in rows if datetime.fromtimestamp(r["t"] / NS, UTC).year == year]
        folder = tmp_path / "1Min" / symbol
        folder.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(part, schema=SCHEMA), folder / f"{year}.parquet")

    # A normal call caps at last_year: the 2023 file is never opened or returned.
    sm = load_symbol_minutes(tmp_path, symbol, last_year=2022)
    assert list(sm.dates) == ["2022-12-29"]
    assert sm.open.shape == (1, MINUTES) and sm.channels.shape == (1, MINUTES, 5)
    traded = 50.0  # no 1DayRaw: factor 1.0
    expected = 2 * (half_spread_bps(universe_half_spreads([symbol])[0], traded) + SLIPPAGE_BPS)
    assert sm.rt_cost_bp[0] == pytest.approx(expected, rel=1e-5)
    assert sm.factor_fallbacks == 1  # the one traded session has no 1DayRaw factor

    # Raising last_year past the holdout start must refuse before opening any file.
    monkeypatch.setattr(seq_data, "minute_store", lambda *a, **k: pytest.fail("opened"))
    with pytest.raises(ValueError, match="holdout"):
        load_symbol_minutes(tmp_path, symbol, last_year=2023)
    monkeypatch.undo()
    monkeypatch.setattr(seq_data, "reserved_final_sessions", lambda: {(symbol, "2022-12-29")})
    with pytest.raises(ValueError, match="reserved"):
        load_symbol_minutes(tmp_path, symbol, last_year=2022)


def test_decision_minutes_stop_before_last_minute_minus_horizon():
    got = decision_minutes(380, 30)
    assert got[0] == 4 and (np.diff(got) == 5).all()
    assert got[-1] == 344 and got[-1] <= 380 - 30 - 5 < got[-1] + 5
    assert len(decision_minutes(20, 30)) == 0


def test_net_target_subtracts_round_trip_cost_on_traded_price():
    sm = _synthetic(rt_cost=4.0)
    m, h = 9, 30
    gross = 1e4 * np.log(float(sm.open[0, m + 1 + h]) / float(sm.open[0, m + 1]))
    assert net_target(sm, 0, m, h) == pytest.approx(gross - 4.0, rel=1e-5)


def test_net_target_is_nan_when_exit_open_is_missing_or_past_the_session():
    sm = _synthetic()
    sm.open[0, 40] = np.nan  # exit open for m=9, H=30 is minute 9 + 1 + 30
    sm.open[1, 10] = np.nan  # entry open for m=9
    assert np.isnan(net_target(sm, 0, 9, 30))
    assert np.isnan(net_target(sm, 1, 9, 30))
    assert np.isfinite(net_target(sm, 2, 9, 30))
    assert np.isnan(net_target(sm, 2, 350, 30))  # 351 + 30 > last_minute 380


def test_gather_windows_zero_pads_and_never_crosses_sessions():
    sm = _synthetic()
    sm.channels[1, 3, 2] = np.nan
    rows, minutes = np.array([0, 1, 2]), np.array([4, 4, 200])
    x = gather_windows(sm.channels, rows, minutes, lookback=10)
    assert x.shape == (3, 10, 5) and x.dtype == np.float32
    # Minute 4 with lookback 10: five zero-padded steps, then minutes 0..4 of the same row.
    assert (x[0, :5] == 0).all() and (x[0, 5:] == 1).all()
    assert (x[1, :5] == 0).all()  # never the previous session's bars
    assert x[1, 8, 2] == 0 and not np.isnan(x).any()  # NaN replaced by zero
    assert (x[2] == 3).all()  # full window inside session 2


def test_gather_windows_right_edge_is_the_decision_minute():
    channels = np.tile(np.arange(MINUTES, dtype=np.float32)[None, :, None], (2, 1, 5))
    minutes = np.array([4, 200])
    x = gather_windows(channels, np.array([0, 1]), minutes, lookback=10)
    for i, m in enumerate(minutes):
        assert (x[i, -1] == m).all()  # last step is minute m itself
        assert x[i].max() <= m  # nothing after the decision minute
    assert x[1, 0, 0] == 191  # first step is m - lookback + 1


def test_sample_training_points_drops_nan_targets_and_respects_per_session():
    sm = _synthetic()
    sm.open[0, 60:120] = np.nan  # many NaN targets in session 0
    rng = np.random.default_rng(0)
    rows, minutes, y = sample_training_points(sm, np.array([0, 1]), 30, 6, rng)
    assert len(rows) == len(minutes) == len(y) <= 12
    assert not np.isnan(y).any()
    assert np.bincount(rows, minlength=2).max() <= 6 and (np.bincount(rows) == 6).all()
    assert all(np.isfinite(net_target(sm, r, m, 30)) for r, m in zip(rows, minutes, strict=True))
    assert session_rows(sm.dates, 2019, 2019).tolist() == [0, 1]
    assert session_rows(sm.dates, 2020, 2022).tolist() == [2]

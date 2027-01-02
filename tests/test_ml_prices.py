"""Tests for `hft.ml.prices`: adjustment factors (traded price over adjusted price)."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml.download import SCHEMA
from hft.ml.features import MinuteData
from hft.ml.fills import half_spread_bps
from hft.ml.prices import (
    adjustment_factors,
    basis_mismatch,
    minute_session_factors,
    session_factors,
    traded_price,
)


def _write(root: Path, timeframe: str, symbol: str, dates: list[str], close: list[float]) -> None:
    """Daily bars stamped 05:00 UTC (the same New York date all year), one file per year."""
    folder = root / timeframe / symbol
    folder.mkdir(parents=True, exist_ok=True)
    day = np.array(dates, dtype="datetime64[D]")
    stamps = (day.astype("datetime64[s]").astype("int64") + 5 * 3600) * 1_000_000_000
    price = np.asarray(close, dtype=float)
    years = day.astype("datetime64[Y]").astype(int) + 1970
    for year in sorted(set(years)):
        keep = years == year
        table = pa.table(
            {
                "t": stamps[keep],
                "o": price[keep],
                "h": price[keep],
                "l": price[keep],
                "c": price[keep],
                "v": np.full(keep.sum(), 1000.0),
                "vw": price[keep],
                "n": np.full(keep.sum(), 10, dtype="int64"),
            },
            schema=SCHEMA,
        )
        pq.write_table(table, folder / f"{year}.parquet")


DATES = ["2016-01-04", "2016-01-05", "2017-01-03", "2017-01-04"]


def test_factor_is_raw_over_adjusted_close(tmp_path):
    adjusted = np.array([[25.0], [25.0], [30.0], [31.0]])
    _write(tmp_path, "1DayRaw", "AAA", DATES, [100.0, 100.0, 30.0, 31.0])  # 4:1 split in 2016-17
    factors, fallback = adjustment_factors(
        tmp_path, ["AAA"], np.array(DATES), adjusted, until_year=2022
    )
    assert factors.shape == (4, 1) and factors.dtype == np.float64
    np.testing.assert_allclose(factors[:, 0], [4.0, 4.0, 1.0, 1.0])
    assert fallback == {"AAA": 0}


def test_missing_raw_row_borrows_previous_session_only(tmp_path):
    adjusted = np.array([[25.0], [25.0], [30.0], [31.0]])
    # Raw is missing the second and the first sessions' neighbours: rows 1 and 3 are absent.
    _write(tmp_path, "1DayRaw", "AAA", [DATES[0], DATES[2]], [100.0, 30.0])
    factors, fallback = adjustment_factors(
        tmp_path, ["AAA"], np.array(DATES), adjusted, until_year=2022
    )
    np.testing.assert_allclose(factors[:, 0], [4.0, 4.0, 1.0, 1.0])  # never the next session
    assert fallback == {"AAA": 2}
    # A missing first row gets 1.0, not the next session's factor.
    _write(tmp_path, "1DayRaw", "BBB", DATES[1:], [100.0, 30.0, 31.0])
    factors, fallback = adjustment_factors(
        tmp_path, ["BBB"], np.array(DATES), adjusted, until_year=2022
    )
    np.testing.assert_allclose(factors[:, 0], [1.0, 4.0, 1.0, 1.0])
    assert fallback == {"BBB": 1}


def test_symbol_without_raw_file_gets_one_and_is_counted(tmp_path):
    adjusted = np.full((4, 2), 10.0)
    _write(tmp_path, "1DayRaw", "AAA", DATES, [20.0] * 4)
    factors, fallback = adjustment_factors(
        tmp_path, ["AAA", "NEW"], np.array(DATES), adjusted, until_year=2022
    )
    np.testing.assert_allclose(factors, [[2.0, 1.0]] * 4)
    assert fallback == {"AAA": 0, "NEW": 4}


def test_unusable_rows_fall_back(tmp_path):
    adjusted = np.array([[25.0], [np.nan], [30.0], [0.0]])  # NaN and zero adjusted closes
    _write(tmp_path, "1DayRaw", "AAA", DATES, [100.0, 100.0, 30.0, 31.0])
    factors, fallback = adjustment_factors(
        tmp_path, ["AAA"], np.array(DATES), adjusted, until_year=2022
    )
    np.testing.assert_allclose(factors[:, 0], [4.0, 4.0, 1.0, 1.0])
    # Only the zero close counts: the NaN row has no bar, so it is never traded or costed.
    assert fallback == {"AAA": 1}


def test_sessions_without_an_adjusted_bar_are_not_fallbacks(tmp_path):
    adjusted = np.array([[np.nan], [np.nan], [30.0], [31.0]])  # listed in 2017
    factors, fallback = adjustment_factors(
        tmp_path, ["LATE"], np.array(DATES), adjusted, until_year=2022
    )
    np.testing.assert_allclose(factors[:, 0], 1.0)
    assert fallback == {"LATE": 2}  # the two traded sessions, not the two before listing


def test_factors_never_open_files_after_until_year(tmp_path):
    adjusted = np.full((4, 1), 25.0)
    _write(tmp_path, "1DayRaw", "AAA", DATES, [100.0] * 4)
    (tmp_path / "1DayRaw" / "AAA" / "2025.parquet").write_bytes(b"not a parquet file")
    factors, _ = adjustment_factors(tmp_path, ["AAA"], np.array(DATES), adjusted, until_year=2022)
    np.testing.assert_allclose(factors[:, 0], 4.0)  # would raise if 2025 were opened


def test_traded_price_identity_without_factors():
    adjusted = np.array([[1.0, 2.0], [3.0, np.nan]])
    assert traded_price(adjusted, None) is adjusted
    np.testing.assert_allclose(
        traded_price(adjusted, np.array([[4.0, 1.0], [1.0, 2.0]])), [[4.0, 2.0], [3.0, np.nan]]
    )
    np.testing.assert_allclose(traded_price(np.array([1.0, 2.0]), np.array([4.0, 0.5])), [4.0, 1.0])


def test_shape_mismatch_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="adjusted_closes"):
        adjustment_factors(tmp_path, ["AAA"], np.array(DATES), np.ones((3, 1)), until_year=2022)


def _minute(dates: list[str], close: list[float], *, last_close: bool = True) -> MinuteData:
    """A flat minute store: every minute of session d opens and closes at `close[d]`."""
    price = np.asarray(close, dtype=float)
    opens = np.repeat(price[:, None], 390, axis=1).astype(np.float32)
    return MinuteData(
        dates=np.array(dates, dtype="datetime64[D]"),
        open=opens,
        valid=np.isfinite(opens),
        last_minute=np.full(len(dates), 385),
        channels=np.zeros((*opens.shape, 5), np.float32),
        last_close=price if last_close else None,
    )


def test_minute_factor_uses_the_minute_series_own_basis(tmp_path):
    # As SNDK on real data: 1Day was re-adjusted for a later 8:1 split, while the minute
    # bars were downloaded before it and still carry traded prices, 8x the daily closes.
    adjusted = [12.5, 12.5, 12.5, 12.5]
    _write(tmp_path, "1Day", "AAA", DATES, adjusted)
    _write(tmp_path, "1DayRaw", "AAA", DATES, [100.0] * 4)
    minute = _minute(DATES, [100.0] * 4)
    daily = session_factors(tmp_path, ["AAA"], np.array(DATES), log=None)[:, 0]
    factors = minute_session_factors(tmp_path, "AAA", minute, log=None)
    assert factors.shape == (4,) and factors.dtype == np.float64
    np.testing.assert_allclose(factors, 1.0)  # the minute series is already traded
    for d in range(4):
        daily_floor = half_spread_bps(0.0, adjusted[d] * daily[d])
        minute_floor = half_spread_bps(0.0, float(minute.open[d, 0]) * factors[d])
        assert minute_floor == pytest.approx(daily_floor)  # the factor compensates
    # The daily factor (8) on minute prices would price the floor at $800, not $100.
    assert half_spread_bps(0.0, 100.0 * daily[0]) != pytest.approx(daily_floor)


def test_minute_factor_without_last_close_uses_last_valid_open(tmp_path):
    _write(tmp_path, "1DayRaw", "AAA", DATES, [100.0, 100.0, 30.0, 31.0])
    minute = _minute(DATES, [25.0, 25.0, 30.0, 31.0], last_close=False)
    minute.valid[0, 300:] = False  # the last valid minute of session 0 is 299
    minute.open[0, 299] = 20.0
    factors = minute_session_factors(tmp_path, "AAA", minute, log=None)
    np.testing.assert_allclose(factors, [5.0, 4.0, 1.0, 1.0])


def test_minute_factor_borrows_earlier_sessions_only(tmp_path):
    _write(tmp_path, "1DayRaw", "AAA", [DATES[1], DATES[3]], [100.0, 31.0])
    minute = _minute(DATES, [25.0, 25.0, 30.0, 31.0])
    lines = []
    factors = minute_session_factors(tmp_path, "AAA", minute, log=lines.append)
    np.testing.assert_allclose(factors, [1.0, 4.0, 4.0, 1.0])  # 1.0 before any raw row
    assert len(lines) == 1 and "AAA" in lines[0] and "2 of 4" in lines[0]
    # A symbol without `1DayRaw` keeps its minute prices (factor 1.0 throughout).
    np.testing.assert_allclose(minute_session_factors(tmp_path, "NEW", minute, log=None), 1.0)


def test_basis_mismatch_is_the_median_relative_gap():
    minute = np.array([8.0, 8.0, 8.0, np.nan, 1.0])
    daily = np.array([1.0, 1.0, 1.0, 1.0, 0.0])  # unusable pairs are skipped
    assert basis_mismatch(minute, daily) == pytest.approx(7.0)
    assert basis_mismatch(np.array([1.001, 0.999]), np.array([1.0, 1.0])) == pytest.approx(1e-3)
    assert np.isnan(basis_mismatch(np.array([np.nan]), np.array([1.0])))


def test_basis_warning_fires_once_for_a_mismatched_symbol_only(tmp_path):
    for name in ("OFF", "OK"):
        _write(tmp_path, "1Day", name, DATES, [12.5] * 4)
        _write(tmp_path, "1DayRaw", name, DATES, [100.0] * 4)
    lines = []
    minute_session_factors(tmp_path, "OFF", _minute(DATES, [100.0] * 4), log=lines.append)
    minute_session_factors(tmp_path, "OK", _minute(DATES, [12.52] * 4), log=lines.append)
    assert len(lines) == 1  # 8x apart warns once; 0.16% apart is within tolerance
    assert lines[0].startswith("cost floor: OFF") and "basis" in lines[0]

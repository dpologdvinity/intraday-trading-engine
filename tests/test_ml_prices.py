"""Tests for `hft.ml.prices`: adjustment factors (traded price over adjusted price)."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from hft.ml.download import SCHEMA
from hft.ml.prices import adjustment_factors, traded_price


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

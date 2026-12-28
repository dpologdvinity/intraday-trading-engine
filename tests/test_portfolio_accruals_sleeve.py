"""Tests for the low-accruals sleeve and its point-in-time factor source (synthetic data)."""

import math

import numpy as np

from hft.ideas.signals import Bars
from hft.ml.fundamentals import FiscalYear
from hft.portfolio.factors import FactorSource
from hft.portfolio.sleeve import Horizon, SleeveView
from hft.portfolio.sleeves.accruals import AccrualsSleeve

ROWS = 90
NAN = math.nan


def _bars(symbols: int, rows: int = ROWS) -> Bars:
    days = np.arange(
        np.datetime64("2023-01-02"), np.datetime64("2023-01-02") + np.timedelta64(rows * 2, "D")
    )
    dates = np.array([str(d) for d in days[np.is_busday(days)][:rows]])
    closes = np.full((rows, symbols), 100.0)
    return Bars(
        dates=dates,
        opens=closes.copy(),
        highs=closes.copy(),
        lows=closes.copy(),
        closes=closes,
        volumes=np.ones_like(closes),
        symbols=tuple(f"S{i}" for i in range(symbols)),
    )


def _year(accrual: float, filed: str = "2022-12-01") -> FiscalYear:
    """Fiscal year with accruals = accrual / 100 (assets 100, cfo 0)."""
    values = {
        "revenue": NAN,
        "cogs": NAN,
        "gross_profit": NAN,
        "assets": 100.0,
        "net_income": accrual,
        "cfo": 0.0,
    }
    return FiscalYear("2022-09-30", filed, "0001", values, 90.0)


def _source(count: int, filed: str = "2022-12-01") -> FactorSource:
    return FactorSource({f"S{i}": [_year(float(i), filed)] for i in range(count)})


def _month_starts(bars: Bars) -> list[int]:
    return [r for r in range(1, len(bars.dates)) if bars.dates[r][:7] != bars.dates[r - 1][:7]]


def test_targets_only_on_month_start():
    bars = _bars(30)
    sleeve = AccrualsSleeve(_source(30))
    starts = set(_month_starts(bars))
    assert sleeve.horizon is Horizon.WEEKS and sleeve.hold == 21 and sleeve.name == "accruals"
    for row in range(ROWS):
        targets = sleeve.targets(SleeveView(bars, row))
        if row in starts:
            assert targets
        elif row != 0:
            assert targets == []


def test_top_25_equal_weight_low_accruals_first():
    bars = _bars(30)
    sleeve = AccrualsSleeve(_source(30), edge_bps=7.0)
    targets = sleeve.targets(SleeveView(bars, _month_starts(bars)[0]))
    assert [t.symbol for t in targets] == [f"S{i}" for i in range(25)]
    assert all(t.weight == 1 / 25 and t.expected_edge_bps == 7.0 for t in targets)


def test_month_start_ranks_when_at_least_five_names():
    bars = _bars(5)
    targets = AccrualsSleeve(_source(5)).targets(SleeveView(bars, _month_starts(bars)[0]))
    assert len(targets) == 5
    assert abs(sum(t.weight for t in targets) - 1) < 1e-12


def test_fewer_than_five_names_falls_back():
    bars = _bars(30)
    first, second = _month_starts(bars)[:2]
    four = FactorSource({f"S{i}": [_year(float(i))] for i in range(4)})
    # 4 ranked names is below the ranking floor: nothing ranked, no history -> [].
    assert AccrualsSleeve(four).targets(SleeveView(bars, first)) == []
    sleeve = AccrualsSleeve(_source(30))
    kept = sleeve.targets(SleeveView(bars, first))
    sleeve.replace_source(four)
    assert sleeve.targets(SleeveView(bars, second)) == kept


def test_falls_back_to_previous_month_when_nothing_ranked():
    bars = _bars(30)
    first, second = _month_starts(bars)[:2]
    # Nothing is ever ranked: no previous targets, so the sleeve holds nothing.
    assert AccrualsSleeve(FactorSource({})).targets(SleeveView(bars, first)) == []
    # Rank in the first month, then nothing is ranked in the second: repeat the first.
    sleeve = AccrualsSleeve(_source(30))
    kept = sleeve.targets(SleeveView(bars, first))
    assert kept
    sleeve.replace_source(FactorSource({}))
    assert sleeve.targets(SleeveView(bars, second)) == kept


def test_point_in_time_second_session_rule_through_source():
    bars = _bars(30)
    row = _month_starts(bars)[0]
    on_time = _source(30, filed=bars.dates[row - 2])  # usable from row
    late = _source(30, filed=bars.dates[row - 1])  # usable from row + 1
    assert AccrualsSleeve(on_time).targets(SleeveView(bars, row))
    assert AccrualsSleeve(late).targets(SleeveView(bars, row)) == []
    matrix = late.matrix(bars.dates, bars.symbols, "accruals")
    assert np.isnan(matrix[row]).all() and np.isfinite(matrix[row + 1]).all()


def test_from_json_roundtrip(tmp_path):
    import json

    source = _source(6)
    path = tmp_path / "fiscal-tables.json"
    path.write_text(json.dumps({s: [y._asdict() for y in ys] for s, ys in source.tables.items()}))
    loaded = FactorSource.from_json(path)
    bars = _bars(6)
    np.testing.assert_array_equal(
        loaded.matrix(bars.dates, bars.symbols, "accruals"),
        source.matrix(bars.dates, bars.symbols, "accruals"),
    )


def test_from_cache_skips_symbols_without_cik_or_facts(tmp_path):
    source = FactorSource.from_cache(tmp_path, ["A", "B"], {"B": 123})
    assert source.tables == {}

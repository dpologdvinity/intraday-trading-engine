"""Tests for the portfolio sleeve interface, edge gate, momentum and fallback sleeves."""

import numpy as np
import pytest

from hft.ideas.signals import Bars
from hft.portfolio.sleeve import (
    Horizon,
    Sleeve,
    SleeveView,
    Target,
    edge_gate,
    round_trip_cost_bps,
)
from hft.portfolio.sleeves.fallback import FallbackSleeve
from hft.portfolio.sleeves.momentum import MOMENTUM_EDGE_BPS, MomentumSleeve


def _bars(closes: np.ndarray, start: str = "2023-01-02") -> Bars:
    """Business-day bars; opens equal closes, symbols named S0, S1, ..."""
    rows, count = closes.shape
    days = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(rows * 2, "D"))
    dates = np.array([str(d) for d in days[np.is_busday(days)][:rows]])
    return Bars(
        dates=dates,
        opens=closes.copy(),
        highs=closes.copy(),
        lows=closes.copy(),
        closes=closes,
        volumes=np.ones_like(closes),
        symbols=tuple(f"S{i}" for i in range(count)),
    )


def _first_rows_of_month(dates: np.ndarray) -> list[int]:
    return [r for r in range(1, len(dates)) if dates[r][:7] != dates[r - 1][:7]]


def _trending(rows: int, symbols: int, slope: float) -> np.ndarray:
    base = np.linspace(100.0, 100.0 * (1 + slope), rows)[:, None]
    return base * (1 + 0.01 * np.arange(symbols))[None, :]


def test_edge_gate_drops_targets_below_k_times_cost():
    assert round_trip_cost_bps(4.0, 100.0) == pytest.approx(10.0)
    targets = [Target("LOW", 0.5, 15.0), Target("HIGH", 0.5, 25.0)]
    kept = edge_gate(targets, {"LOW": 100.0, "HIGH": 100.0}, {"LOW": 4.0, "HIGH": 4.0}, k=2.0)
    assert [t.symbol for t in kept] == ["HIGH"]


def test_edge_gate_drops_targets_missing_price_or_half_spread():
    targets = [Target("A", 0.5, 1e6), Target("B", 0.5, 1e6)]
    assert edge_gate(targets, {"A": 100.0}, {"A": 4.0, "B": 4.0}) == [targets[0]]
    assert edge_gate(targets, {"A": 100.0, "B": 100.0}, {"B": 4.0}) == [targets[1]]


def test_round_trip_cost_applies_half_cent_floor():
    # price 2.0: half a cent is 25 bp, above the 0.5 bp estimate; plus 1 bp slippage.
    assert round_trip_cost_bps(0.5, 2.0) == pytest.approx(2 * (25.0 + 1.0))


def test_sleeve_view_exposes_only_history_up_to_row():
    bars = _bars(_trending(30, 2, 0.1))
    view = SleeveView(bars, 9)
    assert len(view.closes) == len(view.opens) == len(view.dates) == 10
    assert len(view.highs) == len(view.lows) == len(view.volumes) == 10
    assert view.closes[-1, 0] == bars.closes[9, 0]
    assert view.symbols == bars.symbols


def test_sleeves_satisfy_protocol_and_gate_flag():
    momentum, fallback = MomentumSleeve(), FallbackSleeve(half_spreads={"S0": 1.0})
    assert isinstance(momentum, Sleeve) and isinstance(fallback, Sleeve)
    assert momentum.horizon is Horizon.WEEKS and momentum.hold == 21
    assert not getattr(momentum, "exempt_from_edge_gate", False)
    assert fallback.exempt_from_edge_gate is True and fallback.expected_edge_bps == 0.0


def test_momentum_sleeve_targets_on_first_row_of_month_only():
    rows = 420
    closes = _trending(rows, 12, 0.5) * (1 + 0.001 * np.arange(rows))[:, None]
    bars = _bars(closes)
    sleeve = MomentumSleeve(top=3)
    month_starts = set(_first_rows_of_month(bars.dates))
    hits = [r for r in range(rows) if sleeve.targets(SleeveView(bars, r))]
    assert hits and set(hits) <= month_starts
    # Rows that are not month starts always hold.
    for r in range(rows):
        if r not in month_starts:
            assert sleeve.targets(SleeveView(bars, r)) == []
    # Short history: not enough months for the 12-month lookback.
    assert sleeve.targets(SleeveView(bars, min(month_starts))) == []


def test_momentum_sleeve_weights_sum_to_one():
    rows = 420
    bars = _bars(_trending(rows, 12, 0.5))
    sleeve = MomentumSleeve(top=4)
    row = max(r for r in _first_rows_of_month(bars.dates))
    targets = sleeve.targets(SleeveView(bars, row))
    assert len(targets) == 4
    assert sum(t.weight for t in targets) == pytest.approx(1.0)
    assert all(t.expected_edge_bps == MOMENTUM_EDGE_BPS == 67.0 for t in targets)
    assert all(t.symbol in bars.symbols for t in targets)


def test_momentum_sleeve_ignores_the_future():
    rows = 420
    bars = _bars(_trending(rows, 12, 0.5))
    row = max(r for r in _first_rows_of_month(bars.dates))
    base = MomentumSleeve(top=3).targets(SleeveView(bars, row))
    scrambled = bars.closes.copy()
    scrambled[row + 1 :] = 1.0
    other = MomentumSleeve(top=3).targets(SleeveView(bars._replace(closes=scrambled), row))
    assert base == other


def _fallback_bars(rows: int, up: bool) -> Bars:
    slope = 0.5 if up else -0.4
    closes = _trending(rows, 6, slope)
    return _bars(closes)


def test_fallback_picks_lowest_spread_names_when_trend_up():
    bars = _fallback_bars(260, up=True)
    spreads = {"S0": 5.0, "S1": 1.0, "S2": 3.0, "S3": 2.0, "S4": 9.0, "S5": 4.0}
    sleeve = FallbackSleeve(names=3, trend_window=50, half_spreads=spreads)
    row = max(_first_rows_of_month(bars.dates))
    targets = sleeve.targets(SleeveView(bars, row))
    assert [t.symbol for t in targets] == ["S1", "S3", "S2"]
    assert sum(t.weight for t in targets) == pytest.approx(1.0)
    assert all(t.expected_edge_bps == 0.0 for t in targets)


def test_fallback_returns_cash_when_trend_down():
    bars = _fallback_bars(260, up=False)
    spreads = {f"S{i}": 1.0 + i for i in range(6)}
    sleeve = FallbackSleeve(names=3, trend_window=50, half_spreads=spreads)
    row = max(_first_rows_of_month(bars.dates))
    assert sleeve.targets(SleeveView(bars, row)) == []


def test_fallback_holds_on_non_month_start_rows():
    bars = _fallback_bars(260, up=True)
    spreads = {f"S{i}": 1.0 + i for i in range(6)}
    sleeve = FallbackSleeve(names=3, trend_window=50, half_spreads=spreads)
    starts = set(_first_rows_of_month(bars.dates))
    row = max(starts) + 1
    assert row not in starts
    assert sleeve.targets(SleeveView(bars, row)) == []


def test_fallback_returns_cash_with_short_history():
    bars = _fallback_bars(150, up=True)
    spreads = {f"S{i}": 1.0 + i for i in range(6)}
    sleeve = FallbackSleeve(names=3, trend_window=200, half_spreads=spreads)
    for row in _first_rows_of_month(bars.dates):
        assert sleeve.targets(SleeveView(bars, row)) == []


def test_fallback_skips_nan_symbols():
    bars = _fallback_bars(260, up=True)
    closes = bars.closes.copy()
    closes[-30:, 1] = np.nan  # S1: lowest spread, no valid close in the last month
    bars = bars._replace(closes=closes)
    spreads = {"S0": 5.0, "S1": 1.0, "S2": 3.0, "S3": 2.0, "S4": 9.0, "S5": 4.0}
    sleeve = FallbackSleeve(names=3, trend_window=50, half_spreads=spreads)
    row = max(_first_rows_of_month(bars.dates))
    assert row >= 230  # the NaN rows are in view at the last month start
    targets = sleeve.targets(SleeveView(bars, row))
    assert "S1" not in [t.symbol for t in targets]
    assert [t.symbol for t in targets] == ["S3", "S2", "S5"]

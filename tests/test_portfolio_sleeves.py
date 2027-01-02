"""Tests for the portfolio sleeve interface, edge gate, momentum and fallback sleeves."""

import numpy as np
import pytest
from split_bars import floor_bp, split_bars

from hft.ideas.signals import Bars
from hft.ml.prices import traded_price
from hft.portfolio.backtest import BacktestConfig, simulate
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


def test_fallback_decides_on_a_live_row_that_has_only_todays_open():
    """Live use appends today's row with opens only (`with_today_open`): the trend and the
    valid-close check then use closes through yesterday, not the empty row."""
    from hft.portfolio.live_bars import with_today_open

    bars = _fallback_bars(260, up=True)
    row = max(_first_rows_of_month(bars.dates))
    spreads = {"S0": 5.0, "S1": 1.0, "S2": 3.0, "S3": 2.0, "S4": 9.0, "S5": 4.0}
    sleeve = FallbackSleeve(names=3, trend_window=50, half_spreads=spreads)
    history = Bars(*(a[:row] if isinstance(a, np.ndarray) else a for a in bars))
    opens = dict(zip(bars.symbols, bars.opens[row], strict=True))
    live = with_today_open(history, opens, str(bars.dates[row]))
    targets = sleeve.targets(SleeveView(live, len(live.dates) - 1))
    assert [t.symbol for t in targets] == ["S1", "S3", "S2"]


class _Claim:
    """Test sleeve: S0 at full weight with a fixed claimed edge, after every close."""

    name = "claim"
    horizon = Horizon.DAYS
    hold = 1

    def __init__(self, edge: float):
        self.edge = edge

    def targets(self, view: SleeveView) -> list[Target]:
        return [Target("S0", 1.0, self.edge)]


def test_edge_gate_floor_uses_traded_price():
    bars = split_bars(rows=8, split_row=4)  # traded 100 before the split, adjusted 25
    traded, adjusted = 100.0, float(bars.closes[0, 0])
    cost_traded = round_trip_cost_bps(0.0, traded)  # 2 * (0.5 + 1) = 3 bp
    cost_adjusted = round_trip_cost_bps(0.0, adjusted)  # 2 * (2 + 1) = 6 bp
    assert cost_traded == pytest.approx(2 * (floor_bp(traded) + 1.0))
    claim = Target("S0", 1.0, 9.0)  # between k * 3 bp = 6 and k * 6 bp = 12
    assert 2.0 * cost_traded < claim.expected_edge_bps < 2.0 * cost_adjusted
    prices = dict(zip(bars.symbols, traded_price(bars.closes[0], bars.factors[0]), strict=True))
    assert edge_gate([claim], prices, {"S0": 0.0}, k=2.0) == [claim]
    assert edge_gate([claim], {"S0": adjusted}, {"S0": 0.0}, k=2.0) == []
    # The backtester prices the gate at the traded close, so the claim clears it before
    # the split; at the adjusted close it would have been gated out and never traded.
    spreads = {"S0": 0.0}
    fallback = FallbackSleeve(spreads, names=1, trend_window=100_000)
    config = BacktestConfig(first_allocation_rows=2)
    result = simulate(bars, [_Claim(claim.expected_edge_bps)], fallback, spreads, config)
    assert result.sleeve_daily["claim"][1] < 0.0  # bought at row 1's open: the entry cost
    unadjusted = simulate(
        bars._replace(factors=None), [_Claim(claim.expected_edge_bps)], fallback, spreads, config
    )
    assert np.all(unadjusted.sleeve_daily["claim"] == 0.0)


def _vol_setup():
    rows = 420
    rng = np.random.default_rng(3)
    closes = 100 * np.cumprod(1 + rng.normal(0.001, 0.02, (rows, 12)), axis=0)
    bars = _bars(closes)
    return bars, max(_first_rows_of_month(bars.dates))


def test_vol_target_none_is_byte_identical():
    bars, row = _vol_setup()
    assert MomentumSleeve(top=4, vol_target=None).targets(SleeveView(bars, row)) == MomentumSleeve(
        top=4
    ).targets(SleeveView(bars, row))


def test_vol_scale_uses_returns_through_the_decision_row_only():
    bars, row = _vol_setup()
    sleeve = MomentumSleeve(top=4, vol_target=0.05)
    base = sleeve.targets(SleeveView(bars, row))
    assert 0 < sum(t.weight for t in base) < 1.0  # high vol: scaled down
    after = bars.closes.copy()
    after[row + 1 :] *= 3.0
    assert (
        MomentumSleeve(top=4, vol_target=0.05).targets(SleeveView(bars._replace(closes=after), row))
        == base
    )
    now = bars.closes.copy()
    now[row] *= 1.2
    changed = MomentumSleeve(top=4, vol_target=0.05).targets(
        SleeveView(bars._replace(closes=now), row)
    )
    assert sum(t.weight for t in changed) != pytest.approx(sum(t.weight for t in base))


def test_vol_weights_sum_to_scale_and_cap_at_one():
    bars, row = _vol_setup()
    sleeve = MomentumSleeve(top=4, vol_target=0.05)
    targets = sleeve.targets(SleeveView(bars, row))
    scale = sleeve.scales[str(bars.dates[row])[:10]]
    assert sum(t.weight for t in targets) == pytest.approx(scale) and scale < 1.0
    big = MomentumSleeve(top=4, vol_target=50.0).targets(SleeveView(bars, row))
    assert sum(t.weight for t in big) == pytest.approx(1.0)


def test_vol_scale_is_one_with_short_history():
    bars, row = _vol_setup()
    sleeve = MomentumSleeve(top=4, vol_target=0.05, vol_window=10_000)
    assert sum(t.weight for t in sleeve.targets(SleeveView(bars, row))) == pytest.approx(1.0)


def _noisy(rows: int, symbols: int, seed: int = 3) -> np.ndarray:
    """Random-walk closes so every name has a distinct trailing return."""
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=(rows, symbols)), axis=0))


def test_momentum_lookback_mode_picks_the_harness_ranking():
    from hft.ideas.signals import _lookback_return

    rows = 420
    bars = _bars(_noisy(rows, 15))
    sleeve = MomentumSleeve(top=4, lookback=126, skip=21)
    score = _lookback_return(bars.closes, 126, 21)
    checked = 0
    for r in _first_rows_of_month(bars.dates):
        targets = sleeve.targets(SleeveView(bars, r))
        if r < 126 + 21:
            assert targets == []
            continue
        expected = list(np.argsort(-score[r + 1], kind="stable")[:4])  # harness row r + 1
        assert [t.symbol for t in targets] == [bars.symbols[i] for i in expected]
        assert all(t.weight == pytest.approx(0.25) for t in targets)
        assert all(t.expected_edge_bps == MOMENTUM_EDGE_BPS for t in targets)
        checked += 1
    assert checked >= 5


def test_momentum_lookback_mode_needs_lookback_plus_skip_rows_and_a_month_start():
    bars = _bars(_noisy(420, 12))
    sleeve = MomentumSleeve(top=3, lookback=126, skip=21)
    starts = _first_rows_of_month(bars.dates)
    short = [r for r in starts if r < 147]
    assert short and all(sleeve.targets(SleeveView(bars, r)) == [] for r in short)
    off_month = next(r for r in range(200, 400) if r not in set(starts))
    assert sleeve.targets(SleeveView(bars, off_month)) == []


def test_momentum_lookback_mode_ignores_the_future():
    bars = _bars(_noisy(420, 12))
    row = max(_first_rows_of_month(bars.dates))
    base = MomentumSleeve(top=3, lookback=126, skip=21).targets(SleeveView(bars, row))
    scrambled = bars.closes.copy()
    scrambled[row + 1 :] = 1.0
    other = MomentumSleeve(top=3, lookback=126, skip=21).targets(
        SleeveView(bars._replace(closes=scrambled), row)
    )
    assert base and base == other


def test_momentum_default_path_is_unchanged_and_records_no_lookback():
    bars = _bars(_trending(420, 12, 0.5))
    row = max(_first_rows_of_month(bars.dates))
    plain = MomentumSleeve(top=3)
    assert plain.lookback is None and plain.skip is None
    from hft.trading.momentum import choose

    picks = choose(bars.dates, bars.closes, str(bars.dates[row])[:7], 3)
    assert [t.symbol for t in plain.targets(SleeveView(bars, row))] == [
        bars.symbols[i] for i in picks
    ]


def test_momentum_lookback_and_skip_come_together_and_are_valid():
    with pytest.raises(ValueError):
        MomentumSleeve(lookback=126)
    with pytest.raises(ValueError):
        MomentumSleeve(skip=21)
    with pytest.raises(ValueError):
        MomentumSleeve(lookback=0, skip=0)
    with pytest.raises(ValueError):
        MomentumSleeve(lookback=126, skip=-1)
    sleeve = MomentumSleeve(lookback=126, skip=21)
    assert (sleeve.lookback, sleeve.skip) == (126, 21)

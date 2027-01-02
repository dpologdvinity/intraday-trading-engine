"""Net-of-cost labels for the intraday and overnight sleeves."""

import numpy as np
import pytest
from split_bars import floor_bp, split_bars

from hft.ideas.harness import per_row_costs
from hft.ideas.signals import Bars
from hft.ml.fills import SLIPPAGE_BPS
from hft.ml.labels import (
    OVERNIGHT_FEE_PER_SHARE,
    OVERNIGHT_HALF_SPREAD_BPS,
    SleeveHorizon,
    decision_cost,
    gross_return,
    net_label,
    round_trip_cost,
)


def _bars(opens: list[list[float]], closes: list[list[float]]) -> Bars:
    o, c = np.array(opens, float), np.array(closes, float)
    dates = np.array([f"2024-01-{d + 2:02d}" for d in range(len(o))])
    return Bars(dates, o, np.maximum(o, c), np.minimum(o, c), c, np.ones_like(o), ("AAA", "BBB"))


def test_intraday_gross_is_open_to_close() -> None:
    bars = _bars([[100.0, 50.0], [110.0, 40.0]], [[101.0, 49.0], [121.0, 44.0]])
    gross = gross_return(bars, SleeveHorizon.INTRADAY)
    np.testing.assert_allclose(gross, [[0.01, -0.02], [0.10, 0.10]])


def test_overnight_gross_is_close_to_next_open_with_nan_last_row() -> None:
    bars = _bars([[100.0, 50.0], [102.0, 55.0]], [[101.0, 49.0], [103.0, 54.0]])
    gross = gross_return(bars, SleeveHorizon.OVERNIGHT)
    np.testing.assert_allclose(gross[0], [102.0 / 101.0 - 1, 55.0 / 49.0 - 1])
    assert np.isnan(gross[-1]).all()


def test_intraday_cost_equals_two_harness_sides() -> None:
    bars = _bars([[100.0, 50.0], [110.0, 40.0]], [[101.0, 49.0], [121.0, 44.0]])
    spreads = np.array([2.0, 5.0])
    cost = round_trip_cost(bars, spreads, SleeveHorizon.INTRADAY, 2.0)
    np.testing.assert_allclose(cost, per_row_costs(bars, spreads, 2.0) * 2)


def test_overnight_cost_is_slippage_plus_per_share_fee() -> None:
    assert OVERNIGHT_HALF_SPREAD_BPS == 0.0
    assert OVERNIGHT_FEE_PER_SHARE == 0.005
    bars = _bars(
        [[100.0, 100.0], [100.0, np.nan], [100.0, 100.0]],
        [[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]],
    )
    # Huge spreads must not matter: auction orders cross no spread.
    cost = round_trip_cost(bars, np.array([50.0, 50.0]), SleeveHorizon.OVERNIGHT)
    per_side_bp = SLIPPAGE_BPS + 0.005 / 100.0 * 1e4  # 1.0 + 0.5 bp
    assert per_side_bp == pytest.approx(1.5)
    assert cost[0, 0] == pytest.approx(3.0e-4)
    assert np.isnan(cost[0, 1])  # next open is NaN
    assert np.isnan(cost[-1]).all()  # no next open after the last row


def test_overnight_cost_prices_entry_at_close_and_exit_at_next_open() -> None:
    bars = _bars([[10.0], [50.0], [10.0]], [[20.0], [20.0], [20.0]])
    bars = bars._replace(symbols=("AAA",))
    cost = round_trip_cost(bars, np.array([0.0]), SleeveHorizon.OVERNIGHT)
    expected = (2 * SLIPPAGE_BPS + 0.005 / 20.0 * 1e4 + 0.005 / 50.0 * 1e4) / 1e4
    assert cost[0, 0] == pytest.approx(expected)


def test_cost_multiple_scales_overnight() -> None:
    bars = _bars([[100.0, 100.0], [100.0, 100.0]], [[100.0, 100.0], [100.0, 100.0]])
    one = round_trip_cost(bars, np.zeros(2), SleeveHorizon.OVERNIGHT, 1.0)
    three = round_trip_cost(bars, np.zeros(2), SleeveHorizon.OVERNIGHT, 3.0)
    np.testing.assert_allclose(three[0], one[0] * 3)


def test_net_label_nan_propagates() -> None:
    bars = _bars([[100.0, np.nan], [100.0, 50.0]], [[101.0, 50.0], [100.0, 51.0]])
    spreads = np.array([1.0, 1.0])
    net = net_label(bars, spreads, SleeveHorizon.INTRADAY)
    gross = gross_return(bars, SleeveHorizon.INTRADAY)
    cost = round_trip_cost(bars, spreads, SleeveHorizon.INTRADAY)
    assert np.isnan(net[0, 1])
    np.testing.assert_allclose(net[1], gross[1] - cost[1])
    overnight = net_label(bars, spreads, SleeveHorizon.OVERNIGHT)
    assert np.isfinite(overnight[0, 1])  # entry close and next open both exist
    assert np.isnan(overnight[-1]).all()


def test_intraday_decision_cost_equals_round_trip_cost() -> None:
    bars = _bars([[100.0, 50.0], [110.0, 0.4]], [[101.0, 49.0], [121.0, 0.5]])
    spreads = np.array([2.0, 5.0])
    for multiple in (1.0, 3.0):
        np.testing.assert_array_equal(
            decision_cost(bars, spreads, SleeveHorizon.INTRADAY, multiple),
            round_trip_cost(bars, spreads, SleeveHorizon.INTRADAY, multiple),
        )


def test_overnight_decision_cost_prices_both_legs_at_the_close() -> None:
    bars = _bars([[100.0, 100.0], [1.0, 400.0]], [[50.0, 200.0], [np.nan, 300.0]])
    cost = decision_cost(bars, np.zeros(2), SleeveHorizon.OVERNIGHT, 2.0)
    side = (SLIPPAGE_BPS + OVERNIGHT_FEE_PER_SHARE / bars.closes * 1e4) / 1e4
    np.testing.assert_allclose(cost[0], 2 * side[0] * 2.0)
    assert np.isfinite(cost[1, 1])  # the last close is known; the next open is not needed
    assert np.isnan(cost[1, 0])  # no close, no decision


def test_overnight_decision_cost_ignores_later_opens() -> None:
    bars = _bars([[100.0, 100.0], [101.0, 99.0], [98.0, 97.0]], [[100.0, 100.0]] * 3)
    opens = bars.opens.copy()
    opens[1:] = [[0.01, 9000.0], [np.nan, 0.02]]  # scramble every open after row 0
    scrambled = bars._replace(opens=opens)
    for horizon in SleeveHorizon:
        np.testing.assert_array_equal(
            decision_cost(bars, np.ones(2), horizon)[0],
            decision_cost(scrambled, np.ones(2), horizon)[0],
        )


def test_overnight_fee_uses_traded_close_and_open() -> None:
    bars = split_bars(rows=6, split_row=3)  # traded 100 on rows 0-2, 25 from row 3
    cost = round_trip_cost(bars, np.zeros(1), SleeveHorizon.OVERNIGHT)[:, 0]

    def side(traded: float) -> float:
        return SLIPPAGE_BPS + OVERNIGHT_FEE_PER_SHARE / traded * 1e4

    assert cost[1] == pytest.approx((side(100.0) + side(100.0)) / 1e4)
    # Row 2 buys at the last pre-split close and sells at the first post-split open,
    # so its exit pays the fee at the NEXT session's traded price.
    assert cost[2] == pytest.approx((side(100.0) + side(25.0)) / 1e4)
    assert cost[3] == pytest.approx((side(25.0) + side(25.0)) / 1e4)
    assert np.isnan(cost[-1])
    adjusted = round_trip_cost(bars._replace(factors=None), np.zeros(1), SleeveHorizon.OVERNIGHT)
    np.testing.assert_allclose(adjusted[:-1, 0], 2 * side(25.0) / 1e4)  # no factors: as before
    # Returns are scale-free: the label's gross part never sees the factors.
    np.testing.assert_array_equal(
        gross_return(bars, SleeveHorizon.OVERNIGHT),
        gross_return(bars._replace(factors=None), SleeveHorizon.OVERNIGHT),
    )


def test_decision_cost_uses_traded_close() -> None:
    bars = split_bars(rows=6, split_row=3)
    fee = OVERNIGHT_FEE_PER_SHARE * 1e4
    overnight = decision_cost(bars, np.zeros(1), SleeveHorizon.OVERNIGHT)[:, 0]
    # Both auction legs at the entry session's traded close; the next open is never read.
    assert overnight[2] == pytest.approx(2 * (SLIPPAGE_BPS + fee / 100.0) / 1e4)
    assert overnight[3] == pytest.approx(2 * (SLIPPAGE_BPS + fee / 25.0) / 1e4)
    assert overnight[-1] == pytest.approx(overnight[3])  # known at the last close
    intraday = decision_cost(bars, np.zeros(1), SleeveHorizon.INTRADAY)[:, 0]
    assert intraday[2] == pytest.approx(2 * (floor_bp(100.0) + SLIPPAGE_BPS) / 1e4)
    assert intraday[3] == pytest.approx(2 * (floor_bp(25.0) + SLIPPAGE_BPS) / 1e4)

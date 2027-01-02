"""Idea sprint Family C: market-neutral long/short scorer on synthetic bars."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_earnings_broad import _sessions

from hft.ideas.harness import per_row_costs
from hft.ideas.signals import Bars
from hft.ml import wave2
from hft.ml.hold21 import hold_matrices
from hft.ml.long_short import (
    evaluate_long_short,
    leg_picks,
    momentum_score,
    rule_score,
    short_net,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_long_short.py"
spec = importlib.util.spec_from_file_location("sprint_long_short", SCRIPT)
sprint_long_short = importlib.util.module_from_spec(spec)
sys.modules["sprint_long_short"] = sprint_long_short
spec.loader.exec_module(sprint_long_short)

NAMES = ("A", "B", "C", "D", "E", "F")


def _bars(opens: np.ndarray, closes: np.ndarray | None = None) -> Bars:
    dates = _sessions(len(opens)).dates
    closes = opens.copy() if closes is None else closes
    return Bars(dates, opens, opens, opens, closes, np.ones(opens.shape), NAMES[: opens.shape[1]])


def _random_bars(days: int = 300, seed: int = 0) -> Bars:
    rng = np.random.default_rng(seed)
    shape = (days, len(NAMES))
    closes = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, shape), axis=0))
    opens = closes * (1 + rng.normal(0, 0.002, shape))
    return _bars(opens, closes)


def test_cohort_equals_long_minus_short_on_a_hand_built_case():
    days, hold = 40, 5
    opens = np.full((days, 4), 100.0)
    opens[hold:, 0] = 110.0  # long name: +10%
    opens[hold:, 1] = 95.0  # short name: -5%, so the short gains 5%
    bars = _bars(opens)
    spreads = np.full(4, 2.0)
    longs = np.zeros(opens.shape, bool)
    shorts = np.zeros(opens.shape, bool)
    longs[0, 0] = shorts[0, 1] = True
    folds, daily, _ = evaluate_long_short(bars, spreads, longs, shorts, hold=hold)
    cost = per_row_costs(bars, spreads, 1.0)[0, 0]  # flat prices: same cost every row
    # Long names +10%, short names -5%: the spread is +15% minus four one-way costs.
    assert daily[0] == pytest.approx(0.15 - 4 * cost)
    (fold,) = folds.values()
    assert fold.active[0] and not fold.active[1:].any()
    assert np.all(fold.holding == 0.0)
    assert sorted(fold.trades) == pytest.approx(sorted([0.10 - 2 * cost, 0.05 - 2 * cost]))
    assert fold.extra["long_trades"] == 1 and fold.extra["short_trades"] == 1


def test_zero_return_world_pays_both_legs_round_trip_costs():
    days, hold = 60, 5
    opens = np.full((days, 4), 20.0)
    bars = _bars(opens)
    spreads = np.array([2.0, 3.0, 4.0, 6.0])
    longs = np.zeros(opens.shape, bool)
    shorts = np.zeros(opens.shape, bool)
    longs[:10, :2] = True
    shorts[:10, 2:] = True
    folds, daily, _ = evaluate_long_short(bars, spreads, longs, shorts, hold=hold)
    costs = per_row_costs(bars, spreads, 1.0)[0]
    long_cost = 2 * costs[:2].mean()
    short_cost = 2 * costs[2:].mean()
    # Both legs pay their round trips: the cohort loses exactly the sum of the two.
    assert daily[:10] == pytest.approx(np.full(10, -(long_cost + short_cost)))
    (fold,) = folds.values()
    # Every position, long or short, loses exactly its own round trip.
    expected = np.concatenate([np.tile(-2 * costs[:2], 10), np.tile(-2 * costs[2:], 10)])
    assert np.sort(fold.trades) == pytest.approx(np.sort(expected))
    assert fold.net_3x[:10] == pytest.approx(3 * daily[:10])


def test_short_net_charges_entry_and_exit_costs():
    bars = _random_bars(80)
    h = hold_matrices(bars, np.full(len(NAMES), 4.0), hold=10)
    ok = h.valid
    assert np.allclose(short_net(h)[ok], -h.gross[ok] - h.cost_entry[ok] - h.cost_exit[ok])
    assert np.allclose(short_net(h)[ok] + h.net[ok], -2 * (h.cost_entry + h.cost_exit)[ok])


def test_active_needs_both_legs_with_a_finite_pick():
    days, hold = 40, 5
    opens = np.full((days, 4), 50.0)
    opens[2 + hold, 1] = np.nan  # the short pick of row 2 has no exit open
    bars = _bars(opens)
    longs = np.zeros(opens.shape, bool)
    shorts = np.zeros(opens.shape, bool)
    longs[0, 0] = True  # row 0: long only
    shorts[1, 1] = True  # row 1: short only
    longs[2, 0] = shorts[2, 1] = True  # row 2: short leg untradable
    longs[3, 0] = shorts[3, 1] = True  # row 3: both legs
    folds, daily, _ = evaluate_long_short(bars, np.full(4, 2.0), longs, shorts, hold=hold)
    (fold,) = folds.values()
    assert list(np.flatnonzero(fold.active)) == [3]
    assert daily[:3] == pytest.approx([0.0, 0.0, 0.0])
    assert fold.extra["picks_without_net"] == 1


def test_overlapping_legs_and_reserved_bars_are_refused():
    bars = _random_bars(40)
    picks = np.zeros(bars.opens.shape, bool)
    picks[0, 0] = True
    with pytest.raises(ValueError, match="both legs"):
        evaluate_long_short(bars, np.full(len(NAMES), 2.0), picks, picks, hold=5)
    late = _sessions(1900)
    shape = (len(late.dates), len(NAMES))
    reserved = Bars(late.dates, *(np.ones(shape),) * 5, NAMES)
    none = np.zeros(shape, bool)
    with pytest.raises(ValueError, match="development bars only"):
        evaluate_long_short(reserved, np.full(len(NAMES), 2.0), none, none, hold=5)


def test_leg_picks_are_disjoint_even_with_ties_and_need_enough_names():
    score = np.array([[1.0, 1.0, 1.0, 1.0, np.nan], [5.0, 4.0, 3.0, 2.0, 1.0], [1, 2, 3, 4, 5.0]])
    opens = np.ones(score.shape)
    opens[2, :3] = np.nan  # row 2: only two eligible names
    longs, shorts = leg_picks(score, opens, 2, 2)
    assert not (longs & shorts).any()
    assert longs[0].sum() == shorts[0].sum() == 2  # all tied: still disjoint
    assert list(np.flatnonzero(longs[1])) == [0, 1] and list(np.flatnonzero(shorts[1])) == [3, 4]
    assert not longs[2].any() and not shorts[2].any()


def test_momentum_picks_do_not_look_ahead():
    bars = _random_bars(300, seed=3)
    d = 200
    before = leg_picks(momentum_score(bars), bars.opens, 2, 2)
    closes = bars.closes.copy()
    closes[d:] *= np.random.default_rng(9).uniform(0.5, 1.5, closes[d:].shape)
    changed = bars._replace(closes=closes)
    after = leg_picks(momentum_score(changed), changed.opens, 2, 2)
    for a, b in zip(before, after, strict=True):
        assert np.array_equal(a[: d + 1], b[: d + 1])
        assert a[d].any()


def test_rule_scores_rank_low_accruals_long():
    bars = _random_bars(300)
    accruals = np.tile(np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), (300, 1))
    longs, shorts = leg_picks(rule_score("ls_accruals", bars, accruals), bars.opens, 2, 2)
    assert list(np.flatnonzero(longs[10])) == [0, 1]
    assert list(np.flatnonzero(shorts[10])) == [4, 5]
    composite = rule_score("ls_composite", bars, accruals)
    assert np.isnan(composite[100]).all() and np.isfinite(composite[200]).all()
    with pytest.raises(ValueError, match="needs the accruals"):
        rule_score("ls_accruals", bars, None)


def test_plan_ledger_row_and_summary(tmp_path):
    plan = sprint_long_short.variant_plan()
    assert [c["hold"] for _, c in plan] == [21, 21, 63, 21]
    assert [(c["rule"], c["long"], c["short"]) for _, c in plan] == [
        ("ls_momentum", 10, 10),
        ("ls_momentum", 25, 25),
        ("ls_accruals", 25, 25),
        ("ls_composite", 25, 25),
    ]
    bars = _random_bars(300)
    spreads = np.full(len(NAMES), 2.0)
    for i, (name, config) in enumerate(plan):
        config = {**config, "long": 2, "short": 2, "hold": 5 + i}
        longs, shorts = leg_picks(momentum_score(bars), bars.opens, 2, 2)
        folds, daily, dates = evaluate_long_short(bars, spreads, longs, shorts, hold=5 + i)
        summary = wave2.write_variant(
            tmp_path, name, config, folds, daily, dates, hold=5 + i, per_fold_3x=False
        )
        summary = sprint_long_short._with_benchmark(tmp_path, summary)
        assert summary["excess_bp"] == pytest.approx(summary["net_bp"])
    ledger = tmp_path / "ledger.md"
    result = wave2.wave2_summarize(
        tmp_path, method="long_short", expected=4, ledger=ledger, pbo_per_session=True
    )
    assert result["complete"] and result["pbo_basis"] == "per_session"
    first = next(iter(result["variants"].values()))
    assert first["benchmark"] == "zero"
    config = json.loads((tmp_path / first["variant"] / "config.json").read_text())
    row = wave2.ledger_row("long_short", first, config, 10, wave2.date(2026, 12, 31))
    assert f"| long_short {first['variant']} {first['name']} [broad:sp500-2026-12-26] |" in row
    assert "bp/trade" in row and "bp/day" not in row

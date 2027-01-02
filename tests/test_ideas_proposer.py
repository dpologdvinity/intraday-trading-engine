"""Tests for the ledger-driven proposer (`hft.ideas.proposer`)."""

import math
import re
import shutil
from pathlib import Path

import pytest

from hft.ideas.harness import IdeaResult, IdeaSpec, append_ledger_row, result_row
from hft.ideas.proposer import (
    NOT_PROPOSED,
    LedgerRow,
    candidate_space,
    parse_ledger,
    propose,
    seed_rows,
    spec_key,
)
from hft.ideas.signals import REGISTRY, SPACES

REAL_LEDGER = Path(__file__).resolve().parents[1] / "docs" / "research" / "idea-ledger.md"
HOLDS = (1, 5, 21)


def _row(
    signal: str,
    params: dict,
    hold: int = 1,
    ci_low: float = 1.0,
    split="development",
    excess: float = math.nan,
    sharpe: float | None = None,
):
    """A ledger row; its Sharpe ratio defaults to `ci_low` so both rank rows alike."""
    return LedgerRow(
        date="2026-12-21",
        idea=f"{signal} {split}",
        signal=signal,
        params=params,
        hold=hold,
        split=split,
        n=100,
        net_bp=5.0,
        ci_low_bp=ci_low,
        net_bp_3x=1.0,
        dsr=0.1,
        verdict="fail",
        excess_bp=excess,
        sharpe=ci_low if sharpe is None else sharpe,
    )


def _result(spec: IdeaSpec, ci_low: float) -> IdeaResult:
    return IdeaResult(
        spec=spec,
        n_trades=120,
        net_bp=12.5,
        ci_low_bp=ci_low,
        ci_high_bp=23.0,
        positive_share=0.55,
        net_bp_3x=3.1,
        excess_bp=4.0,
        sharpe=0.8,
        deflated_sharpe=0.7,
        trials=40,
        passed=False,
    )


def _spec(signal: str, params: dict, hold: int = 1) -> IdeaSpec:
    return IdeaSpec(name="x", signal=signal, params=params, hold=hold)


def _keys(rows: list[LedgerRow]) -> set[str]:
    return {spec_key(_spec(r.signal, r.params, r.hold)) for r in rows}


TOP_ROWS = [
    _row("momentum", {"lookback": 126, "skip": 0, "top": 5}, 1, ci_low=9.0),
    _row("reversal", {"lookback": 10, "bottom": 5}, 5, ci_low=8.0),
    _row("breakout", {"window": 126}, 21, ci_low=7.0),
    _row("low_vol", {"window": 20, "bottom": 5}, 1, ci_low=6.0),
    _row("dual_momentum", {"lookback": 126, "skip": 21, "top": 5}, 5, ci_low=5.0),
    _row("turn_of_month", {"days_before": 1, "days_after": 1}, 1, ci_low=-4.0),
]


def test_parse_ledger_reads_rule_rows_and_marks_sleeve_rows(tmp_path):
    ledger = tmp_path / "ledger.md"
    inner = {"lookback": 126, "skip": 21, "top": 5}
    regime = IdeaSpec(
        "regime momentum",
        "regime",
        {"inner": "momentum", "inner_params": inner, "window": 200},
        hold=5,
    )
    plain = IdeaSpec("momentum holdout", "momentum", {"lookback": 252, "skip": 21, "top": 10}, 21)
    append_ledger_row(ledger, result_row(_result(plain, 30.9), "2026-12-21"))
    append_ledger_row(ledger, result_row(_result(regime, -4.5), "2026-12-22"))
    sleeve = (
        "| 2026-12-21 | sleeve 7e5bd5300f44 intraday-m1-topall-default | sleeve | horizon=intraday, "
        "margin=1, top=all, params=default | 1 | 5405 | +5.7 bp/trade | 95%/day: -15.5 .. +7.7 bp "
        "| 0.52 | +1.6%/yr | -3.9 bp/day | -0.05 | 0.00 (161 trials) | fail (sleeve rule) |"
    )
    append_ledger_row(ledger, sleeve)

    rows = parse_ledger(ledger)

    assert [r.signal for r in rows] == ["momentum", "regime", "sleeve"]
    first, second, third = rows
    assert first.params == {"lookback": 252, "skip": 21, "top": 10}
    assert isinstance(first.params["top"], int)
    assert (first.hold, first.n, first.split, first.verdict) == (21, 120, "holdout", "fail")
    assert first.net_bp == pytest.approx(12.5) and first.ci_low_bp == pytest.approx(30.9)
    assert first.net_bp_3x == pytest.approx(3.1) and first.dsr == pytest.approx(0.7)
    assert first.sharpe == pytest.approx(0.8)
    assert second.params == {"inner": "momentum", "inner_params": inner, "window": 200}
    assert second.split == "development" and second.date == "2026-12-22"
    assert (third.n, third.hold, third.params) == (5405, 1, {})
    assert third.ci_low_bp == pytest.approx(-15.5) and third.net_bp == pytest.approx(5.7)
    assert third.verdict == "fail (sleeve rule)"


def test_parse_ledger_reads_the_real_ledger(tmp_path):
    copy = tmp_path / "idea-ledger.md"
    shutil.copy(REAL_LEDGER, copy)
    dated = [ln for ln in copy.read_text().splitlines() if re.match(r"^\|\s*\d{4}-\d{2}-", ln)]

    rows = parse_ledger(copy)

    assert len(rows) == len(dated) >= 74
    sleeves = [r for r in rows if r.signal == "sleeve"]
    assert len(sleeves) >= 72 and all(r.params == {} for r in sleeves)
    rules = [r for r in rows if r.signal != "sleeve"]
    assert rules and all(r.signal in REGISTRY for r in rules)
    assert any(r.params == {"lookback": 252, "skip": 21, "top": 10} and r.hold == 21 for r in rules)
    assert all(math.isfinite(r.ci_low_bp) for r in rules)


def test_spec_key_normalises_param_order_and_number_types():
    a = _spec("momentum", {"lookback": 126, "skip": 0, "top": 5}, 5)
    b = _spec("momentum", {"top": 5.0, "skip": 0.0, "lookback": 126.0}, 5)
    assert spec_key(a) == spec_key(b)
    assert spec_key(a) != spec_key(_spec("momentum", {"lookback": 126, "skip": 0, "top": 5}, 1))
    assert spec_key(a) != spec_key(_spec("momentum", {"lookback": 126, "skip": 0, "top": 10}, 5))
    one = _spec(
        "regime", {"inner": "momentum", "inner_params": {"top": 5, "skip": 0}, "window": 100}
    )
    two = _spec(
        "regime", {"window": 100.0, "inner_params": {"skip": 0.0, "top": 5.0}, "inner": "momentum"}
    )
    assert spec_key(one) == spec_key(two)
    # The name and the split do not identify an idea, its signal, parameters and hold do.
    renamed = IdeaSpec("other", "momentum", a.params, 5, split="holdout")
    assert spec_key(renamed) == spec_key(a)


def test_propose_never_repeats_ledger_or_batch():
    ledger = TOP_ROWS + [_row("breakout", {"window": 252}, 1, split="holdout")]
    specs = propose(ledger, count=60, seed=3)

    keys = [spec_key(s) for s in specs]
    assert len(specs) == 60 and len(set(keys)) == 60
    assert not set(keys) & _keys(ledger)
    assert all(s.signal in REGISTRY and s.split == "development" for s in specs)
    assert all(s.hold in HOLDS for s in specs)


def test_propose_is_deterministic():
    first = propose(TOP_ROWS, count=24, seed=11)
    again = propose(list(TOP_ROWS), count=24, seed=11)
    assert first == again
    assert propose(TOP_ROWS, count=24, seed=12) != first
    assert all(s.name == f"{s.signal} " + s.name.split(" ", 1)[1] for s in first)
    assert len({s.name for s in first}) == 24 and all("hold=" in s.name for s in first)


def test_propose_mix_has_neighbours_composites_and_random():
    specs = propose(TOP_ROWS, count=30, seed=5)

    top = TOP_ROWS[:5]
    neighbours = [s for s in specs if any(_differs_by_one(s, r) for r in top)]
    composites = [s for s in specs if s.signal == "regime"]
    assert len(neighbours) >= 10 and len(composites) >= 10
    assert len(specs) == 30
    others = [s for s in specs if s not in neighbours and s not in composites]
    assert others, "the random third should add specs beyond neighbours and composites"
    # Composites gate an inner family with a window from the regime space.
    for s in composites:
        assert s.params["window"] in SPACES["regime"]["window"]
        assert s.params["inner_params"] in _inner_candidates(s.params["inner"])


def _differs_by_one(spec: IdeaSpec, row: LedgerRow) -> bool:
    if spec.signal != row.signal:
        return False
    diffs = [k for k in row.params if spec.params.get(k) != row.params[k]]
    return len(diffs) + (spec.hold != row.hold) == 1


def _inner_candidates(inner: str) -> list[dict]:
    return [p for sig, p, _ in candidate_space(HOLDS) if sig == inner]


def test_propose_neighbours_move_one_parameter_to_an_adjacent_value():
    row = _row("momentum", {"lookback": 126, "skip": 0, "top": 10}, hold=5)
    specs = propose([row], count=3, seed=1)

    assert len(specs) == 3
    neighbours = [s for s in specs if _differs_by_one(s, row)]
    assert len(neighbours) >= 1
    adjacent = {  # one step in SPACES for lookback/skip/top, or in the holds (1, 5, 21)
        ("lookback", 252),
        ("skip", 21),
        ("top", 5),
        ("top", 20),
        ("hold", 1),
        ("hold", 21),
    }
    for s in neighbours:
        moved = [(k, s.params[k]) for k in row.params if s.params[k] != row.params[k]]
        moved += [("hold", s.hold)] if s.hold != row.hold else []
        assert moved[0] in adjacent


def test_propose_remainder_goes_to_random_and_zero_is_empty():
    assert propose(TOP_ROWS, count=0, seed=1) == []
    assert len(propose(TOP_ROWS, count=4, seed=1)) == 4
    assert len(propose([], count=7, seed=1)) == 7  # no ledger rows: no neighbours, still 7


def test_propose_fills_from_other_buckets_and_stops_when_space_is_exhausted():
    space = candidate_space(HOLDS)
    ledger = [_row(sig, params, hold) for sig, params, hold in space]
    assert propose(ledger, count=5, seed=1) == []
    left = ledger[2:]
    specs = propose(left, count=5, seed=1)
    assert {spec_key(s) for s in specs} == _keys(ledger[:2])


def test_propose_holdout_rows_never_seed_neighbours():
    holdout = _row("breakout", {"window": 126}, 5, ci_low=500.0, split="holdout")
    dev = TOP_ROWS[:5]  # none of them is a breakout row with hold 5
    ledger = [holdout, *[r for r in dev if r.signal != "breakout"]]
    assert not any(r.signal == "breakout" for r in ledger[1:])
    for seed in range(60):
        # A batch of 3 has one neighbour slot and it is drawn first, from the seeds' moves.
        first = propose(ledger, count=3, seed=seed)[0]
        assert first.signal != "breakout"
        assert any(_differs_by_one(first, r) for r in ledger[1:])
    # The holdout row is still never proposed again, whatever the split.
    assert spec_key(_spec("breakout", {"window": 126}, 5)) not in {
        spec_key(s) for s in propose(ledger, count=250, seed=1)
    }


def test_propose_never_proposes_the_holding_reference():
    specs = propose([], count=300, seed=4)
    assert specs and all(s.signal != "always" for s in specs)
    assert all(sig != "always" for sig, _, _ in candidate_space(HOLDS))
    # Even a ledger row for it seeds nothing.
    always = _row("always", {}, 1, ci_low=99.0)
    assert all(s.signal != "always" for s in propose([always], count=30, seed=1))


def test_propose_snaps_off_grid_values_to_adjacent_grid_values():
    row = _row("momentum", {"lookback": 126, "skip": 0, "top": 7}, hold=5)
    specs = propose([row], count=3, seed=1)
    for s in specs:
        if s.signal == "momentum":
            assert s.params["top"] in SPACES["momentum"]["top"]
            assert s.params["lookback"] in SPACES["momentum"]["lookback"]
    # Moved off-grid parameter: top=7 moves to 5 or 10, never stays 7.
    moved = [s for s in propose([row], count=30, seed=2) if s.signal == "momentum"]
    assert moved and all(s.params["top"] != 7 for s in moved)


def _mom(top: int, ci_low: float, excess: float) -> LedgerRow:
    return _row("momentum", {"lookback": 126, "skip": 0, "top": top}, 21, ci_low, excess=excess)


def test_seed_rows_prefer_positive_excess_over_a_higher_ci_low():
    beta = _mom(5, ci_low=300.0, excess=-6.0)
    positives = [_mom(10, 20.0, 5.0), _mom(20, 15.0, 4.0)]
    seeds = seed_rows([beta, *positives])
    assert seeds[:2] == positives  # ranked by Sharpe (here equal to ci_low) among positives
    assert seeds[2] == beta  # only filled in once the positive rows run out


def test_beta_row_does_not_seed_neighbours_when_five_positive_rows_exist():
    beta = _mom(5, 300.0, -6.0)
    positives = [
        _row("reversal", {"lookback": 10, "bottom": 5}, 5, 20.0 - i, excess=3.0) for i in range(5)
    ]
    assert seed_rows([beta, *positives]) == positives


def test_seed_rows_fall_back_to_other_rows_when_few_have_positive_excess():
    positive = _mom(10, 5.0, 2.0)
    others = [_mom(5, 9.0, -1.0), _mom(20, 7.0, math.nan), _mom(10, -3.0, 0.0)]
    seeds = seed_rows([*others, positive])
    assert seeds == [positive, others[0], others[1], others[2]]
    holdout = _row("momentum", {"lookback": 126, "skip": 0, "top": 5}, 21, 99.0, "holdout", 9.0)
    assert holdout not in seed_rows([holdout, positive])


def test_seed_rows_rank_by_sharpe_not_ci_low():
    # A hold-21 row has a far larger bp-per-trade interval end but a lower Sharpe ratio.
    long_hold = _row(
        "momentum", {"lookback": 126, "skip": 0, "top": 5}, 21, 40.0, excess=3.0, sharpe=0.4
    )
    short_hold = _row("reversal", {"lookback": 10, "bottom": 5}, 1, 2.0, excess=1.0, sharpe=1.2)
    beta = _row("breakout", {"window": 126}, 5, 90.0, excess=-1.0, sharpe=2.0)
    no_sharpe = _row("low_vol", {"window": 20, "bottom": 5}, 1, 99.0, excess=5.0, sharpe=math.nan)
    assert seed_rows([long_hold, beta, no_sharpe, short_hold]) == [short_hold, long_hold, beta]


def test_random_third_draws_families_uniformly():
    families = [f for f in SPACES if f not in NOT_PROPOSED]
    counts = {f: 0 for f in families}
    total = 0
    for seed in range(20):
        # An empty ledger and a batch of 2 leave no neighbour or composite slot: all random.
        for spec in propose([], count=2, seed=seed):
            counts[spec.signal] += 1
            total += 1
    share = 1 / len(families)
    assert total == 40
    for family, n in counts.items():
        assert share - 0.15 <= n / total <= share + 0.15, (family, counts)


def test_propose_families_restricts_every_third():
    ledger = TOP_ROWS  # neighbours of momentum, reversal, ... would be proposed otherwise
    specs = propose(ledger, count=12, seed=1, families=("breakout",))
    assert specs and {s.signal for s in specs} == {"breakout"}
    assert len(specs) == 6 - 1  # 2 windows x 3 holds, minus the ledger's breakout row
    with_regime = propose(ledger, count=12, seed=1, families=("breakout", "regime"))
    assert {s.signal for s in with_regime} == {"breakout", "regime"}
    for bad in (("always",), ("nope",), ()):
        with pytest.raises(ValueError):
            propose(ledger, count=3, seed=1, families=bad)


def test_split_marker_wins_over_the_word_fallback(tmp_path):
    ledger = tmp_path / "ledger.md"
    base = IdeaSpec("x", "momentum", {"lookback": 252, "skip": 21, "top": 10}, 21)
    for name in ("my idea [holdout]", "development check [holdout]", "plain holdout", "plain"):
        spec = IdeaSpec(name, base.signal, base.params, base.hold)
        append_ledger_row(ledger, result_row(_result(spec, 1.0), "2026-12-22"))
    splits = [r.split for r in parse_ledger(ledger)]
    assert splits == ["holdout", "holdout", "holdout", "development"]


def test_broad_rows_are_isolated_from_the_ml_universe_proposer(tmp_path):
    ledger = tmp_path / "ledger.md"
    params = {"lookback": 126, "skip": 21, "top": 5}
    name = "momentum development [broad:my-test-list]"  # the stem holds a split word
    broad = IdeaSpec(name, "momentum", params, 21)
    append_ledger_row(ledger, result_row(_result(broad, 30.9), "2026-12-26"))
    held = IdeaSpec(name + " [holdout]", "momentum", params, 5)
    append_ledger_row(ledger, result_row(_result(held, 30.9), "2026-12-26"))
    rows = parse_ledger(ledger)
    assert [r.split for r in rows] == ["development", "holdout"]
    assert all(r.broad for r in rows)
    assert seed_rows(rows) == []  # never a seed for ML-universe neighbours
    keys = _keys(rows)
    batch = propose(rows, count=400, seed=0)
    assert keys & {spec_key(s) for s in batch} == keys  # not in the dedupe set

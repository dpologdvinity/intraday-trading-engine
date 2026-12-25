"""Tests for the evidence-based allocator (synthetic, seeded return series)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from hft.portfolio.allocator import (
    Allocation,
    AllocatorConfig,
    AllocatorLog,
    SleeveEvidence,
    allocate,
)

EMPTY = np.array([])


def series(mean: float, std: float, days: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, std, days)


def evidence(validation, paper=EMPTY, trials: int = 1, pbo=None, tracked=None) -> SleeveEvidence:
    return SleeveEvidence(
        np.asarray(validation),
        np.asarray(paper),
        trials,
        pbo,
        None if tracked is None else np.asarray(tracked),
    )


STRONG = series(0.004, 0.01, 250, 1)  # annual Sharpe ~6: clears DSR even at 124 trials
WEAK = series(0.0003, 0.01, 100, 2)  # slightly positive mean, far from significant
NEGATIVE = series(-0.002, 0.01, 250, 3)


def assert_sums_to_one(allocation: Allocation) -> None:
    assert abs(sum(allocation.weights.values()) + allocation.fallback - 1.0) < 1e-9


def test_no_sleeves_gives_all_fallback():
    allocation = allocate({})
    assert allocation.weights == {}
    assert allocation.fallback == 1.0
    assert allocation.reasons == {}


def test_all_negative_sleeves_give_all_fallback_and_sum_to_one():
    allocation = allocate({"a": evidence(NEGATIVE), "b": evidence(-STRONG)})
    assert allocation.weights == {"a": 0.0, "b": 0.0}
    assert allocation.reasons == {"a": "unfunded", "b": "unfunded"}
    assert allocation.fallback == pytest.approx(1.0)
    assert_sums_to_one(allocation)


def test_positive_but_weak_validation_gets_probation():
    config = AllocatorConfig()
    allocation = allocate({"a": evidence(WEAK)}, config)
    assert allocation.reasons == {"a": "probation"}
    assert allocation.weights["a"] == config.probation
    assert allocation.fallback == pytest.approx(1 - config.probation)


def test_strong_validation_is_funded_and_capped_at_040():
    allocation = allocate({"a": evidence(STRONG, trials=1, pbo=0.2)})
    assert allocation.reasons == {"a": "funded"}
    assert allocation.weights["a"] == pytest.approx(0.40)  # Kelly is far above the cap
    assert allocation.fallback == pytest.approx(0.60)
    assert_sums_to_one(allocation)


def test_twenty_positive_paper_sessions_fund_without_dsr():
    paper = series(0.002, 0.005, 20, 4)
    assert paper.sum() > 0
    allocation = allocate({"a": evidence(WEAK, paper)})
    assert allocation.reasons == {"a": "funded"}
    assert 0.0 < allocation.weights["a"] <= 0.40
    assert_sums_to_one(allocation)


def test_short_paper_record_is_not_defunded():
    paper = series(-0.01, 0.005, 30, 5)  # 30 clearly negative days, window is 40
    allocation = allocate({"a": evidence(WEAK, paper)})
    assert allocation.reasons == {"a": "probation"}


def test_negative_forty_paper_sessions_defund():
    paper = series(-0.01, 0.005, 40, 6)
    allocation = allocate({"a": evidence(STRONG, paper)})  # would otherwise be funded
    assert allocation.reasons == {"a": "defunded"}
    assert allocation.weights["a"] == 0.0
    assert allocation.fallback == pytest.approx(1.0)


def test_defund_uses_only_the_last_window():
    paper = np.concatenate([series(-0.01, 0.005, 30, 7), series(0.01, 0.005, 40, 8)])
    allocation = allocate({"a": evidence(STRONG, paper)})
    assert allocation.reasons == {"a": "funded"}


def test_high_pbo_blocks_full_funding():
    allocation = allocate({"a": evidence(STRONG, pbo=0.6)})
    assert allocation.reasons == {"a": "probation"}
    allocation = allocate({"a": evidence(STRONG, pbo=0.2)})
    assert allocation.reasons == {"a": "funded"}


def test_missing_pbo_is_not_funded():
    """A deflated Sharpe alone never funds: without a PBO estimate the sleeve waits on
    probation; the paper route does not need a PBO."""
    allocation = allocate({"a": evidence(STRONG)})
    assert allocation.reasons == {"a": "probation"}
    assert allocation.weights["a"] == AllocatorConfig().probation
    assert allocate({"a": evidence(STRONG, pbo=0.2)}).reasons == {"a": "funded"}
    paper = series(0.002, 0.005, 20, 4)
    assert allocate({"a": evidence(WEAK, paper)}).reasons == {"a": "funded"}


def test_shadow_record_counts_for_defund_and_recovery_but_never_for_funding():
    losing = np.full(40, -0.001) + series(0.0, 0.0001, 40, 12)
    winning = np.full(40, 0.002) + series(0.0, 0.0001, 40, 13)
    # A negative 40-session record that includes shadow sessions defunds...
    assert allocate({"a": evidence(WEAK, tracked=losing)}).reasons == {"a": "defunded"}
    # ...and a sleeve whose shadow record turned positive recovers.
    recovered = np.concatenate([losing, winning])
    assert allocate({"a": evidence(WEAK, tracked=recovered)}).reasons == {"a": "probation"}
    # Shadow sessions never fund: only the real paper record takes the paper route.
    allocation = allocate({"a": evidence(NEGATIVE, tracked=winning)})
    assert allocation.reasons == {"a": "unfunded"}
    # Without a tracked record the defund check reads the paper record, as before.
    assert allocate({"a": evidence(WEAK, losing)}).reasons == {"a": "defunded"}


def test_short_validation_cannot_be_funded_by_dsr():
    allocation = allocate({"a": evidence(series(0.01, 0.005, 19, 9))})
    assert allocation.reasons == {"a": "probation"}


def test_funded_weights_scale_down_when_over_one():
    config = AllocatorConfig()
    items = {f"s{i}": evidence(STRONG, pbo=0.2) for i in range(4)}  # 4 x 0.40 = 1.6 before scaling
    items["p"] = evidence(WEAK)
    allocation = allocate(items, config)
    funded = [allocation.weights[f"s{i}"] for i in range(4)]
    assert allocation.weights["p"] == config.probation  # probation is never scaled
    assert sum(funded) == pytest.approx(1 - config.probation)
    assert funded == pytest.approx([0.2375] * 4)
    assert allocation.fallback == pytest.approx(0.0, abs=1e-9)
    assert_sums_to_one(allocation)


def test_probation_alone_over_one_scales_and_funded_get_zero():
    config = AllocatorConfig(probation=0.2)
    items = {f"p{i}": evidence(WEAK) for i in range(6)}  # 6 x 0.2 = 1.2
    items["f"] = evidence(STRONG, pbo=0.2)
    allocation = allocate(items, config)
    assert allocation.weights["f"] == 0.0
    assert allocation.weights["p0"] == pytest.approx(1 / 6)
    assert_sums_to_one(allocation)


def test_zero_variance_funded_sleeve_gets_zero_weight():
    paper = np.full(20, 0.001)
    allocation = allocate({"a": evidence(np.full(10, 0.001), paper)})
    assert allocation.reasons == {"a": "funded"}
    assert allocation.weights["a"] == 0.0
    assert_sums_to_one(allocation)


def test_flat_validation_series_is_not_dsr_funded():
    allocation = allocate({"a": evidence(np.full(30, 0.001))})
    assert allocation.reasons == {"a": "probation"}
    assert allocation.weights["a"] == AllocatorConfig().probation


def test_negative_validation_with_twenty_positive_paper_sessions_is_funded():
    paper = series(0.002, 0.005, 20, 11)
    assert paper.sum() > 0
    allocation = allocate({"a": evidence(NEGATIVE, paper)})
    assert allocation.reasons == {"a": "funded"}
    assert 0.0 <= allocation.weights["a"] <= 0.40
    assert_sums_to_one(allocation)


def test_allocation_is_deterministic_for_a_seed():
    items = {"a": evidence(STRONG, series(-0.004, 0.01, 40, 10)), "b": evidence(WEAK)}
    assert allocate(items, seed=3) == allocate(items, seed=3)


def test_allocation_rejects_weights_that_do_not_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        Allocation(weights={"a": 0.3}, fallback=0.3, reasons={"a": "funded"})


def test_evidence_rejects_non_finite_returns():
    with pytest.raises(ValueError, match="finite"):
        evidence(np.array([0.01, float("nan")]))


def test_log_appends_json_lines(tmp_path):
    log = AllocatorLog(tmp_path / "nested" / "allocator.jsonl")
    first = allocate({"a": evidence(WEAK)})
    log.append("2026-12-21", first, {"a": {"validation_days": 100}})
    log.append("2026-12-22", allocate({}), {})
    lines = (tmp_path / "nested" / "allocator.jsonl").read_text().splitlines()
    assert len(lines) == 2
    record = json.loads(lines[0])
    assert record == {
        "session": "2026-12-21",
        "weights": {"a": 0.05},
        "fallback": pytest.approx(0.95),
        "reasons": {"a": "probation"},
        "evidence": {"a": {"validation_days": 100}},
    }
    assert json.loads(lines[1])["fallback"] == 1.0

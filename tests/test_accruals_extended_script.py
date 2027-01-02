"""Tests for `scripts/accruals_extended.py`: Amendment 1's tradable pool and variant plan
(synthetic arrays only; no data or artifacts are read)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "accruals_extended.py"


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("accruals_extended", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tradable_pool_drops_names_without_a_bar(script):
    accruals = np.array([[0.1, -0.2, 0.3], [0.0, np.nan, 0.5]])
    opens = np.array([[10.0, np.nan, 5.0], [np.nan, 4.0, 5.0]])
    pool = script.tradable(accruals, opens)
    assert np.isnan(pool[0, 1]) and np.isnan(pool[1, 0]) and np.isnan(pool[1, 1])
    assert pool[0, 0] == 0.1 and pool[0, 2] == 0.3 and pool[1, 2] == 0.5


def test_tradable_pool_fills_the_top_picks_with_tradable_names(script):
    from hft.ml.fundamentals_rank import factor_percentile, top_picks

    # Eight names (the ranking needs at least five per session); the two lowest accruals
    # have no bar today, so the whole pool picks them and the tradable pool the next two.
    accruals = np.array([[-0.9, -0.8, -0.1, -0.2, 0.3, 0.4, 0.5, 0.6]])
    opens = np.array([[np.nan, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    whole = top_picks(factor_percentile(accruals, "accruals"), 2)
    pool = top_picks(factor_percentile(script.tradable(accruals, opens), "accruals"), 2)
    assert whole[0].nonzero()[0].tolist() == [0, 1]
    assert pool[0].nonzero()[0].tolist() == [2, 3]


def test_amendment_plan_adds_two_trials_and_keeps_ids_apart(script):
    plan = script.amendment_plan()
    trials = [(n, c) for n, c, _, _ in plan if not c.get("control")]
    assert [n for n, _ in trials] == [
        "accruals-top25-h63-pit-ext-tradable",
        "accruals-top25-h21-pit-ext-tradable",
    ]
    assert all(c["pool"] == "tradable" and c["amendment"] == 1 for _, c in trials)
    pre = {script.variant_id(c) for _, c, _, _ in script.variant_plan()}
    assert not pre & {script.variant_id(c) for _, c, _, _ in plan}
    modes = {n: (m, c.get("pool")) for n, c, m, _ in plan}
    assert modes["control-pit-holding-h63-amendment-1"] == ("holding", None)
    assert modes["control-members-ranked-accruals-top25-h21-pit-ext-amendment-1"] == (
        "members",
        "tradable",
    )
    assert len(plan) == len(script.variant_plan())  # two trials and the same 11 controls

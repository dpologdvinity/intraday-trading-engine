"""Light checks of scripts/sprint_pit.py: the pre-registered plan, pick modes and CLI wiring."""

import importlib.util
from pathlib import Path

import numpy as np

from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_pit.py"
spec = importlib.util.spec_from_file_location("sprint_pit", SCRIPT)
sprint_pit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sprint_pit)


def test_plan_has_two_trials_with_the_preregistered_configs():
    plan = sprint_pit.variant_plan()
    trials = [config for _, config, _ in plan if not config.get("control")]
    assert trials == [
        {"method": "pit", "rule": "momentum-126-21-top10-h21", "universe": "broad-pit"},
        {"method": "pit", "rule": "accruals-top25-h63", "universe": "broad-pit"},
    ]
    assert len(trials) == sprint_pit.EXPECTED
    modes = [mode for _, config, mode in plan if config.get("control")]
    assert modes == ["none", "none", "members", "members"]
    assert len({name for name, _, _ in plan}) == len(plan)


def test_pick_modes_mask_after_or_before_ranking():
    days, names = 3, 4
    accruals = np.tile(np.array([0.9, 0.8, 0.7, 0.6]), (days, 1))
    mask = np.ones((days, names), bool)
    mask[:, 0] = False  # the best name is not a member
    opens = np.full((days, names), 10.0)
    bars = Bars(np.array(["2016-01-04"] * days), opens, opens, opens, opens, opens, "ABCD", None)
    sprint_pit.ACCRUALS_TOP = 2
    try:
        pit = sprint_pit._picks("accruals-top25-h63", bars, accruals, mask, "pit")
        ranked = sprint_pit._picks("accruals-top25-h63", bars, accruals, mask, "members")
        none = sprint_pit._picks("accruals-top25-h63", bars, accruals, mask, "none")
    finally:
        sprint_pit.ACCRUALS_TOP = 25
    assert pit[0].tolist() == [False, True, False, False]  # top 2 overall, then masked
    assert ranked[0].tolist() == [False, True, True, False]  # top 2 among members
    assert none[0].tolist() == [True, True, False, False]


def test_parser_never_records_without_the_flag():
    args = sprint_pit.build_parser().parse_args(["summarize"])
    assert args.record is None and args.expected == 2

"""Light checks of scripts/sprint_a.py: the pre-registered variant list and the CLI wiring."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sprint_a.py"
spec = importlib.util.spec_from_file_location("sprint_a", SCRIPT)
sprint_a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sprint_a)


def test_variant_names_are_unique_and_seventeen():
    from hft.ideas.signals import SPRINT_VARIANTS

    names = [sprint_a.variant_name(*v) for v in SPRINT_VARIANTS]
    assert len(names) == len(set(names)) == sprint_a.EXPECTED == 17
    assert "illiquidity-top25-h63" in names


def test_controls_are_the_two_preregistered_ones():
    assert [c[1] for c in sprint_a.CONTROLS] == ["always", "momentum"]
    assert sprint_a.CONTROLS[1][2] == {"lookback": 126, "skip": 21, "top": 10}


def test_parser_never_records_without_the_flag():
    args = sprint_a.build_parser().parse_args(["summarize"])
    assert args.record is None and args.expected == 17

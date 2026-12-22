"""Tests for scripts/idea_loop.py: budget stop, per-idea appends, report wording, dry run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from hft.ideas.harness import IdeaResult, append_ledger_row, ledger_trials
from hft.ideas.proposer import parse_ledger

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "idea_loop.py"


def _module():
    spec = importlib.util.spec_from_file_location("idea_loop", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_result(spec, trials: int) -> IdeaResult:
    """A deterministic result: a hash of the idea name decides the net mean."""
    net = float(sum(ord(c) for c in spec.name) % 40) - 10.0
    return IdeaResult(
        spec=spec,
        n_trades=50,
        net_bp=net,
        ci_low_bp=net - 8.0,
        ci_high_bp=net + 8.0,
        positive_share=0.5,
        net_bp_3x=net - 3.0,
        excess_bp=1.0,
        sharpe=0.5,
        deflated_sharpe=0.1,
        trials=trials,
        passed=net - 8.0 > 0 and net - 3.0 > 0,
    )


def _patched(monkeypatch, module, on_run=None):
    """Replace the data load and the backtest with fast fakes; return the call log."""
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        module, "load_bars", lambda root, symbols, split: SimpleNamespace(symbols=("A", "B"))
    )
    monkeypatch.setattr(module, "universe_symbols", lambda: ["A", "B"])
    monkeypatch.setattr(module, "universe_half_spreads", lambda symbols: np.full(len(symbols), 1.0))

    def fake_run(spec, bars, *, half_spreads, trials, seed=0):
        calls.append((spec.name, trials))
        if on_run:
            on_run()
        return _fake_result(spec, trials)

    monkeypatch.setattr(module, "run_idea", fake_run)
    return calls


def _run(module, tmp_path, **kwargs):
    options = {
        "cycles": 2,
        "proposals_per_cycle": 4,
        "budget_seconds": 1000.0,
        "seed": 1,
        "ledger": tmp_path / "ledger.md",
        "reports_dir": tmp_path / "reports",
        "dry_run": False,
        "log": lambda message: None,
    }
    options.update(kwargs)
    return module.run_loop(tmp_path, **options)


def test_loop_stops_at_budget_and_writes_report(tmp_path, monkeypatch):
    module = _module()
    now = [0.0]
    _patched(monkeypatch, module, on_run=lambda: now.__setitem__(0, now[0] + 100.0))
    summary = _run(module, tmp_path, budget_seconds=250.0, cycles=3, clock=lambda: now[0])
    assert summary.stopped_by == "budget"
    assert summary.ideas_run == 3  # checked before each idea: 0, 100, 200 < 250; 300 is not
    assert summary.cycles_run == 1  # stopped inside the first cycle (3 of 4 ideas)
    reports = list((tmp_path / "reports").glob("*.md"))
    assert len(reports) == 1
    assert "budget" in reports[0].read_text()
    assert len(parse_ledger(tmp_path / "ledger.md")) == 3


def test_loop_appends_each_result_before_the_next(tmp_path, monkeypatch):
    module = _module()
    ledger = tmp_path / "ledger.md"
    rows_seen: list[int] = []
    calls = _patched(
        monkeypatch, module, on_run=lambda: rows_seen.append(len(parse_ledger(ledger)))
    )
    summary = _run(module, tmp_path)
    assert summary.stopped_by == "cycles"
    assert summary.cycles_run == 2
    assert summary.ideas_run == 8
    assert rows_seen == list(range(8))  # row k is on disk before idea k+1 starts
    assert [t for _, t in calls] == [ledger_trials(ledger) - 8 + 1 + k for k in range(8)]


def test_report_states_trials_and_no_funding_language(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path)
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    assert "not funding" in text
    assert "frozen" not in text.lower()
    assert "fundable" not in text.lower()
    assert "Suggested next families" in text
    assert "always" not in text.split("Suggested next families")[1]
    assert "125" in text  # first trial count of the session: 124 prior + 1
    assert "98.75% CI bp" in text


def test_report_file_name_gets_a_suffix_instead_of_overwriting(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path, cycles=1)
    _run(module, tmp_path, cycles=1)
    assert len(list((tmp_path / "reports").glob("*-seed1*.md"))) == 2


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    module = _module()
    ledger = tmp_path / "ledger.md"
    append_ledger_row(
        ledger,
        "| 2026-12-20 | seed | momentum | lookback=126, skip=0, top=5 | 21 | 9 | +1.0 "
        "| -5.0 to 7.0 | 0.5 | +0.5 | +0.0 | 0.1 | 0.1 (124 trials) | fail |",
    )
    before = ledger.read_text()
    _patched(monkeypatch, module)
    summary = _run(module, tmp_path, dry_run=True)
    assert summary.ideas_run == 8
    assert ledger.read_text() == before
    assert not (tmp_path / "reports").exists()
    assert "DRY RUN: nothing recorded" in capsys.readouterr().out

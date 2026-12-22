"""Tests for scripts/idea_loop.py: budget stop, per-idea appends, report wording, dry run."""

import importlib.util
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from hft.ideas.harness import PRIOR_TRIALS, IdeaResult, append_ledger_row, ledger_trials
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
        excess_bp=net - 20.0,
        sharpe=net / 10.0,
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


def _ideas(calls):
    """The backtest calls for ideas, without the report's holding reference runs."""
    return [c for c in calls if "holding reference" not in c[0]]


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
    references = len(summary.references)
    assert references >= 1
    # Row k is on disk before idea k+1 starts; the holding references add no row.
    assert rows_seen == list(range(8)) + [8] * references
    assert [t for _, t in _ideas(calls)] == [ledger_trials(ledger) - 8 + 1 + k for k in range(8)]


def test_report_states_trials_and_no_funding_language(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path)
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    assert "not funding" in text
    assert "frozen" not in text.lower()
    assert "fundable" not in text.lower()
    assert "## Least-tried families" in text
    assert "always" not in text.split("Least-tried families")[1]
    assert f"{PRIOR_TRIALS + 1} to" in text  # first trial count of the session: prior + 1
    assert f"({PRIOR_TRIALS} earlier variants" in text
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


def _table_rows(text: str, heading: str) -> list[list[str]]:
    """Cells of every line of the first table after `heading` (header and separator too)."""
    lines = text.split(heading)[1].splitlines()[1:]
    rows = []
    for line in lines:
        if not line.startswith("|"):
            if rows or line.startswith("#"):
                break
            continue  # an intro paragraph before the table
        rows.append([c.strip() for c in line.strip("|").split(" | ")])
    return rows


def test_every_report_table_has_the_excess_column(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path)
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    for heading in (
        "## Ideas run this session",
        "## Ledger top 5 by Sharpe",
        "## Ledger top 5 by excess",
    ):
        rows = _table_rows(text, heading)
        assert len(rows) > 2
        assert "excess bp (vs equal weight)" in rows[0]
        column = rows[0].index("excess bp (vs equal weight)")
        assert {len(r) for r in rows} == {len(rows[0])}
        assert all(r[column].startswith(("+", "-")) for r in rows[2:])
    assert "market beta, not an edge" in text
    assert "near-duplicate" in text.lower()


def test_second_top_five_is_ranked_by_excess(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path)
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    excess = [float(r[-4]) for r in _table_rows(text, "## Ledger top 5 by excess")[2:]]
    assert excess == sorted(excess, reverse=True)


def test_first_top_five_ranks_by_sharpe_with_positive_excess_first(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    _run(module, tmp_path, cycles=3)
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    rows = _table_rows(text, "## Ledger top 5 by Sharpe")
    header = rows[0]
    assert "CI low bp" in header and "Sharpe" in header  # CI low stays a displayed column
    sharpe = header.index("Sharpe")
    excess = header.index("excess bp (vs equal weight)")
    keys = [(float(r[excess]) > 0, float(r[sharpe])) for r in rows[2:]]
    assert len(keys) == 5 and keys == sorted(keys, reverse=True)


def test_beta_only_pass_is_flagged_in_the_report_only(tmp_path):
    module = _module()
    assert module.shown_verdict("pass", -6.1) == "pass (beta only)"
    assert module.shown_verdict("pass", 0.0) == "pass (beta only)"
    assert module.shown_verdict("pass", 12.0) == "pass"
    assert module.shown_verdict("fail", -3.0) == "fail"
    row = parse_ledger_text(
        "| 2026-12-20 | tom | turn_of_month | days_after=1, days_before=1 | 21 | 9 | +176.2 "
        "| +54.1 to +298.7 | 0.5 | +164.0 | -6.1 | 1.12 | 0.03 (231 trials) | pass |",
        tmp_path,
    )
    assert row.excess_bp == -6.1
    lines = module._top_table([row])
    assert lines[-1].rstrip(" |").endswith("pass (beta only)")


def parse_ledger_text(line: str, tmp_path: Path):
    path = tmp_path / "one.md"
    append_ledger_row(path, line)
    return parse_ledger(path)[0]


def test_dates_use_new_york_time_from_the_injected_now(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    # 2026-12-22 01:30 UTC is still 2026-12-21 evening in New York.
    utc_night = datetime(2026, 12, 22, 1, 30, tzinfo=ZoneInfo("UTC"))
    _run(module, tmp_path, cycles=1, now=lambda: utc_night)
    assert [p.name for p in (tmp_path / "reports").glob("*.md")] == ["2026-12-21-seed1.md"]
    assert {r.date for r in parse_ledger(tmp_path / "ledger.md")} == {"2026-12-21"}


def test_dry_run_trial_counts_skip_no_trade_results(tmp_path, monkeypatch):
    module = _module()
    calls = _patched(monkeypatch, module)
    real = module.run_idea

    def zero_first(spec, bars, **kwargs):
        result = real(spec, bars, **kwargs)
        return replace(result, n_trades=0) if len(calls) == 1 else result

    monkeypatch.setattr(module, "run_idea", zero_first)
    _run(module, tmp_path, dry_run=True, cycles=1, proposals_per_cycle=3)
    # The no-trade idea is not a recorded trial.
    assert [t for _, t in _ideas(calls)] == [PRIOR_TRIALS + k for k in (1, 1, 2)]


def test_report_carries_a_holding_reference_that_is_not_a_trial(tmp_path, monkeypatch):
    module = _module()
    calls = _patched(monkeypatch, module)
    summary = _run(module, tmp_path, cycles=3)
    holds = sorted({r.spec.hold for r in summary.results})
    assert [r.spec.signal for r in summary.references] == ["always"] * len(holds)
    assert [r.spec.hold for r in summary.references] == holds
    # Same trial count as the session's last idea; no reference is a ledger row.
    last = _ideas(calls)[-1][1]
    assert all(r.trials == last for r in summary.references)
    ledger_rows = parse_ledger(tmp_path / "ledger.md")
    assert len(ledger_rows) == summary.ideas_run
    assert not any(r.signal == "always" or "holding reference" in r.idea for r in ledger_rows)
    text = summary.report.read_text()
    table = _table_rows(text, "## Holding reference (not a trial)")
    assert table[0] == [
        "hold (sessions)",
        "net bp/trade",
        "98.75% CI bp",
        "3x net bp",
        "Sharpe",
        "DSR",
    ]
    assert [int(r[0]) for r in table[2:]] == holds
    assert module.DSR_NOTE in text
    assert "out-of-sample deflated Sharpe gate (0.9)" in module.DSR_NOTE


def test_families_restricts_the_session(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    summary = _run(module, tmp_path, cycles=1, proposals_per_cycle=3, families=("breakout",))
    assert summary.ideas_run == 3
    assert {r.spec.signal for r in summary.results} == {"breakout"}
    assert "families: breakout" in summary.report.read_text()
    args = module.build_parser().parse_args(["--families", "breakout", "low_vol"])
    assert args.families == ["breakout", "low_vol"]
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--families", "always"])


def test_caps_line_counts_beta_only_passes(tmp_path, monkeypatch):
    module = _module()
    _patched(monkeypatch, module)
    summary = _run(module, tmp_path, cycles=3)
    beta = sum(r.passed and r.excess_bp <= 0 for r in summary.results)
    assert summary.beta_only == beta
    assert f"passed: {summary.passed} ({beta} beta only)" in summary.report.read_text()


def test_an_exception_still_writes_a_partial_report(tmp_path, monkeypatch):
    module = _module()
    calls = _patched(monkeypatch, module)
    real = module.run_idea

    def third_fails(spec, bars, **kwargs):
        if len(calls) == 2:
            raise RuntimeError("disk full")
        return real(spec, bars, **kwargs)

    monkeypatch.setattr(module, "run_idea", third_fails)
    with pytest.raises(RuntimeError, match="disk full"):
        _run(module, tmp_path)
    assert len(parse_ledger(tmp_path / "ledger.md")) == 2  # rows written before it survive
    text = next((tmp_path / "reports").glob("*.md")).read_text()
    assert "PARTIAL REPORT" in text and "error (RuntimeError)" in text
    assert len(_table_rows(text, "## Ideas run this session")) == 4  # header, rule, 2 ideas

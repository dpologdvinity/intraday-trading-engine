"""Tests for scripts/portfolio_backtest.py: the reserved-split guards and the markdown report."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "portfolio_backtest.py"
SYMBOLS = 12


def _module():
    spec = importlib.util.spec_from_file_location("portfolio_backtest", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_bars(start: str, end: str, seed: int = 3) -> Bars:
    """Business-day bars with a mild upward drift for symbols S0..S11 between two dates."""
    rng = np.random.default_rng(seed)
    days = np.arange(np.datetime64(start), np.datetime64(end))
    days = days[np.is_busday(days)]
    steps = 1.0 + rng.normal(0.0005, 0.01, (len(days), SYMBOLS))
    closes = 100.0 * np.cumprod(steps, axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        days.astype(str),
        opens,
        np.maximum(opens, closes),
        np.minimum(opens, closes),
        closes,
        np.full_like(closes, 1e6),
        tuple(f"S{i}" for i in range(SYMBOLS)),
    )


def _patch(module, monkeypatch, requested: list[str]) -> None:
    """Replace data access with synthetic bars and record every split asked for."""

    def fake_load(root, symbols, split):
        # Like `hft.ideas.harness.load_bars`: all history through the split's last year.
        requested.append(split)
        if split == "development":
            return _synthetic_bars("2016-01-04", "2023-01-01")
        return _synthetic_bars("2016-01-04", "2025-01-01")

    monkeypatch.setattr(module, "load_bars", fake_load)
    monkeypatch.setattr(module, "universe_symbols", lambda: [f"S{i}" for i in range(SYMBOLS)])
    monkeypatch.setattr(
        module, "universe_half_spreads", lambda symbols: {name: 1.5 for name in symbols}
    )


def _report(passed: bool, total: float = 12.5) -> dict:
    return {
        "total_pct": total,
        "annualized_pct": 6.1,
        "months_positive": 14,
        "months_total": 24,
        "stress_year_pct": -3.2,
        "sharpe": 0.8,
        "deflated_sharpe": 0.31,
        "max_drawdown_pct": 18.4,
        "holding_total_pct": 40.0,
        "fallback_total_pct": 9.0,
        "unresolved_positions": 0,
        "passed": passed,
    }


def _weights(rows: int) -> list:
    return [
        (f"2022-12-{i + 1:02d}", {"momentum": 0.05 + i / 1000}, 0.95 - i / 1000)
        for i in range(rows)
    ]


def test_cli_default_split_never_loads_holdout(monkeypatch, tmp_path):
    module = _module()
    requested: list[str] = []
    _patch(module, monkeypatch, requested)
    out = tmp_path / "results.md"
    assert module.main(["--root", str(tmp_path), "--out", str(out)]) == 0
    assert requested == ["development"]
    text = out.read_text()
    assert "development" in text.lower() and "2016-01-04" in text
    assert "2022-12-30" in text and "2023-01" not in text  # bars stop with the development years


def test_cli_holdout_flag_is_the_only_way_to_request_holdout_bars(monkeypatch, tmp_path, capsys):
    module = _module()
    requested: list[str] = []
    _patch(module, monkeypatch, requested)
    results = []
    real_simulate = module.simulate

    def recording_simulate(*args, **kwargs):
        results.append(real_simulate(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(module, "simulate", recording_simulate)
    out = tmp_path / "h.md"
    assert module.main(["--root", str(tmp_path), "--out", str(out), "--holdout"]) == 0
    assert requested == ["holdout"]  # one load: history through 2024, warmup included
    assert "holdout is spent" in capsys.readouterr().err
    one_x = results[0]
    assert one_x.dates[0] == "2016-01-04" and one_x.dates[-1] >= "2024-12-01"
    expected_stress = (
        np.prod(1 + one_x.portfolio_daily[np.char.startswith(one_x.dates, "2022")]) - 1
    ) * 100
    report = module.success_report(one_x, years=(2023, 2024), stress_year=2022, trials=125)
    assert report["months_total"] == 24
    assert np.isfinite(report["stress_year_pct"])
    assert report["stress_year_pct"] == pytest.approx(expected_stress)
    text = out.read_text()
    assert "Stress year 2022" in text and f"{expected_stress:+.1f}%" in text
    assert "Total return 2023-2024" in text


def test_cli_without_data_exits_with_one_line_error(tmp_path, capsys):
    module = _module()  # real load_bars on an empty root
    out = tmp_path / "x.md"
    with pytest.raises(SystemExit) as exit_info:
        module.main(["--root", str(tmp_path / "empty"), "--out", str(out)])
    assert exit_info.value.code != 0
    message = str(exit_info.value.code) + capsys.readouterr().err
    assert message.count("\n") <= 1 and "error:" in message and "1Day" in message
    assert not out.exists()


def test_cli_trials_count_the_idea_ledger_plus_the_sleeves(monkeypatch, tmp_path):
    module = _module()
    _patch(module, monkeypatch, [])
    ledger = tmp_path / "ledger.md"
    ledger.write_text(
        "| 2026-12-21 | a | momentum | - | 21 | 5 | +1.0 | x | 0.5 | 1 | 1 | 1 | 1 | fail |\n"
        "| 2026-12-22 | b | momentum | - | 21 | 5 | +1.0 | x | 0.5 | 1 | 1 | 1 | 1 | fail |\n"
    )
    out = tmp_path / "r.md"
    assert module.main(["--out", str(out), "--ledger", str(ledger)]) == 0
    assert "counts 127 trials" in out.read_text()  # 124 prior + 2 ledger rows + 1 sleeve


def test_cli_refuses_the_test_split(monkeypatch, tmp_path, capsys):
    module = _module()
    requested: list[str] = []
    _patch(module, monkeypatch, requested)
    with pytest.raises(SystemExit) as exit_info:
        module.main(["--split", "test", "--out", str(tmp_path / "x.md")])
    assert exit_info.value.code != 0
    assert "reserved" in (str(exit_info.value.code) + capsys.readouterr().err)
    assert requested == []


def test_render_leads_with_percent_and_pass_line():
    module = _module()
    text = module.render(_report(False), _report(False, total=9.0), _weights(15))
    lines = text.splitlines()
    assert lines[0].startswith("# ")
    table = [line for line in lines if line.startswith("| ")]
    assert "1x costs" in table[0] and "3x costs" in table[0]
    assert "+12.5%" in table[2] and "+9.0%" in table[2]  # total return is the first data row
    assert text.index("| Sharpe |") > text.index("+12.5%")
    assert "FAIL" in text and "20" in text and "0.5" in text  # the rule is stated with the verdict
    assert "reference, not a gate" in text
    assert "+40.0%" in text and "+9.0%" in text  # holding and fallback-alone references
    assert "cost-free" in text and "same decisions" in text and "plan 2" in text
    assert "experiment 19" in text and "not fresh" in text  # momentum's holdout was seen
    assert "half-cent" in text and "PBO" in text and "shadow" in text
    assert "last 12 allocation rows" in text and "final allocator weights" not in text
    assert "/home/" not in text


def test_render_shows_pass_and_only_the_last_twelve_allocation_rows():
    module = _module()
    text = module.render(_report(True), _report(True), _weights(15))
    assert "**Result: PASS.**" in text and "FAIL" not in text
    assert "2022-12-15" in text and "2022-12-04" in text
    assert "2022-12-03" not in text


def test_render_verdict_needs_a_positive_3x_run():
    module = _module()
    text = module.render(_report(True), _report(True, total=-0.5), _weights(3))
    assert "**Result: FAIL.**" in text
    assert "3x-cost run must have a positive total return" in text
    assert "**Result: PASS.**" in module.render(_report(True), _report(True), _weights(3))


def _series_dir(root: Path, variant: str = "abc123def456", horizon: str = "overnight") -> Path:
    """A variant directory like `artifacts/sleeves/<id>`: config, out-of-sample returns, dates."""
    folder = root / variant
    folder.mkdir(parents=True)
    days = np.arange(np.datetime64("2019-01-02"), np.datetime64("2023-01-01"))
    days = days[np.is_busday(days)]
    rng = np.random.default_rng(7)
    np.save(folder / "oos-daily.npy", rng.normal(0.0004, 0.004, len(days)))
    np.save(folder / "oos-dates.npy", days.astype("U10"))
    (folder / "config.json").write_text(
        f'{{"variant": "{variant}", "horizon": "{horizon}", "name": "{horizon}-m1-topall-default"}}'
    )
    return folder


def test_load_series_sleeve_names_it_after_the_variant_and_takes_its_horizon(tmp_path):
    module = _module()
    folder = _series_dir(tmp_path)
    sleeve = module.load_series_sleeve(folder)
    assert sleeve.name == "sleeve-abc123def456"
    assert sleeve.horizon == "overnight"
    assert sleeve.covers("2019-01-02") and not sleeve.covers("2018-12-31")
    saved = np.load(folder / "oos-daily.npy")
    assert sleeve.daily_return("2019-01-02") == pytest.approx(float(saved[0]))


def test_load_series_sleeve_rejects_a_directory_without_the_series(tmp_path):
    module = _module()
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="oos-daily.npy"):
        module.load_series_sleeve(tmp_path / "empty")


def test_cli_series_sleeve_appears_in_the_allocation_rows_and_the_command(monkeypatch, tmp_path):
    module = _module()
    _patch(module, monkeypatch, [])
    first = _series_dir(tmp_path / "sleeves", "aaa111aaa111", "intraday")
    second = _series_dir(tmp_path / "sleeves", "bbb222bbb222", "overnight")
    ledger = tmp_path / "ledger.md"
    ledger.write_text("")
    out = tmp_path / "r.md"
    args = ["--out", str(out), "--ledger", str(ledger), "--series", str(first)]
    assert module.main([*args, "--series", str(second)]) == 0
    text = out.read_text()
    header = next(line for line in text.splitlines() if line.startswith("| Date |"))
    assert "momentum" in header and "sleeve-aaa111aaa111" in header
    assert "sleeve-bbb222bbb222" in header and header.rstrip().endswith("fallback |")
    assert "--series" in text and "/home/" not in text
    assert "counts 127 trials" in text  # 124 prior + no ledger rows + momentum + 2 series
    assert "does not reprice them" in text
    assert "momentum, sleeve-aaa111aaa111 and sleeve-bbb222bbb222 sleeves" in text
    assert "sleeve-search-results.md" in text


def test_cli_default_out_separates_the_series_diagnostic(monkeypatch, tmp_path):
    """Without --out, a --series run must not overwrite the main dry-run document."""
    module = _module()
    _patch(module, monkeypatch, [])
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    ledger = tmp_path / "ledger.md"
    ledger.write_text("")
    assert module.main(["--ledger", str(ledger)]) == 0
    main_doc = tmp_path / "docs" / "portfolio-backtest-results.md"
    series_doc = tmp_path / "docs" / "portfolio-backtest-series-results.md"
    assert main_doc.is_file() and not series_doc.exists()
    before = main_doc.read_text()
    folder = _series_dir(tmp_path / "sleeves")
    assert module.main(["--ledger", str(ledger), "--series", str(folder)]) == 0
    assert main_doc.read_text() == before
    text = series_doc.read_text()
    assert "--out docs/portfolio-backtest-series-results.md" in text
    assert "--out docs/portfolio-backtest-results.md" in before


def test_cli_holdout_refuses_a_series_outside_the_scored_years(monkeypatch, tmp_path, capsys):
    """A 2019-2022 series contributes nothing to 2023-2024; it is refused, not zero-filled."""
    module = _module()
    requested: list[str] = []
    _patch(module, monkeypatch, requested)
    folder = _series_dir(tmp_path / "sleeves")
    out = tmp_path / "r.md"
    with pytest.raises(SystemExit) as exit_info:
        module.main(["--out", str(out), "--holdout", "--series", str(folder)])
    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert "sleeve-abc123def456" in error and "2023-2024" in error
    assert not out.exists() and requested == []  # refused before any holdout bar is read


def test_series_label_keeps_a_symlinked_artifact_directory(monkeypatch, tmp_path):
    """A worktree's `artifacts` is often a symlink to the main checkout's: the label must
    name the directory the reader passes (`artifacts/sleeves-rawfloor/<variant>`), not the
    symlink target or a hard-coded `artifacts/sleeves/<variant>`."""
    module = _module()
    repo, shared = tmp_path / "repo", tmp_path / "shared"
    (shared / "sleeves-rawfloor" / "68be0cdc6c93").mkdir(parents=True)
    repo.mkdir()
    (repo / "artifacts").symlink_to(shared, target_is_directory=True)
    monkeypatch.setattr(module, "ROOT", repo)
    folder = repo / "artifacts" / "sleeves-rawfloor" / "68be0cdc6c93"
    assert module._series_label(folder) == "artifacts/sleeves-rawfloor/68be0cdc6c93"
    monkeypatch.chdir(repo)  # a relative argument, as typed from the repository root
    assert module._series_label(Path("artifacts/sleeves-rawfloor/68be0cdc6c93")) == (
        "artifacts/sleeves-rawfloor/68be0cdc6c93"
    )

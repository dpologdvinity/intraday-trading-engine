"""Tests for scripts/try_idea.py: ledger counting, the reserved-split guard and recording."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "try_idea.py"
LEDGER_HEADER = (
    "| date | idea | signal | params | hold | n | net bp | 95% CI bp | positive share "
    "| 3x net bp | excess bp | Sharpe | DSR | verdict |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
)


def _module():
    spec = importlib.util.spec_from_file_location("try_idea", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ledger(tmp_path: Path, rows: int) -> Path:
    path = tmp_path / "ledger.md"
    body = "".join(
        f"| 2026-12-2{i} | idea{i} | momentum | - | 21 | 5 | +1.0 | x | 0.5 | 1 | 1 | 1 | 1 | fail |\n"
        for i in range(rows)
    )
    path.write_text(
        "# Idea ledger\n\nPurpose paragraph with | a pipe-free line.\n\n" + LEDGER_HEADER + body
    )
    return path


def _synthetic_bars(days: int = 400, symbols: int = 12, start: str = "2016-01-04") -> Bars:
    rng = np.random.default_rng(3)
    dates = np.arange(np.datetime64(start), np.datetime64(start) + np.timedelta64(days * 2, "D"))
    dates = dates[np.is_busday(dates)][:days]
    steps = 1.0 + rng.normal(0.0005, 0.01, (days, symbols))
    closes = 100.0 * np.cumprod(steps, axis=0)
    opens = np.vstack([closes[:1], closes[:-1]])
    return Bars(
        dates.astype(str),
        opens,
        np.maximum(opens, closes),
        np.minimum(opens, closes),
        closes,
        np.full_like(closes, 1e6),
        tuple(f"S{i}" for i in range(symbols)),
    )


def test_ledger_trials_counts_rows_plus_prior(tmp_path):
    module = _module()
    assert module.ledger_trials(_ledger(tmp_path, 0)) == module.PRIOR_TRIALS == 124
    assert module.ledger_trials(_ledger(tmp_path, 3)) == 127
    assert module.ledger_trials(tmp_path / "missing.md") == 124


def test_cli_rejects_test_split(tmp_path, capsys):
    module = _module()
    argv = ["--signal", "momentum", "--param", "lookback=5", "--param", "top=2", "--split", "test"]
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv + ["--ledger", str(_ledger(tmp_path, 0))])
    assert exit_info.value.code != 0
    assert "reserved" in (str(exit_info.value.code) + capsys.readouterr().err)


def test_cli_record_appends_one_row(tmp_path, monkeypatch, capsys):
    module = _module()
    monkeypatch.setattr(module, "load_bars", lambda root, symbols, split: _synthetic_bars())
    monkeypatch.setattr(module, "universe_symbols", lambda: [f"S{i}" for i in range(12)])
    monkeypatch.setattr(module, "universe_half_spreads", lambda symbols: np.full(len(symbols), 1.5))
    ledger = _ledger(tmp_path, 2)
    argv = [
        "--signal",
        "momentum",
        "--param",
        "lookback=60",
        "--param",
        "skip=5",
        "--param",
        "top=3",
        "--hold",
        "10",
        "--ledger",
        str(ledger),
    ]
    assert module.main(argv) == 0
    assert module.ledger_trials(ledger) == 126  # no --record: nothing written
    assert "127 trials" in capsys.readouterr().out
    assert module.main(argv + ["--record"]) == 0
    assert module.ledger_trials(ledger) == 127
    last = ledger.read_text().rstrip("\n").splitlines()[-1]
    assert (
        last.startswith("| ")
        and "momentum" in last
        and "lookback=60" in last
        and "127 trials" in last
    )
    assert module.main(argv + ["--record"]) == 0
    assert "128 trials" in ledger.read_text().splitlines()[-1]


def test_param_values_parse_int_then_float_then_string():
    module = _module()
    assert module.parse_params(["a=252", "b=0.5", "c=text"]) == {"a": 252, "b": 0.5, "c": "text"}
    with pytest.raises(ValueError):
        module.parse_params(["novalue"])


def test_holdout_prints_a_spent_warning(tmp_path, monkeypatch, capsys):
    module = _module()
    monkeypatch.setattr(
        module, "load_bars", lambda root, symbols, split: _synthetic_bars(start="2023-01-02")
    )
    monkeypatch.setattr(module, "universe_symbols", lambda: [f"S{i}" for i in range(12)])
    monkeypatch.setattr(module, "universe_half_spreads", lambda symbols: np.full(len(symbols), 1.5))
    argv = ["--signal", "always", "--split", "holdout", "--ledger", str(_ledger(tmp_path, 0))]
    assert module.main(argv) == 0
    assert "holdout is spent" in capsys.readouterr().err

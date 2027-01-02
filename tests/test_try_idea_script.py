"""Tests for scripts/try_idea.py: ledger counting, the reserved-split guard and recording."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.harness import PRIOR_TRIALS, ledger_header
from hft.ideas.signals import Bars

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "try_idea.py"
LEDGER_HEADER = (
    "| date | idea | signal | params | hold | n | net bp | 98.75% CI bp | positive share "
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
    assert module.ledger_trials(_ledger(tmp_path, 0)) == PRIOR_TRIALS == 124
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


def _patch_data(module, monkeypatch, bars: Bars) -> None:
    monkeypatch.setattr(module, "load_bars", lambda root, symbols, split: bars)
    monkeypatch.setattr(module, "universe_symbols", lambda: list(bars.symbols))
    monkeypatch.setattr(module, "universe_half_spreads", lambda symbols: np.full(len(symbols), 1.5))


def test_record_refuses_a_zero_trade_row(tmp_path, monkeypatch, capsys):
    module = _module()
    _patch_data(module, monkeypatch, _synthetic_bars(days=30))  # too short for the lookback
    ledger = _ledger(tmp_path, 1)
    before = ledger.read_text()
    argv = ["--signal", "momentum", "--param", "lookback=60", "--param", "top=3"]
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv + ["--ledger", str(ledger), "--record"])
    assert exit_info.value.code != 0
    assert "no trades" in str(exit_info.value.code) + capsys.readouterr().err
    assert ledger.read_text() == before


def test_missing_data_root_exits_with_one_line_error(tmp_path, capsys):
    module = _module()
    ledger = _ledger(tmp_path, 0)
    argv = ["--signal", "always", "--root", str(tmp_path / "nowhere"), "--ledger", str(ledger)]
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv + ["--record"])
    assert exit_info.value.code != 0
    message = str(exit_info.value.code) + capsys.readouterr().err
    assert "1Day" in message and "--root" in message
    assert module.ledger_trials(ledger) == 124  # nothing recorded


def test_missing_signal_params_are_named_before_any_data_is_read(tmp_path, monkeypatch, capsys):
    module = _module()

    def no_data(*args):
        raise AssertionError("data must not be read")

    monkeypatch.setattr(module, "load_bars", no_data)
    argv = ["--signal", "momentum", "--param", "top=3", "--ledger", str(_ledger(tmp_path, 0))]
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv)
    assert exit_info.value.code != 0
    err = capsys.readouterr().err
    assert "lookback" in err and "top" not in err.split("missing")[-1]


def test_printed_labels_name_the_interval_level_and_the_statistic(tmp_path, monkeypatch, capsys):
    module = _module()
    _patch_data(module, monkeypatch, _synthetic_bars())
    argv = ["--signal", "always", "--hold", "21", "--ledger", str(_ledger(tmp_path, 0))]
    assert module.main(argv) == 0
    out = capsys.readouterr().out
    assert "98.75% CI" in out and "95%" not in out
    assert "mean 21-session hold return of the names entered each day" in out


def test_record_into_a_new_ledger_writes_the_header_first(tmp_path, monkeypatch):
    module = _module()
    _patch_data(module, monkeypatch, _synthetic_bars())
    ledger = tmp_path / "new-ledger.md"
    assert module.main(["--signal", "always", "--ledger", str(ledger), "--record"]) == 0
    lines = ledger.read_text().splitlines()
    start = lines.index(LEDGER_HEADER.splitlines()[0])  # after the sleeve-rows note
    assert lines[start + 1].startswith("| --- |")
    assert ledger_header() == LEDGER_HEADER
    assert module.ledger_trials(ledger) == 125


def test_record_writes_header_into_empty_ledger(tmp_path, monkeypatch):
    module = _module()
    _patch_data(module, monkeypatch, _synthetic_bars())
    ledger = tmp_path / "empty-ledger.md"
    ledger.write_text("")
    assert module.main(["--signal", "always", "--ledger", str(ledger), "--record"]) == 0
    lines = ledger.read_text().splitlines()
    start = lines.index(LEDGER_HEADER.splitlines()[0])  # after the sleeve-rows note
    assert lines[start + 1].startswith("| --- |")
    assert module.ledger_trials(ledger) == 125


def test_holdout_rows_carry_a_split_marker_in_the_idea_name(tmp_path, monkeypatch):
    from hft.ideas.proposer import parse_ledger

    module = _module()
    _patch_data(module, monkeypatch, _synthetic_bars(start="2023-01-02"))
    ledger = _ledger(tmp_path, 0)
    base = ["--signal", "always", "--hold", "5", "--ledger", str(ledger), "--record"]
    assert module.main(base + ["--split", "holdout", "--name", "my idea"]) == 0
    assert module.main(base + ["--split", "holdout"]) == 0
    _patch_data(module, monkeypatch, _synthetic_bars())
    assert module.main(base + ["--name", "dev idea"]) == 0
    rows = parse_ledger(ledger)
    assert [r.idea for r in rows] == ["my idea [holdout]", "always holdout [holdout]", "dev idea"]
    assert [r.split for r in rows] == ["holdout", "holdout", "development"]


def _write_parquet_symbol(root: Path, symbol: str, seed: int) -> None:
    """Synthetic daily bars (2019-2020) in the layout `hft.ml.download` writes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from hft.ml.download import SCHEMA

    days = np.arange(np.datetime64("2019-01-02"), np.datetime64("2021-01-01"))
    days = days[np.is_busday(days)]
    stamps = (days.astype("datetime64[s]").astype("int64") + 5 * 3600) * 1_000_000_000
    rng = np.random.default_rng(seed)
    price = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(days)))
    table = pa.table(
        {
            "t": stamps,
            "o": price,
            "h": price + 1,
            "l": price - 1,
            "c": price,
            "v": np.full(len(days), 1e6),
            "vw": price,
            "n": np.full(len(days), 10, dtype="int64"),
        },
        schema=SCHEMA,
    )
    years = days.astype("datetime64[Y]").astype(int) + 1970
    folder = root / "1Day" / symbol
    folder.mkdir(parents=True)
    for year in np.unique(years):
        pq.write_table(table.filter(pa.array(years == year)), folder / f"{year}.parquet")


def _broad_setup(tmp_path: Path, names: str):
    root = tmp_path / "broad"
    for seed, symbol in enumerate(["AAPL", "NEWA", "NEWB"]):
        _write_parquet_symbol(root, symbol, seed)
    symbols = tmp_path / "mini-list.txt"
    symbols.write_text(names)
    argv = [
        "--root",
        str(root),
        "--symbols-file",
        str(symbols),
        "--signal",
        "momentum",
        "--param",
        "lookback=60",
        "--param",
        "skip=5",
        "--param",
        "top=1",
        "--hold",
        "5",
        "--ledger",
        str(_ledger(tmp_path, 0)),
    ]
    return argv


def test_broad_run_needs_a_default_spread_for_outside_symbols(tmp_path, capsys):
    module = _module()
    argv = _broad_setup(tmp_path, "AAPL\nNEWA\nNEWB\n")
    with pytest.raises(SystemExit) as exit_info:
        module.main(argv)
    assert exit_info.value.code != 0
    assert "--half-spread-default" in capsys.readouterr().err


def test_broad_run_records_a_marked_row_using_the_default_spread(tmp_path):
    module = _module()
    argv = _broad_setup(tmp_path, "# mini\nAAPL\nNEWA\nNEWB\n") + ["--half-spread-default", "5"]
    assert module.main(argv + ["--record"]) == 0
    ledger = Path(argv[argv.index("--ledger") + 1])
    last = ledger.read_text().rstrip("\n").splitlines()[-1]
    assert "momentum development [broad:mini-list]" in last


def test_default_spread_is_refused_without_a_symbols_file(tmp_path, capsys):
    module = _module()
    argv = [
        "--signal",
        "always",
        "--half-spread-default",
        "5",
        "--ledger",
        str(_ledger(tmp_path, 0)),
    ]
    with pytest.raises(SystemExit):
        module.main(argv)
    assert "--symbols-file" in capsys.readouterr().err


def test_broad_marker_stem_is_sanitised(tmp_path):
    module = _module()
    argv = _broad_setup(tmp_path, "AAPL\nNEWA\nNEWB\n") + ["--half-spread-default", "5"]
    symbols = tmp_path / "my list.v2.txt"
    symbols.write_text("AAPL\nNEWA\nNEWB\n")
    argv[argv.index("--symbols-file") + 1] = str(symbols)
    assert module.main(argv + ["--record"]) == 0
    last = Path(argv[argv.index("--ledger") + 1]).read_text().splitlines()[-1]
    assert "[broad:my-list-v2]" in last

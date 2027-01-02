"""Tests for the sleeve search grid, its ledger rows and the training notebook."""

import importlib.util
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.harness import LEDGER_COLUMNS, PRIOR_TRIALS, ledger_header, ledger_trials
from hft.ml import sleeve_search
from hft.ml.labels import SleeveHorizon
from hft.ml.sleeve_search import GRID, ledger_row, run_grid
from hft.ml.sleeve_train import SleeveSpec, variant_id

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "train.ipynb"
SCRIPT = REPO / "scripts" / "sleeve_search.py"


def _fold(year: int, trades: int = 10, per_trade: float = 0.001, total: float = 0.02) -> dict:
    return {
        "year": year,
        "trades": trades,
        "per_trade": per_trade,
        "hit_rate": 0.6,
        "daily_difference": 0.0002,
        "daily_difference_ci95": [-0.0001, 0.0005],
        "at_3x": {"total": total, "trades": trades, "unresolved": 0, "daily_difference": 0.0},
    }


class FakeSleeve:
    """Stands in for `run_sleeve`: writes tiny oos files and returns a canned summary."""

    def __init__(self, difference=None, passed=None):
        self.calls: list[dict] = []
        self.difference = difference or {}
        self.passed = passed or {}

    def __call__(self, spec, bars, frame, half_spreads, *, out, threads, trials, rounds):
        vid = variant_id(spec)
        self.calls.append(
            {"spec": spec, "bars": bars, "frame": frame, "threads": threads, "trials": trials}
            | {"rounds": rounds}
        )
        folder = Path(out) / vid
        folder.mkdir(parents=True, exist_ok=True)
        days = 40
        dates = (np.datetime64("2019-01-02") + np.arange(days)).astype("U10")
        rng = np.random.default_rng(len(self.calls))
        np.save(folder / "oos-daily.npy", rng.normal(0.0005, 0.01, days))
        np.save(folder / "oos-dates.npy", dates)
        return {
            "variant": vid,
            "folds": {str(y): _fold(y) for y in (2019, 2020, 2021, 2022)},
            "mean_daily_difference": self.difference.get(spec.name, 0.0001),
            "mean_sharpe": 1.25,
            "deflated_sharpe": 0.8,
            "trades": 40,
            "days_with_trades": 30,
            "unresolved": 0,
            "passed": self.passed.get(spec.name, False),
            "weights": {"fold-2019.txt": f"sha-{vid}"},
            "oos_sha256": "abc",
        }


@pytest.fixture
def patched(monkeypatch):
    """Patch data loading and `run_sleeve`; return the fake so tests can configure it."""
    fake = FakeSleeve()
    loads: list[tuple] = []

    def fake_load(root, symbols):
        loads.append((root, tuple(symbols)))
        return "BARS", "FRAME", np.zeros(1)

    monkeypatch.setattr(sleeve_search, "load_development", fake_load)
    monkeypatch.setattr(sleeve_search, "run_sleeve", fake)
    fallbacks: list[tuple] = []

    def fake_fallbacks(root, bars):
        fallbacks.append((root, bars))
        return {"AAA": 0, "BBB": 3, "CCC": 2}

    monkeypatch.setattr(sleeve_search, "factor_fallbacks", fake_fallbacks)
    fake.loads = loads
    fake.fallbacks = fallbacks
    return fake


def _ledger(tmp_path: Path, rows: int = 0) -> Path:
    path = tmp_path / "ledger.md"
    body = "".join(
        f"| 2026-12-2{i} | idea{i} | momentum | - | 21 | 5 | +1.0 | x | 0.5 | 1 | 1 | 1 | 1 | fail |\n"
        for i in range(rows)
    )
    path.write_text("# Ledger\n\n" + ledger_header() + body)
    return path


def _specs(count: int) -> list[SleeveSpec]:
    return GRID[:count]


def test_grid_has_36_unique_variants():
    assert len(GRID) == 36
    assert len({variant_id(s) for s in GRID}) == 36
    assert len({s.name for s in GRID}) == 36
    assert {s.horizon for s in GRID} == {SleeveHorizon.INTRADAY, SleeveHorizon.OVERNIGHT}
    assert {s.margin_multiple for s in GRID} == {1.0, 1.5, 2.0}
    assert {s.top for s in GRID} == {None, 5, 10}
    assert {json.dumps(s.params) for s in GRID} == {
        "null",
        json.dumps({"num_leaves": 15, "min_data_in_leaf": 400}),
    }


def test_grid_names_follow_the_pattern():
    names = {s.name for s in GRID}
    assert "intraday-m1-top5-default" in names
    assert "overnight-m1.5-topall-nl15-md400" in names
    assert GRID[0].name == "intraday-m1-topall-default"
    assert all(s.horizon == SleeveHorizon.INTRADAY for s in GRID[:18])  # --limit is a prefix


def test_run_grid_appends_one_ledger_row_per_spec(tmp_path, patched):
    ledger = _ledger(tmp_path, rows=2)
    specs = _specs(3)
    summary = run_grid(specs, tmp_path / "data", tmp_path / "out", ledger=ledger, log=lambda _: 0)
    lines = ledger.read_text().splitlines()
    rows = [line for line in lines if line.startswith("| 20")]
    assert len(rows) == 2 + 3
    assert ledger_trials(ledger) == PRIOR_TRIALS + 5
    for spec, row in zip(specs, rows[2:], strict=True):
        assert f"sleeve {variant_id(spec)} {spec.name}" in row
        assert f"({PRIOR_TRIALS + 2 + 3} trials)" in row
    assert summary["trials"] == PRIOR_TRIALS + 2 + 3
    assert [c["trials"] for c in patched.calls] == [summary["trials"]] * 3  # fixed up front


def test_run_grid_loads_data_once_and_passes_settings(tmp_path, patched):
    run_grid(
        _specs(3),
        tmp_path / "data",
        tmp_path / "out",
        threads=2,
        rounds=77,
        ledger=_ledger(tmp_path),
        symbols=["AAA", "BBB"],
        log=lambda _: 0,
    )
    assert patched.loads == [(tmp_path / "data", ("AAA", "BBB"))]
    assert {(c["bars"], c["frame"], c["threads"], c["rounds"]) for c in patched.calls} == {
        ("BARS", "FRAME", 2, 77)
    }


def test_run_grid_writes_runs_jsonl_and_summary(tmp_path, patched):
    out = tmp_path / "out"
    summary = run_grid(_specs(3), tmp_path, out, ledger=_ledger(tmp_path), threads=3, rounds=50)
    runs = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    assert [r["variant"] for r in runs] == [variant_id(s) for s in _specs(3)]
    assert all("folds" not in r for r in runs)
    assert runs[0]["spec"] == {
        "name": "intraday-m1-topall-default",
        "horizon": "intraday",
        "margin_multiple": 1.0,
        "top": None,
        "params": None,
        "seed": 0,
    }
    assert runs[0]["mean_daily_difference"] == 0.0001
    on_disk = json.loads((out / "summary.json").read_text())
    assert on_disk == summary
    assert set(on_disk) == {
        "trials",
        "pbo",
        "best",
        "frozen",
        "frozen_blocked_by_pbo",
        "weights",
        "threads",
        "rounds",
        "factor_fallbacks",
    }
    assert (on_disk["threads"], on_disk["rounds"]) == (3, 50)
    assert 0.0 <= on_disk["pbo"] <= 1.0


def test_pbo_is_none_for_a_single_spec(tmp_path, patched):
    summary = run_grid(_specs(1), tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert summary["pbo"] is None


def test_best_is_the_highest_mean_daily_difference(tmp_path, patched):
    specs = _specs(4)
    patched.difference = {specs[2].name: 0.01, specs[0].name: 0.005}
    summary = run_grid(specs, tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert summary["best"] == variant_id(specs[2])
    assert summary["frozen"] == []  # nothing passed
    assert summary["weights"] == {}


def test_frozen_contains_only_passed_specs(tmp_path, patched):
    specs = _specs(6)
    patched.difference = {s.name: 0.001 * (i + 1) for i, s in enumerate(specs)}
    patched.passed = {specs[i].name: True for i in (0, 1, 2, 3)}  # specs 4, 5 rank higher, fail
    summary = run_grid(specs, tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert summary["best"] == variant_id(specs[5])
    assert summary["frozen"] == [variant_id(specs[i]) for i in (3, 2, 1)]  # top 3, best first
    assert set(summary["weights"]) == set(summary["frozen"])
    assert summary["weights"][variant_id(specs[3])] == {
        "fold-2019.txt": f"sha-{variant_id(specs[3])}"
    }


def test_frozen_is_empty_when_pbo_is_too_high(tmp_path, patched, monkeypatch):
    """The registered freeze rule: PBO >= 0.5 blocks every freeze, whatever passed."""
    specs = _specs(4)
    patched.passed = {s.name: True for s in specs}
    monkeypatch.setattr(sleeve_search, "pbo", lambda matrix, blocks: 0.6)
    summary = run_grid(specs, tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert summary["pbo"] == 0.6
    assert summary["frozen"] == []
    assert summary["weights"] == {}
    assert summary["frozen_blocked_by_pbo"] is True
    on_disk = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert on_disk["frozen_blocked_by_pbo"] is True


def test_frozen_is_empty_without_a_pbo_estimate(tmp_path, patched):
    """No estimate (one spec) cannot freeze: the pre-registration requires one below 0.5."""
    specs = _specs(1)
    patched.passed = {specs[0].name: True}
    summary = run_grid(specs, tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert summary["pbo"] is None
    assert summary["frozen"] == []
    assert summary["frozen_blocked_by_pbo"] is True


def test_frozen_not_blocked_flag_is_false_when_pbo_is_low(tmp_path, patched, monkeypatch):
    specs = _specs(4)
    patched.passed = {s.name: True for s in specs}
    monkeypatch.setattr(sleeve_search, "pbo", lambda matrix, blocks: 0.2)
    summary = run_grid(specs, tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))
    assert len(summary["frozen"]) == 3
    assert summary["frozen_blocked_by_pbo"] is False


def test_run_grid_refuses_an_empty_spec_list(tmp_path, patched):
    with pytest.raises(ValueError, match="at least one spec"):
        run_grid([], tmp_path, tmp_path / "out", ledger=_ledger(tmp_path))


def test_ledger_row_follows_the_ledger_columns(tmp_path, patched):
    spec = SleeveSpec(
        "overnight-m1.5-top5-nl15-md400",
        SleeveHorizon.OVERNIGHT,
        1.5,
        5,
        {"num_leaves": 15, "min_data_in_leaf": 400},
    )
    summary = patched(spec, None, None, None, out=tmp_path, threads=4, trials=130, rounds=1)
    summary["passed"] = True
    cells = [
        c.strip() for c in ledger_row(spec, summary, 130, date(2026, 12, 21)).strip("|").split("|")
    ]
    assert len(cells) == len(LEDGER_COLUMNS)
    row = dict(zip(LEDGER_COLUMNS, cells, strict=True))
    assert row["date"] == "2026-12-21"
    assert row["idea"] == f"sleeve {variant_id(spec)} {spec.name}"
    assert row["signal"] == "sleeve"
    assert row["hold"] == "1"
    assert row["n"] == "40"
    assert row["net bp"] == "+10.0 bp/trade"  # per_trade 0.001 in every fold
    assert row["98.75% CI bp"] == "95%/day: -1.0 .. +5.0 bp"
    assert row["positive share"] == "0.60"
    assert row["3x net bp"] == "+2.0%/yr"
    assert row["excess bp"] == "+1.0 bp/day"
    assert row["Sharpe"] == "1.25"
    assert row["DSR"] == "0.80 (130 trials)"
    assert row["verdict"] == "pass (sleeve rule)"
    assert "horizon=overnight" in row["params"] and "top=5" in row["params"]
    assert "margin=1.5" in row["params"] and "params=nl15-md400" in row["params"]


def test_ledger_row_weights_per_trade_by_fold_trades(tmp_path, patched):
    spec = GRID[0]
    summary = patched(spec, None, None, None, out=tmp_path, threads=4, trials=1, rounds=1)
    summary["folds"] = {
        "2019": _fold(2019, trades=30, per_trade=0.002),
        "2020": _fold(2020, trades=10, per_trade=-0.002),
    }
    summary["trades"] = 40
    row = ledger_row(spec, summary, 1, date(2026, 12, 21))
    assert "| +10.0 bp/trade |" in row  # (30 * 20 + 10 * -20) / 40 = 10 bp


def test_ledger_row_handles_a_variant_with_no_trades(tmp_path, patched):
    spec = GRID[0]
    summary = patched(spec, None, None, None, out=tmp_path, threads=4, trials=1, rounds=1)
    summary["folds"] = {"2019": _fold(2019, trades=0, per_trade=0.0)}
    summary["trades"] = 0
    assert "| 0 | +0.0 bp/trade |" in ledger_row(spec, summary, 1, date(2026, 12, 21))


def test_load_development_caps_the_year_for_the_feature_frame(tmp_path, monkeypatch):
    seen: dict = {}
    frame = sleeve_search.DailyFrame(
        np.array(["2022-01-03", "2022-01-04"], "datetime64[D]"),
        np.array(["AAA"]),
        np.zeros((2, 1, 3)),
        np.zeros((2, 1)),
        np.ones((2, 1), bool),
    )
    bars = type("B", (), {"symbols": ("AAA",), "dates": np.array(["2022-01-04"])})()
    monkeypatch.setattr(sleeve_search, "load_bars", lambda root, symbols, split: bars)

    def fake_frame(root, symbols, **kwargs):
        seen.update(kwargs)
        return frame

    monkeypatch.setattr(sleeve_search, "daily_frame", fake_frame)
    monkeypatch.setattr(sleeve_search, "universe_half_spreads", lambda names: np.ones(len(names)))
    _, loaded, spreads = sleeve_search.load_development(tmp_path, ["AAA"])
    assert seen == {"until_year": 2022}
    assert [str(d) for d in loaded.dates] == ["2022-01-04"]  # cut to the bars' calendar
    assert loaded.x.shape == (1, 1, 3) and spreads.shape == (1,)


def test_load_development_holdout_split_caps_at_2024(tmp_path, monkeypatch):
    seen: dict = {}
    frame = sleeve_search.DailyFrame(
        np.array(["2024-01-03"], "datetime64[D]"),
        np.array(["AAA"]),
        np.zeros((1, 1, 3)),
        np.zeros((1, 1)),
        np.ones((1, 1), bool),
    )
    bars = type("B", (), {"symbols": ("AAA",), "dates": np.array(["2024-01-03"])})()

    def fake_bars(root, symbols, split):
        seen["split"] = split
        return bars

    monkeypatch.setattr(sleeve_search, "load_bars", fake_bars)
    monkeypatch.setattr(
        sleeve_search, "daily_frame", lambda root, symbols, **kw: seen.update(kw) or frame
    )
    monkeypatch.setattr(sleeve_search, "universe_half_spreads", lambda names: np.ones(len(names)))
    sleeve_search.load_development(tmp_path, ["AAA"], split="holdout")
    assert seen == {"split": "holdout", "until_year": 2024}


def _script():
    spec = importlib.util.spec_from_file_location("sleeve_search_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_limit_takes_the_first_specs_and_forwards_options(tmp_path, monkeypatch):
    module = _script()
    seen: dict = {}

    def fake_run_grid(specs, root, out, **kwargs):
        seen.update(specs=specs, root=root, out=out, **kwargs)
        return {}

    monkeypatch.setattr(module, "run_grid", fake_run_grid)
    ledger = tmp_path / "ledger.md"
    argv = ["--root", "d", "--out", "o", "--limit", "2", "--threads", "3", "--rounds", "9"]
    assert module.main(argv + ["--ledger", str(ledger)]) == 0
    assert [s.name for s in seen["specs"]] == [s.name for s in GRID[:2]]
    assert (seen["root"], seen["out"]) == (Path("d"), Path("o"))
    assert (seen["threads"], seen["rounds"], seen["ledger"]) == (3, 9, ledger)
    assert module.main(["--out", str(tmp_path / "full")]) == 0 and len(seen["specs"]) == 36


def test_cli_refuses_an_out_that_already_holds_a_grid_unless_forced(tmp_path, monkeypatch, capsys):
    """A re-run would overwrite variant folders and duplicate runs.jsonl and ledger rows."""
    module = _script()
    calls: list[Path] = []
    monkeypatch.setattr(module, "run_grid", lambda specs, root, out, **kw: calls.append(out))
    out = tmp_path / "sleeves"
    out.mkdir()
    (out / "summary.json").write_text("{}")
    ledger = tmp_path / "ledger.md"
    with pytest.raises(SystemExit) as stop:
        module.main(["--out", str(out), "--ledger", str(ledger)])
    assert stop.value.code == 2 and calls == []
    error = capsys.readouterr().err.strip()
    assert "summary.json" in error and "--force" in error and len(error.splitlines()) == 1
    assert module.main(["--out", str(out), "--ledger", str(ledger), "--force"]) == 0
    assert calls == [out]


def test_documented_smoke_run_uses_a_temporary_out_and_ledger():
    """The smoke example must not write into artifacts/sleeves or the repository ledger."""
    smoke = next(line for line in SCRIPT.read_text().splitlines() if "smoke" in line)
    assert "--out /tmp/" in smoke and "--ledger /tmp/" in smoke


def test_cli_rejects_a_non_positive_limit():
    with pytest.raises(SystemExit) as stop:
        _script().main(["--limit", "0"])
    assert stop.value.code == 2


def test_cli_missing_data_exits_with_one_line_error(tmp_path, capsys):
    module = _script()
    argv = ["--root", str(tmp_path / "nowhere"), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as stop:
        module.main(argv + ["--ledger", str(_ledger(tmp_path)), "--limit", "1"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.startswith("error: no 1Day directory")


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text())


def _code_cells(notebook: dict) -> list[str]:
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_notebook_has_platform_detection_cell():
    first = _code_cells(_notebook())[0]
    assert "/kaggle/input" in first and "google.colab" in first
    assert "/content/drive/MyDrive/hft-ml" in first
    assert "torch.cuda.is_available()" in first


def test_notebook_is_valid_nbformat4_without_outputs():
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code) == 3
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    for cell in code:  # every cell must parse
        compile("".join(cell["source"]), "<cell>", "exec")


def test_notebook_runs_the_grid_and_zips_results():
    _, grid, package = _code_cells(_notebook())
    assert "run_grid(GRID" in grid and 'ledger=work / "idea-ledger.md"' in grid
    assert "threads=4" in grid
    assert "search-results.zip" in package


def test_sleeve_rows_label_their_own_units(tmp_path, patched):
    spec = GRID[0]
    summary = patched(spec, None, None, None, out=tmp_path, threads=4, trials=1, rounds=1)
    for passed, verdict in ((True, "pass (sleeve rule)"), (False, "fail (sleeve rule)")):
        summary["passed"] = passed
        row = ledger_row(spec, summary, 1, date(2026, 12, 21))
        for unit in ("bp/trade", "/day", "%/yr", "(sleeve rule)"):
            assert unit in row
        assert row.endswith(f"| {verdict} |")


def test_a_fresh_ledger_explains_sleeve_rows(tmp_path):
    from hft.ideas.harness import append_ledger_row

    path = tmp_path / "fresh.md"
    append_ledger_row(path, "| row |")
    text = path.read_text()
    assert "signal = sleeve" in text and "DSR > 0.5" in text
    assert text.index("signal = sleeve") < text.index(ledger_header())


def test_run_grid_reports_factor_fallbacks_at_the_end(tmp_path, patched):
    lines: list[str] = []
    out = tmp_path / "out"
    result = sleeve_search.run_grid(
        _specs(2), tmp_path / "data", out, ledger=_ledger(tmp_path), log=lines.append
    )
    assert patched.fallbacks == [(tmp_path / "data", "BARS")]  # on the loaded bars, once
    expected = {"AAA": 0, "BBB": 3, "CCC": 2}
    assert result["factor_fallbacks"] == expected
    assert json.loads((out / "summary.json").read_text())["factor_fallbacks"] == expected
    assert lines[-1] == (
        "factor fallbacks: 5 traded symbol-sessions use a borrowed or default cost factor "
        "(BBB 3, CCC 2)"
    )


def test_half_spreads_use_the_default_only_for_unknown_symbols():
    from hft.ml.sleeve_search import universe_half_spreads
    from hft.ml.universe import UNIVERSE

    known = UNIVERSE[0]
    out = universe_half_spreads([known.ticker, "ZZZZ"], default_bps=5.0)
    assert out.tolist() == [known.half_spread_bps, 5.0]
    with pytest.raises(KeyError):
        universe_half_spreads([known.ticker, "ZZZZ"])

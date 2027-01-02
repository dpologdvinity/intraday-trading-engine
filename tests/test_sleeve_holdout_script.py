"""Tests for scripts/sleeve_holdout.py: its guards, the empty path and a synthetic run.

Artifacts are written to `tmp_path`; the pre-registration lives in a throwaway git
repository. Nothing reads `data/ml`: `load_development` is replaced by synthetic bars that
span 2016-2024 with a planted intraday signal, and LightGBM trains a 4-leaf, 20-round model.
"""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from hft.ideas.harness import PRIOR_TRIALS
from hft.ideas.signals import Bars
from hft.ml.features import DAILY_FEATURES, DailyFrame
from hft.ml.labels import SleeveHorizon
from hft.ml.sleeve_train import SleeveSpec, variant_id

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sleeve_holdout.py"
SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
TINY = {"num_leaves": 4, "min_data_in_leaf": 5}
ROUNDS = 20
SPEC = SleeveSpec("intraday-test", SleeveHorizon.INTRADAY, params=TINY)
VARIANT = variant_id(SPEC)


def _script():
    spec = importlib.util.spec_from_file_location("sleeve_holdout_cli", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def prereg(tmp_path) -> Path:
    """A committed pre-registration in its own git repository."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    path = repo / "prereg.md"
    path.write_text("# registered\n")
    _git(repo, "add", "prereg.md")
    _git(repo, "commit", "-q", "-m", "docs: prereg")
    return path


def _artifacts(tmp_path: Path, *, frozen=(VARIANT,), pbo=0.3, spec=SPEC, blocked=None) -> Path:
    """Fake `summary.json`, a variant folder with config and two fold files, matching hashes."""
    out = tmp_path / "sleeves"
    out.mkdir()
    weights: dict[str, dict] = {}
    for variant in frozen:
        folder = out / variant
        folder.mkdir()
        config = {
            "name": spec.name,
            "horizon": SleeveHorizon(spec.horizon).value,
            "margin_multiple": spec.margin_multiple,
            "top": spec.top,
            "params": spec.params,
            "seed": spec.seed,
        }
        (folder / "config.json").write_text(json.dumps(config))
        weights[variant] = {}
        for year in (2019, 2020):
            text = f"booster {variant} {year}\n"
            (folder / f"fold-{year}.txt").write_text(text)
            weights[variant][f"fold-{year}.txt"] = hashlib.sha256(text.encode()).hexdigest()
    summary = {
        "trials": 161,
        "pbo": pbo,
        "best": VARIANT,
        "frozen": list(frozen),
        "weights": weights,
        "threads": 2,
        "rounds": ROUNDS,
    }
    if blocked is not None:
        summary["frozen_blocked_by_pbo"] = blocked
    (out / "summary.json").write_text(json.dumps(summary))
    return out


def _run(module, out: Path, prereg: Path, tmp_path: Path, extra=()):
    ledger = tmp_path / "ledger.md"
    ledger.write_text("# ledger\n")
    return module.main(
        [
            "--root",
            str(tmp_path),
            "--artifacts",
            str(out),
            "--prereg",
            str(prereg),
            "--ledger",
            str(ledger),
            "--state",
            str(_state(tmp_path)),
            *extra,
        ]
    )


def _state(tmp_path: Path) -> Path:
    """The test's registry path; the repository's `.state/` is never touched."""
    return tmp_path / "state" / "sleeve-holdout.json"


def _refusal(module, out, prereg, tmp_path, capsys) -> str:
    with pytest.raises(SystemExit) as raised:
        _run(module, out, prereg, tmp_path)
    assert raised.value.code == 2
    return capsys.readouterr().err


def _synthetic(seed=0):
    """Bars and frame for 2016-2024, 6 symbols; intraday gross return = 1% x[..., 0] + noise."""
    rng = np.random.default_rng(seed)
    days = np.arange(np.datetime64("2016-01-01"), np.datetime64("2025-01-01"))
    days = days[np.is_busday(days)]
    n, s = len(days), len(SYMBOLS)
    x = rng.standard_normal((n, s, len(DAILY_FEATURES))).astype(np.float32)
    gross = 0.01 * x[..., 0] + 0.002 * rng.standard_normal((n, s))
    opens = np.full((n, s), 100.0)
    closes = opens * (1.0 + gross)
    bars = Bars(
        days.astype(str),
        opens,
        np.maximum(opens, closes),
        np.minimum(opens, closes),
        closes,
        np.full((n, s), 1e6),
        SYMBOLS,
    )
    frame = DailyFrame(days, np.array(SYMBOLS), x, gross.astype(np.float32), np.ones((n, s), bool))
    return bars, frame


# --- guards -------------------------------------------------------------------------------


def test_holdout_refuses_without_committed_prereg(tmp_path, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    repo = tmp_path / "other"
    repo.mkdir()
    _git(repo, "init", "-q")
    loose = repo / "prereg.md"
    loose.write_text("never committed\n")
    assert "not committed" in _refusal(module, out, loose, tmp_path, capsys)
    missing = repo / "absent.md"
    assert "does not exist" in _refusal(module, out, missing, tmp_path, capsys)
    assert not (out / "holdout.json").exists()


def test_holdout_refuses_a_prereg_with_uncommitted_edits(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    prereg.write_text("# edited after registration\n")
    assert "uncommitted" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_refuses_when_already_spent(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    (out / "holdout.json").write_text('{"spent_at": "earlier"}')
    assert "already spent" in _refusal(module, out, prereg, tmp_path, capsys)
    assert json.loads((out / "holdout.json").read_text()) == {"spent_at": "earlier"}


def test_holdout_refuses_on_weight_hash_mismatch(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    (out / VARIANT / "fold-2020.txt").write_text("tampered\n")
    assert "does not match" in _refusal(module, out, prereg, tmp_path, capsys)
    assert not (out / "holdout.json").exists()


def test_holdout_refuses_a_missing_weight_file(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    (out / VARIANT / "fold-2019.txt").unlink()
    assert "is missing" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_refuses_a_high_pbo(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path, pbo=0.6)
    assert "pbo" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_refuses_a_missing_pbo_with_a_frozen_set(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path, pbo=None)
    assert "pbo is missing" in _refusal(module, out, prereg, tmp_path, capsys)
    assert not (out / "holdout.json").exists()


def test_holdout_refuses_a_summary_flagged_as_blocked_by_pbo(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path, blocked=True)
    assert "blocked by pbo" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_refuses_cleanly_when_git_is_unavailable(tmp_path, prereg, monkeypatch, capsys):
    module = _script()
    out = _artifacts(tmp_path)

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(module.subprocess, "run", no_git)
    assert "cannot run git" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_refuses_a_config_that_names_another_variant(tmp_path, prereg, capsys):
    module = _script()
    other = SleeveSpec("other", SleeveHorizon.INTRADAY, margin_multiple=2.0, params=TINY)
    out = _artifacts(tmp_path, spec=other)  # config.json describes `other`, folder says VARIANT
    assert "describes variant" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_guards_run_prereg_first_then_spent_then_pbo(tmp_path, capsys):
    module = _script()
    out = _artifacts(tmp_path, pbo=0.9)
    (out / "holdout.json").write_text("{}")
    loose = tmp_path / "loose.md"
    loose.write_text("x")
    assert "not committed" in _refusal(module, out, loose, tmp_path, capsys)


def test_holdout_spent_beats_a_high_pbo_when_the_prereg_is_committed(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path, pbo=0.9)
    (out / "holdout.json").write_text("{}")
    assert "already spent" in _refusal(module, out, prereg, tmp_path, capsys)


def test_holdout_help_works_without_a_module_docstring(capsys):
    with pytest.raises(SystemExit) as raised:
        _script().main(["--help"])
    assert raised.value.code == 0
    assert "holdout" in capsys.readouterr().out


def test_holdout_empty_frozen_exits_cleanly(tmp_path, prereg, capsys):
    module = _script()
    out = _artifacts(tmp_path, frozen=(), pbo=0.34)
    assert _run(module, out, prereg, tmp_path) == 0
    assert "frozen set is empty; nothing to run" in capsys.readouterr().out
    assert not (out / "holdout.json").exists()  # a later grid can still spend it


# --- masks and the synthetic run ----------------------------------------------------------


def test_split_masks_embargo_the_rows_before_2023():
    module = _script()
    bars, _ = _synthetic()
    train, score = module.split_masks(bars.dates)
    dates = np.asarray(bars.dates)
    assert max(dates[train]) < min(dates[score])
    assert min(dates[score]) >= "2023-01-01" and max(dates[score]) < "2025-01-01"
    gap = (dates < "2023-01-01").sum() - train.sum()
    assert gap == 21
    assert not (train & score).any()
    with pytest.raises(ValueError, match="reserved"):
        module.split_masks(np.append(dates, "2025-01-02"))


def test_holdout_runs_once_on_synthetic_data_and_spends_it(tmp_path, prereg, monkeypatch, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    bars, frame = _synthetic()
    seen: dict = {}

    def fake_load(root, symbols, split="development"):
        seen["split"] = split
        return bars, frame, np.ones(len(SYMBOLS))

    fits: list[dict] = []
    real_fit = module.fit_fold

    def spy_fit(spec, x, y, *, threads, rounds=2000):
        fits.append({"threads": threads, "rounds": rounds, "days": len(x)})
        return real_fit(spec, x, y, threads=threads, rounds=rounds)

    monkeypatch.setattr(module, "load_development", fake_load)
    monkeypatch.setattr(module, "fit_fold", spy_fit)
    assert _run(module, out, prereg, tmp_path) == 0

    assert seen["split"] == "holdout"
    assert fits == [{"threads": 2, "rounds": ROUNDS, "days": fits[0]["days"]}]
    dates = np.asarray(bars.dates)
    assert fits[0]["days"] == (dates < "2023-01-01").sum() - 21  # 2016-2022 minus the embargo
    spent = json.loads((out / "holdout.json").read_text())
    assert set(spent) >= {"spent_at", "prereg_commit", "variants"}
    assert (
        spent["prereg_commit"]
        == subprocess.run(
            ["git", "log", "-1", "--format=%H"],
            cwd=prereg.parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    row = spent["variants"][VARIANT]
    assert set(row) >= {"report", "at_3x", "trades", "unresolved"}
    assert row["report"]["strategy"]["days"] == (dates >= "2023-01-01").sum()
    assert row["trades"] > 0 and row["trades"] == row["report"]["trades"]
    assert row["report"]["trials"] == PRIOR_TRIALS + 1  # empty ledger + one frozen variant
    assert spent["trials"] == PRIOR_TRIALS + 1
    assert (out / VARIANT / "holdout-model.txt").is_file()
    printed = capsys.readouterr().out
    assert VARIANT in printed and "total %" in printed and "diff bp/day" in printed
    # a second run is refused: the holdout is spent
    with pytest.raises(SystemExit) as raised:
        _run(module, out, prereg, tmp_path)
    assert raised.value.code == 2
    assert "already spent" in capsys.readouterr().err


def test_holdout_never_reads_the_test_years(tmp_path, prereg, monkeypatch):
    module = _script()
    out = _artifacts(tmp_path)
    bars, frame = _synthetic()
    late = np.append(bars.dates, "2025-01-02")
    leaked = Bars(late, *(np.vstack([a, a[-1:]]) for a in bars[1:6]), bars.symbols)
    monkeypatch.setattr(
        module, "load_development", lambda root, symbols, split="x": (leaked, frame, np.ones(6))
    )
    with pytest.raises(SystemExit):
        _run(module, out, prereg, tmp_path)
    assert not (out / "holdout.json").exists()


def test_holdout_refuses_when_the_registry_entry_exists(tmp_path, prereg, monkeypatch, capsys):
    module = _script()
    out = _artifacts(tmp_path)
    state = _state(tmp_path)
    state.parent.mkdir()
    state.write_text('{"status": "started"}\n')
    monkeypatch.setattr(module, "load_development", lambda *a, **k: pytest.fail("bars read"))
    error = _refusal(module, out, prereg, tmp_path, capsys)
    assert str(state) in error and "registry" in error
    assert json.loads(state.read_text()) == {"status": "started"}  # never rewritten
    assert not (out / "holdout.json").exists()


def test_holdout_registers_before_reading_bars_and_stamps_finished(tmp_path, prereg, monkeypatch):
    module = _script()
    out = _artifacts(tmp_path)
    bars, frame = _synthetic()
    state = _state(tmp_path)
    seen: list[dict] = []

    def fake_load(root, symbols, split="development"):
        assert state.is_file(), "the registry entry must exist before any holdout bar is read"
        seen.append(json.loads(state.read_text()))
        return bars, frame, np.ones(len(SYMBOLS))

    monkeypatch.setattr(module, "load_development", fake_load)
    assert _run(module, out, prereg, tmp_path) == 0
    started = seen[0]
    assert set(started) == {"started_at", "prereg_commit", "frozen", "artifacts_path", "status"}
    assert started["status"] == "started" and started["frozen"] == [VARIANT]
    assert started["artifacts_path"] == str(out)
    spent = json.loads((out / "holdout.json").read_text())
    assert started["prereg_commit"] == spent["prereg_commit"]
    final = json.loads(state.read_text())
    assert final["status"] == "finished" and "finished_at" in final
    assert {k: v for k, v in final.items() if k not in ("status", "finished_at")} == {
        k: v for k, v in started.items() if k != "status"
    }


def test_holdout_empty_frozen_leaves_no_registry_entry(tmp_path, prereg):
    module = _script()
    out = _artifacts(tmp_path, frozen=(), pbo=0.34)
    assert _run(module, out, prereg, tmp_path) == 0
    assert not _state(tmp_path).exists()  # nothing was read, nothing is spent

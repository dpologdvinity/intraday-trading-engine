"""The Colab runner for the wave-2 cross-sectional net: arguments, pins and cap logic.

No network: setup is never called; the grid runner gets a fake clock and fake runs.
"""

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "xsec_colab.py"
spec = importlib.util.spec_from_file_location("xsec_colab", SCRIPT)
colab = importlib.util.module_from_spec(spec)
sys.modules["xsec_colab"] = colab  # dataclasses look the module up
spec.loader.exec_module(colab)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_args_ignore_kernel_arguments_and_read_env(monkeypatch):
    monkeypatch.setenv("XSEC_CAP_HOURS", "2.5")
    args = colab.parse_args(["-f", "/root/.local/kernel-1.json", "--device", "cpu"])
    assert args.cap_hours == 2.5 and args.device == "cpu"
    assert args.work == Path("/content")
    assert colab.parse_args([]).variant_seconds == colab.VARIANT_SECONDS


def test_pins_come_from_requirement_files_without_torch():
    root = SCRIPT.parents[1]
    texts = [(root / n).read_text() for n in ("requirements-runtime.txt", "requirements-train.txt")]
    pins = colab.pinned(texts)
    assert [p.split("==")[0] for p in pins] == list(colab.PACKAGES)
    assert not any(p.startswith("torch") for p in pins)
    with pytest.raises(ValueError, match="pinned"):
        colab.pinned(["numpy==1.0"])


def test_cap_skips_variants_that_would_not_fit_and_rescales():
    clock = Clock()
    calls = []

    def run(index, timeout):
        calls.append((index, timeout))
        clock.now += 1000  # each variant takes 1000 s; estimate 2000 s -> x0.5
        return 0

    state = colab.run_capped(
        list("abcde"), run, cap_seconds=3500, variant_seconds=2000, clock=clock, log=lambda m: None
    )
    # a at 0 (2000 <= 3500), rescaled to 1000: b at 1000, c at 2000, d at 3000 + 1000 > 3500
    assert [i for i, _ in calls] == [0, 1, 2]
    assert calls[0][1] == 3500 + colab.GRACE_SECONDS
    assert set(state.not_run) == {"d", "e"}
    assert state.wall == {"a": 1000, "b": 1000, "c": 1000}


def test_failures_and_timeouts_are_recorded_and_the_grid_continues():
    clock = Clock()
    codes = iter([None, 3, 0])

    def run(index, timeout):
        clock.now += 10
        return next(codes)

    state = colab.run_capped(
        ["a", "b", "c"], run, cap_seconds=1e6, variant_seconds=100, clock=clock, log=lambda m: None
    )
    assert state.failed["a"].startswith("timeout") and state.failed["b"] == "exit code 3"
    assert "c" not in state.failed and state.not_run == {}


def test_main_always_writes_the_results_zip(tmp_path):
    """With nothing uploaded, setup fails; the zip and run status are still written."""
    code = colab.main(["--work", str(tmp_path)])
    assert code == 1
    target = tmp_path / "xsec-colab-results.zip"
    names = zipfile.ZipFile(target).namelist()
    assert "xsec-colab/run-status.json" in names
    status = json.loads((tmp_path / "xsec-colab" / "run-status.json").read_text())
    assert "setup-or-run" in status["failed"]


def test_credentials_are_copied_privately(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / "home").mkdir()
    with pytest.raises(FileNotFoundError):
        colab._credentials(tmp_path)
    (tmp_path / "kaggle.json").write_text("{}")
    colab._credentials(tmp_path)
    copied = tmp_path / "home" / ".kaggle" / "kaggle.json"
    assert copied.exists() and (copied.stat().st_mode & 0o777) == 0o600

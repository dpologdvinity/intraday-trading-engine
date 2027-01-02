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


def test_pins_come_from_requirement_files_without_torch_or_numpy():
    root = SCRIPT.parents[1]
    texts = [(root / n).read_text() for n in ("requirements-runtime.txt", "requirements-train.txt")]
    pins = colab.pinned(texts)
    assert [p.split("==")[0] for p in pins] == list(colab.PACKAGES)
    assert not any(p.startswith(("torch", "numpy")) for p in pins)
    with pytest.raises(ValueError, match="pinned"):
        colab.pinned(["scipy==1.0"])


def test_install_plan_lists_only_missing_packages_and_never_numpy_or_torch():
    present = {"scipy", "kaggle"}

    def find(name):
        return object() if name in present else None

    pins = ["numpy==2.5.3", "torch==2.14.1", "pyarrow==23.0.1", "scipy==1.18.1", "kaggle==2.2.4"]
    assert colab.install_plan(pins, find) == ["pyarrow==23.0.1"]
    assert colab.install_plan(pins, lambda name: object()) == []


def test_versions_record_python_packages_and_device():
    found = colab.versions(("numpy", "surely-not-a-package"))
    assert found["python"] and found["numpy"]
    assert found["surely-not-a-package"] is None
    assert "cuda_device" in found


def test_variant_listing_uses_the_colab_source_keys():
    from hft.ml.xsec_train import COLAB_GRID, variant_key

    pairs = colab.list_variants(SCRIPT.parents[1])
    assert pairs == [(s.name, variant_key(s, "colab")) for s in COLAB_GRID]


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
    assert status["finished_at"] and status["versions"]["python"]
    assert "numpy" in status["versions"] and "cuda_device" in status["versions"]


def test_credentials_are_copied_privately(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    (tmp_path / "home").mkdir()
    with pytest.raises(FileNotFoundError):
        colab._credentials(tmp_path)
    (tmp_path / "kaggle.json").write_text("{}")
    colab._credentials(tmp_path)
    copied = tmp_path / "home" / ".kaggle" / "kaggle.json"
    assert copied.exists() and (copied.stat().st_mode & 0o777) == 0o600


def test_finished_variants_are_skipped_on_resume_and_the_zip_follows_each_variant(tmp_path):
    clock = Clock()
    out = tmp_path / colab.OUT_NAME
    keys = ["k0", "k1", "k2"]
    (out / "k0").mkdir(parents=True)
    (out / "k0" / "summary.json").write_text("{}")  # finished before a restart
    zips: list[list[str]] = []

    def run(index, timeout):
        clock.now += 10
        if index == 1:
            (out / "k1").mkdir()
            (out / "k1" / "summary.json").write_text("{}")
            return 0
        return 0  # index 2 exits 0 without writing its summary

    def after(state):
        target = colab.write_outputs(tmp_path, state)
        zips.append(sorted(zipfile.ZipFile(target).namelist()))

    state = colab.run_capped(
        ["a", "b", "c"],
        run,
        cap_seconds=1e6,
        variant_seconds=100,
        clock=clock,
        log=lambda m: None,
        already_done=lambda i: (out / keys[i] / "summary.json").exists(),
        after_each=after,
    )
    assert state.done == ["a", "b"] and "a" not in state.wall
    assert state.failed == {"c": "exit 0 but no complete summary.json"}
    assert len(zips) == 2  # re-zipped after b and after c, not for the skipped a
    assert "xsec-colab/k1/summary.json" in zips[0]
    assert "xsec-colab/run-status.json" in zips[0]
    status = json.loads((out / "run-status.json").read_text())
    assert status["variants"] == ["a", "b", "c"] and status["done"] == ["a", "b"]
    assert status["started_at"] and "finished_at" in status
    assert not list(tmp_path.glob("*.partial*"))


def test_corrupt_or_incomplete_summary_is_rerun_not_skipped(tmp_path):
    good, partial, corrupt, empty = (tmp_path / n for n in ("good", "partial", "corrupt", "e"))
    for folder in (good, partial, corrupt, empty):
        folder.mkdir()
    (good / "summary.json").write_text(json.dumps({"source": "colab"}))
    (partial / "summary.json").write_text(json.dumps({"variant": "x"}))  # first write only
    (corrupt / "summary.json").write_text('{"source": "co')  # truncated
    assert colab.variant_complete(good)
    for folder in (partial, corrupt, empty):
        assert not colab.variant_complete(folder)
        assert not folder.exists()  # removed so the variant re-runs from scratch
    ran = []
    out = tmp_path / "out"
    (out / "k0").mkdir(parents=True)
    (out / "k0" / "summary.json").write_text("{")

    def run(index, timeout):
        ran.append(index)
        (out / "k0").mkdir(exist_ok=True)
        (out / "k0" / "summary.json").write_text(json.dumps({"source": "colab"}))
        return 0

    state = colab.run_capped(
        ["a"],
        run,
        cap_seconds=1e6,
        variant_seconds=1,
        log=lambda m: None,
        already_done=lambda i: colab.variant_complete(out / "k0"),
    )
    assert ran == [0] and state.done == ["a"]


def test_status_merges_on_reexec_and_the_cap_counts_from_the_first_start(tmp_path):
    from datetime import UTC, datetime, timedelta

    first = (datetime.now(UTC) - timedelta(hours=9)).isoformat(timespec="seconds")
    path = tmp_path / "run-status.json"
    path.write_text(
        json.dumps(
            {
                "started_at": first,
                "done": ["a"],
                "failed": {"b": "exit code 1"},
                "wall_seconds": {"a": 3000, "b": 100},
                "not_run": {"c": "cap"},
            }
        )
    )
    state = colab.GridState.resume(path)
    assert state.started_at == first and state.not_run == {}
    assert 9 * 3600 - 5 <= state.elapsed() <= 9 * 3600 + 60
    clock = Clock()
    finished = {0}

    def run(index, timeout):
        clock.now += 50
        finished.add(index)
        return 0

    state = colab.run_capped(
        ["a", "b", "c"],
        run,
        cap_seconds=10 * 3600,
        variant_seconds=1800,
        clock=clock,
        log=lambda m: None,
        elapsed_before=state.elapsed(),
        already_done=lambda i: i in finished,
        state=state,
    )
    # 9 h used: b (1800 s estimate) fits under 10 h, then c is re-estimated at 50 s and fits
    assert state.done == ["a", "b", "c"]
    assert state.wall["b"] == 150  # accumulated over both executions
    assert state.failed == {} and state.recovered == {"b": "exit code 1"}
    assert state.started_at == first
    assert colab.GridState.resume(tmp_path / "missing.json").started_at != first
    (tmp_path / "bad.json").write_text("{")
    assert colab.GridState.resume(tmp_path / "bad.json").done == []


def test_partial_zip_is_restored_on_a_new_vm(tmp_path):
    state = colab.GridState(done=["a"], wall={"a": 10})
    (tmp_path / "xsec-colab" / "k0").mkdir(parents=True)
    (tmp_path / "xsec-colab" / "k0" / "summary.json").write_text('{"source": "colab"}')
    colab.write_outputs(tmp_path, state)
    import shutil

    shutil.rmtree(tmp_path / "xsec-colab")  # the new VM has only the uploaded zip
    assert colab.restore_partial(tmp_path)
    assert colab.variant_complete(tmp_path / "xsec-colab" / "k0")
    assert colab.GridState.resume(tmp_path / "xsec-colab" / "run-status.json").done == ["a"]
    assert not colab.restore_partial(tmp_path)  # folder present: nothing overwritten

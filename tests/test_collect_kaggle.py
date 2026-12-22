"""`scripts/collect_kaggle.sh` with a fake Kaggle CLI: no network, no real kernel."""

import os
import subprocess
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_kaggle.sh"


def _fake_kaggle(directory: Path) -> Path:
    """A stand-in `kaggle kernels output <slug> -p <dir>` that drops a results zip."""
    zip_source = directory / "results.zip"
    with zipfile.ZipFile(zip_source, "w") as archive:
        archive.writestr("rl-rawfloor/B-conv-rich-dsr/result.json", "{}")
        archive.writestr("rl-rawfloor/not-run.json", "[]")
    fake = directory / "kaggle"
    fake.write_text(
        '#!/usr/bin/env bash\nset -e\nmkdir -p "$5"\ncp "' + str(zip_source) + '" "$5/out.zip"\n'
    )
    fake.chmod(0o755)
    return fake


def _run(tmp_path, *args, python: str = "echo"):
    env = {**os.environ, "KAGGLE": str(_fake_kaggle(tmp_path)), "PYTHON": python}
    return subprocess.run(
        ["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env, check=False
    )


def test_collects_the_results_zip_and_summarises(tmp_path):
    dest = tmp_path / "dest"
    done = _run(tmp_path, "--trials", "238", "--expected", "4", "user/kernel", str(dest))
    assert done.returncode == 0, done.stderr
    assert (dest / "B-conv-rich-dsr" / "result.json").exists()  # the top directory is stripped
    assert f"--out {dest} --summarize --trials 238 --expected 4" in done.stdout
    # The printed summary is also kept in summary.json, which the overwrite guard checks.
    assert "--summarize --trials 238" in (dest / "summary.json").read_text()


def test_a_failed_summary_leaves_no_summary_file_to_block_a_retry(tmp_path):
    dest = tmp_path / "dest"
    failed = _run(tmp_path, "user/kernel", str(dest), python="false")
    assert failed.returncode != 0
    assert not (dest / "summary.json").exists()
    assert _run(tmp_path, "user/kernel", str(dest)).returncode == 0  # no --force needed


def test_refuses_an_existing_summary_unless_forced(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    (dest / "summary.json").write_text("{}")
    refused = _run(tmp_path, "user/kernel", str(dest))
    assert refused.returncode == 1 and "summary.json exists" in refused.stderr
    assert _run(tmp_path, "--force", "user/kernel", str(dest)).returncode == 0


def test_dry_run_prints_the_commands_and_changes_nothing(tmp_path):
    dest = tmp_path / "dest"
    done = _run(tmp_path, "--dry-run", "user/kernel", str(dest))
    assert done.returncode == 0 and "kernels output user/kernel" in done.stdout
    assert f'| tee "{dest}/summary.json"' in done.stdout
    assert not dest.exists()

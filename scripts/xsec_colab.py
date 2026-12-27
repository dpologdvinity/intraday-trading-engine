"""Run the wave-2 cross-sectional net's Colab grid ON a Colab VM (method D heavy run).

Executed by the controller with the official `colab` CLI (docs/research/colab-runbook.md):

    colab exec -s hft-xsec --timeout 0 -f scripts/xsec_colab.py

after `colab upload` has placed the code zip at `/content/hft-ml-code.zip` (built with
`python -m hft.ml.package`) and the Kaggle credentials file at `/content/kaggle.json` (or
`/content/access_token`). The script is self-contained (standard library only until the
code is unpacked):

1. unzips the code and `pip install`s the pinned packages the import chain needs
   (`numpy`, `pyarrow`, `scipy`, `lightgbm` from `requirements-*.txt`; Colab's own torch
   is kept) plus the Kaggle CLI;
2. copies the credentials to `~/.kaggle/` (mode 600; never printed) and downloads the
   private dataset `kaitlynbassford/hft-ml-data` (and `kaitlynbassford/hft-ml-code` only
   when no code zip was uploaded); nested zips are unpacked; `ml-broad` must hold `1DayRaw`, `1Day/SPY` and `1Day/QQQ`;
3. runs `hft.ml.xsec_train --grid colab` one variant at a time under a 10 h cap with the
   Kaggle notebook's skip/timeout/rescale rules, then `--summarize --grid colab`;
4. always writes `/content/xsec-colab-results.zip` (top dir `xsec-colab`, with
   `run-status.json`), which the controller fetches with `colab download`.

`colab exec` runs the file inside the VM's kernel, so `sys.argv` holds kernel arguments:
options are read with `parse_known_args` and may also be set with `colab exec --env
XSEC_CAP_HOURS=...` (see `parse_args`). The dataset download is skipped when the code
zip is already unpacked and the data directory exists, so a re-exec resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

DATASETS = ("kaitlynbassford/hft-ml-data", "kaitlynbassford/hft-ml-code")
PACKAGES = ("numpy", "pyarrow", "scipy", "lightgbm")
KAGGLE_PIN = "kaggle==2.2.4"
CAP_HOURS = 10.0
VARIANT_SECONDS = 3600  # width 128 x 24 epochs: about 2x the Kaggle per-variant estimate
GRACE_SECONDS = 900  # a running variant may overrun the cap by this much before it is killed
OUT_NAME = "xsec-colab"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Options; unknown arguments (the kernel's own) are ignored. Env vars give defaults."""
    env = os.environ
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=Path(env.get("XSEC_WORK", "/content")))
    parser.add_argument(
        "--cap-hours", type=float, default=float(env.get("XSEC_CAP_HOURS", CAP_HOURS))
    )
    parser.add_argument(
        "--variant-seconds",
        type=float,
        default=float(env.get("XSEC_VARIANT_SECONDS", VARIANT_SECONDS)),
    )
    parser.add_argument("--device", default=env.get("XSEC_DEVICE", "cuda"))
    parser.add_argument(
        "--skip-setup", action="store_true", default=bool(env.get("XSEC_SKIP_SETUP"))
    )
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    return args


def pinned(requirement_texts: Sequence[str], names: Sequence[str] = PACKAGES) -> list[str]:
    """`name==version` pins for `names` found in requirement files' text (torch excluded)."""
    pins: dict[str, str] = {}
    for text in requirement_texts:
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if "==" not in line or line.startswith("-"):
                continue
            name, version = (part.strip() for part in line.split("==", 1))
            if name.lower() in names:
                pins[name.lower()] = f"{name.lower()}=={version.split('+')[0]}"
    missing = [n for n in names if n not in pins]
    if missing:
        raise ValueError(f"no pinned version for {missing}")
    return [pins[n] for n in names]


@dataclass
class GridState:
    """Progress of the capped grid: skipped and failed variants and their wall times."""

    not_run: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    wall: dict[str, int] = field(default_factory=dict)

    def as_json(self) -> dict:
        """`run-status.json` content."""
        return {"not_run": self.not_run, "failed": self.failed, "wall_seconds": self.wall}


Runner = Callable[[int, float], int | None]  # (index, timeout) -> exit code, None on timeout


def run_capped(
    names: Sequence[str],
    run: Runner,
    *,
    cap_seconds: float,
    variant_seconds: float,
    clock: Callable[[], float] = time.time,
    log: Callable[[str], None] = print,
) -> GridState:
    """Run `names` in order under the cap, as the Kaggle notebooks do.

    A variant whose estimate would overrun the cap is skipped (`not_run`); each runs with a
    timeout of the remaining cap plus `GRACE_SECONDS`; a non-zero exit or timeout is
    `failed` and the grid continues. After the first successful variant, the remaining
    estimates are rescaled by measured / expected.
    """
    state = GridState()
    expected = [float(variant_seconds)] * len(names)
    started = clock()
    rescaled = False
    for index, name in enumerate(names):
        elapsed = clock() - started
        if elapsed + expected[index] > cap_seconds:
            state.not_run[name] = (
                f"{elapsed:.0f}s used, needs about {expected[index]:.0f}s of the {cap_seconds:.0f}s cap"
            )
            log(f"{name}: not run, {state.not_run[name]}")
            continue
        timeout = cap_seconds - elapsed + GRACE_SECONDS
        t0 = clock()
        code = run(index, timeout)
        if code is None:
            state.failed[name] = f"timeout after {timeout:.0f}s"
        elif code != 0:
            state.failed[name] = f"exit code {code}"
        state.wall[name] = round(clock() - t0)
        log(f"{name} took {state.wall[name]}s; failed: {state.failed.get(name)}")
        if not rescaled and name not in state.failed:
            rescaled = True
            ratio = state.wall[name] / expected[index]
            for later in range(index + 1, len(names)):
                expected[later] *= ratio
            log(f"estimates x{ratio:.2f}")
    return state


def _sh(cmd: Sequence[str], **kw) -> None:
    """Run a command, raising on failure (output streams to the exec log)."""
    subprocess.run(list(cmd), check=True, **kw)


def _unpack_all(folder: Path) -> None:
    """Extract every zip under `folder` next to itself, repeatedly (nested uploads)."""
    done: set[Path] = set()
    while True:
        todo = [z for z in folder.rglob("*.zip") if z not in done]
        if not todo:
            return
        for archive in todo:
            with zipfile.ZipFile(archive) as z:
                z.extractall(archive.parent)
            done.add(archive)


def _credentials(work: Path) -> None:
    """Copy the uploaded Kaggle credentials file to ~/.kaggle with mode 600 (not printed)."""
    home = Path.home() / ".kaggle"
    home.mkdir(mode=0o700, exist_ok=True)
    found = False
    for name in ("kaggle.json", "access_token"):
        source = work / name
        if source.exists():
            shutil.copyfile(source, home / name)
            os.chmod(home / name, 0o600)
            found = True
    if not found:
        raise FileNotFoundError(f"upload kaggle.json or access_token to {work} first")


def _download(slug: str, target: Path) -> None:
    """Download and fully unpack one private Kaggle dataset into `target`."""
    target.mkdir(parents=True, exist_ok=True)
    kaggle = shutil.which("kaggle") or "kaggle"
    _sh([kaggle, "datasets", "download", "-d", slug, "-p", str(target), "--unzip"])
    _unpack_all(target)


def setup(work: Path) -> tuple[Path, Path]:
    """Unpack the code, install packages, download the data; return (code_dir, broad_dir).

    The uploaded `hft-ml-code.zip` is preferred (it is the commit being tested); without
    it the `hft-ml-code` dataset is downloaded instead.
    """
    code_dir = work / "hft-ml-code"
    if not code_dir.exists():
        if (work / "hft-ml-code.zip").exists():
            with zipfile.ZipFile(work / "hft-ml-code.zip") as z:
                z.extractall(work)
        else:
            _sh([sys.executable, "-m", "pip", "install", "-q", KAGGLE_PIN])
            _credentials(work)
            _download(DATASETS[1], work / "kaggle-code")
            found = next(iter((work / "kaggle-code").rglob("hft/ml/xsec_train.py")))
            shutil.copytree(found.parents[2], code_dir)
    texts = [
        (code_dir / n).read_text() for n in ("requirements-runtime.txt", "requirements-train.txt")
    ]
    _sh([sys.executable, "-m", "pip", "install", "-q", *pinned(texts), KAGGLE_PIN])
    data = work / "kaggle-data"
    if not data.exists():
        _credentials(work)
        _download(DATASETS[0], data)
    broad = next(iter(data.rglob("ml-broad/calendar.json")), None)
    if broad is None:
        raise FileNotFoundError("hft-ml-data lacks ml-broad: package it with --extra-root")
    broad_dir = broad.parent
    for need in ("1DayRaw", "1Day/SPY", "1Day/QQQ"):
        if not (broad_dir / need).exists():
            raise FileNotFoundError(f"ml-broad lacks {need}")
    return code_dir, broad_dir


def main(argv: Sequence[str] | None = None) -> int:
    """Set up, run the Colab grid under the cap, and always write the results zip."""
    args = parse_args(argv)
    work = Path(args.work)
    out = work / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    state = GridState()
    summary_text = ""
    try:
        if args.skip_setup:
            code_dir = work / "hft-ml-code"
            broad_dir = next(iter((work / "kaggle-data").rglob("ml-broad/calendar.json"))).parent
        else:
            code_dir, broad_dir = setup(work)
        env = {**os.environ, "PYTHONPATH": str(code_dir)}
        base = [
            sys.executable,
            "-m",
            "hft.ml.xsec_train",
            "--root",
            str(broad_dir),
            "--out",
            str(out),
            "--symbols-file",
            str(code_dir / "configs" / "sp500-2026-12-26.txt"),
            "--half-spread-default",
            "5",
            "--grid",
            "colab",
        ]
        listing = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from hft.ml.xsec_train import COLAB_GRID as g;"
                    "print('\\n'.join(s.name for s in g))"
                ),
            ],
            env=env,
            cwd=code_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        names = listing.stdout.split()

        def run(index: int, timeout: float) -> int | None:
            cmd = [*base, "--device", args.device, "--variants", str(index)]
            try:
                return subprocess.run(
                    cmd, cwd=code_dir, env=env, timeout=timeout, check=False
                ).returncode
            except subprocess.TimeoutExpired:
                return None

        state = run_capped(
            names,
            run,
            cap_seconds=args.cap_hours * 3600,
            variant_seconds=args.variant_seconds,
            log=lambda m: print(m, flush=True),
        )
        done = subprocess.run(
            [*base, "--summarize", "--expected", str(len(names))],
            cwd=code_dir,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        summary_text = done.stdout
        print(done.stdout, done.stderr[-2000:], flush=True)
        if done.returncode != 0:
            state.failed["summarize"] = f"exit code {done.returncode}"
    except (
        OSError,
        ValueError,
        StopIteration,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as error:
        # record and still zip whatever finished
        state.failed["setup-or-run"] = f"{type(error).__name__}: {error}"
        print("error:", state.failed["setup-or-run"], flush=True)
    finally:
        (out / "summary.txt").write_text(summary_text)
        (out / "run-status.json").write_text(json.dumps(state.as_json(), indent=1))
        (out / "not-run.json").write_text(json.dumps(list(state.not_run)))
        target = work / f"{OUT_NAME}-results.zip"
        shutil.make_archive(str(target.with_suffix("")), "zip", work, OUT_NAME)
        print(f"wrote {target}; not run: {list(state.not_run)}; failed: {state.failed}")
    return 0 if not state.failed else 1


if __name__ == "__main__":
    code = main()
    if "ipykernel" not in sys.modules:  # inside `colab exec` a SystemExit would only be noise
        raise SystemExit(code)

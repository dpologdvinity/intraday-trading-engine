"""Run the wave-2 cross-sectional net's Colab grid ON a Colab VM (method D heavy run).

Executed by the controller with the official `colab` CLI (docs/research/colab-runbook.md):

    colab exec -s hft-xsec --timeout 0 -f scripts/xsec_colab.py

after `colab upload` has placed the code zip at `/content/hft-ml-code.zip` (built with
`python -m hft.ml.package`) and the Kaggle credentials file at `/content/kaggle.json` (or
`/content/access_token`). The script is self-contained (standard library only until the
code is unpacked):

1. unzips the code and `pip install`s only the packages that are MISSING
   (`importlib.util.find_spec`), at the versions pinned in `requirements-*.txt`; numpy and
   torch are never installed (Colab ships matching CUDA builds) and the resulting versions
   of every package are recorded in `run-status.json`;
2. copies the credentials to `~/.kaggle/` (mode 600; never printed) and downloads the
   private dataset `kaitlynbassford/hft-ml-data` (and `kaitlynbassford/hft-ml-code` only
   when no code zip was uploaded); nested zips are unpacked; `ml-broad` must hold `1DayRaw`, `1Day/SPY` and `1Day/QQQ`;
3. runs `hft.ml.xsec_train --grid colab --source colab` one variant at a time under a
   10 h cap with the Kaggle notebook's skip/timeout/rescale rules; a variant whose
   `summary.json` already exists in the output folder is skipped (resume after a restart);
4. rewrites `/content/xsec-colab-results.zip` (top dir `xsec-colab`, with
   `run-status.json`) after EVERY variant and at the end, so a preempted VM still leaves a
   collectable partial zip, which the controller fetches with `colab download`.

`run-status.json` holds `started_at`/`finished_at` (UTC ISO), the variant list, the done
list (finished now or earlier), `not_run`, `failed`, `wall_seconds`, the package versions
and the CUDA device name.

`colab exec` runs the file inside the VM's kernel, so `sys.argv` holds kernel arguments:
options are read with `parse_known_args` and may also be set with `colab exec --env
XSEC_CAP_HOURS=...` (see `parse_args`). The dataset download is skipped when the code
zip is already unpacked and the data directory exists, so a re-exec resumes.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DATASETS = ("kaitlynbassford/hft-ml-data", "kaitlynbassford/hft-ml-code")
PACKAGES = ("pyarrow", "scipy", "lightgbm")  # installed only when missing, at the pinned version
NEVER_INSTALL = ("numpy", "torch")  # Colab's CUDA builds; reinstalling would break them
KAGGLE_PIN = "kaggle==2.2.4"
VERSIONED = ("torch", "numpy", "pyarrow", "scipy", "lightgbm", "kaggle")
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
    """`name==version` pins for `names` found in requirement files' text (no local tags)."""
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


def install_plan(
    pins: Sequence[str],
    find_spec: Callable[[str], object | None] = importlib.util.find_spec,
) -> list[str]:
    """The pins whose module is missing; numpy and torch are never in the plan."""
    plan = []
    for pin in pins:
        name = pin.split("==", 1)[0].strip().lower()
        if name in NEVER_INSTALL:
            continue
        if find_spec(name) is None:
            plan.append(pin)
    return plan


def versions(names: Sequence[str] = VERSIONED) -> dict:
    """Python and installed package versions (None when absent) and the CUDA device name."""
    found: dict[str, str | None] = {"python": sys.version.split()[0]}
    for name in names:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    device = None
    if found.get("torch"):
        try:
            import torch

            if torch.cuda.is_available():
                device = torch.cuda.get_device_name(0)
        except (ImportError, RuntimeError):
            device = None
    found["cuda_device"] = device
    return found


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class GridState:
    """Progress of the capped grid: variants, done/skipped/failed ones and wall times."""

    variants: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    not_run: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    wall: dict[str, int] = field(default_factory=dict)
    recovered: dict[str, str] = field(default_factory=dict)
    started_at: str = field(default_factory=_now)
    finished_at: str | None = None
    versions: dict = field(default_factory=dict)

    def as_json(self) -> dict:
        """`run-status.json` content."""
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "variants": self.variants,
            "done": self.done,
            "not_run": self.not_run,
            "failed": self.failed,
            "wall_seconds": self.wall,
            "recovered": self.recovered,
            "versions": self.versions,
        }

    @classmethod
    def resume(cls, path: Path) -> GridState:
        """The state of an earlier execution from its `run-status.json` (fresh if unusable).

        Keeps `started_at`, `failed`, `wall_seconds`, `recovered` and `done`; `not_run` and
        `finished_at` describe one execution and start empty.
        """
        try:
            old = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return cls()
        if not isinstance(old, dict) or not old.get("started_at"):
            return cls()
        return cls(
            done=list(old.get("done", [])),
            failed=dict(old.get("failed", {})),
            wall={k: int(v) for k, v in old.get("wall_seconds", {}).items()},
            recovered=dict(old.get("recovered", {})),
            started_at=str(old["started_at"]),
        )

    def elapsed(self) -> float:
        """Seconds since `started_at` (0 when it cannot be parsed)."""
        try:
            start = datetime.fromisoformat(self.started_at)
        except ValueError:
            return 0.0
        return max(0.0, (datetime.now(UTC) - start).total_seconds())


Runner = Callable[[int, float], int | None]  # (index, timeout) -> exit code, None on timeout


def run_capped(
    names: Sequence[str],
    run: Runner,
    *,
    cap_seconds: float,
    variant_seconds: float,
    clock: Callable[[], float] = time.time,
    log: Callable[[str], None] = print,
    elapsed_before: float = 0.0,
    already_done: Callable[[int], bool] | None = None,
    after_each: Callable[[GridState], None] = lambda state: None,
    state: GridState | None = None,
) -> GridState:
    """Run `names` in order under the cap, as the Kaggle notebooks do.

    A variant whose estimate would overrun the cap is skipped (`not_run`); each runs with a
    timeout of the remaining cap plus `GRACE_SECONDS`; a non-zero exit or timeout is
    `failed` and the grid continues. After the first successful variant, the remaining
    estimates are rescaled by measured / expected. A variant for which `already_done` is
    true is skipped and listed in `done` (resume); `after_each` runs after every variant
    that was started (the caller re-zips the results there). `elapsed_before` is the time
    already used by earlier executions of the same run, so the cap counts from the
    original start. Failures accumulate per name; a later success moves the name's
    failure history to `recovered`.
    """
    state = GridState() if state is None else state
    state.variants = list(names)
    expected = [float(variant_seconds)] * len(names)
    started = clock() - float(elapsed_before)
    rescaled = False
    for index, name in enumerate(names):
        if already_done is not None and already_done(index):
            if name not in state.done:
                state.done.append(name)
            log(f"{name}: already done, skipped")
            continue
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
        reason = None
        if code is None:
            reason = f"timeout after {timeout:.0f}s"
        elif code != 0:
            reason = f"exit code {code}"
        elif already_done is not None and not already_done(index):
            reason = "exit 0 but no complete summary.json"
        measured = round(clock() - t0)
        state.wall[name] = state.wall.get(name, 0) + measured
        if reason:
            previous = state.failed.get(name)
            state.failed[name] = f"{previous}; {reason}" if previous else reason
        else:
            if name in state.failed:
                state.recovered[name] = state.failed.pop(name)
            if name not in state.done:
                state.done.append(name)
        log(f"{name} took {measured}s; failed: {reason}")
        if not rescaled and not reason:
            rescaled = True
            ratio = measured / expected[index]
            for later in range(index + 1, len(names)):
                expected[later] *= ratio
            log(f"estimates x{ratio:.2f}")
        after_each(state)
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
            if install_plan([KAGGLE_PIN]):
                _sh([sys.executable, "-m", "pip", "install", "-q", KAGGLE_PIN])
            _credentials(work)
            _download(DATASETS[1], work / "kaggle-code")
            found = next(iter((work / "kaggle-code").rglob("hft/ml/xsec_train.py")))
            shutil.copytree(found.parents[2], code_dir)
    texts = [
        (code_dir / n).read_text() for n in ("requirements-runtime.txt", "requirements-train.txt")
    ]
    plan = install_plan([*pinned(texts), KAGGLE_PIN])
    print("installing missing packages:", plan or "none", flush=True)
    if plan:
        _sh([sys.executable, "-m", "pip", "install", "-q", *plan])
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


LISTING = (
    "from hft.ml.xsec_train import COLAB_GRID as g, variant_key as k\n"
    "for s in g: print(s.name, k(s, 'colab'))"
)


def list_variants(code_dir: Path, env: dict | None = None) -> list[tuple[str, str]]:
    """`(name, artifact folder)` of every Colab-grid variant, from the unpacked code."""
    done = subprocess.run(
        [sys.executable, "-c", LISTING],
        env=env,
        cwd=code_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    pairs = [tuple(line.split()) for line in done.stdout.splitlines() if line.strip()]
    return [(name, key) for name, key in pairs]


def variant_complete(folder: Path) -> bool:
    """True when `folder/summary.json` parses and holds `source` (the final write).

    A missing key, a truncated file or a folder without a summary means the variant did
    not finish: the folder is removed so the variant re-runs from scratch.
    """
    folder = Path(folder)
    try:
        summary = json.loads((folder / "summary.json").read_text())
        if isinstance(summary, dict) and "source" in summary:
            return True
    except (OSError, ValueError):
        pass
    if folder.is_dir():
        shutil.rmtree(folder)
    return False


def restore_partial(work: Path) -> bool:
    """Unpack an uploaded `<work>/xsec-colab-results.zip` when `<work>/xsec-colab` is missing.

    This is how a run resumes on a new VM (a preempted VM loses `/content`). Returns True
    when the folder was restored. Only members under the `xsec-colab/` top folder are read.
    """
    target = work / f"{OUT_NAME}-results.zip"
    if (work / OUT_NAME).exists() or not target.exists():
        return False
    with zipfile.ZipFile(target) as archive:
        members = [m for m in archive.namelist() if m.startswith(f"{OUT_NAME}/") and ".." not in m]
        archive.extractall(work, members)
    return True


def write_outputs(work: Path, state: GridState, summary_text: str | None = None) -> Path:
    """Write the status files and (re)build `<work>/xsec-colab-results.zip`; return it."""
    out = work / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    if summary_text is not None:
        (out / "summary.txt").write_text(summary_text)
    (out / "run-status.json").write_text(json.dumps(state.as_json(), indent=1))
    (out / "not-run.json").write_text(json.dumps(list(state.not_run)))
    target = work / f"{OUT_NAME}-results.zip"
    partial = work / f"{OUT_NAME}-results.partial"
    shutil.make_archive(str(partial), "zip", work, OUT_NAME)
    os.replace(f"{partial}.zip", target)  # atomic: a download never sees a half-written zip
    return target


def main(argv: Sequence[str] | None = None) -> int:
    """Set up, run the Colab grid under the cap, and re-zip the results after each variant."""
    args = parse_args(argv)
    work = Path(args.work)
    out = work / OUT_NAME
    restore_partial(work)
    out.mkdir(parents=True, exist_ok=True)
    state = GridState.resume(out / "run-status.json")  # a re-exec continues the same run
    summary_text = ""
    try:
        if args.skip_setup:
            code_dir = work / "hft-ml-code"
            broad_dir = next(iter((work / "kaggle-data").rglob("ml-broad/calendar.json"))).parent
        else:
            code_dir, broad_dir = setup(work)
        state.versions = versions()
        print("versions:", json.dumps(state.versions), flush=True)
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
            "--source",
            "colab",
        ]
        pairs = list_variants(code_dir, env)
        names = [name for name, _ in pairs]
        keys = [key for _, key in pairs]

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
            elapsed_before=state.elapsed(),
            already_done=lambda i: variant_complete(out / keys[i]),
            after_each=lambda st: write_outputs(work, st),
            state=state,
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
        state.finished_at = _now()
        if not state.versions:
            state.versions = versions()
        target = write_outputs(work, state, summary_text)
        print(f"wrote {target}; not run: {list(state.not_run)}; failed: {state.failed}")
    return 0 if not state.failed else 1


if __name__ == "__main__":
    code = main()
    if "ipykernel" not in sys.modules:  # inside `colab exec` a SystemExit would only be noise
        raise SystemExit(code)

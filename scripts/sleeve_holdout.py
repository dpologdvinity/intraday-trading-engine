"""Spend the one-time 2023-2024 holdout on the frozen sleeve variants.

Run once, after the sleeve search is committed with its pre-registration:

    .venv/bin/python scripts/sleeve_holdout.py --root data/ml --artifacts artifacts/sleeves \\
        --prereg docs/specs/2026-12-22-sleeve-search-preregistration.md

Guards, checked in this order (any failure exits 2 with one line, nothing is written):

1. the pre-registration file exists, is committed and has no uncommitted edits;
2. `<artifacts>/holdout.json` does not exist (the holdout is spent once);
3. the registry entry `--state` (default `.state/sleeve-holdout.json`) does not exist;
4. an empty frozen set exits 0 with "frozen set is empty; nothing to run" and writes nothing,
   so a later grid that does freeze something can still spend the holdout;
5. the grid's `pbo` in `summary.json` is a number below 0.5 (missing, 0.5 or higher, or a
   `frozen_blocked_by_pbo` flag all refuse);
6. every frozen variant's `config.json` still names its variant id and every
   `fold-<year>.txt` hashes to the sha256 `summary.json` recorded.

Then, before any holdout bar is read, the registry entry is written exclusively:
`{started_at, prereg_commit, frozen, artifacts_path, status: "started"}`. `.state/` is
kept across checkouts and never reset (AGENTS.md), so the one-time property does not rest
on the git-ignored artifacts alone. After `holdout.json` is written the entry is stamped
`status: "finished"` with `finished_at`; `holdout.json` stays the result record. A run that
crashes after registering leaves `status: "started"` and every later run is refused: the
holdout prices were already observed, so any rerun is an owner decision recorded in the
project history, never a silent retry.

Each frozen spec is then refit on every labelled development row (2016-2022, minus the
21-row embargo before 2023, early stopping on the last 15% of days as in `fit_fold`) with
the grid's `threads` and `rounds`, scored on 2023-2024 only with `hft.ml.sleeve_train`'s
`select` and `score_rows` (1x and 3x costs), and compared with holding the same names.
The refit weights are saved as `<artifacts>/<variant>/holdout-model.txt`. Prices before
2023 are warmup history only; bars after 2024 are never opened. `holdout.json` is written
exclusively and last, so a crash before the end writes nothing. A crashed run has still
observed holdout prices in-process, so a rerun after a crash is a re-observation of the
holdout, not a fresh one; record it as such.
"""

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ideas.harness import ledger_trials
from hft.ml.folds import HOLDOUT_START
from hft.ml.labels import SleeveHorizon
from hft.ml.sleeve_search import LEDGER, PBO_LIMIT, load_development, universe_symbols
from hft.ml.sleeve_train import (
    EMBARGO,
    SleeveSpec,
    build_inputs,
    fit_fold,
    score_rows,
    variant_id,
)

HOLDOUT_FILE = "holdout.json"
DEFAULT_STATE = ROOT / ".state" / "sleeve-holdout.json"  # one-time registry; never reset
TEST_START = "2025-01-01"  # first reserved test day; no input may reach it
DEFAULT_PREREG = Path("docs/specs/2026-12-22-sleeve-search-preregistration.md")
EMPTY_MESSAGE = "frozen set is empty; nothing to run"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class HoldoutRefused(Exception):
    """A guard failed; the message is the one-line reason."""


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=False
        )
    except OSError as error:  # git missing or not executable
        raise HoldoutRefused(f"cannot run git to check the pre-registration: {error}") from error


def committed_hash(prereg: Path) -> str:
    """Commit that last touched `prereg`, in the git repository that holds the file.

    Refuses a missing file, a file git has never committed (untracked or only staged) and
    a committed file with uncommitted edits, since the registered text must be the text run.
    """
    if not prereg.is_file():
        raise HoldoutRefused(f"pre-registration {prereg} does not exist")
    resolved = prereg.resolve()
    repo, name = resolved.parent, resolved.name
    logged = _git(repo, "log", "-1", "--format=%H", "--", name)
    commit = logged.stdout.strip()
    if logged.returncode != 0 or not commit:
        raise HoldoutRefused(f"pre-registration {prereg} is not committed; commit it first")
    if _git(repo, "status", "--porcelain", "--", name).stdout.strip():
        raise HoldoutRefused(f"pre-registration {prereg} has uncommitted changes")
    return commit


def load_summary(artifacts: Path) -> dict:
    """The grid's `summary.json`; refuses a missing file."""
    path = artifacts / "summary.json"
    if not path.is_file():
        raise HoldoutRefused(f"{path} does not exist; run scripts/sleeve_search.py first")
    return json.loads(path.read_text())


def check_overfitting(summary: dict) -> None:
    """Fail closed: refuse unless the grid PBO is a number below 0.5.

    A missing estimate (None or absent) or a summary flagged `frozen_blocked_by_pbo` is
    refused too, because the pre-registration freezes nothing without an estimate below 0.5.
    """
    overfit = summary.get("pbo")
    if overfit is None:
        raise HoldoutRefused("grid pbo is missing; the registered freeze rule needs one below 0.5")
    if summary.get("frozen_blocked_by_pbo") is True:
        raise HoldoutRefused("summary.json says the freeze was blocked by pbo")
    if overfit >= PBO_LIMIT:
        raise HoldoutRefused(f"grid pbo {overfit:.2f} is not below {PBO_LIMIT}; nothing may freeze")


def check_weights(artifacts: Path, summary: dict) -> None:
    """Every frozen variant's fold files must hash to what the grid recorded."""
    recorded = summary.get("weights", {})
    for variant in summary["frozen"]:
        hashes = recorded.get(variant)
        if not hashes:
            raise HoldoutRefused(f"summary.json has no weight hashes for frozen variant {variant}")
        for name, expected in sorted(hashes.items()):
            path = artifacts / variant / name
            if not path.is_file():
                raise HoldoutRefused(f"weight file {path} is missing")
            if _sha256(path) != expected:
                raise HoldoutRefused(f"weight file {path} does not match its recorded sha256")


def load_spec(artifacts: Path, variant: str) -> SleeveSpec:
    """Rebuild a variant's `SleeveSpec` from its `config.json`; its id must still match."""
    path = artifacts / variant / "config.json"
    if not path.is_file():
        raise HoldoutRefused(f"{path} does not exist")
    config = json.loads(path.read_text())
    spec = SleeveSpec(
        config["name"],
        SleeveHorizon(config["horizon"]),
        margin_multiple=config["margin_multiple"],
        top=config["top"],
        params=config["params"],
        seed=config["seed"],
    )
    if variant_id(spec) != variant:
        raise HoldoutRefused(f"{path} describes variant {variant_id(spec)}, not {variant}")
    return spec


def _shown(path: Path) -> str:
    """`path` relative to the repository when inside it, so no home path is recorded."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def register_start(state: Path, commit: str, frozen: list[str], artifacts: Path) -> dict:
    """Write the registry entry exclusively, before any holdout bar is read; return it."""
    entry = {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "prereg_commit": commit,
        "frozen": list(frozen),
        "artifacts_path": _shown(artifacts),
        "status": "started",
    }
    state.parent.mkdir(parents=True, exist_ok=True)
    try:
        with state.open("x") as handle:  # exclusive: a racing second run fails here
            handle.write(json.dumps(entry, indent=2) + "\n")
    except FileExistsError as error:
        raise HoldoutRefused(f"holdout registry {state} exists: the holdout is spent") from error
    return entry


def register_finish(state: Path, entry: dict) -> None:
    """Stamp the registry entry finished once `holdout.json` has been written."""
    finished = {
        **entry,
        "status": "finished",
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    state.write_text(json.dumps(finished, indent=2) + "\n")


def split_masks(dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(train, score)` boolean day masks for ISO `dates`.

    Train is every date before 2023 except the last `EMBARGO` rows before it (their
    forward labels reach into the holdout); score is 2023-2024. Dates from 2025 on, or a
    calendar without both periods, raise ValueError.
    """
    dates = np.asarray(dates).astype(str)
    if dates.size and (dates >= TEST_START).any():
        raise ValueError(f"inputs reach {TEST_START}: the test years are reserved")
    before = dates < HOLDOUT_START
    score = ~before
    if before.sum() <= EMBARGO or not score.any():
        raise ValueError("the calendar needs development rows and 2023-2024 rows")
    train = before.copy()
    train[np.flatnonzero(before)[-EMBARGO:]] = False
    return train, score


def run_holdout(
    specs: dict[str, SleeveSpec],
    bars,
    frame,
    half_spreads: np.ndarray,
    *,
    threads: int,
    rounds: int,
    trials: int,
    out: Path,
) -> dict[str, dict]:
    """Refit and score each spec; returns `{variant: {report, at_3x, trades, unresolved}}`."""
    dates = np.asarray(bars.dates).astype(str)
    frame_dates = np.asarray(frame.dates).astype("datetime64[D]").astype(str)
    if dates.shape != frame_dates.shape or (dates != frame_dates).any():
        raise ValueError("bars.dates and frame.dates differ; align them before the holdout run")
    train, score = split_masks(dates)
    results: dict[str, dict] = {}
    for variant, spec in specs.items():
        inputs = build_inputs(bars, frame, half_spreads, spec.horizon)
        booster = fit_fold(
            spec, inputs.x[train], inputs.target[train], threads=threads, rounds=rounds
        )
        weights = Path(out) / variant / "holdout-model.txt"
        booster.save_model(str(weights))
        metrics, _ = score_rows(spec, booster, inputs, score, threads=threads, trials=trials)
        metrics = json.loads(json.dumps(metrics))  # plain JSON types
        at_3x = metrics.pop("at_3x")
        results[variant] = {
            "report": metrics,
            "at_3x": at_3x,
            "trades": metrics["trades"],
            "unresolved": metrics["unresolved"],
            "weights_sha256": _sha256(weights),
        }
    return results


def format_table(results: dict[str, dict]) -> str:
    """Percent-first table, one line per variant."""
    header = (
        f"{'variant':<14}{'total %':>10}{'annual %':>10}{'hold %':>10}{'diff bp/day':>13}"
        f"{'DSR':>7}{'3x total %':>12}{'trades':>8}{'unresolved':>12}"
    )
    lines = [header]
    for variant, row in results.items():
        rep = row["report"]
        lines.append(
            f"{variant:<14}{rep['strategy']['total'] * 100:>+10.1f}"
            f"{rep['strategy']['annualized'] * 100:>+10.1f}"
            f"{rep['holding']['total'] * 100:>+10.1f}"
            f"{rep['daily_difference'] * 1e4:>+13.2f}"
            f"{rep['deflated_sharpe']:>7.2f}"
            f"{row['at_3x']['total'] * 100:>+12.1f}"
            f"{row['trades']:>8d}{row['unresolved']:>12d}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Spend the one-time 2023-2024 holdout on the frozen sleeve variants."
    )
    parser.add_argument("--root", type=Path, default=Path("data/ml"), help="daily bar store")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/sleeves"))
    parser.add_argument("--prereg", type=Path, default=ROOT / DEFAULT_PREREG)
    parser.add_argument("--ledger", type=Path, default=ROOT / LEDGER, help="idea ledger (trials)")
    parser.add_argument(
        "--state",
        type=Path,
        default=DEFAULT_STATE,
        help="one-time registry entry (default .state/sleeve-holdout.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Check the guards, then run the holdout once; return 0 (or exit 2 on a refusal)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    artifacts: Path = args.artifacts
    try:
        commit = committed_hash(args.prereg)
        if (artifacts / HOLDOUT_FILE).exists():
            raise HoldoutRefused(f"{artifacts / HOLDOUT_FILE} exists: the holdout is already spent")
        if args.state.exists():
            raise HoldoutRefused(f"holdout registry {args.state} exists: the holdout is spent")
        summary = load_summary(artifacts)
        if not summary.get("frozen"):
            print(EMPTY_MESSAGE)
            return 0
        check_overfitting(summary)
        check_weights(artifacts, summary)
        specs = {v: load_spec(artifacts, v) for v in summary["frozen"]}
        threads, rounds = int(summary["threads"]), int(summary["rounds"])
        entry = register_start(args.state, commit, list(summary["frozen"]), artifacts)
    except HoldoutRefused as error:
        parser.exit(2, f"error: {error}\n")
    except KeyError as error:
        parser.exit(2, f"error: summary.json lacks {error}\n")

    trials = ledger_trials(args.ledger) + len(specs)
    try:
        bars, frame, half_spreads = load_development(args.root, universe_symbols(), split="holdout")
        results = run_holdout(
            specs,
            bars,
            frame,
            half_spreads,
            threads=threads,
            rounds=rounds,
            trials=trials,
            out=artifacts,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    record = {
        "spent_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "prereg_commit": commit,
        "trials": trials,
        "variants": results,
    }
    with (artifacts / HOLDOUT_FILE).open("x") as handle:  # exclusive: never overwrite
        handle.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
    register_finish(args.state, entry)
    print(format_table(results))
    print(f"holdout spent; wrote {artifacts / HOLDOUT_FILE} (trials {trials})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

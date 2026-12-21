"""Run the 36-variant sleeve search on development data and record every variant.

Trains each `hft.ml.sleeve_search.GRID` spec on the walk-forward folds (validation years
2019-2022), writes artifacts and `summary.json` under `--out`, and appends one row per
variant to the idea ledger. Development years only; holdout and test prices are never read.
The last line printed (and `factor_fallbacks` in `summary.json`) counts the traded
symbol-sessions whose cost floor had no `1DayRaw` factor (`hft.ideas.harness.factor_fallbacks`).

An `--out` that already holds `summary.json` is refused unless `--force` is given: variant
folders are named by spec alone (not rounds or threads), so a re-run would overwrite them
and append duplicate `runs.jsonl` lines and ledger rows. Smoke runs therefore write to a
temporary `--out` and `--ledger`, never into artifacts/sleeves or the repository ledger.

    .venv/bin/python scripts/sleeve_search.py --root data/ml --out artifacts/sleeves
    .venv/bin/python scripts/sleeve_search.py --limit 2 --rounds 50 \\
        --out /tmp/sleeves-smoke --ledger /tmp/sleeves-smoke-ledger.md   # smoke run
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ml.sleeve_search import GRID, LEDGER, run_grid

DEFAULT_LEDGER = ROOT / LEDGER


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/ml"), help="daily bar store")
    parser.add_argument("--out", type=Path, default=Path("artifacts/sleeves"))
    parser.add_argument("--limit", type=int, help="train only the first N specs (smoke runs)")
    parser.add_argument("--threads", type=int, default=4, help="LightGBM threads (affects hashes)")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="idea ledger to extend")
    parser.add_argument("--rounds", type=int, default=2000, help="boosting-round cap")
    parser.add_argument(
        "--force",
        action="store_true",
        help="run even if --out already holds summary.json (overwrites variants, adds rows)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the grid; print the summary line; return 0."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be a positive number of specs")
    if args.threads <= 0 or args.rounds <= 0:
        parser.error("--threads and --rounds must be positive")
    if (args.out / "summary.json").exists() and not args.force:
        parser.exit(
            2,
            f"error: {args.out / 'summary.json'} exists; a re-run would overwrite its variants "
            "and duplicate runs.jsonl and ledger rows (use another --out, or --force)\n",
        )
    specs = GRID if args.limit is None else GRID[: args.limit]
    try:
        run_grid(
            specs,
            args.root,
            args.out,
            threads=args.threads,
            ledger=args.ledger,
            rounds=args.rounds,
        )
    except FileNotFoundError as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

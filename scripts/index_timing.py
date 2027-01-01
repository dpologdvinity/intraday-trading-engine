"""Family K: long-only SPY timing rules (overnight, turn-of-month, pre-FOMC), scored once.

Pre-registration: docs/specs/2026-12-31-index-timing-preregistration.md.

    .venv/bin/python scripts/index_timing.py fomc
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ml import fomc

FIRST_FOMC_YEAR, LAST_FOMC_YEAR = 1994, 2022


def cmd_fomc(args: argparse.Namespace) -> int:
    """Fetch (or reuse) the Fed calendar pages and write the scheduled announcement days."""
    try:
        meetings, pages = fomc.collect(
            FIRST_FOMC_YEAR, LAST_FOMC_YEAR, args.out / "raw", refresh=args.refresh
        )
    except fomc.FomcError as error:
        print(f"stopped: {error}", file=sys.stderr)
        return 2
    payload = fomc.write_dates(
        args.out / "dates.json", meetings, pages, FIRST_FOMC_YEAR, LAST_FOMC_YEAR
    )
    print(json.dumps(payload["counts"], indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fomc", help="fetch and cache the scheduled FOMC announcement days")
    f.add_argument("--out", type=Path, default=ROOT / "data" / "fomc")
    f.add_argument("--refresh", action="store_true")
    f.set_defaults(func=cmd_fomc)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

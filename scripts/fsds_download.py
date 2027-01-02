"""Download and extract the SEC Financial Statement Data Sets 2009q1..2022q4 (family J).

Data acquisition only (no prices, no returns); see `hft.ml.fsds` for the rules.

* `download`: fetch the quarterly zips into `data/fsds/raw/` (manifest with sha256, size,
  url, last-modified and fetch time; at most one request per second). The User-Agent is
  read from the environment variable `SEC_EDGAR_USER_AGENT` and never printed.
* `extract`: write `data/fsds/sub.parquet` (10-K submissions) and
  `data/fsds/num-selected.parquet` (the kept facts) plus `data/fsds/extract.json`.

    (set -a; . ./.env; set +a; .venv/bin/python scripts/fsds_download.py download)
    taskset -c 0-3,6-9 .venv/bin/python scripts/fsds_download.py extract
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ml.fsds import (
    FIRST_QUARTER,
    LAST_QUARTER,
    FsdsError,
    download_quarters,
    extract,
    quarter_names,
)


def _log(message: str) -> None:
    print(message, flush=True)


def download(args: argparse.Namespace) -> int:
    """Fetch the missing zips; exit 2 without a User-Agent, 1 on a failed request."""
    agent = os.environ.get("SEC_EDGAR_USER_AGENT", "")
    if not agent.strip():
        print("error: SEC_EDGAR_USER_AGENT is not set (load .env in a subshell)")
        return 2
    quarters = quarter_names(args.first, args.last)
    try:
        manifest = download_quarters(quarters, args.raw, agent, log=_log)
    except FsdsError as error:
        print(f"error: {error}")
        return 1
    have = [q for q in quarters if q in manifest["quarters"]]
    total = sum(manifest["quarters"][q]["bytes"] for q in have)
    print(f"{len(have)}/{len(quarters)} quarters on disk, {total / 1e9:.2f} GB")
    return 0


def extract_cmd(args: argparse.Namespace) -> int:
    """Extract the 10-K submissions and the kept facts from every quarter."""
    result = extract(args.raw, args.out, quarter_names(args.first, args.last), log=_log)
    print(
        f"sub rows {result['sub.parquet']['rows']}, "
        f"facts kept {result['num-selected.parquet']['rows']}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with `download` and `extract`."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("download", download), ("extract", extract_cmd)):
        cmd = sub.add_parser(name)
        cmd.set_defaults(handler=handler)
        cmd.add_argument("--raw", type=Path, default=Path("data/fsds/raw"))
        cmd.add_argument("--out", type=Path, default=Path("data/fsds"))
        cmd.add_argument("--first", default=FIRST_QUARTER)
        cmd.add_argument("--last", default=LAST_QUARTER)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

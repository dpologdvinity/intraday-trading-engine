"""Post-earnings drift on the broad universe: data and evaluation commands.

Implements docs/specs/2026-12-28-earnings-drift-broad-preregistration.md. This file
holds the `fetch` command (EDGAR 8-K Item 2.02 filings for a symbol list, cached under
a name) and `counts` (events per filing year). It prints counts only, never prices.

    .venv/bin/python scripts/earnings_broad.py fetch --symbols-file configs/sp500-2026-12-26.txt \\
        --earnings-root data/earnings --name edgar-8k-broad --with-reports
    .venv/bin/python scripts/earnings_broad.py counts --name edgar-8k-broad
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hft.ml.earnings import (
    EdgarClient,
    download_filings,
    earnings_8k,
    event_counts,
    read_filings,
    read_manifest,
)
from hft.ml.universe import read_symbol_file

MAX_SKIPPED_SHARE = 0.25  # more unmappable tickers than this fails the fetch


def _file_name(name: str) -> str:
    return name if name.endswith(".parquet") else f"{name}.parquet"


def fetch(args: argparse.Namespace, client: EdgarClient | None = None) -> int:
    """Download (once) the filings of every symbol in the file; non-zero if >25% skipped."""
    symbols = read_symbol_file(args.symbols_file)
    client = client or EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    file_name = _file_name(args.name)
    download_filings(
        symbols, args.earnings_root, client, file_name=file_name, with_reports=args.with_reports
    )
    manifest = read_manifest(args.earnings_root, file_name)
    skipped = manifest["skipped"]
    print(f"{len(symbols)} symbols, {len(skipped)} skipped")
    if len(skipped) > MAX_SKIPPED_SHARE * len(symbols):
        print(f"error: more than {MAX_SKIPPED_SHARE:.0%} of the symbols were skipped")
        return 1
    return 0


def counts(args: argparse.Namespace) -> int:
    """Print 8-K events per filing year and the number of names covered."""
    file_name = _file_name(args.name)
    table = read_filings(args.earnings_root, file_name)
    for year, count in event_counts(table).items():
        print(f"{year} {count}")
    names = len(set(earnings_8k(table).column("symbol").to_pylist()))
    print(f"names {names}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per step."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("fetch", fetch), ("counts", counts)):
        command = sub.add_parser(name)
        command.add_argument("--earnings-root", type=Path, default=Path("data/earnings"))
        command.add_argument("--name", default="edgar-8k-broad")
        command.set_defaults(handler=handler)
        if name == "fetch":
            command.add_argument("--symbols-file", type=Path, required=True)
            command.add_argument("--with-reports", action="store_true")
    return parser


def main(argv=None) -> int:
    """Run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())

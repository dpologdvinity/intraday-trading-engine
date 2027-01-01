"""Tiingo end-of-day data: supported tickers, daily-bar download and coverage report.

Data acquisition only (no returns, statistics or signals). The API token is read from the
`TIINGO_API_KEY` environment variable and is never printed or written.

    set -a; . ~/git/hft/.env; set +a
    .venv/bin/python scripts/tiingo_download.py tickers
    .venv/bin/python scripts/tiingo_download.py download \
        --symbols-file configs/sp500-2026-12-26.txt \
        --extra-from-membership data/ml-broad/membership.json \
        --extra-from-dir data/kaggle-history/spy-holdings --root data/tiingo
    .venv/bin/python scripts/tiingo_download.py coverage --root data/tiingo \
        --compare-kaggle data/kaggle-history/prices/extracted
    .venv/bin/python scripts/tiingo_download.py meta --root data/tiingo

Commands:

* `tickers`: download and cache the supported-ticker list under `<root>`, print the counts
  by assetType and exchange.
* `download`: the universe is the symbols file, every symbol with an interval in the
  membership file and every ticker in the yearly holdings CSVs (an empty or missing
  directory is reported and skipped). Idempotent; `--refresh` re-downloads.
* `coverage`: per-symbol first/last date and rows, Tiingo versus the Kaggle archive;
  writes `<root>/coverage.json` (counts and dates only).
* `meta`: ticker metadata (name, exchange, start/end date) for every downloaded symbol
  into `<root>/meta.json` (family J identity checks; no prices).
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hft.ml import tiingo
from hft.ml.wave2 import write_json_atomic


def _client(rate: float) -> tiingo.TiingoClient:
    token = os.environ.get("TIINGO_API_KEY", "")
    if not token:
        raise SystemExit("TIINGO_API_KEY is not set")
    return tiingo.TiingoClient(token, rate_per_second=rate)


def _universe(args: argparse.Namespace) -> list[str]:
    """Deduplicated universe from the three sources, with a per-source count printed."""
    sources: list[tuple[str, list[str]]] = []
    for file in args.symbols_file:
        sources.append((str(file), tiingo.read_symbols_file(file)))
    if args.extra_from_membership:
        sources.append(
            (str(args.extra_from_membership), tiingo.membership_symbols(args.extra_from_membership))
        )
    if args.extra_from_dir:
        directory = Path(args.extra_from_dir)
        found = tiingo.holdings_symbols(directory) if directory.is_dir() else []
        if not found:
            print(f"{directory}: no yearly CSV files with tickers; skipped")
        sources.append((str(directory), found))
    symbols = list(dict.fromkeys(s for _, names in sources for s in names))
    for name, names in sources:
        print(f"{name}: {len(names)} symbols")
    print(f"universe: {len(symbols)} unique symbols")
    return symbols


def cmd_tickers(args: argparse.Namespace) -> int:
    table = tiingo.supported_tickers(_client(args.rate), Path(args.root), refresh=args.refresh)
    print(json.dumps(tiingo.supported_counts(table), indent=1))
    return 0


def cmd_download(args: argparse.Namespace) -> int:
    root = Path(args.root)
    client = _client(args.rate)
    table = tiingo.supported_tickers(client, root)
    symbols = _universe(args)
    manifest = tiingo.download_daily(
        client,
        symbols,
        root,
        start=args.start,
        end=args.end,
        refresh=args.refresh,
        supported=tiingo.supported_index(table),
        log=lambda message: print(message, flush=True),
    )
    print(
        json.dumps(
            {
                "requested": len(symbols),
                "downloaded_total": len(manifest["symbols"]),
                "skipped_unknown": len(manifest["skipped"]),
                "failed": len(manifest["failed"]),
            }
        )
    )
    return 0 if not manifest["failed"] else 1


def cmd_coverage(args: argparse.Namespace) -> int:
    root = Path(args.root)
    kaggle = Path(args.compare_kaggle) if args.compare_kaggle else None
    report = tiingo.coverage(root, kaggle)
    write_json_atomic(root / "coverage.json", report, indent=1, sort_keys=True)
    print(json.dumps(report["summary"], indent=1))
    return 0


def cmd_meta(args: argparse.Namespace) -> int:
    """Fetch ticker metadata for every downloaded symbol (the manifest's symbols)."""
    root = Path(args.root)
    client = _client(args.rate)
    supported = tiingo.supported_index(tiingo.supported_tickers(client, root))
    symbols = sorted(tiingo.load_manifest(root)["symbols"])
    cache = tiingo.fetch_metadata(
        client,
        symbols,
        root / "meta.json",
        supported=supported,
        refresh=args.refresh,
        log=lambda message: print(message, flush=True),
    )
    print(json.dumps({"symbols": len(cache["symbols"]), "failed": len(cache["failed"])}))
    return 0 if not cache["failed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    tickers = sub.add_parser("tickers", help="cache and count the supported-ticker list")
    tickers.add_argument("--root", default="data/tiingo")
    tickers.add_argument("--rate", type=float, default=2.0, help="requests per second")
    tickers.add_argument("--refresh", action="store_true")
    tickers.set_defaults(func=cmd_tickers)

    download = sub.add_parser("download", help="download daily bars for the universe")
    download.add_argument("--symbols-file", action="append", default=[], type=Path)
    download.add_argument("--extra-from-membership", type=Path)
    download.add_argument("--extra-from-dir", type=Path)
    download.add_argument("--root", default="data/tiingo")
    download.add_argument("--start", default=tiingo.DEFAULT_START)
    download.add_argument("--end")
    download.add_argument("--rate", type=float, default=2.0, help="requests per second")
    download.add_argument("--refresh", action="store_true")
    download.set_defaults(func=cmd_download)

    cover = sub.add_parser("coverage", help="Tiingo versus Kaggle first/last dates and rows")
    cover.add_argument("--root", default="data/tiingo")
    cover.add_argument("--compare-kaggle")
    cover.set_defaults(func=cmd_coverage)

    meta = sub.add_parser("meta", help="ticker metadata (company names) into <root>/meta.json")
    meta.add_argument("--root", default="data/tiingo")
    meta.add_argument("--rate", type=float, default=2.0, help="requests per second")
    meta.add_argument("--refresh", action="store_true")
    meta.set_defaults(func=cmd_meta)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

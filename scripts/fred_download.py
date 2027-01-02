"""Download FRED macro series into a parquet cache (data acquisition only).

The key is read from the `FRED_API_KEY` environment variable and is never printed.

    set -a; . ~/git/hft/.env; set +a
    .venv/bin/python scripts/fred_download.py download --root data/fred
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hft.ml import fred


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="download the series to <root>")
    download.add_argument("--root", default="data/fred")
    download.add_argument("--series", nargs="+", default=list(fred.DEFAULT_SERIES))
    args = parser.parse_args(argv)
    key = os.environ.get("FRED_API_KEY", "")
    if not key:
        raise SystemExit("FRED_API_KEY is not set")
    manifest = fred.download_series(
        fred.FredClient(key), args.series, Path(args.root), log=lambda m: print(m, flush=True)
    )
    summary = {
        "downloaded": sorted(manifest["series"]),
        "failed": manifest["failed"],
    }
    print(json.dumps(summary))
    return 0 if not manifest["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

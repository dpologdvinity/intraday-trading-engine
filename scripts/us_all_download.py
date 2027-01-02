"""Survivorship-free all-US daily panel: reference sources, universe and Tiingo download.

Data acquisition only (no returns, statistics or signals). API keys are read from the
environment (`TIINGO_API_KEY`, `MASSIVE_API_KEY`, `ALPHAVANTAGE_API_KEY`) and are never
printed or written. Load them in a subshell, for example:

    ( set -a; . ./.env; set +a; .venv/bin/python scripts/us_all_download.py sources )

Commands (each is resumable and safe to rerun):

* `sources`: cache the three reference sources: Tiingo's supported-ticker list under
  `<root>`, Massive's active and delisted ticker lists plus security types under
  `data/massive`, Alpha Vantage's listing snapshots under `data/alphavantage` (at most
  `--av-cap` requests per rolling 24 hours). `--only` limits it to some sources.
* `universe`: merge the cached sources into `<root>/universe.json` (no network).
* `download`: request the panel names missing from `<root>` (resumable; paced at
  `--rate` requests per second; pauses on rate-limit bursts), then write `verify`,
  `audit` and `summary` results. `--limit N` requests only N names (a probe).
* `verify`: check every stored file against the manifest.
* `audit`: per-file facts into `<root>/audit.json` and the counts into `<root>/summary.json`.
* `all`: `sources`, `universe`, `download` in one resumable run.

Resume after an interruption by running the same command again. Everything is written
under the git-ignored `data/` folder.
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hft.ml import alphavantage, massive, tiingo, us_panel, us_universe

# 2010-01-04 anchors the window start (the API rejects dates before 2010-01-01);
# the rest are calendar year ends 2010-2022
AV_DATES = ("2010-01-04",) + tuple(f"{year}-12-31" for year in range(2010, 2023))


MAX_TIINGO_RATE = 2.0  # requests per second: another job may share the same Tiingo key
MIN_SOURCE_INTERVAL = 12.0  # seconds between Massive or Alpha Vantage requests (5 per minute)


def _bounded(low: float, high: float, kind: type):
    """argparse type accepting only `low <= value <= high` (rate limits are not negotiable)."""

    def parse(text: str):
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"{text} is outside the allowed range {low}..{high}")
        return value

    return parse


def _say(message: str) -> None:
    print(message, flush=True)


def _key(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise SystemExit(f"{name} is not set (load .env in a subshell; never print it)")
    return value


def cmd_sources(args: argparse.Namespace) -> int:
    only = set(args.only or ("tiingo", "massive", "alphavantage"))
    status = 0
    if "tiingo" in only:
        client = tiingo.TiingoClient(_key("TIINGO_API_KEY"), rate_per_second=args.rate)
        table = tiingo.supported_tickers(client, Path(args.root), refresh=args.refresh_tiingo)
        _say(f"tiingo supported list: {json.dumps(tiingo.supported_counts(table))}")
    if "massive" in only:
        client = massive.MassiveClient(_key("MASSIVE_API_KEY"), args.massive_interval)
        cache = Path(args.massive_dir)
        types = massive.fetch_types(client, cache)
        _say(f"massive types: {len(types)} codes")
        for active in (True, False):
            document = massive.fetch_tickers(client, cache, active=active, log=_say)
            _say(f"massive {'active' if active else 'delisted'}: {document['count']} records")
    if "alphavantage" in only:
        cache = Path(args.av_dir)
        ledger = alphavantage.RequestLedger(cache / "requests.json", cap=args.av_cap)
        client = alphavantage.AlphaVantageClient(
            _key("ALPHAVANTAGE_API_KEY"), ledger, args.av_interval
        )
        dates = args.av_dates or list(AV_DATES)
        outcomes = alphavantage.fetch_listings(client, cache, dates, log=_say)
        _say(f"alphavantage outcomes: {json.dumps(outcomes, indent=1)}")
        _say(f"alphavantage requests in the last 24 h: {ledger.used()} of cap {ledger.cap}")
        if any(v.startswith("stopped") for v in outcomes.values()):
            status = 1
    return status


def cmd_universe(args: argparse.Namespace) -> int:
    root = Path(args.root)
    universe = us_universe.build_from_caches(root, Path(args.massive_dir), Path(args.av_dir))
    us_universe.write_universe(root / "universe.json", universe)
    counts = universe["counts"]
    _say(json.dumps({k: counts[k] for k in ("universe", "panel", "panel_by_type")}, indent=1))
    _say(f"wrote {root / 'universe.json'}")
    return 0


def _load_universe(root: Path) -> dict:
    path = root / "universe.json"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run the universe command first")
    return us_universe.read_universe(path)


def _reports(root: Path, universe: dict) -> dict:
    """Verify, audit and summarise the stored files, write the reports, return the summary."""
    verdict = us_panel.verify_panel(root)
    _say(
        f"verify: {verdict['checked']} files, {len(verdict['problems'])} problems, "
        f"{len(verdict['orphans'])} orphans, {len(verdict['temporary'])} temporary files"
    )
    for problem in verdict["problems"][:20]:
        _say(f"  {problem}")
    audit = us_panel.audit_panel(root, universe, log=_say)
    summary = us_panel.panel_summary(root, universe, audit)
    summary["snapshot_bar_coverage"] = us_panel.snapshot_bar_coverage(root, universe)
    summary["verify"] = {k: verdict[k] for k in ("checked", "problems", "orphans", "temporary")}
    us_panel.write_reports(root, audit=audit, summary=summary)
    _say(json.dumps({k: v for k, v in summary.items() if k != "suspect_short_history"}, indent=1))
    return summary


def cmd_download(args: argparse.Namespace) -> int:
    root = Path(args.root)
    universe = _load_universe(root)
    client = tiingo.TiingoClient(_key("TIINGO_API_KEY"), rate_per_second=args.rate)
    table = tiingo.supported_tickers(client, root)
    manifest = us_panel.download_panel(
        client,
        universe,
        root,
        start=args.start,
        end=args.end,
        supported=tiingo.supported_index(table),
        cooldown=args.cooldown,
        refresh=args.refresh,
        retry_skipped=args.retry_skipped,
        limit=args.limit,
        log=_say,
    )
    left = len(us_panel.remaining(universe, root))
    _say(
        f"download finished: {len(manifest['symbols'])} stored, {len(manifest['skipped'])} "
        f"skipped (no prices at Tiingo), {len(manifest['failed'])} failed, {left} still to request"
    )
    summary = _reports(root, universe)
    if left or summary["failed"]["count"] or summary["verify"]["problems"]:
        _say(f"resume with: {RESUME}")
        return 1
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    verdict = us_panel.verify_panel(Path(args.root))
    _say(json.dumps({**verdict, "problems": verdict["problems"][:50]}, indent=1))
    return 1 if verdict["problems"] else 0


def cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.root)
    _reports(root, _load_universe(root))
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    for name in ("sources", "universe", "download"):
        status = COMMANDS[name](args)
        if status and name != "download":
            return status
    return status


RESUME = (
    "( set -a; . ./.env; set +a; .venv/bin/python scripts/us_all_download.py download )  "
    "(same command, same options)"
)


COMMANDS = {
    "sources": cmd_sources,
    "universe": cmd_universe,
    "download": cmd_download,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    sources = sub.add_parser("sources", help="cache Tiingo, Massive and Alpha Vantage lists")
    sources.add_argument("--root", default="data/us-all")
    sources.add_argument("--massive-dir", default="data/massive")
    sources.add_argument("--av-dir", default="data/alphavantage")
    sources.add_argument("--only", action="append", choices=("tiingo", "massive", "alphavantage"))
    sources.add_argument(
        "--rate",
        type=_bounded(0.01, MAX_TIINGO_RATE, float),
        default=MAX_TIINGO_RATE,
        help=f"Tiingo requests per second (at most {MAX_TIINGO_RATE})",
    )
    sources.add_argument(
        "--massive-interval",
        type=_bounded(MIN_SOURCE_INTERVAL, 3600.0, float),
        default=massive.MIN_INTERVAL,
    )
    sources.add_argument(
        "--av-interval",
        type=_bounded(MIN_SOURCE_INTERVAL, 3600.0, float),
        default=alphavantage.MIN_INTERVAL,
    )
    sources.add_argument(
        "--av-cap",
        type=_bounded(1, alphavantage.DAILY_CAP, int),
        default=alphavantage.DAILY_CAP,
        help=f"Alpha Vantage requests per rolling 24 hours (at most {alphavantage.DAILY_CAP})",
    )
    sources.add_argument("--av-dates", nargs="+", help="snapshot dates (YYYY-MM-DD)")
    sources.add_argument("--refresh-tiingo", action="store_true")
    sources.set_defaults(func=cmd_sources)

    for name, helptext, func in (
        ("universe", "merge the cached sources into universe.json", cmd_universe),
        ("download", "download the panel names (resumable), then verify and audit", cmd_download),
        ("verify", "check stored files against the manifest", cmd_verify),
        ("audit", "write audit.json and summary.json", cmd_audit),
        ("all", "sources, universe and download in one run", cmd_all),
    ):
        command = sub.add_parser(name, help=helptext)
        command.add_argument("--root", default="data/us-all")
        command.set_defaults(func=func)
        if name in ("universe", "all"):
            command.add_argument("--massive-dir", default="data/massive")
            command.add_argument("--av-dir", default="data/alphavantage")
        if name in ("download", "all"):
            command.add_argument("--start", default=us_panel.DEFAULT_START)
            command.add_argument("--end", default=us_panel.DEFAULT_END)
            command.add_argument(
                "--rate",
                type=_bounded(0.01, MAX_TIINGO_RATE, float),
                default=MAX_TIINGO_RATE,
                help=f"Tiingo requests/second (at most {MAX_TIINGO_RATE})",
            )
            command.add_argument(
                "--cooldown",
                type=_bounded(0.0, 86400.0, float),
                default=us_panel.COOLDOWN_SECONDS,
            )
            command.add_argument("--refresh", action="store_true", help="re-download every name")
            command.add_argument(
                "--retry-skipped",
                action="store_true",
                help="request again the names Tiingo answered with no rows",
            )
            command.add_argument("--limit", type=int, help="request only this many names")
        if name == "all":
            command.add_argument(
                "--only", action="append", choices=("tiingo", "massive", "alphavantage")
            )
            command.add_argument(
                "--massive-interval",
                type=_bounded(MIN_SOURCE_INTERVAL, 3600.0, float),
                default=massive.MIN_INTERVAL,
            )
            command.add_argument(
                "--av-interval",
                type=_bounded(MIN_SOURCE_INTERVAL, 3600.0, float),
                default=alphavantage.MIN_INTERVAL,
            )
            command.add_argument(
                "--av-cap",
                type=_bounded(1, alphavantage.DAILY_CAP, int),
                default=alphavantage.DAILY_CAP,
            )
            command.add_argument("--av-dates", nargs="+")
            command.add_argument("--refresh-tiingo", action="store_true")

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

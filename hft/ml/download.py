"""Download Alpaca SIP daily and minute bars for the ML universe, resumably.

Bars are split- and dividend-adjusted (`adjustment=all`), except the separate
unadjusted daily series (`adjustment=raw`, stored under `1DayRaw/`) that the cost
floor needs to see the prices a real order would have paid. Minute bars keep only
regular-session minutes, cut at each session's real close from the exchange
calendar (13:00 on half days). Each year is written atomically once all its pages
arrived, so an interrupted run resumes at the first missing year; the latest year is
always refreshed. Sessions reserved for the final test of the original research are
never stored.

    .venv/bin/python -m hft.ml.download --timeframe 1Day
    .venv/bin/python -m hft.ml.download --timeframe 1Min
    .venv/bin/python -m hft.ml.download --raw-daily        # unadjusted daily bars only
"""

import argparse
import fcntl
import json
import os
import sys
import time as time_module
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..feed import parse_timestamp
from ..history import DATA_BASE, HistoryError, ReadOnlyClient, _calendar
from .universe import DATA_START, UNIVERSE, read_symbol_file

NEW_YORK = ZoneInfo("America/New_York")
SCHEMA = pa.schema(
    [
        ("t", pa.int64()),
        ("o", pa.float64()),
        ("h", pa.float64()),
        ("l", pa.float64()),
        ("c", pa.float64()),
        ("v", pa.float64()),
        ("vw", pa.float64()),
        ("n", pa.int64()),
    ]
)
MAX_PAGES = 10_000
# Unadjusted daily bars: fetched as timeframe 1Day with adjustment=raw, but stored in
# their own folder so the adjusted 1Day series is never mixed with raw prices.
RAW_TIMEFRAME_DIR = "1DayRaw"


def _utc(day, at=time(0)):
    return datetime.combine(day, at, NEW_YORK).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _end(day):
    # Free SIP data excludes the latest 15 minutes; asking for them is refused (403).
    latest = datetime.now(UTC) - timedelta(minutes=16)
    wanted = datetime.combine(day, time(23, 59), NEW_YORK).astimezone(UTC)
    return min(wanted, latest).strftime("%Y-%m-%dT%H:%M:%SZ")


def _session_day(ns):
    return datetime.fromtimestamp(ns / 1e9, UTC).astimezone(NEW_YORK).date().isoformat()


def _fetch(client, symbol, timeframe, start, end, adjustment="all"):
    params = {
        "timeframe": timeframe,
        "start": _utc(start),
        "end": _end(end),
        "adjustment": adjustment,
        "feed": "sip",
        "sort": "asc",
        "limit": 10000,
    }
    rows, seen = [], set()
    for _ in range(MAX_PAGES):
        payload = client.get(f"{DATA_BASE}/v2/stocks/{symbol}/bars", params)
        if not isinstance(payload, dict):
            raise TypeError("invalid bars response")
        rows += payload.get("bars") or []
        token = payload.get("next_page_token")
        if not token:
            return rows
        if token in seen:
            raise RuntimeError("pagination token loop")
        seen.add(token)
        params = {**params, "page_token": token}
    raise RuntimeError("pagination page budget exhausted")


def _table(rows, timeframe, windows, reserved):
    t = np.array([parse_timestamp(r["t"]) for r in rows], dtype=np.int64)
    keep = np.ones(len(t), dtype=bool)
    if timeframe == "1Min" and len(t):
        opens = np.array([w.open_ns for w in windows], dtype=np.int64)
        closes = np.array([w.close_ns for w in windows], dtype=np.int64)
        index = np.searchsorted(opens, t, side="right") - 1
        keep = (index >= 0) & (t < closes[np.clip(index, 0, None)])
    if reserved:
        keep &= np.array([_session_day(x) not in reserved for x in t], dtype=bool)
    kept = [r for r, k in zip(rows, keep, strict=True) if k]
    columns = {
        "t": t[keep],
        **{k: np.array([float(r[k]) for r in kept], dtype=np.float64) for k in "ohlcv"},
        "vw": np.array([float(r.get("vw") or r["c"]) for r in kept], dtype=np.float64),
        "n": np.array([int(r.get("n") or 0) for r in kept], dtype=np.int64),
    }
    order = np.argsort(columns["t"], kind="stable")
    table = pa.table({k: v[order] for k, v in columns.items()}, schema=SCHEMA)
    unique = np.concatenate([[True], np.diff(table.column("t").to_numpy()) > 0])[: len(table)]
    return table.filter(pa.array(unique))


def temporary_path(path: Path) -> Path:
    """A temporary file beside `path`, unique to this process (`<file>.<pid>.tmp`).

    Two processes refreshing the same file never write one shared temporary file; each
    `os.replace`s its own complete copy into place.
    """
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


REFRESH_LOCK = ".refresh.lock"


REFRESH_LOCK_TIMEOUT = 600.0  # seconds a morning refresh waits for another one


@contextmanager
def refresh_lock(
    root: Path,
    timeout: float = REFRESH_LOCK_TIMEOUT,
    *,
    poll: float = 1.0,
    clock: Callable[[], float] = time_module.monotonic,
    sleep: Callable[[float], Any] = time_module.sleep,
    stop: Callable[[], bool] | None = None,
) -> Iterator[bool]:
    """Try an exclusive `fcntl.flock` on `<root>/.refresh.lock` for at most `timeout` s.

    The morning refreshes of several bots (the portfolio runner's
    `hft.portfolio.live_bars.refresh_daily` and `hft.ml.live.NewsPicker.refresh`) download
    into the same `data/ml` files; under this lock they run one after the other. Yields
    True while holding the lock, or False when the wait ran out (a degraded data API can
    hold it for minutes): the caller then skips its refresh and uses the data on disk
    rather than blocking its trading loop. The lock is released when the holder exits or
    dies. `stop()` returning True (a runner shutting down) also ends the wait with False.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / REFRESH_LOCK, "a") as handle:
        deadline = clock() + timeout
        while True:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if clock() >= deadline or (stop is not None and stop()):
                    yield False
                    return
                sleep(poll)
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def download_bars(symbol, timeframe, start, end, root, *, client=None, windows=None):
    """Write `root/<timeframe>/<SYMBOL>/<YEAR>.parquet`; returns the year files."""
    if timeframe not in ("1Day", "1Min"):
        raise ValueError("timeframe must be 1Day or 1Min")
    client = client or ReadOnlyClient()
    if windows is None:
        windows, _ = _calendar(client, start.isoformat(), end.isoformat())
    from ..training import reserved_final_sessions  # heavy; only downloads need it

    reserved = {d for s, d in reserved_final_sessions() if s == symbol}
    folder = Path(root) / timeframe / symbol
    folder.mkdir(parents=True, exist_ok=True)
    if _adjustments_changed(client, symbol, timeframe, folder, windows, reserved):
        for stale in folder.glob("*"):
            stale.unlink()  # history was re-adjusted (split or dividend): fetch it all again
    paths = []
    for year in range(start.year, end.year + 1):
        path = folder / f"{year}.parquet"
        paths.append(path)
        if year < end.year and _complete(path, year):
            continue
        first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
        rows = _fetch(client, symbol, timeframe, first, last)
        temporary = temporary_path(path)
        pq.write_table(_table(rows, timeframe, windows, reserved), temporary)
        os.replace(temporary, path)
        path.with_suffix(".json").write_text(json.dumps({"through": last.isoformat()}) + "\n")
    return paths


def _retry_rate_limits(label: str, call: Callable[[], Any], log: Callable[..., Any] = print):
    """Run `call`, waiting 60 s and retrying on HTTP 429 (limits are shared with other
    programs on the same key); any other error, or the sixth 429, is raised."""
    for attempt in range(6):
        try:
            return call()
        except HistoryError as error:
            if "429" not in str(error) or attempt == 5:
                raise
            log(f"{label:<6} rate limited; retrying in 60 s")
            time_module.sleep(60)


def _is_unavailable(error: HistoryError) -> bool:
    """HTTP 400, 404 or 422: the symbol is unknown. Auth (401/403), rate limit (429) and
    server errors are never "unavailable"; they must stop the run."""
    return any(f"HTTP {code};" in str(error) for code in (400, 404, 422))


def _forget(folder: Path) -> None:
    """Remove the folder of a skipped ticker if it holds no rows, so it leaves no trace."""
    if not folder.is_dir():
        return
    files = [f for f in folder.iterdir()]
    if any(f.suffix == ".parquet" and pq.read_metadata(f).num_rows for f in files):
        return
    for f in files:
        f.unlink()
    folder.rmdir()


MAX_SKIPPED_SHARE = 0.25  # more skipped outside tickers than this makes the run fail


def _too_many_skipped(skipped: Sequence[str], outside: Sequence[str]) -> bool:
    """True (after printing why) when the skipped share of the outside tickers is too high."""
    if not outside or len(skipped) <= MAX_SKIPPED_SHARE * len(outside):
        return False
    print(
        f"error: {len(skipped)} of {len(outside)} tickers outside the universe had no data; "
        "check the symbols file and the date range",
        flush=True,
    )
    return True


def download_raw_daily(
    root: Path,
    symbols: Sequence[str],
    *,
    client: Any = None,
    log: Callable[..., Any] = print,
    end: date | None = None,
    skip_unavailable: bool = False,
) -> dict[str, int]:
    """Write unadjusted daily bars to `root/1DayRaw/<SYMBOL>/<YEAR>.parquet`.

    Same schema and `<year>.json` sidecar as the adjusted `1Day` files. Raw history
    never changes when a stock splits or pays a dividend, so a refresh refetches only
    the last stored year (and any year that was never completed); there is no
    re-adjustment probe. Sessions reserved for the original final test are dropped.
    With `skip_unavailable`, a symbol outside the universe that has no data or is refused
    with a 4xx (not rate limiting) is logged once and left out of the result.
    Returns symbol -> rows stored.
    """
    from ..training import reserved_final_sessions  # heavy; only downloads need it

    client = client or ReadOnlyClient()
    end = end or datetime.now(NEW_YORK).date()
    starts = {s.ticker: s.first_date for s in UNIVERSE}
    result: dict[str, int] = {}
    for symbol in symbols:
        started = time_module.monotonic()
        tolerant = skip_unavailable and symbol not in starts
        start = starts.get(symbol, DATA_START)
        reserved = {d for s, d in reserved_final_sessions() if s == symbol}
        folder = Path(root) / RAW_TIMEFRAME_DIR / symbol
        folder.mkdir(parents=True, exist_ok=True)
        stored = sorted(int(f.stem) for f in folder.glob("*.parquet") if f.stem.isdigit())
        refresh_from = stored[-1] if stored else start.year
        paths = []
        try:
            for year in range(start.year, end.year + 1):
                path = folder / f"{year}.parquet"
                paths.append(path)
                if year < refresh_from and _complete(path, year):
                    continue
                first, last = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
                fetch = partial(_fetch, client, symbol, "1Day", first, last, "raw")
                rows = _retry_rate_limits(symbol, fetch, log)
                temporary = temporary_path(path)
                pq.write_table(_table(rows, "1Day", [], reserved), temporary)
                os.replace(temporary, path)
                path.with_suffix(".json").write_text(
                    json.dumps({"through": last.isoformat()}) + "\n"
                )
        except HistoryError as error:
            if not (tolerant and _is_unavailable(error)):
                raise
            log(f"{symbol:<6} skipped: {error}")
            _forget(folder)
            continue
        result[symbol] = sum(pq.read_metadata(p).num_rows for p in paths)
        if tolerant and not result[symbol]:
            log(f"{symbol:<6} skipped: no data")
            del result[symbol]
            _forget(folder)
            continue
        seconds = time_module.monotonic() - started
        log(f"{symbol:<6} raw 1Day {result[symbol]:>9} bars {seconds:6.1f}s")
    return result


def _complete(path, year):
    """A year file counts as finished only once it was requested through December 31."""
    marker = path.with_suffix(".json")
    if path.exists() and marker.exists():
        return json.loads(marker.read_text())["through"] >= f"{year}-12-31"
    if path.exists():  # written before markers existed: trust it if it reaches year end
        times = pq.read_table(path, columns=["t"]).column("t").to_numpy()
        return len(times) > 0 and _session_day(int(times.max())) >= f"{year}-12-28"
    return False


def _adjustments_changed(client, symbol, timeframe, folder, windows, reserved):
    """Refetch the last stored week and compare: adjusted history moves after a split
    or dividend, and mixing old and new adjustments would fake a jump between files."""
    files = sorted(folder.glob("*.parquet"))
    if not files:
        return False
    stored = pq.read_table(files[-1])
    if not len(stored):
        return False
    last = date.fromisoformat(_session_day(int(stored.column("t").to_numpy().max())))
    fresh = _table(
        _fetch(client, symbol, timeframe, last - timedelta(days=7), last),
        timeframe,
        windows,
        reserved,
    )
    old = dict(zip(stored.column("t").to_pylist(), stored.column("c").to_pylist(), strict=True))
    pairs = [
        (old[t], c)
        for t, c in zip(fresh.column("t").to_pylist(), fresh.column("c").to_pylist(), strict=True)
        if t in old
    ]
    return any(abs(a / b - 1) > 1e-6 for a, b in pairs)


def save_calendar(root, windows):
    rows = [
        {"session_id": w.session_id, "open_ns": w.open_ns, "close_ns": w.close_ns} for w in windows
    ]
    path = Path(root) / "calendar.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows) + "\n")


def update_calendar(root, windows):
    """Add or replace sessions in the saved calendar, keeping every earlier session."""
    path = Path(root) / "calendar.json"
    sessions = {w.session_id: w for w in (load_calendar(root) if path.exists() else [])}
    sessions.update({w.session_id: w for w in windows})
    save_calendar(root, [sessions[k] for k in sorted(sessions)])


def load_calendar(root):
    """Exchange sessions saved by the download, as SessionWindow objects."""
    from ..calendar import SessionWindow

    rows = json.loads((Path(root) / "calendar.json").read_text())
    return [SessionWindow(r["session_id"], r["open_ns"], r["close_ns"]) for r in rows]


def read_bars(root, timeframe, symbol, until_year: int | None = None) -> pa.Table:
    """All stored bars of `symbol`, sorted by time.

    With `until_year`, only `<YEAR>.parquet` files for that year or earlier are opened
    (files not named after a year are ignored), so later, reserved years are never read.
    """
    files = sorted((Path(root) / timeframe / symbol).glob("*.parquet"))
    if until_year is not None:
        files = [
            f for f in files if f.stem.isdigit() and len(f.stem) == 4 and int(f.stem) <= until_year
        ]
    if not files:
        return SCHEMA.empty_table()
    table = pa.concat_tables([pq.read_table(f, schema=SCHEMA) for f in files])
    return table.sort_by("t")


def _refresh_manifest(root: Path) -> None:
    """The data changed on purpose: record the new version if a manifest exists."""
    if (root / "manifest.json").exists():
        from .datasets import write_data_manifest

        write_data_manifest(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeframe", choices=["1Day", "1Min"])
    parser.add_argument(
        "--raw-daily",
        action="store_true",
        help="download only the unadjusted daily series into 1DayRaw (--timeframe is ignored)",
    )
    parser.add_argument("--root", type=Path, default=Path("data/ml"))
    names = parser.add_mutually_exclusive_group()
    names.add_argument("--symbols", nargs="*", help="default: the whole universe")
    names.add_argument(
        "--symbols-file", type=Path, help="tickers, one per line (`#` comments allowed)"
    )
    parser.add_argument(
        "--allow-outside-universe",
        action="store_true",
        help="download tickers outside the ML universe too (needs --symbols or --symbols-file); "
        "a ticker with no data is logged and skipped",
    )
    parser.add_argument("--end", type=date.fromisoformat, default=datetime.now(NEW_YORK).date())
    args = parser.parse_args(argv)
    if not args.raw_daily and not args.timeframe:
        parser.error("--timeframe is required unless --raw-daily is given")
    if args.allow_outside_universe and not (args.symbols or args.symbols_file):
        parser.error("--allow-outside-universe needs --symbols or --symbols-file")
    if args.symbols_file:
        try:
            args.symbols = list(read_symbol_file(args.symbols_file))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    from ..cli import _read_credentials

    _read_credentials()
    client = ReadOnlyClient()
    wanted = set(args.symbols or [])
    known = {s.ticker for s in UNIVERSE}
    outside = sorted(wanted - known)
    if outside and not args.allow_outside_universe:
        # A requested ticker that is not in the universe would otherwise be dropped silently.
        print(
            f"skipped {len(outside)} tickers outside the universe: {', '.join(outside)}",
            flush=True,
        )
        outside = []
    if args.raw_daily:
        tickers = [s.ticker for s in UNIVERSE if not wanted or s.ticker in wanted] + outside
        done = download_raw_daily(
            args.root,
            tickers,
            client=client,
            end=args.end,
            log=partial(print, flush=True),
            skip_unavailable=args.allow_outside_universe,
        )
        _refresh_manifest(args.root)
        return 1 if _too_many_skipped([t for t in outside if t not in done], outside) else 0
    windows, _ = _calendar(client, "2016-01-01", args.end.isoformat())
    save_calendar(args.root, [w for w in windows if w.session_id <= args.end.isoformat()])
    jobs = [(s.ticker, s.first_date) for s in UNIVERSE if not wanted or s.ticker in wanted]
    jobs += [(ticker, DATA_START) for ticker in outside]
    skipped: list[str] = []
    for ticker, first_date in jobs:
        started = time_module.monotonic()
        try:
            paths = _retry_rate_limits(
                ticker,
                lambda ticker=ticker, first_date=first_date: download_bars(
                    ticker,
                    args.timeframe,
                    first_date,
                    args.end,
                    args.root,
                    client=client,
                    windows=windows,
                ),
            )
        except HistoryError as error:
            if ticker in known or not _is_unavailable(error):
                raise
            print(f"{ticker:<6} skipped: {error}", flush=True)
            skipped.append(ticker)
            _forget(args.root / args.timeframe / ticker)
            continue
        rows = sum(pq.read_metadata(p).num_rows for p in paths)
        if not rows and ticker not in known:
            print(f"{ticker:<6} skipped: no data", flush=True)
            skipped.append(ticker)
            _forget(args.root / args.timeframe / ticker)
            continue
        seconds = time_module.monotonic() - started
        print(f"{ticker:<6} {args.timeframe} {rows:>9} bars {seconds:6.1f}s", flush=True)
    _refresh_manifest(args.root)
    return 1 if _too_many_skipped(skipped, outside) else 0


if __name__ == "__main__":
    sys.exit(main())

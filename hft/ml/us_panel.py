"""All-US daily panel: resumable Tiingo download, file verification, audit and summary.

Data acquisition only. Given the universe from `hft.ml.us_universe` (which names belong in the
panel), this module downloads each name's daily bars with the same client, schema, parquet
writer and manifest as `hft.ml.tiingo` (`root/<TICKER>.parquet`, `root/manifest.json`), then
checks the files and records facts about them. It computes no returns and makes no research
claim. Raw files are stored exactly as Tiingo returned them.

* `download_panel`: requests the panel names in batches and is resumable: a name with a
  manifest entry and a file is never requested again, a name Tiingo answered with no rows is
  settled (`retry_skipped` asks again), and a rerun retries failures. When a batch shows
  rate-limit or server errors the run pauses (`cooldown`) instead of recording a burst of
  failures, and transient failures get further rounds. Every entry of a manifest belongs to
  the manifest's window; another window needs `refresh`, which first forgets all entries so
  that a failed or interrupted refresh cannot leave old-window data that looks complete.
* `verify_panel`: every manifest entry against its file (size, sha256, row count, schema) and
  stray or temporary files.
* `audit_panel`: per-file facts that matter before any use: first and last date, rows inside
  the universe window, the last date with traded volume and the run of zero-volume rows after
  it (Tiingo keeps writing the last close after a delisting), rows with volume after the
  delisting date, the longest gap, and whether the history of a ticker's earlier holder
  (`tiingo_shadowed` rows) is present in the file.
* `snapshot_bar_coverage`: for each Alpha Vantage snapshot date, how many of the panel names it
  lists have a stored bar near that date (the practical survivorship check).
* `panel_summary`: counts by exchange, type, listing decade, delisting status and failures.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from hft.ml import tiingo
from hft.ml.us_universe import WINDOW, decade, panel_symbols
from hft.ml.wave2 import write_json_atomic

DEFAULT_START = "2009-01-01"  # one year before the window, so 2010 features have a lookback
DEFAULT_END = "2022-12-31"  # the window end: later years (the holdout) are never downloaded
BATCH = 100  # symbols per `download_daily` call (one manifest flush at least per batch)
COOLDOWN_SECONDS = 600.0  # pause after a batch with many transient failures
TRANSIENT_STATUS = frozenset({0, 429, 500, 502, 503, 504})  # 0: connection error
ROUNDS = 3  # passes over the names whose last failure was transient
STALE_MIN_ROWS = 5  # a zero-volume tail at least this long counts as a stale tail
GAP_DAYS = 30  # a calendar gap above this between two bars is counted
STOPPED_DAYS = 30  # no traded bar in the last 30 days of the window: the name stopped trading
DELIST_SLACK_DAYS = 7  # trading this long after the delisting date counts as trading after it
SHADOW_HIT_ROWS = 20  # bars inside a hidden row's own dates that show the history is present


def _chunks(items: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def is_done(manifest: Mapping, root: Path, symbol: str) -> bool:
    """A symbol is complete when the manifest lists it and its file exists."""
    return symbol in manifest["symbols"] and (Path(root) / f"{symbol}.parquet").exists()


def remaining(universe: Mapping, root: Path, *, retry_skipped: bool = False) -> list[str]:
    """Panel names still to request, in ticker order.

    A name Tiingo answered with no rows (or a 404) is settled: the answer does not change, so it
    is not requested again unless `retry_skipped`. Failed names always count as remaining.
    """
    manifest = tiingo.load_manifest(root)
    return [
        s
        for s in panel_symbols(universe)
        if not is_done(manifest, root, s) and (retry_skipped or s not in manifest["skipped"])
    ]


def _save(root: Path, manifest: dict) -> None:
    """Write `manifest.json` atomically with a fresh `updated_at` (as `tiingo` does)."""
    manifest["updated_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    write_json_atomic(Path(root) / "manifest.json", manifest, indent=1, sort_keys=True)


def _persist(root: Path, manifest: dict) -> None:
    """Save the manifest when its failures or skips differ from the file on disk.

    `tiingo.download_daily` only writes when a name was stored, so a batch that produced only
    failures or skips would otherwise lose them.
    """
    on_disk = tiingo.load_manifest(root)
    if (on_disk["failed"], on_disk["skipped"]) != (manifest["failed"], manifest["skipped"]):
        _save(root, manifest)


def download_panel(
    client: tiingo.TiingoClient,
    universe: Mapping,
    root: Path,
    *,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    supported: Mapping[str, Mapping[str, str]] | None = None,
    batch: int = BATCH,
    cooldown: float = COOLDOWN_SECONDS,
    rounds: int = ROUNDS,
    refresh: bool = False,
    retry_skipped: bool = False,
    limit: int | None = None,
    log: Callable[[str], None] = lambda message: None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Download the panel names missing from `root` and return the manifest.

    Every entry in a manifest belongs to the manifest's own window (`start`, `end`). Asking
    for another window on a non-empty manifest raises `ValueError` unless `refresh` is set.
    `refresh` forgets every stored, skipped and failed entry first (the files stay until a new
    download replaces them), so an interrupted or partly failed refresh never leaves an entry of
    the old window that looks complete; a plain rerun then finishes it in the new window.
    `limit` stops after that many requested names (a probe).
    """
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    held = (manifest.get("start"), manifest.get("end"))
    if manifest["symbols"] and not refresh and held != (start, end):
        raise ValueError(
            f"{root} holds {held[0]}..{held[1]}; asked for {start}..{end}; "
            "pass refresh to re-download"
        )
    if refresh:
        manifest.update({"start": start, "end": end, "symbols": {}, "skipped": {}, "failed": {}})
        _save(root, manifest)
    todo = remaining(universe, root, retry_skipped=retry_skipped)
    if limit is not None:
        todo = todo[:limit]
    started = clock()
    log(f"download: {len(todo)} names to request ({start}..{end})")
    for round_number in range(1, rounds + 1):
        transient: list[str] = []
        chunks = list(_chunks(todo, batch))
        for index, chunk in enumerate(chunks, 1):
            manifest = tiingo.download_daily(
                client,
                chunk,
                root,
                start=start,
                end=end,
                supported=supported,
                log=lambda message: None,
            )
            _persist(root, manifest)
            bad = [
                s for s in chunk if manifest["failed"].get(s, {}).get("status") in TRANSIENT_STATUS
            ]
            transient.extend(bad)
            done = sum(1 for s in chunk if s in manifest["symbols"])
            log(
                f"round {round_number} batch {index}: {done} stored, {len(bad)} transient "
                f"failures, {len(manifest['skipped'])} skipped so far, "
                f"{clock() - started:.0f}s elapsed"
            )
            if len(bad) >= max(3, len(chunk) // 10) and index < len(chunks):
                log(f"pausing {cooldown:.0f}s after {len(bad)} transient failures")
                sleep(cooldown)
        if not transient or round_number == rounds:
            break
        log(f"round {round_number}: retrying {len(transient)} names after a pause")
        sleep(cooldown)
        todo = transient
    return manifest


# -- verification ----------------------------------------------------------------------------


def verify_panel(root: Path) -> dict:
    """Check every manifest entry against its file and look for stray files.

    Returns `{"checked": n, "problems": [...], "orphans": [...], "temporary": [...]}`. A problem
    is a missing file, a sha256 or row-count mismatch, a schema other than `tiingo.PRICE_SCHEMA`
    or unsorted/duplicate dates.
    """
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    problems: list[str] = []
    for symbol, entry in sorted(manifest["symbols"].items()):
        path = root / entry["file"]
        if not path.exists():
            problems.append(f"{symbol}: file missing")
            continue
        if tiingo.sha256_file(path) != entry["sha256"]:
            problems.append(f"{symbol}: sha256 differs from the manifest")
            continue
        table = pq.read_table(path)
        if table.num_rows != entry["rows"]:
            problems.append(f"{symbol}: {table.num_rows} rows, manifest says {entry['rows']}")
        if not table.schema.equals(tiingo.PRICE_SCHEMA):
            problems.append(f"{symbol}: schema differs from PRICE_SCHEMA")
        days = table.column("date").to_numpy()
        if len(days) > 1 and not bool(np.all(days[1:] > days[:-1])):
            problems.append(f"{symbol}: dates are not strictly increasing")
    listed = {entry["file"] for entry in manifest["symbols"].values()}
    orphans = sorted(
        p.name
        for p in root.glob("*.parquet")
        if p.name not in listed and p.name != "supported_tickers.parquet"
    )
    temporary = sorted(p.name for p in root.glob(".*.tmp*"))
    return {
        "checked": len(manifest["symbols"]),
        "problems": problems,
        "orphans": orphans,
        "temporary": temporary,
    }


# -- audit -----------------------------------------------------------------------------------


def _count_between(days: np.ndarray, first: str, last: str) -> int:
    """Number of datetime64[D] values in `days` within the inclusive ISO range."""
    low, high = np.datetime64(first, "D"), np.datetime64(last, "D")
    return int(np.count_nonzero((days >= low) & (days <= high)))


def audit_file(path: Path, entry: Mapping | None, window: tuple[str, str]) -> dict:
    """Facts about one price file (see the module docstring); `entry` is its universe entry.

    Reads only the `date`, `close` and `volume` columns. `hidden_history_present` is None when
    the universe entry names no hidden row, else whether the file holds at least
    `SHADOW_HIT_ROWS` bars inside a hidden row's dates and outside the served row's dates.
    """
    table = pq.read_table(path, columns=["date", "close", "volume"])
    days = table.column("date").to_numpy()
    volume = np.nan_to_num(table.column("volume").to_numpy(zero_copy_only=False), nan=0.0)
    close = table.column("close").to_numpy(zero_copy_only=False)
    rows = len(days)
    facts: dict = {"rows": rows}
    if rows == 0:
        return {**facts, "rows_in_window": 0}
    traded = np.flatnonzero(volume > 0)
    last_traded = int(traded[-1]) if len(traded) else -1
    gaps = (
        np.diff(days).astype("timedelta64[D]").astype(int) if rows > 1 else np.array([], dtype=int)
    )
    facts.update(
        {
            "first_date": str(days[0]),
            "last_date": str(days[-1]),
            "rows_in_window": _count_between(days, *window),
            "last_volume_date": str(days[last_traded]) if last_traded >= 0 else None,
            "stopped_before_window_end": (
                bool(
                    days[last_traded]
                    < np.datetime64(window[1], "D") - np.timedelta64(STOPPED_DAYS, "D")
                )
                if last_traded >= 0
                else None
            ),
            "stale_tail_rows": rows - 1 - last_traded,
            "zero_volume_rows": int(np.count_nonzero(volume <= 0)),
            "nonpositive_close_rows": int(np.count_nonzero(~(close > 0))),
            "max_gap_days": int(gaps.max()) if len(gaps) else 0,
            "gaps_over_30_days": int(np.count_nonzero(gaps > GAP_DAYS)),
        }
    )
    delisted_on = (entry or {}).get("delisted_date")
    if delisted_on:
        after = days > np.datetime64(delisted_on, "D") + np.timedelta64(DELIST_SLACK_DAYS, "D")
        facts["traded_after_delisting_rows"] = int(np.count_nonzero(after & (volume > 0)))
    hidden = (entry or {}).get("tiingo_shadowed") or []
    if hidden:
        served = entry["tiingo_served"]
        hits = 0
        for row in hidden:
            first, last = max(row["start"], window[0]), min(row["end"], window[1])
            inside = _count_between(days, first, last)
            on_served = _count_between(days, max(first, served["start"]), min(last, served["end"]))
            hits += max(0, inside - on_served)
        facts["hidden_history_present"] = hits >= SHADOW_HIT_ROWS
    else:
        facts["hidden_history_present"] = None
    return facts


def audit_panel(
    root: Path, universe: Mapping, *, log: Callable[[str], None] = lambda m: None
) -> dict:
    """`audit_file` for every downloaded name: `{"window": [...], "symbols": {ticker: facts}}`."""
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    window = tuple(universe.get("window", WINDOW))
    facts: dict[str, dict] = {}
    for index, symbol in enumerate(sorted(manifest["symbols"]), 1):
        path = root / manifest["symbols"][symbol]["file"]
        if path.exists():
            facts[symbol] = audit_file(path, universe["symbols"].get(symbol), window)
        if index % 1000 == 0:
            log(f"audit: {index} of {len(manifest['symbols'])} files")
    return {"window": list(window), "symbols": facts}


# -- summary ---------------------------------------------------------------------------------


def _no_rows(manifest: Mapping, symbols: Mapping[str, Mapping]) -> dict:
    """Names Tiingo answered with no rows: those whose served row lies outside the window
    (expected) and the rest (listed by Tiingo, no prices behind the listing)."""
    empty = sorted(s for s, v in manifest["skipped"].items() if v["reason"] == "no rows")
    expected = [
        s for s in empty if "tiingo_served_outside_window" in symbols.get(s, {}).get("flags", [])
    ]
    other = [s for s in empty if s not in expected]
    return {
        "total": len(empty),
        "served_row_outside_window": len(expected),
        "no_prices_at_tiingo": len(other),
        "no_prices_delisted": sum(1 for s in other if symbols.get(s, {}).get("delisted")),
        "no_prices_examples": other[:20],
    }


def _share(part: int, whole: int) -> float:
    return round(part / whole, 4) if whole else 0.0


def panel_summary(root: Path, universe: Mapping, audit: Mapping | None = None) -> dict:
    """Counts of the downloaded panel: by exchange, type, listing decade, delisting status,
    failures and skips, and (with `audit`) stale tails, gaps and the hidden-history check."""
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    symbols = universe["symbols"]
    wanted = panel_symbols(universe)
    stored = sorted(manifest["symbols"])
    entries = [symbols[s] for s in stored if s in symbols]
    window_end = tuple(universe["window"])[1]
    delisted = [e for e in entries if e["delisted"]]
    dated = [e["delisted_date"] for e in delisted if e["delisted_date"]]
    size = sum(
        (root / manifest["symbols"][s]["file"]).stat().st_size
        for s in stored
        if (root / manifest["symbols"][s]["file"]).exists()
    )
    summary: dict = {
        "window": universe["window"],
        "requested": {"start": manifest.get("start"), "end": manifest.get("end")},
        "panel_names": len(wanted),
        "stored": len(stored),
        "not_yet_downloaded": len(
            [s for s in wanted if s not in manifest["symbols"] and s not in manifest["skipped"]]
        ),
        "skipped": dict(Counter(v["reason"] for v in manifest["skipped"].values()).most_common()),
        "failed": {
            "count": len(manifest["failed"]),
            "by_status": dict(Counter(str(v.get("status")) for v in manifest["failed"].values())),
            "symbols": sorted(manifest["failed"])[:50],
        },
        "stored_by_exchange": dict(
            Counter(e["exchange"] or "blank" for e in entries).most_common()
        ),
        "stored_by_type": dict(Counter(e["type"] for e in entries).most_common()),
        "stored_by_decade": dict(sorted(Counter(decade(e["ipo_date"]) for e in entries).items())),
        "stored_delisted": {
            "delisted": len(delisted),
            "share": _share(len(delisted), len(entries)),
            "by_window_end": sum(1 for d in dated if d <= window_end),
            "after_window": sum(1 for d in dated if d > window_end),
        },
        "no_rows": _no_rows(manifest, symbols),
        "suspect_short_history": sorted(s for s, e in manifest["symbols"].items() if e["suspect"]),
        "rows": sum(e["rows"] for e in manifest["symbols"].values()),
        "gigabytes": round(size / 1e9, 3),
    }
    if audit:
        facts = audit["symbols"]
        summary["audit"] = {
            "files": len(facts),
            "no_rows_in_window": sum(1 for f in facts.values() if f["rows_in_window"] == 0),
            "stale_tail_names": sum(
                1 for f in facts.values() if f.get("stale_tail_rows", 0) >= STALE_MIN_ROWS
            ),
            "stale_tail_rows": sum(f.get("stale_tail_rows", 0) for f in facts.values()),
            "names_with_gap_over_30_days": sum(
                1 for f in facts.values() if f.get("gaps_over_30_days", 0)
            ),
            "stopped_trading_before_window_end": sum(
                1 for f in facts.values() if f.get("stopped_before_window_end") is True
            ),
            "names_traded_after_delisting": sum(
                1 for f in facts.values() if f.get("traded_after_delisting_rows", 0) > 0
            ),
            "names_with_nonpositive_close": sum(
                1 for f in facts.values() if f.get("nonpositive_close_rows", 0)
            ),
            "hidden_history": {
                "names_expected": sum(
                    1 for f in facts.values() if f.get("hidden_history_present") is not None
                ),
                "present": sum(
                    1 for f in facts.values() if f.get("hidden_history_present") is True
                ),
            },
        }
    return summary


def snapshot_bar_coverage(root: Path, universe: Mapping, tolerance_days: int = 10) -> dict:
    """For each Alpha Vantage snapshot date: the panel names it lists and how many of them
    have a stored bar within `tolerance_days` of that date.

    This is the practical survivorship check. A name listed on the date but without bars
    around it is missing from the panel for a stated reason (no prices at Tiingo, or the
    ticker's earlier holder is hidden behind a later one); `share` is the fraction retrievable.
    """
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    listed: dict[str, list[str]] = {}
    for ticker, entry in universe["symbols"].items():
        if entry["in_panel"]:
            for stamp in entry["av_snapshots"]:
                listed.setdefault(stamp, []).append(ticker)
    slack = np.timedelta64(tolerance_days, "D")
    with_bars: Counter[str] = Counter()
    for ticker in sorted({t for names in listed.values() for t in names}):
        path = root / f"{ticker}.parquet"
        if ticker not in manifest["symbols"] or not path.exists():
            continue
        days = pq.read_table(path, columns=["date"]).column("date").to_numpy()
        for stamp, names in listed.items():
            if ticker not in names:
                continue
            day = np.datetime64(stamp, "D")
            first = int(np.searchsorted(days, day - slack))
            if first < len(days) and days[first] <= day + slack:
                with_bars[stamp] += 1
    return {
        stamp: {
            "listed": len(names),
            "with_bars": with_bars[stamp],
            "share": _share(with_bars[stamp], len(names)),
        }
        for stamp, names in sorted(listed.items())
    }


def write_reports(
    root: Path, *, audit: Mapping | None = None, summary: Mapping | None = None
) -> None:
    """Write `audit.json` and `summary.json` under `root` (atomically)."""
    root = Path(root)
    if audit is not None:
        write_json_atomic(root / "audit.json", audit, sort_keys=True)
    if summary is not None:
        write_json_atomic(root / "summary.json", summary, indent=1, sort_keys=True)

"""All-US daily panel: resumable Tiingo download, file verification, audit and summary.

Data acquisition only. Given the universe from `hft.ml.us_universe` (which names belong in the
panel), this module downloads each name's daily bars with the same client, schema, parquet
writer and manifest as `hft.ml.tiingo` (`root/<TICKER>.parquet`, `root/manifest.json`), then
checks the files and records facts about them. It computes no returns and makes no research
claim. Raw files are stored exactly as Tiingo returned them.

* `download_panel`: requests the panel names in batches and is resumable: a name with a
  manifest entry and a file is never requested again, and a rerun retries failures. When a
  batch shows rate-limit or server errors the run pauses (`cooldown`) instead of recording a
  burst of failures, and transient failures get further rounds. The requested window is
  recorded; rerunning with a different window needs `refresh`.
* `verify_panel`: every manifest entry against its file (size, sha256, row count, schema) and
  stray or temporary files.
* `audit_panel`: per-file facts that matter before any use: first and last date, rows inside
  the universe window, the last date with traded volume and the run of zero-volume rows after
  it (Tiingo keeps writing the last close after a delisting), the longest gap, and whether the
  history of a ticker's earlier holder (`tiingo_shadowed` rows) is present in the file.
* `panel_summary`: counts by exchange, type, listing decade, delisting status and failures.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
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
SHADOW_HIT_ROWS = 20  # bars inside a hidden row's own dates that show the history is present


def _chunks(items: Sequence[str], size: int) -> Iterator[list[str]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def is_done(manifest: Mapping, root: Path, symbol: str) -> bool:
    """A symbol is complete when the manifest lists it and its file exists."""
    return symbol in manifest["symbols"] and (Path(root) / f"{symbol}.parquet").exists()


def remaining(universe: Mapping, root: Path) -> list[str]:
    """Panel names without a completed download, in ticker order."""
    manifest = tiingo.load_manifest(root)
    return [s for s in panel_symbols(universe) if not is_done(manifest, root, s)]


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
    limit: int | None = None,
    log: Callable[[str], None] = lambda message: None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Download the panel names missing from `root` and return the manifest.

    Raises `ValueError` when `root` already holds a download of another window and `refresh`
    is not set (mixed windows would silently break the panel). `limit` stops after that many
    requested names (a probe). Returns the final manifest.
    """
    root = Path(root)
    manifest = tiingo.load_manifest(root)
    held = (manifest.get("start"), manifest.get("end"))
    if manifest["symbols"] and not refresh and held != (start, end):
        raise ValueError(
            f"{root} holds {held[0]}..{held[1]}; asked for {start}..{end}; "
            "pass refresh to re-download"
        )
    todo = panel_symbols(universe) if refresh else remaining(universe, root)
    if limit is not None:
        todo = todo[:limit]
    started, total = clock(), len(todo)
    log(f"download: {total} names to request ({start}..{end})")
    for round_number in range(1, rounds + 1):
        transient: list[str] = []
        for index, chunk in enumerate(_chunks(todo, batch), 1):
            manifest = tiingo.download_daily(
                client,
                chunk,
                root,
                start=start,
                end=end,
                supported=supported,
                refresh=refresh and round_number == 1,
                log=lambda message: None,
            )
            bad = [
                s for s in chunk if manifest["failed"].get(s, {}).get("status") in TRANSIENT_STATUS
            ]
            transient.extend(bad)
            done = sum(1 for s in chunk if s in manifest["symbols"])
            elapsed = clock() - started
            log(
                f"round {round_number} batch {index}: {done} stored, {len(bad)} transient "
                f"failures, {len(manifest['skipped'])} skipped so far, {elapsed:.0f}s elapsed"
            )
            if len(bad) >= max(3, len(chunk) // 10):
                log(f"pausing {cooldown:.0f}s after {len(bad)} transient failures")
                sleep(cooldown)
        if not transient or refresh:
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
            "stale_tail_rows": rows - 1 - last_traded,
            "zero_volume_rows": int(np.count_nonzero(volume <= 0)),
            "nonpositive_close_rows": int(np.count_nonzero(~(close > 0))),
            "max_gap_days": int(gaps.max()) if len(gaps) else 0,
            "gaps_over_30_days": int(np.count_nonzero(gaps > GAP_DAYS)),
        }
    )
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
        "not_yet_downloaded": len([s for s in wanted if s not in manifest["symbols"]]),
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


def write_reports(
    root: Path, *, audit: Mapping | None = None, summary: Mapping | None = None
) -> None:
    """Write `audit.json` and `summary.json` under `root` (atomically)."""
    root = Path(root)
    if audit is not None:
        write_json_atomic(root / "audit.json", audit, sort_keys=True)
    if summary is not None:
        write_json_atomic(root / "summary.json", summary, indent=1, sort_keys=True)

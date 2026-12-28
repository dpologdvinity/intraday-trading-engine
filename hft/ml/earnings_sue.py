"""XBRL diluted-EPS facts and standardized unexpected earnings (SUE) for rule B.

Source: SEC companyfacts, `us-gaap:EarningsPerShareDiluted` in `USD/shares`. Only quarter
facts (`end - start` of 80-100 days) are used, so year-to-date and annual figures never
enter, and the fourth fiscal quarter (annual only) produces no difference.

Conventions fixed by the pre-registration:

* Single-filing basis. A quarter q is represented by the first filing (smallest
  `(filed_ns, accession)`) in which q is the latest quarter end present. The year-ago value
  comes from that same filing (the fact ending within 10 days of q minus 365 days), so both
  numbers sit on one share basis. Restated values of q in later filings are never used.
* `pct = (current - prior) / max(abs(prior), 0.05)`, a percentage of year-ago |EPS| with a
  $0.05 floor.
* `filed` is a date only, so `filed_ns` is midnight UTC of that date. Companyfacts carries no
  acceptance time; the 10-Q-entry control looks it up by accession in the Task 2 filings table.
* `sue_events`: z is pct over the sample standard deviation (ddof=1) of the previous
  `window` valid differences, with at least `minimum` of them. Fourth-quarter gaps are simply
  absent from the list, so they are not counted. A zero or NaN deviation yields no event.

Edge cases worth knowing when reading results:

* `since` (2012-01-01) also drops the pre-2012 year-ago facts, so 2012 quarters have no
  difference and the first z (six differences needed) lands before the 2016 evaluation start.
* An amendment (10-Q/A, 10-K/A) can represent a quarter only when no earlier filing
  carries that fact, because the first filing by `(filed_ns, accession)` always wins.
* Filers that tag quarterly tables inside a 10-K supply quarter-length Q4 facts; those do
  produce Q4 differences, unlike annual-only filers.
* Cached files are checksummed: `read_companyfacts` verifies the sha256 recorded in
  `companyfacts.manifest.json` and refuses a mismatch or an unlisted file.
"""

import gzip
import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from hft.ml.earnings import TICKERS_URL, EdgarClient, EdgarError, cik_map, lookup_cik

COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FOLDER = "companyfacts"
MANIFEST = "companyfacts.manifest.json"
SINCE = date(2012, 1, 1)
QUARTER_DAYS = (80, 100)
EPS_FLOOR = 0.05
YEAR_AGO_TOLERANCE_DAYS = 10


class EpsFact(NamedTuple):
    """One quarterly diluted-EPS fact as reported in one filing."""

    end: str
    start: str
    val: float
    filed_ns: int
    accession: str
    form: str


class SeasonalDiff(NamedTuple):
    """Year-over-year EPS change for a quarter, in units of year-ago |EPS|."""

    end: str
    filed_ns: int
    accession: str
    pct: float


class SueEvent(NamedTuple):
    """A seasonal difference standardized by its own history."""

    end: str
    filed_ns: int
    accession: str
    pct: float
    z: float


def _midnight_ns(day: str) -> int:
    moment = datetime.fromisoformat(day).replace(tzinfo=UTC)
    return int(moment.timestamp()) * 10**9


def quarter_facts(payload: dict, since: date = SINCE) -> list[EpsFact]:
    """Quarter-length diluted EPS facts ending on or after `since`."""
    concept = payload.get("facts", {}).get("us-gaap", {}).get("EarningsPerShareDiluted", {})
    out = []
    for raw in concept.get("units", {}).get("USD/shares", []):
        try:
            end, start = date.fromisoformat(raw["end"]), date.fromisoformat(raw["start"])
            filed, accession, value = raw["filed"], raw["accn"], float(raw["val"])
        except (KeyError, ValueError, TypeError):
            continue  # instant facts have no start; malformed rows are not quarters
        if end < since or not QUARTER_DAYS[0] <= (end - start).days <= QUARTER_DAYS[1]:
            continue
        out.append(
            EpsFact(
                raw["end"], raw["start"], value, _midnight_ns(filed), accession, raw.get("form", "")
            )
        )
    return out


def seasonal_differences(facts: Sequence[EpsFact]) -> list[SeasonalDiff]:
    """One difference per quarter, from the first filing that reports it as the latest."""
    by_filing: dict[str, list[EpsFact]] = {}
    for fact in facts:
        by_filing.setdefault(fact.accession, []).append(fact)
    chosen: dict[str, tuple[int, str]] = {}  # quarter end -> smallest (filed_ns, accession)
    for accession, group in by_filing.items():
        latest = max(group, key=lambda f: f.end)
        key = (min(f.filed_ns for f in group if f.end == latest.end), accession)
        if latest.end not in chosen or key < chosen[latest.end]:
            chosen[latest.end] = key
    out = []
    for end in sorted(chosen):
        filed_ns, accession = chosen[end]
        group = by_filing[accession]
        current = next(f for f in group if f.end == end and f.filed_ns == filed_ns)
        target = date.fromisoformat(end) - timedelta(days=365)
        near = [
            f
            for f in group
            if abs((date.fromisoformat(f.end) - target).days) <= YEAR_AGO_TOLERANCE_DAYS
        ]
        if not near:
            continue
        prior = min(near, key=lambda f: abs((date.fromisoformat(f.end) - target).days))
        pct = (current.val - prior.val) / max(abs(prior.val), EPS_FLOOR)
        out.append(SeasonalDiff(end, filed_ns, accession, pct))
    return out


def sue_events(
    diffs: Sequence[SeasonalDiff], *, window: int = 8, minimum: int = 6
) -> list[SueEvent]:
    """Standardize each difference by the std of up to `window` earlier valid ones."""
    ordered = sorted(diffs, key=lambda d: d.end)
    out = []
    for index, diff in enumerate(ordered):
        previous = [d.pct for d in ordered[max(0, index - window) : index]]
        if len(previous) < minimum:
            continue
        spread = statistics.stdev(previous)
        if not math.isfinite(spread) or spread == 0:
            continue
        out.append(SueEvent(diff.end, diff.filed_ns, diff.accession, diff.pct, diff.pct / spread))
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_companyfacts(
    symbols: Sequence[str],
    root,
    client: EdgarClient,
    *,
    since: date = SINCE,
    refetch: Sequence[str] = (),
    locked: bool = False,
    failed: list[str] | None = None,
    lock_timeout: float = 600.0,
) -> Path:
    """Cache each symbol's companyfacts as `root/companyfacts/CIK##########.json.gz`.

    Existing files are kept. Tickers without a CIK, or whose document EDGAR refuses, are
    listed under `skipped` in `companyfacts.manifest.json` beside the folder. The manifest
    is MERGED with an existing one (earlier checksums and unknown keys such as the weekly
    `refresh_cursor` are kept, a symbol fetched now leaves `skipped`), so a partial call
    never drops entries. Symbols in `refetch` are downloaded again even when cached (a new
    10-K was filed); a failed refetch keeps the old file, and a refetch name that fails or
    has no CIK is appended to `failed` when a list is given (cached or not). The sha256 is verified on read.

    Writers are serialised by `root/.refresh.lock` (`hft.ml.download.refresh_lock`); a
    caller already holding it (the runner's weekly refresh) passes `locked=True`, since a
    second `flock` from the same process on a new descriptor would deadlock. Raises
    `TimeoutError` when the lock is not free within `lock_timeout` seconds.
    """
    if not locked:
        from hft.ml.download import refresh_lock

        with refresh_lock(Path(root), lock_timeout) as acquired:
            if not acquired:
                raise TimeoutError(f"{root}/.refresh.lock is held by another writer")
            return download_companyfacts(
                symbols, root, client, since=since, refetch=refetch, locked=True, failed=failed
            )
    base = Path(root)
    folder = base / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    ciks = cik_map(client.get(TICKERS_URL))
    skipped, files, fetched = [], {}, set()
    manifest_path = base / MANIFEST
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for symbol in symbols:
        cik = lookup_cik(ciks, symbol)
        if cik is None:
            skipped.append(symbol)
            if symbol in refetch and failed is not None:
                failed.append(symbol)  # a due name left without a document
            continue
        path = folder / f"CIK{cik:010d}.json.gz"
        if not path.exists() or symbol in refetch:
            try:
                payload = client.get(COMPANYFACTS_URL.format(cik=cik))
            except EdgarError:
                if failed is not None and symbol in refetch:
                    failed.append(symbol)  # retried later: the caller keeps its cursor
                if not path.exists():
                    skipped.append(symbol)
                    continue
                payload = None  # a failed refetch keeps the cached document
            if payload is not None:
                temporary = path.with_suffix(".gz.tmp")
                temporary.write_bytes(gzip.compress(json.dumps(payload).encode()))
                temporary.replace(path)
        files[path.name] = _sha256(path)
        fetched.add(symbol)
    merged_skipped = sorted((set(previous.get("skipped", ())) - fetched) | set(skipped))
    manifest = {
        **previous,
        "downloaded_at": datetime.now(UTC).isoformat(),
        "source": "https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json",
        "since": since.isoformat(),
        "skipped": merged_skipped,
        "symbols": max(len(symbols), previous.get("symbols", 0)),
        "sha256": {**previous.get("sha256", {}), **files},
    }
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return folder


def read_companyfacts(root, cik: int) -> dict:
    """The cached companyfacts document for a CIK, sha256-verified against the manifest.

    Raises FileNotFoundError when the file is not cached, and ValueError when the manifest
    is missing, does not list the file, or records a different checksum.
    """
    base = Path(root)
    path = base / FOLDER / f"CIK{cik:010d}.json.gz"
    data = path.read_bytes()
    manifest_path = base / MANIFEST
    if not manifest_path.exists():
        raise ValueError(f"no {MANIFEST} beside {FOLDER}/; cannot verify {path.name}")
    expected = json.loads(manifest_path.read_text()).get("sha256", {}).get(path.name)
    if expected is None:
        raise ValueError(f"{path.name} is not listed in {MANIFEST}")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{path.name} does not match its manifest checksum")
    return json.loads(gzip.decompress(data))

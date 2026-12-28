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
    symbols: Sequence[str], root, client: EdgarClient, *, since: date = SINCE
) -> Path:
    """Cache each symbol's companyfacts as `root/companyfacts/CIK##########.json.gz`.

    Existing files are kept. Tickers without a CIK, or whose document EDGAR refuses, are
    listed under `skipped` in `companyfacts.manifest.json` beside the folder.
    """
    base = Path(root)
    folder = base / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    ciks = cik_map(client.get(TICKERS_URL))
    skipped, files = [], {}
    for symbol in symbols:
        cik = lookup_cik(ciks, symbol)
        if cik is None:
            skipped.append(symbol)
            continue
        path = folder / f"CIK{cik:010d}.json.gz"
        if not path.exists():
            try:
                payload = client.get(COMPANYFACTS_URL.format(cik=cik))
            except EdgarError:
                skipped.append(symbol)
                continue
            temporary = path.with_suffix(".gz.tmp")
            temporary.write_bytes(gzip.compress(json.dumps(payload).encode()))
            temporary.replace(path)
        files[path.name] = _sha256(path)
    manifest = {
        "downloaded_at": datetime.now(UTC).isoformat(),
        "source": "https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json",
        "since": since.isoformat(),
        "skipped": skipped,
        "symbols": len(symbols),
        "sha256": files,
    }
    (base / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return folder


def read_companyfacts(root, cik: int) -> dict:
    """The cached companyfacts document for a CIK."""
    path = Path(root) / FOLDER / f"CIK{cik:010d}.json.gz"
    return json.loads(gzip.decompress(path.read_bytes()))

"""Filing-event rules of idea-sprint family B: pick matrices from cached EDGAR filings.

Pre-registration: docs/specs/2026-12-31-idea-sprint-preregistration.md, "Family B". Every
rule yields a boolean (D, S) matrix on `bars` whose True cells are entry rows (the open of
that row is the entry price); `hft.ml.earnings_broad.evaluate_variant` scores it.

* `eap`: for each Item 2.02 event accepted at t, the predicted next-year announcement session
  is the session whose New York date is nearest to the date of t + 364 days (ties go to the
  earlier session); entry at the open `window` sessions before it.
* `filing_lag`: 10-Q filings accepted within 30 days after the fiscal quarter end (the
  period of report when stored, else the calendar quarter end before the acceptance date);
  entry at day 1 as in the earnings test (first session whose close is strictly after the
  acceptance is day 0, the next open the entry).
* `item_8_01`: 8-K filings listing Item 8.01 or 7.01.
* `repurchase`: the `item_8_01` filings whose primary document mentions "repurchase" or
  "buyback".
* controls: every 8-K regardless of item (`all_8k`).

Picks whose entry falls outside the data are dropped and counted; filings of names not in
`bars.symbols` are skipped and counted. Only filing metadata is read, never prices.
"""

import bisect
import gzip
import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa

from .earnings_broad import DAY_NS, Sessions, _count, _mark, day0_index

NEW_YORK = ZoneInfo("America/New_York")
EAP_OFFSET_DAYS = 364
EAP_VARIANTS = ((5, 10), (2, 5))  # (sessions before the predicted announcement, hold)
LAG_DAYS = 30
ITEM_CODES = ("8.01", "7.01")
KEYWORDS = ("repurchase", "buyback")
DOC_CAP = 3000
DOC_SUFFIX = ".txt.gz"
_TAG = re.compile(r"<[^>]*>")


@dataclass(frozen=True)
class Filing:
    """One cached filing row (the fields these rules read)."""

    symbol: str
    accession: str
    form: str
    items: str
    acceptance_ns: int
    filing_date: str
    report_date: str = ""
    primary_document: str = ""
    cik: int = 0


def filings_from_table(table: pa.Table) -> list[Filing]:
    """`Filing` rows of a cache table (the detail columns default to empty when absent)."""
    data = table.to_pydict()
    n = table.num_rows
    blank = [""] * n
    return [
        Filing(
            symbol=data["symbol"][i],
            accession=data["accession"][i],
            form=data["form"][i],
            items=data["items"][i] or "",
            acceptance_ns=int(data["acceptance_ns"][i]),
            filing_date=data["filing_date"][i],
            report_date=(data.get("report_date") or blank)[i] or "",
            primary_document=(data.get("primary_document") or blank)[i] or "",
            cik=int(data["cik"][i]),
        )
        for i in range(n)
    ]


def parse_items(text: str) -> frozenset[str]:
    """Item codes of an EDGAR `items` string ("2.02, 9.01") as a set."""
    return frozenset(part.strip() for part in (text or "").split(",") if part.strip())


def has_item(filing: Filing, codes: Iterable[str] = ITEM_CODES) -> bool:
    """True when the 8-K lists any of `codes`."""
    return bool(parse_items(filing.items) & set(codes))


def eight_ks(filings: Iterable[Filing]) -> list[Filing]:
    """The 8-K rows only."""
    return [f for f in filings if f.form == "8-K"]


def strip_markup(raw: str) -> str:
    """Document text without HTML/XML tags (keyword search never sees tag names)."""
    return _TAG.sub(" ", raw)


def mentions_repurchase(text: str) -> bool:
    """True when `text` contains "repurchase" or "buyback" in any case."""
    lowered = text.lower()
    return any(word in lowered for word in KEYWORDS)


def doc_path(docs_dir: Path, accession: str) -> Path:
    """Cache file of one document; an accession number is digits and dashes only."""
    if not re.fullmatch(r"[0-9-]+", accession):
        raise ValueError(f"unexpected accession number {accession!r}")
    return Path(docs_dir) / f"{accession}{DOC_SUFFIX}"


def read_doc(docs_dir: Path, accession: str) -> str | None:
    """Cached document text, or None when it was never fetched."""
    path = doc_path(docs_dir, accession)
    if not path.exists():
        return None
    return gzip.decompress(path.read_bytes()).decode("utf-8", errors="replace")


def doc_url(filing: Filing) -> str:
    """EDGAR archive URL of the filing's primary document."""
    folder = filing.accession.replace("-", "")
    return (
        f"https://www.sec.gov/Archives/edgar/data/{filing.cik}/{folder}/{filing.primary_document}"
    )


def repurchase_candidates(
    filings: Iterable[Filing], *, until_ns: int, cap: int = DOC_CAP
) -> tuple[list[Filing], int]:
    """First `cap` unique-accession 8-Ks with Item 8.01/7.01 accepted up to `until_ns`
    (acceptance order) that name a primary document, and how many qualified in all."""
    seen: set[str] = set()
    rows = []
    for f in sorted(eight_ks(filings), key=lambda r: (r.acceptance_ns, r.accession)):
        if f.acceptance_ns > until_ns or not has_item(f) or not f.primary_document:
            continue
        if f.accession in seen:
            continue
        seen.add(f.accession)
        rows.append(f)
    return rows[:cap], len(rows)


def quarter_end_before(day: date) -> date:
    """Latest calendar quarter end (Mar 31, Jun 30, Sep 30, Dec 31) strictly before `day`."""
    for month, last in ((12, 31), (9, 30), (6, 30), (3, 31)):
        candidate = date(day.year, month, last)
        if candidate < day:
            return candidate
    return date(day.year - 1, 12, 31)


def filing_lag_days(filing: Filing) -> int:
    """Days from the quarter end to the acceptance date (New York): the period of report
    when stored, else the calendar quarter end before the acceptance date."""
    accepted = datetime.fromtimestamp(filing.acceptance_ns / 1e9, NEW_YORK).date()
    end = date.fromisoformat(filing.report_date) if filing.report_date else None
    if end is None:
        end = quarter_end_before(accepted)
    return (accepted - end).days


def is_early_filer(filing: Filing) -> bool:
    """10-Q accepted 0..30 days after its quarter end."""
    return filing.form == "10-Q" and 0 <= filing_lag_days(filing) <= LAG_DAYS


def predicted_session(acceptance_ns: int, sessions: Sessions) -> int | None:
    """Row of the session nearest (New York date, earlier on a tie) to acceptance + 364 days.

    None when that date is after the last session (nothing to enter) or before the first.
    """
    target = datetime.fromtimestamp(
        (acceptance_ns + EAP_OFFSET_DAYS * DAY_NS) / 1e9, NEW_YORK
    ).date()
    dates = [date.fromisoformat(str(d)) for d in sessions.dates]
    if not dates or target > dates[-1] or target < dates[0]:
        return None
    i = bisect.bisect_left(dates, target)
    if i == 0:
        return 0
    before, after = dates[i - 1], dates[i]
    return i - 1 if (target - before) <= (after - target) else i


def _empty(bars) -> np.ndarray:
    return np.zeros((len(bars.dates), len(bars.symbols)), bool)


def _column(bars) -> dict[str, int]:
    return {s: i for i, s in enumerate(bars.symbols)}


def eap_picks(
    filings: Iterable[Filing],
    bars,
    sessions: Sessions,
    *,
    window: int,
    counters: dict | None = None,
) -> np.ndarray:
    """(D, S) bool: entry `window` sessions before each event's predicted next-year
    announcement session; same-name same-row duplicates collapse."""
    col = _column(bars)
    picks = _empty(bars)
    for f in eight_ks(filings):
        if f.symbol not in col:
            _count(counters, "skipped_symbols")
            continue
        row = predicted_session(f.acceptance_ns, sessions)
        if row is None:
            _count(counters, "no_predicted_session")
            continue
        if row - window < 0:
            _count(counters, "entry_before_data")
            continue
        picks[row - window, col[f.symbol]] = True
    return picks


def day1_picks(
    selected: Iterable[Filing], bars, sessions: Sessions, counters: dict | None = None
) -> np.ndarray:
    """(D, S) bool at day 0 + 1 of each filing (the earnings-test timing)."""
    col = _column(bars)
    picks = _empty(bars)
    for f in selected:
        if f.symbol not in col:
            _count(counters, "skipped_symbols")
            continue
        d0 = day0_index(f.acceptance_ns, sessions)
        if d0 is None:
            _count(counters, "no_day0")
            continue
        _mark(picks, d0, col[f.symbol])
    return picks


def lag_events(filings: Iterable[Filing]) -> list[Filing]:
    """10-Q filings accepted within 30 days of their quarter end."""
    return [f for f in filings if is_early_filer(f)]


def item_events(filings: Iterable[Filing]) -> list[Filing]:
    """8-Ks listing Item 8.01 or 7.01."""
    return [f for f in eight_ks(filings) if has_item(f)]


def repurchase_events(filings: Iterable[Filing], docs_dir: Path, *, until_ns: int) -> list[Filing]:
    """`item_8_01` filings among the capped candidates whose cached document mentions a
    repurchase or buyback (a document that was never fetched does not match)."""
    candidates, _ = repurchase_candidates(filings, until_ns=until_ns)
    out = []
    for f in candidates:
        text = read_doc(docs_dir, f.accession)
        if text is not None and mentions_repurchase(strip_markup(text)):
            out.append(f)
    return out


def calendar_sessions(calendar_root: Path, end: str) -> Sessions:
    """Sessions of `calendar_root`'s calendar up to and including `end` (a date string).

    Reads only the exchange calendar, never prices, so event counts can be made before any
    return is loaded.
    """
    from .download import load_calendar

    windows = [w for w in load_calendar(calendar_root) if w.session_id <= end]
    return Sessions(
        np.array([w.session_id for w in windows]),
        np.array([w.open_ns for w in windows], np.int64),
        np.array([w.close_ns for w in windows], np.int64),
    )

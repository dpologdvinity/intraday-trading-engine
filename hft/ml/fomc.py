"""Scheduled FOMC announcement dates from the Federal Reserve's public meeting calendars.

Data acquisition and parsing only: nothing here reads prices or computes returns.

Sources (fetched once, cached with their sha256 and fetch time):

* the per-year historical pages `/monetarypolicy/fomchistorical<year>.htm`, as linked from
  `/monetarypolicy/fomc_historical_year.htm` (the Fed moves a year there about five years
  after it ends; 1936-2020 on 2026-12-31);
* `/monetarypolicy/fomccalendars.htm` for the recent years that have no historical page yet.

Parsing rules:

* Historical pages list one `<h5>` heading per event, e.g. `January 28-29 Meeting - 2020`,
  `January 31-February 1 Meeting - 1995`, `Jan/Feb 31-1 Meeting - 2017`,
  `March 17-18 (cancelled) Meeting - 2020`, `October 16 (unscheduled) - 2013`,
  `March 19 (notation vote) - 2020`, `February 28 Conference Call - 1994`. The panel under
  a heading (up to the next heading) lists the meeting's documents.
* The recent-years page has one section per year (`<year> FOMC Meetings`) with a month
  cell (`January`, `Apr/May`) and a date cell (`26-27`, `16-17*` where `*` marks a
  Summary of Economic Projections, `30-1`, `22 (notation vote)`) per event.
* An event is a SCHEDULED meeting when its kind is a meeting, it carries no qualifier
  (`unscheduled`, `cancelled`, `notation vote`) and, on a historical page, its panel links
  the staff forecast prepared for every regularly scheduled meeting (Greenbook, Bluebook or
  Tealbook). The last rule drops one special meeting in the window (2003-09-15: agenda and
  transcript only, held the day before the regular 2003-09-16 meeting). The recent-years
  page lists only scheduled meetings plus qualified events, and its staff documents are not
  released yet, so it has no staff-forecast check.
* The announcement day of a scheduled meeting is its last day (the second day of a two-day
  meeting). Every other event is excluded and counted per year under its reason.

An unknown heading shape or qualifier raises `FomcError`: a new page format needs a person
to look, never a silent guess. Fetching stops at the first refused request (403, 429 or
another 4xx): blocked pages are reported, never bypassed.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from hft.ml.wave2 import write_json_atomic

HOST = "www.federalreserve.gov"
BASE = f"https://{HOST}"
INDEX_PATH = "/monetarypolicy/fomc_historical_year.htm"
CALENDAR_PATH = "/monetarypolicy/fomccalendars.htm"
HISTORICAL_PATH = "/monetarypolicy/fomchistorical{year}.htm"
USER_AGENT = "hft-research"
ATTEMPTS = 3  # per request, including the first; only 5xx and connection errors retry
BACKOFF = 5.0  # seconds before a retry, doubled each time
RATE_SECONDS = 1.0  # spacing between requests
QUALIFIERS = frozenset({"unscheduled", "cancelled", "notation vote"})
STAFF_FORECAST = re.compile(r"greenbook|bluebook|tealbook", re.IGNORECASE)
MONTHS = {
    name: number
    for number, names in enumerate(
        [
            ("january", "jan"),
            ("february", "feb"),
            ("march", "mar"),
            ("april", "apr"),
            ("may",),
            ("june", "jun"),
            ("july", "jul"),
            ("august", "aug"),
            ("september", "sep", "sept"),
            ("october", "oct"),
            ("november", "nov"),
            ("december", "dec"),
        ],
        start=1,
    )
    for name in names
}

_HEADING = re.compile(r"<h5\b[^>]*>(.*?)</h5>", re.IGNORECASE | re.DOTALL)
_HISTORICAL = re.compile(
    r"^(?P<months>[A-Za-z]+(?:/[A-Za-z]+)?)\s+(?P<d1>\d{1,2})"
    r"(?:\s*-\s*(?:(?P<month2>[A-Za-z]+)\s+)?(?P<d2>\d{1,2}))?"
    r"\s*(?:\((?P<qualifier>[^)]*)\))?"
    r"\s*(?P<kind>Meeting|Conference Call)?"
    r"\s*-\s*(?P<year>\d{4})$",
    re.IGNORECASE,
)
_YEAR_SECTION = re.compile(r"<h4[^>]*>\s*<a[^>]*>\s*(\d{4}) FOMC Meetings\s*</a>\s*</h4>")
_MONTH_CELL = re.compile(r'fomc-meeting__month[^"]*"[^>]*>\s*<strong>\s*([^<]+?)\s*</strong>')
_DATE_CELL = re.compile(r'fomc-meeting__date[^"]*"[^>]*>\s*([^<]+?)\s*<')
_CALENDAR_DATE = re.compile(
    r"^(?P<d1>\d{1,2})(?:\s*-\s*(?P<d2>\d{1,2}))?\s*(?P<sep>\*)?\s*(?:\((?P<qualifier>[^)]*)\))?$"
)
_LINKED_YEAR = re.compile(r"fomchistorical(\d{4})\.htm")

Transport = Callable[[str, dict[str, str]], bytes]


class FomcError(RuntimeError):
    """A refused or failed request (`status`, 0 for connection errors) or an unknown format."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Meeting:
    """One calendar event: its days, kind, qualifier and where it was read.

    `staff_forecast` is whether the historical panel links a Greenbook, Bluebook or
    Tealbook; None on the recent-years page, where those documents are not released yet.
    """

    year: int
    first: date
    last: date
    kind: str  # "meeting", "conference call" or "notation vote"
    qualifier: str | None
    staff_forecast: bool | None
    label: str
    source: str


def _month(name: str) -> int:
    number = MONTHS.get(name.strip().lower())
    if number is None:
        raise FomcError(f"unknown month name {name!r}")
    return number


def _clean(text: str) -> str:
    """Tag-free text with whitespace runs collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text)).strip()


def _qualifier(raw: str | None) -> str | None:
    if raw is None:
        return None
    value = raw.strip().lower()
    if value not in QUALIFIERS:
        raise FomcError(f"unknown qualifier {raw!r}")
    return value


def _days(year: int, months: str, d1: str, month2: str | None, d2: str | None):
    """(first, last) dates of an event from its month text and day numbers.

    `Jan/Feb 31-1` and `January 31-February 1` cross a month; `28-29` stays in one month.
    """
    names = months.split("/")
    first_month = _month(names[0])
    if month2:
        last_month = _month(month2)
    elif len(names) == 2:
        last_month = _month(names[1])
    else:
        last_month = first_month
    first = date(year, first_month, int(d1))
    last = date(year, last_month, int(d2)) if d2 else first
    if last < first:
        raise FomcError(f"event ends before it starts: {months} {d1}-{d2} {year}")
    return first, last


def parse_heading(text: str, source: str = "", panel: str | None = None) -> Meeting:
    """One historical-page heading (and optionally its panel HTML) as a `Meeting`."""
    label = _clean(text)
    match = _HISTORICAL.match(label)
    if not match:
        raise FomcError(f"unknown heading format {label!r}")
    year = int(match["year"])
    qualifier = _qualifier(match["qualifier"])
    kind_text = (match["kind"] or "").lower()
    if kind_text:
        kind = kind_text
    elif qualifier == "notation vote":
        kind = "notation vote"
    elif qualifier in ("unscheduled", "cancelled"):
        kind = "meeting"
    else:
        raise FomcError(f"heading names no event kind: {label!r}")
    first, last = _days(year, match["months"], match["d1"], match["month2"], match["d2"])
    staff = None if panel is None else bool(STAFF_FORECAST.search(panel))
    return Meeting(year, first, last, kind, qualifier, staff, label, source)


def parse_historical(html: str, year: int, source: str = "") -> list[Meeting]:
    """Every event heading of one historical year page, in page order.

    Each heading's panel runs to the next heading (or the end of the page). A heading of
    another year than `year` raises: the page is not the one requested.
    """
    heads = list(_HEADING.finditer(html))
    meetings = []
    for i, head in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(html)
        meeting = parse_heading(head.group(1), source, html[head.end() : end])
        if meeting.year != year:
            raise FomcError(f"{source or 'page'} for {year} lists {meeting.label!r}")
        meetings.append(meeting)
    return meetings


def parse_calendar(html: str, source: str = "") -> dict[int, list[Meeting]]:
    """Events per year from the recent-years calendar page.

    Each year section pairs its month cells with its date cells in page order; unequal
    counts raise, since pairing would then be a guess.
    """
    sections = list(_YEAR_SECTION.finditer(html))
    out: dict[int, list[Meeting]] = {}
    for i, section in enumerate(sections):
        year = int(section.group(1))
        end = sections[i + 1].start() if i + 1 < len(sections) else len(html)
        body = html[section.end() : end]
        months = _MONTH_CELL.findall(body)
        dates = _DATE_CELL.findall(body)
        if len(months) != len(dates):
            raise FomcError(f"{year}: {len(months)} month cells but {len(dates)} date cells")
        events = []
        for month_text, date_text in zip(months, dates, strict=True):
            match = _CALENDAR_DATE.match(_clean(date_text))
            if not match:
                raise FomcError(f"{year}: unknown date cell {date_text!r}")
            qualifier = _qualifier(match["qualifier"])
            kind = "notation vote" if qualifier == "notation vote" else "meeting"
            first, last = _days(year, _clean(month_text), match["d1"], None, match["d2"])
            label = f"{_clean(month_text)} {_clean(date_text)} - {year}"
            events.append(Meeting(year, first, last, kind, qualifier, None, label, source))
        out[year] = events
    return out


def exclusion(meeting: Meeting) -> str | None:
    """Why `meeting` is not a scheduled announcement, or None when it is one."""
    if meeting.qualifier is not None:
        return meeting.qualifier
    if meeting.kind != "meeting":
        return meeting.kind
    if meeting.staff_forecast is False:
        return "no staff forecast (special meeting)"
    return None


def build_dates(meetings: Iterable[Meeting], first_year: int, last_year: int) -> dict:
    """Scheduled announcement days and counted exclusions per year, `first_year..last_year`.

    Returns `{"years": {year: {"scheduled": [iso...], "excluded": [{label, reason}...]}},
    "announcement_dates": [iso...], "counts": {...}}`. A year with no event at all raises,
    as does one announcement day listed twice.
    """
    years: dict[int, dict] = {
        y: {"scheduled": [], "excluded": []} for y in range(first_year, last_year + 1)
    }
    for meeting in meetings:
        if not first_year <= meeting.year <= last_year:
            continue
        reason = exclusion(meeting)
        row = years[meeting.year]
        if reason is None:
            row["scheduled"].append(meeting.last.isoformat())
        else:
            row["excluded"].append({"label": meeting.label, "reason": reason})
    empty = [y for y, row in years.items() if not row["scheduled"] and not row["excluded"]]
    if empty:
        raise FomcError(f"no FOMC events parsed for {empty}")
    announcement = sorted(d for row in years.values() for d in row["scheduled"])
    if len(set(announcement)) != len(announcement):
        raise FomcError("an announcement day is listed twice")
    for row in years.values():
        row["scheduled"].sort()
    reasons = Counter(e["reason"] for row in years.values() for e in row["excluded"])
    per_year = {y: len(row["scheduled"]) for y, row in years.items()}
    return {
        "years": {str(y): row for y, row in years.items()},
        "announcement_dates": announcement,
        "counts": {
            "scheduled": len(announcement),
            "scheduled_per_year": {str(y): n for y, n in per_year.items()},
            "years_not_8": {str(y): n for y, n in per_year.items() if n != 8},
            "excluded_by_reason": dict(sorted(reasons.items())),
        },
    }


# -- fetching -------------------------------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects, so a request never silently lands on another page or host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _transport(url: str, headers: dict[str, str]) -> bytes:
    request = urllib.request.Request(url, headers=headers)
    with _OPENER.open(request, timeout=60) as response:
        return response.read()


class FedClient:
    """GET-only client for `www.federalreserve.gov`: spaced requests, bounded retries.

    Only 5xx answers and connection errors are retried (`ATTEMPTS` in total); a 403, 429 or
    other 4xx stops at once with `FomcError` (a block is reported, never worked around).
    """

    def __init__(
        self,
        *,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._transport = transport or _transport
        self._clock, self._sleep = clock, sleep
        self._last = -1e9

    def get(self, path: str) -> bytes:
        url = urllib.parse.urljoin(BASE, path)
        if urllib.parse.urlsplit(url).netloc != HOST:
            raise FomcError(f"refusing a request outside {HOST}: {url}")
        for attempt in range(ATTEMPTS):
            wait = self._last + RATE_SECONDS - self._clock()
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            try:
                return self._transport(url, {"User-Agent": USER_AGENT})
            except urllib.error.HTTPError as error:
                if error.code < 500 or attempt == ATTEMPTS - 1:
                    raise FomcError(f"{url} answered {error.code}", error.code) from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                if attempt == ATTEMPTS - 1:
                    raise FomcError(f"network error for {url}: {type(error).__name__}") from None
            self._sleep(BACKOFF * 2**attempt)
        raise FomcError(f"no answer from {url}")  # pragma: no cover - the loop returns or raises


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _page(client: FedClient, path: str, raw_dir: Path, pages: dict, refresh: bool) -> str:
    """The page at `path` as text: cached in `raw_dir` (recorded in `pages`) or fetched."""
    url = urllib.parse.urljoin(BASE, path)
    name = Path(urllib.parse.urlsplit(url).path).name
    file = raw_dir / name
    if not refresh and url in pages and file.exists():
        body = file.read_bytes()
        if hashlib.sha256(body).hexdigest() != pages[url]["sha256"]:
            raise FomcError(f"cached {name} does not match its recorded sha256")
        return body.decode("utf-8", "replace")
    body = client.get(path)
    raw_dir.mkdir(parents=True, exist_ok=True)
    file.write_bytes(body)
    pages[url] = {
        "file": name,
        "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "fetched_at": _now(),
    }
    return body.decode("utf-8", "replace")


def collect(
    first_year: int,
    last_year: int,
    raw_dir: Path,
    *,
    client: FedClient | None = None,
    refresh: bool = False,
) -> tuple[list[Meeting], dict]:
    """Every event of `first_year..last_year` and the pages they were read from.

    Years linked from the historical index use their year page; the rest must appear on
    the recent-years calendar page (else `FomcError`). Pages are kept in `raw_dir` with
    `pages.json` (URL -> file, bytes, sha256, fetch time); a cached page is reused unless
    `refresh`.
    """
    client = client or FedClient()
    raw_dir = Path(raw_dir)
    record = raw_dir / "pages.json"
    pages: dict = json.loads(record.read_text()) if record.exists() else {}
    try:
        index = _page(client, INDEX_PATH, raw_dir, pages, refresh)
        linked = {int(y) for y in _LINKED_YEAR.findall(index)}
        meetings: list[Meeting] = []
        recent = [y for y in range(first_year, last_year + 1) if y not in linked]
        for year in range(first_year, last_year + 1):
            if year in linked:
                path = HISTORICAL_PATH.format(year=year)
                html = _page(client, path, raw_dir, pages, refresh)
                meetings += parse_historical(html, year, urllib.parse.urljoin(BASE, path))
        if recent:
            html = _page(client, CALENDAR_PATH, raw_dir, pages, refresh)
            calendar = parse_calendar(html, urllib.parse.urljoin(BASE, CALENDAR_PATH))
            missing = [y for y in recent if y not in calendar]
            if missing:
                raise FomcError(f"years {missing} are on neither the index nor the calendar")
            for year in recent:
                meetings += calendar[year]
    finally:
        if pages:
            write_json_atomic(record, pages, indent=1, sort_keys=True)
    return meetings, pages


def write_dates(path: Path, meetings: list[Meeting], pages: dict, first: int, last: int) -> dict:
    """Build the dates for `first..last` and write them with their sources to `path`."""
    result = build_dates(meetings, first, last)
    sources = sorted({m.source for m in meetings if first <= m.year <= last})
    payload = {
        "description": (
            "Scheduled FOMC announcement days (last day of each scheduled meeting); "
            "unscheduled meetings, conference calls, notation votes, cancelled and special "
            "meetings excluded and counted. See hft/ml/fomc.py."
        ),
        "first_year": first,
        "last_year": last,
        "sources": {url: pages[url] for url in sources if url in pages},
        "index": {url: page for url, page in pages.items() if url.endswith(INDEX_PATH)},
        "built_at": _now(),
        **result,
        "events": [
            asdict(m) | {"first": m.first.isoformat(), "last": m.last.isoformat()}
            for m in meetings
            if first <= m.year <= last
        ],
    }
    write_json_atomic(Path(path), payload, indent=1)
    return payload


def load_dates(path: Path) -> list[date]:
    """The cached announcement days, ascending."""
    payload = json.loads(Path(path).read_text())
    return [date.fromisoformat(d) for d in payload["announcement_dates"]]

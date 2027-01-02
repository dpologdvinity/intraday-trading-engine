"""Point-in-time S&P 500 membership from Wikipedia, and the masks built from it.

Implements the membership part of docs/specs/2026-12-31-idea-sprint-2-preregistration.md,
Family H (issue #63: the broad universe is today's members with their full ticker history,
which is survivorship-biased and sometimes carries another company's bars under a reused
ticker).

Sources (both free, cached as HTML under `data/ml-broad/` with the fetch date):

* "List of S&P 500 companies": the current constituents table (`id="constituents"`:
  Symbol, Security, ..., Date added, ...).
* "Historical components of the S&P 500": the changes table (`id="changes"`: Effective
  Date, Added ticker/security, Removed ticker/security, Reason). It used to be the
  "Selected changes" section of the first article; Wikipedia moved it.

Intervals are half-open `[start, end)` ISO dates: a symbol added on its effective date is a
member from that session; a removed symbol is no longer a member on its removal date.
`end` None means still a member. An interval whose start is unknown starts at the index's
inception (`INCEPTION`, 1957-03-04) and is flagged `assumed`.

Membership is by ticker, as are the bars: a ticker that two companies used at different
times (Dow Chemical vs Dow Inc. under DOW) is one symbol here, which is why
`ticker_reuse_suspects` exists. Nothing in this module reads returns.
"""

import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from ..ideas.signals import Bars
from .prices import traded_price

INCEPTION = "1957-03-04"  # first day of the S&P 500; start of every `assumed` interval
ZERO_VOLUME_RUN = 20  # consecutive zero-volume sessions that mark a ticker-reuse suspect
MIN_MEMBER_PRICE = 1.0  # a traded close below this is impossible for an S&P member
DEAD_BUFFER = 20  # sessions after a zero-volume stretch that stay masked (re-listing noise)
VERIFY_YEARS = (2016, 2022)  # "Date added" values in these years are checked against changes
VERIFY_DAYS = 10  # a change-table addition this close to "Date added" verifies it

_DATE_FORMATS = ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y", "%d %B %Y", "%B %d %Y")
_FOOTNOTE = re.compile(r"\[[^\]]*\]")  # "[3]" reference markers left in cell text


@dataclass(frozen=True)
class Interval:
    """One membership spell `[start, end)`; `end` None is open-ended (still a member)."""

    start: str
    end: str | None
    assumed: bool = False  # start unknown: set to the index inception


# Manual membership overrides, replacing the parsed intervals of these symbols. Source: the
# Family H code review of 2026-12-31 (sprint 2, issue #63), which found Wikipedia "Date added"
# values inside the development years that no change-table addition supports, for companies
# that were index members throughout 2016-2022:
# * D (Dominion Energy) and SRE (Sempra): long-standing members; "Date added" 2016-11-30 and
#   2017-03-17 are not their index additions. Start unknown, so `assumed` at the inception.
# * DD: old DuPont until 2017-09-01, then DowDuPont (ticker DWDP, the same issuer and the DD
#   bar history) 2017-09..2019-06, renamed DuPont de Nemours (DD) on 2019-06-03; the DD
#   ticker's bars therefore belong to a member throughout.
# FOX/FOXA (added 2019-03-19 after the Disney deal) are correct as parsed.
MANUAL_OVERRIDES: dict[str, tuple[Interval, ...]] = {
    "D": (Interval(INCEPTION, None, assumed=True),),
    "SRE": (Interval(INCEPTION, None, assumed=True),),
    "DD": (Interval(INCEPTION, None, assumed=True),),
}


@dataclass(frozen=True)
class Constituent:
    """One row of the current constituents table."""

    symbol: str
    security: str
    date_added: str | None


@dataclass(frozen=True)
class Change:
    """One row of the changes table; either side may be empty (None)."""

    date: str
    added: str | None
    removed: str | None


# HTML tables --------------------------------------------------------------------------


class _TableParser(HTMLParser):
    """Collect the rows of the tables whose `id` is in `ids`, as text cells.

    Each row is a list of `(text, is_header, rowspan, colspan)`. Text inside `<sup>`
    (reference markers), `<style>` and `<script>` is skipped. Nested tables are ignored.
    """

    def __init__(self, ids: Iterable[str]) -> None:
        super().__init__(convert_charrefs=True)
        self.ids = set(ids)
        self.tables: dict[str, list[list[tuple[str, bool, int, int]]]] = {}
        self._table: str | None = None
        self._depth = 0  # table nesting depth inside a wanted table
        self._row: list | None = None
        self._cell: list[str] | None = None
        self._cell_meta: tuple[bool, int, int] = (False, 1, 1)
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "table":
            if self._table is None and values.get("id") in self.ids:
                self._table = values["id"]
                self.tables[self._table] = []
                self._depth = 1
            elif self._table is not None:
                self._depth += 1
            return
        if self._table is None or self._depth != 1:
            return
        if tag in ("sup", "style", "script"):
            self._skip += 1
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
            self._cell_meta = (
                tag == "th",
                _span(values.get("rowspan")),
                _span(values.get("colspan")),
            )
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if self._table is None:
            return
        if tag == "table":
            self._depth -= 1
            if self._depth == 0:
                self._table = None
            return
        if self._depth != 1:
            return
        if tag in ("sup", "style", "script"):
            self._skip = max(0, self._skip - 1)
        elif tag in ("td", "th") and self._cell is not None and self._row is not None:
            text = " ".join("".join(self._cell).split())
            self._row.append((_FOOTNOTE.sub("", text).strip(), *self._cell_meta))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[self._table].append(self._row)
            self._row = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None and not self._skip and self._depth == 1:
            self._cell.append(data)


def _span(value: str | None) -> int:
    """A rowspan/colspan attribute as a positive int (1 when missing or malformed)."""
    try:
        return max(1, int(str(value).strip()))
    except (TypeError, ValueError):
        return 1


def html_tables(html: str, ids: Iterable[str]) -> dict[str, list[list[tuple[str, bool]]]]:
    """Rows of the tables with the given ids, with rowspan/colspan expanded into a grid.

    Each row is a list of `(text, is_header)`; a cell spanning rows or columns is repeated
    in every grid position it covers, so column k means the same field in every row.
    """
    parser = _TableParser(ids)
    parser.feed(html)
    parser.close()
    grids = {}
    for name, rows in parser.tables.items():
        pending: dict[int, list] = {}  # column -> [remaining rows, (text, is_header)]
        grid = []
        for row in rows:
            out: list[tuple[str, bool]] = []
            cells = list(row)
            col = 0
            while cells or any(c >= col for c in pending):
                if col in pending:
                    left, value = pending[col]
                    out.append(value)
                    if left <= 1:
                        del pending[col]
                    else:
                        pending[col][0] = left - 1
                    col += 1
                    continue
                if not cells:
                    break
                text, header, rowspan, colspan = cells.pop(0)
                for _ in range(colspan):
                    if rowspan > 1:
                        pending[col] = [rowspan - 1, (text, header)]
                    out.append((text, header))
                    col += 1
            grid.append(out)
        grids[name] = grid
    return grids


# Parsing ------------------------------------------------------------------------------


def parse_date(text: str) -> str | None:
    """ISO date of a Wikipedia date cell ("December 21, 2026", "1957-03-04"), else None."""
    text = " ".join(_FOOTNOTE.sub("", text or "").split())
    if not text:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC).date().isoformat()
        except ValueError:
            continue
    match = re.match(r"(\d{4}-\d{2}-\d{2})", text)  # "1957-03-04 (1925)" style cells
    return match.group(1) if match else None


def _ticker(text: str) -> str | None:
    """Upper-cased ticker of a cell, or None when the cell is empty."""
    value = text.strip().upper()
    return value or None


def _header_index(rows: list[list[tuple[str, bool]]], names: Sequence[str]) -> dict[str, int]:
    """Column index per header name (case-insensitive prefix match) from header rows."""
    found: dict[str, int] = {}
    for row in rows:
        if not row or not all(header for _, header in row):
            continue
        for index, (text, _) in enumerate(row):
            for name in names:
                if name not in found and text.lower().startswith(name.lower()):
                    found[name] = index
    return found


def parse_constituents(html: str) -> list[Constituent]:
    """Rows of the current constituents table (`id="constituents"`).

    Raises ValueError when the table or its Symbol/Security/Date added columns are missing.
    """
    rows = html_tables(html, ["constituents"]).get("constituents")
    if not rows:
        raise ValueError("no table with id 'constituents' in the page")
    cols = _header_index(rows, ("Symbol", "Security", "Date added"))
    if len(cols) != 3:
        raise ValueError(f"constituents table lacks columns: found {sorted(cols)}")
    out = []
    for row in rows:
        if not row or all(header for _, header in row) or len(row) <= max(cols.values()):
            continue
        symbol = _ticker(row[cols["Symbol"]][0])
        if symbol:
            security = row[cols["Security"]][0]
            out.append(Constituent(symbol, security, parse_date(row[cols["Date added"]][0])))
    return out


def parse_changes(html: str) -> tuple[list[Change], int]:
    """`(changes, unparsed)`: rows of the changes table (`id="changes"`) and how many data
    rows had no parseable date.

    Columns after span expansion: date, added ticker, added security, removed ticker,
    removed security, reason. Raises ValueError when the table is missing.
    """
    rows = html_tables(html, ["changes"]).get("changes")
    if not rows:
        raise ValueError("no table with id 'changes' in the page")
    out, unparsed = [], 0
    for row in rows:
        if not row or all(header for _, header in row) or len(row) < 4:
            continue
        day = parse_date(row[0][0])
        if day is None:
            unparsed += 1
            continue
        added = _ticker(row[1][0])
        removed = _ticker(row[3][0])
        if added or removed:
            out.append(Change(day, added, removed))
    return out, unparsed


# Intervals ----------------------------------------------------------------------------


def _unverified(constituents: Sequence[Constituent], changes: Sequence[Change]) -> list[str]:
    """Current members whose "Date added" lies in `VERIFY_YEARS` with no change-table
    addition of the same ticker within `VERIFY_DAYS` days of it."""
    added: dict[str, list[np.datetime64]] = defaultdict(list)
    for change in changes:
        if change.added:
            added[change.added].append(np.datetime64(change.date, "D"))
    first, last = VERIFY_YEARS
    out = []
    for c in constituents:
        if c.date_added is None or not first <= int(c.date_added[:4]) <= last:
            continue
        day = np.datetime64(c.date_added, "D")
        near = [abs(int((d - day).astype(int))) <= VERIFY_DAYS for d in added.get(c.symbol, [])]
        if not any(near):
            out.append(c.symbol)
    return sorted(set(out))


def build_intervals(
    constituents: Sequence[Constituent],
    changes: Sequence[Change],
    overrides: Mapping[str, Sequence[Interval]] | None = None,
) -> tuple[dict[str, list[Interval]], dict]:
    """`(intervals, counts)`: membership spells per symbol from the two tables.

    Change-table events are swept in date order per symbol (removals before additions on
    one date, so a same-day remove and re-add leaves the symbol a member):

    * an addition while out opens a spell; an addition while in is a duplicate (counted);
    * a removal while in closes the spell; a removal with no earlier addition closes a
      spell that started at `INCEPTION` (`assumed`).

    A current constituent ends with an open spell. Its start is its "Date added" when the
    table gives one (it is the latest addition); otherwise the open spell from the sweep;
    otherwise `INCEPTION` (`assumed`). A symbol the sweep leaves open that is not a current
    constituent (a ticker change or an unlisted removal) is closed at nothing: it stays
    open-ended and is counted as `open_not_current` so coverage can disclose it.

    Current members whose "Date added" in 2016-2022 has no change-table addition within
    10 days are kept as parsed but listed in `date_added_unverified`. `overrides` (default
    `MANUAL_OVERRIDES`) then replace the parsed spells of their symbols; they are listed in
    `overrides`.
    """
    events: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for change in changes:
        if change.removed:
            events[change.removed].append((change.date, 0))  # 0 sorts removals first
        if change.added:
            events[change.added].append((change.date, 1))
    current = {c.symbol: c for c in constituents}
    counts = {
        "constituents": len(constituents),
        "constituents_without_date": sum(c.date_added is None for c in constituents),
        "changes": len(changes),
        "additions": sum(c.added is not None for c in changes),
        "removals": sum(c.removed is not None for c in changes),
        "duplicate_additions": 0,
        "removals_without_addition": 0,
        "open_not_current": [],
        "date_added_conflicts": [],
    }
    intervals: dict[str, list[Interval]] = {}
    for symbol in sorted(set(events) | set(current)):
        spells: list[Interval] = []
        start: str | None = None
        for day, kind in sorted(events.get(symbol, [])):
            if kind == 1:
                if start is None:
                    start = day
                else:
                    counts["duplicate_additions"] += 1
            elif start is not None:
                spells.append(Interval(start, day))
                start = None
            else:
                counts["removals_without_addition"] += 1
                if not spells:
                    spells.append(Interval(INCEPTION, day, assumed=True))
        if symbol in current:
            added = current[symbol].date_added
            last_end = spells[-1].end if spells else None
            if added is not None:
                if start is not None and start != added:
                    counts["date_added_conflicts"].append(symbol)
                if last_end is not None and added < last_end:
                    counts["date_added_conflicts"].append(symbol)
                    added = last_end  # never overlap a closed spell
                spells.append(Interval(added, None))
            elif start is not None:
                spells.append(Interval(start, None))
            else:
                spells.append(Interval(last_end or INCEPTION, None, assumed=last_end is None))
        elif start is not None:
            counts["open_not_current"].append(symbol)
            spells.append(Interval(start, None))
        intervals[symbol] = spells
    counts["symbols"] = len(intervals)
    counts["assumed_starts"] = sum(any(s.assumed for s in v) for v in intervals.values())
    counts["date_added_conflicts"] = sorted(set(counts["date_added_conflicts"]))
    counts["date_added_unverified"] = _unverified(constituents, changes)
    table = MANUAL_OVERRIDES if overrides is None else overrides
    for symbol, spells in table.items():
        intervals[symbol] = list(spells)
    counts["overrides"] = sorted(table)
    return intervals, counts


def save_membership(
    path: Path, intervals: Mapping[str, list[Interval]], *, fetched: str, source: str, counts: dict
) -> None:
    """Write `membership.json`: fetch date, source note, parse counts and the intervals."""
    payload = {
        "fetched": fetched,
        "source": source,
        "inception": INCEPTION,
        "counts": counts,
        "intervals": {s: [asdict(i) for i in v] for s, v in sorted(intervals.items())},
    }
    Path(path).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def load_membership(path: Path) -> dict[str, list[Interval]]:
    """Intervals per symbol from a `membership.json` written by `save_membership`."""
    raw = json.loads(Path(path).read_text())
    return {s: [Interval(**i) for i in v] for s, v in raw["intervals"].items()}


def is_member(spells: Sequence[Interval], day: str) -> bool:
    """True when ISO `day` lies in one of `spells` (`start <= day < end`)."""
    return any(s.start <= day and (s.end is None or day < s.end) for s in spells)


def member_mask(
    intervals: Mapping[str, Sequence[Interval]], symbols: Sequence[str], dates: Sequence[str]
) -> np.ndarray:
    """(D, S) bool: symbol S was an index member on session D (False for unknown symbols)."""
    days = np.asarray(dates).astype("U10")
    mask = np.zeros((len(days), len(symbols)), bool)
    for col, symbol in enumerate(symbols):
        for spell in intervals.get(symbol, ()):
            inside = days >= spell.start
            if spell.end is not None:
                inside &= days < spell.end
            mask[:, col] |= inside
    return mask


# Ticker identity ----------------------------------------------------------------------


def _longest_run(flags: np.ndarray) -> int:
    """Length of the longest run of True in a 1-D bool array."""
    best = run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def ticker_reuse_suspects(
    bars: Bars, *, zero_run: int = ZERO_VOLUME_RUN, min_price: float = MIN_MEMBER_PRICE
) -> dict[str, dict]:
    """Symbols whose bars cannot belong to an S&P 500 company, with the evidence.

    A suspect has `zero_run` or more consecutive sessions with a bar of zero volume, or a
    traded (unadjusted, `hft.ml.prices.traded_price`) close below `min_price`, anywhere in
    `bars`. Index members trade every session and are far above a dollar, so such bars
    belong to an earlier user of the ticker, a shell or a pre-listing placeholder. Each
    entry gives `zero_volume_run`, `min_traded_close`, `first_bar` and the reasons.
    """
    volumes = np.asarray(bars.volumes, float)
    traded = traded_price(np.asarray(bars.closes, float), bars.factors)
    out = {}
    for col, symbol in enumerate(bars.symbols):
        has_bar = np.isfinite(volumes[:, col])
        if not has_bar.any():
            continue
        zero = _longest_run(has_bar & (volumes[:, col] == 0))
        closes = traded[:, col][np.isfinite(traded[:, col])]
        low = float(closes.min()) if closes.size else float("nan")
        reasons = []
        if zero >= zero_run:
            reasons.append(f"{zero} consecutive zero-volume sessions")
        if closes.size and low < min_price:
            reasons.append(f"traded close {low:.4f} below ${min_price:g}")
        if reasons:
            out[symbol] = {
                "zero_volume_run": zero,
                "min_traded_close": low,
                "first_bar": str(bars.dates[int(np.flatnonzero(has_bar)[0])]),
                "reasons": reasons,
            }
    return out


def zero_volume_stretches(
    bars: Bars, *, zero_run: int = ZERO_VOLUME_RUN
) -> dict[str, list[tuple[int, int]]]:
    """Per symbol, `(first, last)` row indices of every run of at least `zero_run`
    consecutive sessions whose bar has zero volume (missing bars break a run)."""
    volumes = np.asarray(bars.volumes, float)
    out: dict[str, list[tuple[int, int]]] = {}
    for col, symbol in enumerate(bars.symbols):
        zero = np.isfinite(volumes[:, col]) & (volumes[:, col] == 0)
        runs, start = [], None
        for row, flag in enumerate([*zero, False]):
            if flag and start is None:
                start = row
            elif not flag and start is not None:
                if row - start >= zero_run:
                    runs.append((start, row - 1))
                start = None
        if runs:
            out[symbol] = runs
    return out


def dead_bar_mask(
    bars: Bars, *, zero_run: int = ZERO_VOLUME_RUN, buffer: int = DEAD_BUFFER
) -> np.ndarray:
    """(D, S) bool, True on dead bars: each zero-volume stretch of `zero_run`+ sessions and
    the `buffer` sessions after it (a re-listed ticker's first weeks are not trusted).

    This masks only the stretch, so a ticker that was dead before its current company
    listed (DOW before Dow Inc. on 2019-04-01) keeps its later member sessions.
    """
    dead = np.zeros(np.shape(bars.opens), bool)
    for symbol, runs in zero_volume_stretches(bars, zero_run=zero_run).items():
        col = bars.symbols.index(symbol)
        for first, last in runs:
            dead[first : last + 1 + buffer, col] = True
    return dead


def pit_mask(
    membership: Mapping[str, Sequence[Interval]],
    bars: Bars,
    excluded: Iterable[str] = (),
    dead: np.ndarray | None = None,
) -> np.ndarray:
    """(D, S) bool point-in-time universe: a member on that session, not `excluded` and
    not a dead bar (`dead`, from `dead_bar_mask`).

    `excluded` names are False on every session (sprint 2 uses it for tickers with a
    traded close below $1, another company's history). Apply it as
    `picks & mask` before scoring; `hft.ml.earnings_broad.evaluate_variant(universe=mask)`
    restricts the holding benchmark the same way.
    """
    mask = member_mask(membership, bars.symbols, bars.dates)
    drop = set(excluded)
    for col, symbol in enumerate(bars.symbols):
        if symbol in drop:
            mask[:, col] = False
    if dead is not None:
        dead = np.asarray(dead, bool)
        if dead.shape != mask.shape:
            raise ValueError("dead must have the bars' (D, S) shape")
        mask &= ~dead
    return mask


def coverage(
    intervals: Mapping[str, Sequence[Interval]],
    years: Iterable[int],
    available: Iterable[str],
    bars: Bars | None = None,
    skip: Iterable[str] = (),
) -> dict[str, dict]:
    """Per year: members (a spell overlapping the year), how many have a bars folder in
    `available`, how many of those have at least one bar inside the year (when `bars` is
    given), and the shares. Ticker-level: a reused ticker counts as covered.

    `skip` symbols are left out of the member count and reported as `skipped` (the
    `open_not_current` tickers of `build_intervals`: mostly renamed companies such as FB,
    which are members under their current ticker, so counting both would double count).
    """
    have = set(available)
    skipped = set(skip)
    rows: dict[str, dict] = {}
    years_of = None
    if bars is not None:
        years_of = np.array([int(str(d)[:4]) for d in bars.dates])
    for year in years:
        first, last = f"{year}-01-01", f"{year}-12-31"
        overlapping = sorted(
            s
            for s, spells in intervals.items()
            if any(sp.start <= last and (sp.end is None or sp.end > first) for sp in spells)
        )
        members = [s for s in overlapping if s not in skipped]
        covered = [s for s in members if s in have]
        row = {
            "members": len(members),
            "skipped": len(overlapping) - len(members),
            "missing": [s for s in members if s not in have],
            "in_data": len(covered),
            "share": len(covered) / len(members) if members else float("nan"),
        }
        if bars is not None and years_of is not None:
            rows_in = years_of == year
            col = {s: i for i, s in enumerate(bars.symbols)}
            with_bars = [
                s for s in covered if s in col and np.isfinite(bars.opens[rows_in, col[s]]).any()
            ]
            row["with_bars"] = len(with_bars)
            row["share_with_bars"] = len(with_bars) / len(members) if members else float("nan")
        rows[str(year)] = row
    return rows

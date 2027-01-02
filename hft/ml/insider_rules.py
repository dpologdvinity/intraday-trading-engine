"""Insider purchase rules A, B, C and the controls, turned into (D, S) pick matrices.

Pre-registered in docs/specs/2026-12-28-insider-purchases-preregistration.md. Inputs are
the `events.parquet` / `trades.parquet` tables of `hft.ml.insider.build_events`, Form 4
acceptance times (`hft.ml.earnings.acceptance_by_accession`) and session windows
(`hft.ml.earnings_broad.Sessions`).

Timing (identical to the earnings test): day 0 = first session whose close is strictly
after the filing's EDGAR acceptance; entry = open of day 1 = day 0 + 1. Filings without
an acceptance record are dropped and counted (`missing_acceptance`, out of
`qualifying`); issuers outside the CIK map are counted `unknown_issuer`; filings whose
day 1 lies past the data are counted `past_data`; filings accepted (New York date)
before the first session are counted `before_window` and dropped.

Rules:

* **A**: every qualifying purchase filing (`has_purchase`).
* **B** (Cohen-Malloy-Pomorski): each qualifying owner of the filing is classified at the
  same issuer from P or S trades whose `trans_date` parses and is strictly before the
  event's `filing_date` AND whose own `filing_date` is strictly before the event's (a
  trade reported after the event was not known to the market then), excluding the
  event's own filing (accession). Let Y = the
  purchase's calendar year (same proxy as the month below). The owner is *classifiable*
  iff they traded in each of Y-3, Y-2 and Y-1; *routine* iff in each of those years they
  traded in the purchase's transaction month; else *opportunistic*. Transaction month:
  the month of the earliest parseable `trans_date` among the filing's own qualifying P
  lines for that owner (same accession and owner, `qualifying` in `trades`); if none
  exists, the filing date is the proxy for both month and year. Unclassifiable owners are
  excluded; a filing is in B iff at least one of its owners is opportunistic.
* **C-value**: A events with filing purchase value (already summed per filing) >= $100,000.
* **C-cluster**: A events; two filings (distinct accessions) of the same issuer whose
  day 1 values differ by at most `window` sessions and whose owner sets together hold at
  least two distinct owner CIKs form a cluster. The later filing's day 1 is the entry;
  one event per (issuer, day 1). A single joint filing never clusters on its own, but a
  joint filing by owners 1 and 2 plus a later filing by owner 1 alone does cluster (the
  spec's literal rule: >= 2 distinct owner CIKs across >= 2 filings). No value threshold.

Controls (reported, not trials): every original Form 4 row of the events table
(`control_any4`; note the table holds only filings with an Officer/Director owner) and
the rows with `has_sale` (`control_sales`), at the same timing. Pass each control its
own `counters` dict (they default to a fresh one) so the purchase-rule counts are
never mixed with control counts.

Picks: `picks_matrix` marks each event's day 1, so same-issuer events on one day collapse.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, date, datetime
from typing import NamedTuple
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa

from hft.ml.earnings_broad import Sessions, day0_index

_NY = ZoneInfo("America/New_York")


class Event(NamedTuple):
    """One filing with its entry session row (`day1`)."""

    accession: str
    symbol: str
    issuer_cik: int
    acceptance_ns: int
    day1: int
    owners: tuple[int, ...]
    value: float
    filing_date: str


def _count(counters: dict, key: str, n: int = 1) -> None:
    counters[key] = counters.get(key, 0) + n


def _timed(
    events: pa.Table,
    column: str | None,
    acceptance: dict[str, int],
    cik_to_symbol: dict[int, str],
    sessions: Sessions,
    counters: dict,
) -> list[Event]:
    """Rows selected by boolean `column` (None = all) with their day 1."""
    rows = events.to_pylist()
    counters.setdefault("qualifying", 0)
    for key in ("unknown_issuer", "missing_acceptance", "past_data", "before_window"):
        counters.setdefault(key, 0)
    result: list[Event] = []
    n = len(sessions.dates)
    first_day = date.fromisoformat(str(sessions.dates[0])) if n else None
    for row in rows:
        if column is not None and not row[column]:
            continue
        symbol = cik_to_symbol.get(int(row["issuer_cik"]))
        if symbol is None:
            _count(counters, "unknown_issuer")
            continue
        _count(counters, "qualifying")
        stamp = acceptance.get(row["accession"])
        if stamp is None:
            _count(counters, "missing_acceptance")
            continue
        accepted = datetime.fromtimestamp(int(stamp) / 1e9, UTC).astimezone(_NY).date()
        if first_day is not None and accepted < first_day:
            _count(counters, "before_window")  # accepted before the first stored session
            continue
        day0 = day0_index(int(stamp), sessions)
        if day0 is None or day0 + 1 >= n:
            _count(counters, "past_data")
            continue
        result.append(
            Event(
                row["accession"],
                symbol,
                int(row["issuer_cik"]),
                int(stamp),
                day0 + 1,
                tuple(int(o) for o in row["owners"]),
                float(row["purchase_value"] or 0.0),
                row["filing_date"],
            )
        )
    return result


def events_with_timing(
    events: pa.Table,
    acceptance: dict[str, int],
    cik_to_symbol: dict[int, str],
    sessions: Sessions,
    *,
    counters: dict,
) -> list[Event]:
    """Qualifying purchase filings (`has_purchase`) with day 1; drops are counted."""
    return _timed(events, "has_purchase", acceptance, cik_to_symbol, sessions, counters)


def control_any4(
    events_all: pa.Table,
    acceptance: dict[str, int],
    cik_to_symbol: dict[int, str],
    sessions: Sessions,
    *,
    counters: dict | None = None,
) -> list[Event]:
    """Every original Form 4 row (purchase or not) as one event at its day 1."""
    return _timed(
        events_all,
        None,
        acceptance,
        cik_to_symbol,
        sessions,
        counters if counters is not None else {},
    )


def control_sales(
    events_all: pa.Table,
    acceptance: dict[str, int],
    cik_to_symbol: dict[int, str],
    sessions: Sessions,
    *,
    counters: dict | None = None,
) -> list[Event]:
    """Filings with an open-market sale (`has_sale`) at their day 1."""
    return _timed(
        events_all,
        "has_sale",
        acceptance,
        cik_to_symbol,
        sessions,
        counters if counters is not None else {},
    )


def rule_a(events: list[Event]) -> list[Event]:
    """Rule A: every qualifying purchase event."""
    return list(events)


def _parse(text: str | None) -> date | None:
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        return None


class _TradeIndex:
    """Trades by (issuer, owner) and the own P lines by (accession, owner)."""

    def __init__(self, trades: pa.Table) -> None:
        # (trade date, filing date, accession) of every P/S trade by (issuer, owner)
        self.history: dict[tuple[int, int], list[tuple[date, date, str]]] = defaultdict(list)
        self.own_p: dict[tuple[str, int], date] = {}
        t = trades.to_pydict()
        for acc, issuer, owner, code, raw, filed_raw, qualifying in zip(
            t["accession"],
            t["issuer_cik"],
            t["owner_cik"],
            t["code"],
            t["trans_date"],
            t["filing_date"],
            t["qualifying"],
            strict=True,
        ):
            day, filed = _parse(raw), _parse(filed_raw)
            if day is None or code not in ("P", "S"):
                continue
            if filed is not None:  # an unparsable filing date cannot prove it was public
                self.history[(int(issuer), int(owner))].append((day, filed, acc))
            if code == "P" and qualifying:
                key = (acc, int(owner))
                if key not in self.own_p or day < self.own_p[key]:
                    self.own_p[key] = day

    def classify(self, event: Event, owner: int) -> str:
        """'unclassifiable', 'routine' or 'opportunistic' for one owner of `event`."""
        filed = date.fromisoformat(event.filing_date)
        own = self.own_p.get((event.accession, owner))
        anchor = own if own is not None else filed
        month, year = anchor.month, anchor.year
        years = (year - 3, year - 2, year - 1)
        prior = [
            d
            for d, reported, acc in self.history.get((event.issuer_cik, owner), ())
            if d < filed and reported < filed and acc != event.accession
        ]
        if not all(any(d.year == y for d in prior) for y in years):
            return "unclassifiable"
        if all(any(d.year == y and d.month == month for d in prior) for y in years):
            return "routine"
        return "opportunistic"


def routine_counts(events: list[Event], trades: pa.Table) -> dict:
    """Owner-level counts over `events`: classifiable, routine, opportunistic, unclassifiable."""
    index = _TradeIndex(trades)
    counts = {"classifiable": 0, "routine": 0, "opportunistic": 0, "unclassifiable": 0}
    for event in events:
        for owner in event.owners:
            label = index.classify(event, owner)
            counts[label] += 1
            if label != "unclassifiable":
                counts["classifiable"] += 1
    return counts


def rule_b(events: list[Event], trades: pa.Table) -> list[Event]:
    """Rule B: filings with at least one opportunistic owner (see module docstring)."""
    index = _TradeIndex(trades)
    return [e for e in events if any(index.classify(e, o) == "opportunistic" for o in e.owners)]


def rule_c_value(events: list[Event], minimum: float = 100_000.0) -> list[Event]:
    """Rule C-value: filings whose summed purchase value is at least `minimum`."""
    return [e for e in events if e.value >= minimum]


def rule_c_cluster(events: list[Event], window: int = 5) -> list[Event]:
    """Rule C-cluster: one event per (issuer, later day 1) of each qualifying filing pair."""
    by_issuer: dict[int, list[Event]] = defaultdict(list)
    for event in events:
        by_issuer[event.issuer_cik].append(event)
    result: list[Event] = []
    for group in by_issuer.values():
        group.sort(key=lambda e: (e.day1, e.accession))
        taken: set[int] = set()
        for j, later in enumerate(group):
            if later.day1 in taken:
                continue
            for earlier in group[:j]:
                if (
                    later.day1 - earlier.day1 <= window
                    and earlier.accession != later.accession
                    and len(set(earlier.owners) | set(later.owners)) >= 2
                ):
                    taken.add(later.day1)
                    result.append(later)
                    break
    result.sort(key=lambda e: (e.day1, e.symbol, e.accession))
    return result


def picks_matrix(events: list[Event], symbols, n_sessions: int) -> np.ndarray:
    """(D, S) bool, True at each event's (day 1, symbol); unknown symbols are ignored."""
    column = {s: i for i, s in enumerate(symbols)}
    picks = np.zeros((n_sessions, len(column)), bool)
    for event in events:
        c = column.get(event.symbol)
        if c is not None and 0 <= event.day1 < n_sessions:
            picks[event.day1, c] = True
    return picks

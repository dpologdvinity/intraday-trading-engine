"""Survivorship-free all-US universe: merge Tiingo, Massive and Alpha Vantage listings.

Data preparation only: nothing here reads prices or computes returns. The universe is every
US common stock listed at any time in a window (default 2010-01-01..2022-12-31), delisted
names included, built from three reference sources (see `docs/research/us-all-panel.md`):

* Tiingo `supported_tickers`: which tickers have price history, with exchange and the
  first and last date per row. It is the only source of prices, so a name Tiingo lacks is a
  coverage loss. A ticker reused by two companies has one row per company, but the price
  endpoint serves only the row that ends last (checked 2026-12-31 on MON, AAC, ACB).
* Massive reference tickers: security type (`CS`, `ETF`, `PFD`, `WARRANT`, ...), CIK, composite
  FIGI, primary exchange and delisting time. Massive writes class shares with a dot
  (`BRK.B`), preferreds as `ABRpA` and warrants as `AAC.WS`; Tiingo writes `BRK-B`,
  `ABR-P-A` and `AAC-WS`, so tickers are matched through `massive_keys`.
* Alpha Vantage `LISTING_STATUS`: point-in-time snapshots of the listed names (window start and
  each year end) and the delisted list, with names, exchanges, IPO and delisting dates.

`build_universe` is a pure function of the three parsed sources, so it is tested on small
synthetic lists. Every symbol it keeps gets a type, an exchange, IPO and delisting dates with
their sources, and flags for conflicts (ticker reuse, name changes, disagreeing dates). The
panel is the symbols whose type is `CS` or `unknown` (`in_panel`); everything else stays in the
file with the reason it was left out, so the filter is auditable.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path

import pyarrow.parquet as pq

from hft.ml import alphavantage, massive, tiingo
from hft.ml.wave2 import write_json_atomic

WINDOW = ("2010-01-01", "2022-12-31")
US_EXCHANGES = frozenset({"NYSE", "NASDAQ", "NYSE ARCA", "NYSE MKT", "AMEX", "BATS", "NYSE NAT"})
# Massive primary-exchange codes (ISO 10383 MIC) mapped to the names Tiingo and Alpha Vantage use.
MASSIVE_EXCHANGES = {
    "XNYS": "NYSE",
    "XNAS": "NASDAQ",
    "ARCX": "NYSE ARCA",
    "XASE": "NYSE MKT",
    "BATS": "BATS",
}
UNKNOWN = "unknown"
KEEP_TYPES = frozenset({"CS", UNKNOWN})  # common stock, or no evidence either way
ETF_TYPES = frozenset({"ETF", "ETN", "ETV", "ETS", "FUND"})
DELIST_TOLERANCE_DAYS = 10  # candidate delisting dates further apart than this are a conflict
OVERLAP_DAYS = 7  # two Tiingo rows overlapping by more than this are two listings at once
NAME_OVERLAP = 0.5  # share of the shorter name's words two names must share to count as alike
ACTIVE_MARGIN_DAYS = 30  # a Tiingo row ending this close to the list's last date is active
IPO_SLACK_DAYS = 30  # an IPO this long after the served row's start still belongs to its holder
SHADOW_MIN_DAYS = 60  # window days of an unserved row that make its history "hidden"
VERSION = 1

# Words that carry no identity: corporate forms, share-class words and filler.
_NOISE = frozenset(
    {
        *("INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LLC", "LP"),
        *("HOLDINGS", "HOLDING", "GROUP", "THE", "NEW", "CLASS", "A", "B", "C", "COM", "COMMON"),
        *("STOCK", "SHARES", "ORDINARY", "ADR", "NV", "SA", "AG", "TRUST", "SERIES", "ORD", "CL"),
    }
)
_TEST_TICKER = re.compile(r"^(?:A|C|N)?TEST(-[A-Z]+)?$")
_PREFERRED = re.compile(r"^.+(-P(-[A-Z]+)?(-CL)?|/P[A-Z]+)$")
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("test", _TEST_TICKER),
    ("retired", re.compile(r"-RETIRED-")),
    ("note", re.compile(r"[ ]")),  # bonds and notes carry their coupon after a space
    ("preferred", _PREFERRED),
    ("called", re.compile(r"^.+-CL$")),
    ("warrant", re.compile(r"^.+-WS(-[A-Z])?(-W)?$")),
    ("when_issued", re.compile(r"^.+-W(D|I)?$")),
    ("unit", re.compile(r"^.+-U(N)?$")),
    ("right", re.compile(r"^.+-R(T)?(-W)?$")),
)


# -- names -----------------------------------------------------------------------------------


def name_words(name: str) -> frozenset[str]:
    """Identity words of a company name: upper case, no punctuation, no corporate filler."""
    text = re.sub(r"[^A-Z0-9 ]", " ", name.upper().replace("&", " AND "))
    return frozenset(w for w in text.split() if w not in _NOISE)


def names_differ(first: str, second: str) -> bool:
    """True when two names share less than half of the shorter one's words.

    A name with no identity words (empty, or only filler) never differs: there is no evidence.
    """
    a, b = name_words(first), name_words(second)
    if not a or not b:
        return False
    return len(a & b) / min(len(a), len(b)) < NAME_OVERLAP


# -- ticker notation -------------------------------------------------------------------------


def massive_keys(ticker: str) -> list[str]:
    """Massive spellings of a Tiingo `ticker`, most likely first.

    `BRK-B` -> `BRK.B`; a preferred `ABR-P-A` -> `ABRpA` (and `ABR-P-A-CL` -> `ABRpA.CL`).
    """
    keys = [ticker, ticker.replace("-", ".")]
    preferred = re.fullmatch(r"(.+?)-P(?:-([A-Z]+?))?(-CL)?", ticker)
    if preferred:
        keys.append(f"{preferred[1]}p{preferred[2] or ''}" + (".CL" if preferred[3] else ""))
    return list(dict.fromkeys(keys))


def pattern_type(ticker: str, roots: Iterable[str] = ()) -> str | None:
    """Security kind implied by the spelling of a Tiingo `ticker`, or None.

    Only unambiguous forms count: test symbols, retired handles, bonds with a coupon,
    preferreds (`-P-A`), called issues, warrants (`-WS`), when-issued lines (`-W`), units
    (`-U`) and rights (`-R`). A five-letter ticker ending in U, W or R whose first four
    letters are a known ticker (in `roots`) is a SPAC unit, warrant or right.
    """
    for kind, pattern in _PATTERNS:
        if pattern.search(ticker):
            return kind
    if len(ticker) == 5 and ticker[-1] in "UWR" and ticker[:4] in roots:
        return {"U": "unit", "W": "warrant", "R": "right"}[ticker[-1]]
    return None


_NAME_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("note", re.compile(r"\d\s*%|\bNOTES\b|\bDEBENTURES?\b|\bNOTES? DUE\b")),
    ("preferred", re.compile(r"\bPREFERRED (STOCK|SHARES|SECURITIES)\b|\bPFD\b|\bDEPOSITARY SH")),
    ("warrant", re.compile(r"\bWARRANTS?\b|\bWTS?\b")),
    ("right", re.compile(r"\bRIGHTS? (EXP|TO)\b|\bRTS\b")),
    ("ETF", re.compile(r"\bETF\b|\bETN\b|\bEXCHANGE TRADED\b")),
    ("ADRC", re.compile(r"\bADR\b|\bADS\b|\bSPONSO(RED)?\b")),
)


def name_pattern_type(*names: str) -> str | None:
    """Security kind implied by a security's name (`6.0% Notes Due 2050`, `... WTS EXP ...`), or
    None. Used only when neither Massive nor the ticker spelling says what the security is."""
    for name in names:
        upper = name.upper()
        for kind, pattern in _NAME_PATTERNS:
            if pattern.search(upper):
                return kind
    return None


def decade(stamp: str | None) -> str:
    """`1980s`-style label of an ISO date, or `unknown`."""
    if not stamp or not stamp[:4].isdigit():
        return UNKNOWN
    return f"{int(stamp[:4]) // 10 * 10}s"


# -- source indexes --------------------------------------------------------------------------


def index_massive(
    records: Iterable[Mapping],
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Records by exact ticker and by upper-cased ticker (Massive keeps the case of suffixes)."""
    exact: dict[str, list[dict]] = {}
    upper: dict[str, list[dict]] = {}
    for record in records:
        exact.setdefault(record["ticker"], []).append(dict(record))
        upper.setdefault(record["ticker"].upper(), []).append(dict(record))
    return exact, upper


def find_massive(
    ticker: str, exact: Mapping[str, list[dict]], upper: Mapping[str, list[dict]]
) -> list[dict]:
    """Massive records for a Tiingo `ticker`: the first spelling that exists, else a unique
    case-insensitive match of the plain or dotted spelling (`ACPRW` finds `ACPrw`). Tickers
    differing only by case (`ADSW`, `ADSw`) never merge, and the preferred-share spelling
    (`ABRpA`) is matched exactly only, because its lower-case letter is the notation."""
    keys = massive_keys(ticker)
    for key in keys:
        if key in exact:
            return exact[key]
    for key in keys[:2]:
        candidates = upper.get(key.upper(), [])
        if len(candidates) == 1:
            return candidates
    return []


def relevant_to_window(record: Mapping, window: tuple[str, str]) -> bool:
    """A Massive record is usable for the window when it is active or delisted on/after its start."""
    stamp = str(record.get("delisted_utc") or "")[:10]
    return bool(record.get("active", True)) or not stamp or stamp >= window[0]


def index_alphavantage(
    snapshots: Mapping[str, Sequence[Mapping[str, str]]],
    delisted: Sequence[Mapping[str, str]],
) -> dict[str, dict]:
    """Per upper-case symbol: `snapshots` (date -> row, active) and `delisted` rows."""
    info: dict[str, dict] = {}
    for stamp in sorted(snapshots):
        for row in snapshots[stamp]:
            entry = info.setdefault(row["symbol"].upper(), {"snapshots": {}, "delisted": []})
            entry["snapshots"][stamp] = dict(row)
    for row in delisted:
        entry = info.setdefault(row["symbol"].upper(), {"snapshots": {}, "delisted": []})
        entry["delisted"].append(dict(row))
    return info


# -- one symbol ------------------------------------------------------------------------------


def _overlaps(start: str, end: str, window: tuple[str, str]) -> bool:
    return start <= window[1] and end >= window[0]


def _days_between(first: str, second: str) -> int:
    return abs((date.fromisoformat(first) - date.fromisoformat(second)).days)


def _rows_overlap(rows: Sequence[Mapping[str, str]]) -> bool:
    """True when any two rows overlap by more than `OVERLAP_DAYS` (two listings at once)."""
    ordered = sorted(rows, key=lambda r: (r["startDate"], r["endDate"]))
    for first, second in pairwise(ordered):
        if second["startDate"] <= first["endDate"]:
            overlap = _days_between(min(first["endDate"], second["endDate"]), second["startDate"])
            if overlap > OVERLAP_DAYS:
                return True
    return False


def _type_decision(
    massive_records: Sequence[Mapping],
    av_info: Mapping | None,
    pattern: str | None,
    name_kind: str | None,
) -> tuple[str, str, bool]:
    """`(type, source, conflict)`: Massive's code, else the ticker spelling, else Alpha
    Vantage's ETF label, else the security name, else `unknown`. When Massive gives several
    codes for a ticker, `CS` wins (the panel must not lose a common stock to a later unit)."""
    codes = Counter(r["type"] for r in massive_records if r.get("type"))
    av_assets = {
        row["assetType"]
        for row in (list(av_info["snapshots"].values()) + av_info["delisted"] if av_info else [])
    }
    if codes:
        chosen = "CS" if "CS" in codes else codes.most_common(1)[0][0]
        conflict = len(codes) > 1 or (
            (chosen == "CS" and av_assets == {"ETF"})
            or (chosen in ETF_TYPES and av_assets == {"Stock"})
        )
        return chosen, "massive", conflict
    if pattern:
        return pattern, "ticker_pattern", False
    if av_assets == {"ETF"}:
        return "ETF", "alphavantage", False
    if name_kind:
        return name_kind, "name_pattern", False
    return UNKNOWN, "none", False


def _delisting(
    served: Mapping[str, str],
    massive_records: Sequence[Mapping],
    av_info: Mapping | None,
    cutoff: str,
) -> dict:
    """Delisting evidence for the holder whose prices the ticker serves (`served` row).

    Candidate dates: Massive's `delisted_utc` of an inactive record, Alpha Vantage's
    `delistingDate`, and the served row's last date when it ended before `cutoff`. A date
    before the served row's start belongs to an earlier holder of the ticker: it is kept in
    `earlier_holder`, never chosen. The chosen date follows the order Massive, Alpha Vantage,
    Tiingo; while Tiingo still lists the served row as trading, only Massive can delist it (the
    Tiingo rows are then a stale tail). Returns `delisted`, `delisted_date`, `delisted_source`,
    `candidates`, `earlier_holder`, `conflict` (the sources disagree: dates more than
    `DELIST_TOLERANCE_DAYS` apart, an earlier holder, or a status that contradicts Tiingo's),
    `reuse` (the evidence points to two holders) and `reuse_likely` (an earlier holder's
    delisting predates the served row).
    """
    start, end = served["startDate"], served["endDate"]
    found: dict[str, str] = {}
    stamps = [
        str(r["delisted_utc"])[:10]
        for r in massive_records
        if not r.get("active", True) and r.get("delisted_utc")
    ]
    if stamps:
        found["massive"] = max(stamps)
    av_dates = [
        r["delistingDate"] for r in (av_info["delisted"] if av_info else []) if r["delistingDate"]
    ]
    if av_dates:
        found["alphavantage"] = max(av_dates)
    # Tiingo shows the served holder stopped trading when its last row is before the cutoff, or
    # when Massive or Alpha Vantage date the delisting within tolerance of that last row
    # (a delisting in the list's final weeks has no row-free tail yet to show it)
    agrees = any(
        day >= start and _days_between(day, end) <= DELIST_TOLERANCE_DAYS for day in found.values()
    )
    ended = (bool(cutoff) and end < cutoff) or agrees
    if ended:
        found["tiingo"] = end
    earlier = {source: day for source, day in found.items() if day < start}
    candidates = {source: day for source, day in found.items() if day >= start}
    massive_active = any(r.get("active", True) for r in massive_records)
    undated_inactive = any(
        not r.get("active", True) and not r.get("delisted_utc") for r in massive_records
    )
    chosen = None
    if ended or "massive" in candidates:
        chosen = next((s for s in ("massive", "alphavantage", "tiingo") if s in candidates), None)
    dates = list(candidates.values())
    spread = len(dates) > 1 and _days_between(min(dates), max(dates)) > DELIST_TOLERANCE_DAYS
    contradicts = (not ended and bool(candidates)) or (ended and massive_active)
    return {
        "delisted": chosen is not None or undated_inactive,
        "delisted_date": candidates[chosen] if chosen else None,
        "delisted_source": chosen or ("massive" if undated_inactive else None),
        "candidates": candidates,
        "earlier_holder": earlier,
        "conflict": spread or bool(earlier) or contradicts,
        "reuse": bool(earlier)
        or (ended and massive_active)
        or (not ended and bool(candidates) and "massive" not in candidates),
        "reuse_likely": bool(earlier),
    }


def _av_names(av_info: Mapping | None) -> list[list[str]]:
    """Distinct Alpha Vantage names in date order as `[first date seen, name]` pairs."""
    names: list[list[str]] = []
    if not av_info:
        return names
    for stamp in sorted(av_info["snapshots"]):
        name = av_info["snapshots"][stamp]["name"]
        if not names or names[-1][1] != name:
            names.append([stamp, name])
    return names


def _av_flags(av_info: Mapping | None) -> tuple[bool, bool]:
    """`(name_change, relisted)`: names differing across snapshots; a delisting followed by a
    later active snapshot (the symbol was given to another listing)."""
    if not av_info:
        return False, False
    names = [n for _, n in _av_names(av_info)]
    changed = any(names_differ(a, b) for i, a in enumerate(names) for b in names[i + 1 :])
    relisted = any(
        d["delistingDate"] and any(s > d["delistingDate"] for s in av_info["snapshots"])
        for d in av_info["delisted"]
    )
    return changed, relisted


def _av_us_listed(av_info: Mapping | None, window: tuple[str, str]) -> bool:
    """Alpha Vantage shows a US-exchange stock listing inside the window."""
    if not av_info:
        return False
    rows = list(av_info["snapshots"].values())
    rows += [
        r
        for r in av_info["delisted"]
        if _overlaps(r["ipoDate"] or "0000", r["delistingDate"] or "9999", window)
    ]
    return any(r["exchange"] in US_EXCHANGES and r["assetType"] == "Stock" for r in rows)


def _served_row(rows: Sequence[Mapping[str, str]]) -> Mapping[str, str]:
    """The Tiingo row the price endpoint serves: the one ending last (then starting last).

    Checked 2026-12-31 on reused tickers (MON, AAC, ACB): the endpoint returns only this
    row's history, never the earlier holder's. Rows of any asset type count, because an ETF
    that later took over a ticker serves its own prices (CA, EMC).
    """
    return max(rows, key=lambda r: (r["endDate"], r["startDate"]))


def _window_span(row: Mapping[str, str], window: tuple[str, str]) -> tuple[date, date] | None:
    """The part of a Tiingo row inside `window` as `(first, last)` dates, or None."""
    first, last = max(row["startDate"], window[0]), min(row["endDate"], window[1])
    if first > last:
        return None
    return date.fromisoformat(first), date.fromisoformat(last)


def shadowed_rows(
    in_window: Sequence[Mapping[str, str]], served: Mapping[str, str], window: tuple[str, str]
) -> list[Mapping[str, str]]:
    """Rows inside the window that the served row hides: at least `SHADOW_MIN_DAYS` of the
    row's window span lie outside the served row's dates (another company held the ticker)."""
    hidden = []
    for row in in_window:
        span = _window_span(row, window)
        if row is served or span is None:
            continue
        total = (span[1] - span[0]).days + 1
        cover = _window_span(
            {"startDate": served["startDate"], "endDate": served["endDate"]}, window
        )
        overlap = 0
        if cover is not None:
            first, last = max(span[0], cover[0]), min(span[1], cover[1])
            overlap = max(0, (last - first).days + 1)
        if total - overlap >= SHADOW_MIN_DAYS:
            hidden.append(row)
    return hidden


def build_symbol(
    ticker: str,
    tiingo_rows: Sequence[Mapping[str, str]],
    massive_records: Sequence[Mapping],
    av_info: Mapping | None,
    *,
    window: tuple[str, str],
    cutoff: str,
    roots: Iterable[str] = (),
    all_rows: Sequence[Mapping[str, str]] | None = None,
) -> dict | None:
    """Universe entry for one Tiingo `ticker`, or None when no source shows a US listing.

    `tiingo_rows` are the Stock/USD rows of the ticker, `all_rows` every row of any asset type
    (default: `tiingo_rows`) for the served-row rule, `massive_records` all Massive records
    found for it (window relevance is applied here), `av_info` its `index_alphavantage` entry.
    """
    in_window = [r for r in tiingo_rows if _overlaps(r["startDate"], r["endDate"], window)]
    if not in_window:
        return None
    relevant = [r for r in massive_records if relevant_to_window(r, window)]
    served = _served_row(all_rows if all_rows is not None else tiingo_rows)
    hidden = shadowed_rows(in_window, served, window)
    flags: list[str] = []
    if served["assetType"] != "Stock" or served["priceCurrency"] != "USD":
        flags.append("tiingo_serves_other_asset")
    if hidden:
        flags.append("tiingo_history_shadowed")
    if _window_span(served, window) is None:
        flags.append("tiingo_served_outside_window")

    tiingo_us = any(r["exchange"] in US_EXCHANGES or r["exchange"] == "" for r in in_window)
    # an active Massive record has no listing date (it may be a later listing that reuses the
    # ticker), so only a record delisted on or after the window start can rescue a name
    massive_us = any(
        MASSIVE_EXCHANGES.get(str(r.get("primary_exchange")))
        and r.get("type") == "CS"
        and not r.get("active", True)
        for r in relevant
    )
    av_us = _av_us_listed(av_info, window)
    if not (tiingo_us or av_us or massive_us):
        return None
    evidence = [
        name
        for name, ok in (("tiingo", tiingo_us), ("alphavantage", av_us), ("massive", massive_us))
        if ok
    ]
    if not tiingo_us:
        flags.append("listing_via_reference_sources")
    if all(r["exchange"] == "" for r in in_window):
        flags.append("exchange_blank")

    pattern = pattern_type(ticker, roots)
    av_latest = _av_names(av_info)[-1][1] if av_info and av_info["snapshots"] else ""
    massive_name = next((str(r["name"]) for r in relevant if r.get("name")), "")
    name_kind = name_pattern_type(massive_name, av_latest)
    kind, kind_source, type_conflict = _type_decision(relevant, av_info, pattern, name_kind)
    if type_conflict:
        flags.append("type_conflict")
    if kind == UNKNOWN:
        flags.append("type_unknown")
    if massive_records and not relevant:
        flags.append("massive_record_before_window")

    delist = _delisting(served, relevant, av_info, cutoff)
    if delist["conflict"]:
        flags.append("delist_date_conflict")

    name_changed, relisted = _av_flags(av_info)
    multi = len(in_window) > 1
    overlap = multi and _rows_overlap(in_window)
    av_names = _av_names(av_info)
    if multi:
        flags.append("tiingo_multi_row")
    if overlap:
        flags.append("tiingo_rows_overlap")
    if name_changed:
        flags.append("av_name_change")
    if relisted:
        flags.append("av_relisted")
    if massive_name and av_names and names_differ(massive_name, av_names[-1][1]):
        flags.append("massive_name_mismatch")
    if overlap or relisted or delist["reuse_likely"]:
        flags.append("ticker_reuse_likely")
    hints = {"tiingo_multi_row", "av_name_change", "av_relisted", "massive_name_mismatch"}
    if delist["reuse"] or hints & set(flags):
        flags.append("ticker_reuse_suspected")

    av_exchange = (
        av_info["snapshots"][max(av_info["snapshots"])]["exchange"]
        if av_info and av_info["snapshots"]
        else ""
    )
    massive_exchange = next(
        (
            MASSIVE_EXCHANGES[str(r["primary_exchange"])]
            for r in relevant
            if str(r.get("primary_exchange")) in MASSIVE_EXCHANGES
        ),
        "",
    )
    exchange = next(
        (x for x in (served["exchange"], av_exchange, massive_exchange) if x in US_EXCHANGES),
        served["exchange"],
    )
    av_ipos = sorted(
        {
            r["ipoDate"]
            for r in (list(av_info["snapshots"].values()) + av_info["delisted"] if av_info else [])
            if r["ipoDate"]
        }
    )
    # a reused ticker has one IPO date per holder: take the latest one not after the served
    # row's start, which is the holder whose prices the file contains
    limit = (date.fromisoformat(served["startDate"]) + timedelta(days=IPO_SLACK_DAYS)).isoformat()
    before = [d for d in av_ipos if d <= limit]
    av_ipo = max(before) if before else (av_ipos[0] if av_ipos else None)
    ipo_date, ipo_source = (av_ipo, "alphavantage") if av_ipo else (served["startDate"], "tiingo")
    cik = next((str(r["cik"]) for r in relevant if r.get("cik")), None)
    figi = next((str(r["composite_figi"]) for r in relevant if r.get("composite_figi")), None)

    entry: dict = {
        "name": massive_name or (av_names[-1][1] if av_names else ""),
        "exchange": exchange,
        "exchanges": {
            "tiingo": sorted({r["exchange"] for r in in_window}),
            "massive": sorted(
                {str(r["primary_exchange"]) for r in relevant if r.get("primary_exchange")}
            ),
            "alphavantage": sorted(
                {r["exchange"] for r in av_info["snapshots"].values()} if av_info else []
            ),
        },
        "type": kind,
        "type_source": kind_source,
        "massive_types": sorted({str(r["type"]) for r in relevant if r.get("type")}),
        "listing_evidence": evidence,
        "ipo_date": ipo_date,
        "ipo_source": ipo_source,
        "delisted": delist["delisted"],
        "delisted_date": delist["delisted_date"],
        "delisted_source": delist["delisted_source"],
        "delisting_candidates": delist["candidates"],
        "delisting_earlier_holder": delist["earlier_holder"],
        "tiingo_rows": [
            {"exchange": r["exchange"], "start": r["startDate"], "end": r["endDate"]}
            for r in sorted(in_window, key=lambda r: (r["startDate"], r["endDate"]))
        ],
        "tiingo_served": {
            "asset_type": served["assetType"],
            "exchange": served["exchange"],
            "start": served["startDate"],
            "end": served["endDate"],
        },
        "tiingo_shadowed": [
            {"exchange": r["exchange"], "start": r["startDate"], "end": r["endDate"]}
            for r in hidden
        ],
        "av_names": av_names,
        "av_snapshots": sorted(av_info["snapshots"]) if av_info else [],
        "flags": sorted(flags),
        "in_panel": kind in KEEP_TYPES,
    }
    if cik:
        entry["cik"] = cik
    if figi:
        entry["composite_figi"] = figi
    if massive_name:
        entry["massive_name"] = massive_name
    if kind not in KEEP_TYPES:
        entry["excluded"] = f"type:{kind}"
    elif "tiingo_serves_other_asset" in flags:
        # the price endpoint would return an ETF's or fund's prices under this ticker
        entry["in_panel"] = False
        entry["excluded"] = "served_other_asset"
    return entry


# -- the universe ----------------------------------------------------------------------------


def _latest_end_cutoff(rows: Iterable[Mapping[str, str]]) -> str:
    """Tiingo rows ending before this date are delisted (30 days before the list's last date)."""
    ends = [r["endDate"] for r in rows if r["endDate"]]
    if not ends:
        return ""
    return (date.fromisoformat(max(ends)) - timedelta(days=ACTIVE_MARGIN_DAYS)).isoformat()


def build_universe(
    tiingo_rows: Sequence[Mapping[str, str]],
    massive_records: Sequence[Mapping],
    av_snapshots: Mapping[str, Sequence[Mapping[str, str]]],
    av_delisted: Sequence[Mapping[str, str]],
    *,
    window: tuple[str, str] = WINDOW,
) -> dict:
    """Merge the three sources into `{version, window, counts, symbols}` (pure, deterministic).

    A ticker enters when Tiingo has a Stock/USD row overlapping `window` AND a source shows a
    US listing: a US exchange on the Tiingo row (or none at all), a US-exchange stock in an
    Alpha Vantage snapshot or delisted row, or a Massive common-stock record on a US exchange.
    The last two rescue names Tiingo now labels OTC after a delisting from an exchange.
    Tickers Tiingo does not list cannot be downloaded and are only counted in the snapshot
    coverage. `symbols` maps upper-case Tiingo tickers to `build_symbol` entries.
    """
    dated_rows = [r for r in tiingo_rows if r["startDate"] and r["endDate"]]
    stock_rows = [
        r for r in dated_rows if r["assetType"] == "Stock" and r["priceCurrency"] == "USD"
    ]
    cutoff = _latest_end_cutoff(dated_rows)
    by_ticker: dict[str, list[Mapping[str, str]]] = {}
    for row in stock_rows:
        by_ticker.setdefault(row["ticker"].upper(), []).append(row)
    every_row: dict[str, list[Mapping[str, str]]] = {}
    for row in dated_rows:
        if row["ticker"].upper() in by_ticker:
            every_row.setdefault(row["ticker"].upper(), []).append(row)
    exact, upper = index_massive(massive_records)
    av_index = index_alphavantage(av_snapshots, av_delisted)
    roots = frozenset(by_ticker)
    symbols: dict[str, dict] = {}
    for ticker in sorted(by_ticker):
        entry = build_symbol(
            ticker,
            by_ticker[ticker],
            find_massive(ticker, exact, upper),
            av_index.get(ticker),
            window=window,
            cutoff=cutoff,
            roots=roots,
            all_rows=every_row[ticker],
        )
        if entry is None:
            continue
        if not tiingo.SYMBOL_PATTERN.match(ticker) and entry["in_panel"]:
            entry["in_panel"] = False
            entry["excluded"] = "invalid_symbol"
            entry["flags"] = sorted([*entry["flags"], "invalid_symbol"])
        symbols[ticker] = entry
    in_window_tickers = {
        t
        for t, rows in by_ticker.items()
        if any(_overlaps(r["startDate"], r["endDate"], window) for r in rows)
    }
    counts = summarize(symbols, window)
    counts["tiingo"] = {
        "rows": len(tiingo_rows),
        "rows_without_dates": len(tiingo_rows) - len(dated_rows),
        "stock_usd_rows": len(stock_rows),
        "stock_usd_tickers": len(by_ticker),
        "tickers_in_window": len(in_window_tickers),
        "tickers_not_us_listed": len(in_window_tickers) - len(symbols),
    }
    counts["av_snapshot_coverage"] = snapshot_coverage(av_snapshots, symbols, by_ticker)
    counts["massive_delisted_coverage"] = massive_delisted_coverage(
        massive_records, by_ticker, symbols, window
    )
    return {"version": VERSION, "window": list(window), "counts": counts, "symbols": symbols}


def summarize(symbols: Mapping[str, Mapping], window: tuple[str, str] = WINDOW) -> dict:
    """Counts of a universe: types, exclusions, and for the panel exchange, listing decade,
    delisting status, flags, and the sources that decided type and listing."""
    panel = [e for e in symbols.values() if e["in_panel"]]
    window_end = window[1]
    dated = [e["delisted_date"] for e in panel if e["delisted"] and e["delisted_date"]]
    delisted = sum(1 for e in panel if e["delisted"])
    return {
        "universe": len(symbols),
        "panel": len(panel),
        "universe_by_type": dict(Counter(e["type"] for e in symbols.values()).most_common()),
        "excluded_by_reason": dict(
            Counter(e["excluded"] for e in symbols.values() if not e["in_panel"]).most_common()
        ),
        "panel_by_exchange": dict(Counter(e["exchange"] or "blank" for e in panel).most_common()),
        "panel_by_type": dict(Counter(e["type"] for e in panel).most_common()),
        "panel_by_decade": dict(sorted(Counter(decade(e["ipo_date"]) for e in panel).items())),
        "panel_delisted": {
            "delisted": delisted,
            "share": round(delisted / len(panel), 4) if panel else 0.0,
            "by_window_end": sum(1 for d in dated if d <= window_end),
            "after_window": sum(1 for d in dated if d > window_end),
            "no_date": delisted - len(dated),
            "active": len(panel) - delisted,
        },
        "panel_type_source": dict(Counter(e["type_source"] for e in panel).most_common()),
        "panel_listing_evidence": dict(
            Counter("+".join(e["listing_evidence"]) for e in panel).most_common()
        ),
        "flags": dict(Counter(f for e in symbols.values() for f in e["flags"]).most_common()),
        "panel_flags": dict(Counter(f for e in panel for f in e["flags"]).most_common()),
    }


def snapshot_coverage(
    snapshots: Mapping[str, Sequence[Mapping[str, str]]],
    symbols: Mapping[str, Mapping],
    tiingo_by_ticker: Mapping[str, Sequence[Mapping[str, str]]],
) -> dict[str, dict[str, int]]:
    """For each Alpha Vantage snapshot, how many US-exchange stocks the panel holds.

    `stocks` counts snapshot rows typed Stock on a US exchange; `in_panel` those in the panel;
    `excluded` those in the universe but not the panel (preferreds, warrants, ...); `no_tiingo_ticker`
    those Tiingo has no Stock/USD row for; `no_universe_entry` the rest (a Tiingo ticker exists
    but has no row in the window or no US-listing evidence).
    """
    report: dict[str, dict[str, int]] = {}
    for stamp in sorted(snapshots):
        row_counts = Counter({"stocks": 0})
        for row in snapshots[stamp]:
            if row["assetType"] != "Stock" or row["exchange"] not in US_EXCHANGES:
                continue
            symbol = row["symbol"].upper()
            row_counts["stocks"] += 1
            if symbol in symbols:
                row_counts["in_panel" if symbols[symbol]["in_panel"] else "excluded"] += 1
            elif symbol not in tiingo_by_ticker:
                row_counts["no_tiingo_ticker"] += 1
            else:
                row_counts["no_universe_entry"] += 1
        report[stamp] = {
            key: row_counts.get(key, 0)
            for key in ("stocks", "in_panel", "excluded", "no_tiingo_ticker", "no_universe_entry")
        }
    return report


def massive_delisted_coverage(
    massive_records: Iterable[Mapping],
    stock_tickers: Iterable[str],
    symbols: Mapping[str, Mapping],
    window: tuple[str, str] = WINDOW,
) -> dict[str, dict[str, int]]:
    """By delisting year: Massive common-stock records delisted inside the window on a US
    exchange, how many have a Tiingo Stock/USD ticker, and how many are in the panel.

    The gap is the honest size of what Tiingo cannot supply. It overstates the loss: a
    ticker change (the history then sits under the new ticker), a closed-end fund that
    Massive types `CS`, a SPAC shell and a when-issued line also count as missing. Tickers
    match Tiingo's spelling (`.` becomes `-`); lower-case suffixes (`AANw`) never match.
    """
    tickers = set(stock_tickers)
    report: dict[str, Counter] = {}
    for record in massive_records:
        stamp = str(record.get("delisted_utc") or "")[:10]
        if (
            record.get("type") != "CS"
            or record.get("active", True)
            or not window[0] <= stamp <= window[1]
            or str(record.get("primary_exchange")) not in MASSIVE_EXCHANGES
        ):
            continue
        key = str(record["ticker"]).upper().replace(".", "-")
        row = report.setdefault(stamp[:4], Counter())
        row["records"] += 1
        row["with_tiingo_ticker"] += key in tickers
        row["in_panel"] += bool(symbols.get(key, {}).get("in_panel"))
    return {
        year: {k: row[k] for k in ("records", "with_tiingo_ticker", "in_panel")}
        for year, row in sorted(report.items())
    }


def panel_symbols(universe: Mapping) -> list[str]:
    """Sorted tickers to download: the universe entries with `in_panel` set."""
    return sorted(t for t, e in universe["symbols"].items() if e["in_panel"])


# -- cache IO --------------------------------------------------------------------------------


def _manifest(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def build_from_caches(
    tiingo_dir: Path,
    massive_dir: Path,
    av_dir: Path,
    *,
    window: tuple[str, str] = WINDOW,
) -> dict:
    """Read the three cached sources and return the universe with provenance and build time.

    `tiingo_dir` holds `supported_tickers.parquet` (and its `.json` sidecar), `massive_dir` the
    final ticker lists, `av_dir` the listing CSVs. Raises `FileNotFoundError` when a source
    is missing, so a partial pull never yields a partial universe.
    """
    tiingo_dir, massive_dir, av_dir = Path(tiingo_dir), Path(massive_dir), Path(av_dir)
    table = pq.read_table(tiingo_dir / "supported_tickers.parquet")
    rows = table.to_pylist()
    records = massive.load_records(massive_dir)
    snapshots, delisted = alphavantage.load_snapshots(av_dir)
    if not snapshots or not delisted:
        raise FileNotFoundError(f"no Alpha Vantage listing files in {av_dir}")
    universe = build_universe(rows, records, snapshots, delisted, window=window)
    universe["built_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    universe["sources"] = {
        "tiingo": _manifest(tiingo_dir / "supported_tickers.json"),
        "massive": _manifest(massive_dir / "manifest.json"),
        "alphavantage": _manifest(av_dir / "manifest.json"),
    }
    return universe


def write_universe(path: Path, universe: Mapping) -> None:
    """Write the universe as JSON, atomically (sorted keys, so a rebuild diffs cleanly)."""
    write_json_atomic(Path(path), universe, indent=1, sort_keys=True)


def read_universe(path: Path) -> dict:
    """The saved universe; raises `ValueError` for a file of another version."""
    universe = json.loads(Path(path).read_text())
    if universe.get("version") != VERSION:
        raise ValueError(f"{path} is universe version {universe.get('version')}, want {VERSION}")
    return universe

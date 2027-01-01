"""Earnings-drift event pipeline: SEC filings and surprises to (day, name) pick matrices.

Definitions (pre-registration docs/specs/2026-12-28-earnings-drift-broad-preregistration.md):

* Event time t is the SEC acceptance time of the filing.
* Day 0 is the first session whose close is strictly after t. Entry is the open of day 1,
  the session after day 0, so the entry price is never known at t.
* Example 1: a 10:00 ET acceptance makes that session day 0 and the next open the entry.
* Example 2: a 16:30 ET acceptance makes the next session day 0 and the open after it the
  entry. A Friday 20:30Z acceptance has day 0 on Monday.

Pick matrices are boolean (D, S) arrays on `bars`; same-name, same-row duplicates collapse.
Picks whose day 1 falls past the last session are dropped, and filings for names not in
`bars.symbols` are skipped and counted. Evaluation reads only development years.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa

from ..ideas.signals import Bars
from .download import load_calendar
from .earnings import REPORT_FORMS, earnings_8k, first_close_after
from .earnings_sue import SueEvent
from .hold21 import cohort_series, hold_matrices, holding_series
from .wave2 import FoldResult

DEV_YEARS = tuple(range(2016, 2023))
DEV_END = "2022-12-31"
DAY_NS = 86_400 * 10**9
FALLBACK_10Q_NS = 21 * 3600 * 10**9  # 21:00 UTC on the filing date, when the 10-Q row is absent


class Sessions(NamedTuple):
    """Session dates and open/close nanoseconds aligned to `bars.dates`."""

    dates: np.ndarray
    open_ns: np.ndarray
    close_ns: np.ndarray


def load_sessions(calendar_root: Path, bars: Bars) -> Sessions:
    """Calendar windows of every date in `bars`; raises if a bar date has no session."""
    by_id = {w.session_id: w for w in load_calendar(calendar_root)}
    missing = [d for d in bars.dates if str(d) not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} bar dates missing from the calendar, e.g. {missing[0]}")
    windows = [by_id[str(d)] for d in bars.dates]
    return Sessions(
        np.asarray(bars.dates),
        np.array([w.open_ns for w in windows], np.int64),
        np.array([w.close_ns for w in windows], np.int64),
    )


def resolve_sessions(calendar_root: Path, root: Path, bars):
    """Sessions from `calendar_root` (the spec's `data/ml/calendar.json`).

    When `root` has its own calendar.json, the two must agree on every date of `bars`
    (dates, opens and closes); otherwise ValueError names the first difference.
    """
    sessions = load_sessions(calendar_root, bars)
    if (root / "calendar.json").exists() and root.resolve() != calendar_root.resolve():
        other = load_sessions(root, bars)
        for field in sessions._fields:
            a, b = getattr(sessions, field), getattr(other, field)
            if not np.array_equal(a, b):
                first = int(np.flatnonzero(a != b)[0])
                raise ValueError(
                    f"calendar mismatch between {calendar_root} and {root} in {field} at "
                    f"{sessions.dates[first]}: {a[first]} != {b[first]}"
                )
    return sessions


def day0_index(acceptance_ns: int, sessions: Sessions) -> int | None:
    """Row of day 0 (first close strictly after `acceptance_ns`); None past the data."""
    return first_close_after(int(acceptance_ns), sessions.close_ns)


def _count(counters: dict | None, key: str, n: int = 1) -> None:
    if counters is not None:
        counters[key] = counters.get(key, 0) + n


def _events(table: pa.Table):
    """(symbol, accession, acceptance_ns) of the 8-K rows."""
    t = earnings_8k(table).to_pydict()
    return zip(t["symbol"], t["accession"], t["acceptance_ns"], strict=True)


def announcement_returns(
    filings: pa.Table, bars: Bars, sessions: Sessions, counters: dict | None = None
) -> np.ndarray:
    """(D, S) NaN except at each event's day 0: its close-to-close return minus the
    equal-weight mean of that return over names with both closes finite."""
    closes = np.asarray(bars.closes, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = np.full_like(closes, np.nan)
        ret[1:] = closes[1:] / closes[:-1] - 1.0
    ret[~np.isfinite(ret)] = np.nan
    finite = np.isfinite(ret)
    mean = np.where(
        finite.any(axis=1), np.nansum(ret, axis=1) / np.maximum(finite.sum(1), 1), np.nan
    )
    col = {s: i for i, s in enumerate(bars.symbols)}
    out = np.full_like(closes, np.nan)
    for symbol, _, ns in _events(filings):
        if symbol not in col:
            _count(counters, "skipped_symbols")
            continue
        d0 = day0_index(ns, sessions)
        if d0 is None or d0 < 1:
            _count(counters, "no_day0")
            continue
        out[d0, col[symbol]] = ret[d0, col[symbol]] - mean[d0]
    return out


def rule_a_picks(ann: np.ndarray, threshold: float) -> np.ndarray:
    """(D, S) bool: True at row day0 + 1 where the announcement return exceeds `threshold`."""
    ann = np.asarray(ann, float)
    with np.errstate(invalid="ignore"):
        hit = ann > threshold
    picks = np.zeros(ann.shape, bool)
    picks[1:] = hit[:-1]  # row d0 + 1; a hit on the last row has no entry and is dropped
    return picks


def _mark(picks: np.ndarray, d0: int, column: int) -> None:
    if d0 + 1 < picks.shape[0]:
        picks[d0 + 1, column] = True


def rule_b_picks(
    sue: dict[str, list[SueEvent]],
    filings: pa.Table,
    bars: Bars,
    sessions: Sessions,
    z_min: float,
    *,
    entry: str = "8k",
    counters: dict | None = None,
) -> np.ndarray:
    """(D, S) bool picks of the SUE rule at day 0 + 1 for events with `z > z_min`.

    `entry="8k"`: t is the acceptance of the name's first Item 2.02 8-K accepted after the
    quarter `end` (midnight UTC) and before the SUE filing's `filed_ns` + 1 day; an event
    with no such 8-K makes no trade (counted). `entry="10q"`: t is the 10-Q acceptance
    found by accession among the 10-Q/10-K rows, else `filed_ns` + 21 h (counted).
    """
    if entry not in ("8k", "10q"):
        raise ValueError(f"unknown entry {entry!r}")
    col = {s: i for i, s in enumerate(bars.symbols)}
    eight_k: dict[str, list[int]] = defaultdict(list)
    for symbol, _, ns in _events(filings):
        eight_k[symbol].append(ns)
    for times in eight_k.values():
        times.sort()
    reports: dict[str, int] = {}
    t = filings.to_pydict()
    for acc, form, ns in zip(t["accession"], t["form"], t["acceptance_ns"], strict=True):
        if form in REPORT_FORMS:
            reports[acc] = ns
    picks = np.zeros((len(bars.dates), len(bars.symbols)), bool)
    for symbol, events in sue.items():
        if symbol not in col:
            _count(counters, "skipped_symbols", len(events))
            continue
        for ev in events:
            if not ev.z > z_min:
                continue
            if entry == "10q":
                ns = reports.get(ev.accession)
                if ns is None:
                    ns = ev.filed_ns + FALLBACK_10Q_NS
                    _count(counters, "fallback_10q")
            else:
                start = int(np.datetime64(ev.end, "ns").astype(np.int64))
                stop = ev.filed_ns + DAY_NS
                ns = next((x for x in eight_k.get(symbol, ()) if start < x < stop), None)
                if ns is None:
                    _count(counters, "no_8k_match")
                    continue
            d0 = day0_index(ns, sessions)
            if d0 is None:
                _count(counters, "no_day0")
                continue
            _mark(picks, d0, col[symbol])
    return picks


def control_picks(
    filings: pa.Table, bars: Bars, sessions: Sessions, counters: dict | None = None
) -> np.ndarray:
    """(D, S) bool: every 8-K event at day 0 + 1 regardless of surprise."""
    col = {s: i for i, s in enumerate(bars.symbols)}
    picks = np.zeros((len(bars.dates), len(bars.symbols)), bool)
    for symbol, _, ns in _events(filings):
        if symbol not in col:
            _count(counters, "skipped_symbols")
            continue
        d0 = day0_index(ns, sessions)
        if d0 is None:
            _count(counters, "no_day0")
            continue
        _mark(picks, d0, col[symbol])
    return picks


def evaluate_variant(
    bars: Bars,
    half_spreads: np.ndarray,
    picks: np.ndarray,
    *,
    hold: int,
    universe: np.ndarray | None = None,
    years: Sequence[int] = DEV_YEARS,
) -> tuple[dict[int, FoldResult], np.ndarray, np.ndarray]:
    """One `FoldResult` per fold year in `years` (default the development years 2016-2022;
    years without sessions are skipped), pooled daily series and dates. Entries are rows of
    the year; exits may read the next year's opens. A longer panel (`hft.ml.long_history`)
    passes earlier calendar years; every year must still end by 2022-12-31.

    `universe` (D, S) bool, when given, restricts the cost-free holding benchmark to the
    names in it on each entry date (the point-in-time universe of
    `hft.ml.membership.pit_mask`); None holds every valid name, as before. It does not
    filter `picks`: callers mask those themselves (`picks & universe`).

    Raises ValueError unless `bars` end by 2022-12-31 (development bars only), so no exit
    reads a reserved open. `active` marks rows with a pick that has a finite net. `extra`
    holds `trades`, `late_exits` (picks whose exit open falls past the last session) and `untradable`
    (other picks with a missing open or cost).
    """
    if len(bars.dates) and str(bars.dates[-1]) > DEV_END:
        raise ValueError(
            f"development bars only: last date {bars.dates[-1]} is after {DEV_END}; "
            "later opens are reserved and must not price a development exit"
        )
    picks = np.asarray(picks, bool)
    h1 = hold_matrices(bars, half_spreads, hold=hold)
    h3 = hold_matrices(bars, half_spreads, hold=hold, multiple=3.0)
    if universe is None:
        base = holding_series(h1)
    else:
        universe = np.asarray(universe, bool)
        if universe.shape != picks.shape:
            raise ValueError("universe must have the picks' (D, S) shape")
        base = cohort_series(h1.gross, h1.valid & universe)
    daily_all = cohort_series(h1.net, picks)
    net3_all = cohort_series(h3.net, picks)
    if any(int(y) > int(DEV_END[:4]) for y in years):
        raise ValueError(f"fold years must end by {DEV_END[:4]}: {sorted(years)}")
    row_years = np.array([int(str(d)[:4]) for d in bars.dates])
    rows_total = len(row_years)
    folds: dict[int, FoldResult] = {}
    for year in years:
        rows = np.flatnonzero(row_years == year)
        if rows.size == 0:
            continue
        used = picks[rows] & np.isfinite(h1.net[rows])
        unused = picks[rows] & ~np.isfinite(h1.net[rows])
        late = int(unused[rows + hold >= rows_total].sum())
        folds[year] = FoldResult(
            daily=daily_all[rows],
            holding=base[rows],
            trades=h1.net[rows][used],
            net_3x=net3_all[rows],
            active=used.any(axis=1),
            extra={
                "trades": int(used.sum()),
                "late_exits": late,
                "untradable": int(unused.sum()) - late,
            },
        )
    dates = (
        np.concatenate([np.asarray(bars.dates)[row_years == y] for y in folds])
        if folds
        else (np.empty(0, str))
    )
    daily = np.concatenate([f.daily for f in folds.values()]) if folds else np.empty(0)
    return folds, daily, dates


def tercile_report(values_by_event: np.ndarray, excess_by_event: np.ndarray) -> dict:
    """Tercile edges of `values_by_event` and the mean excess (bp) and count of each tercile.

    Pairs with a non-finite value or excess are dropped. Lowest tercile first.
    """
    v = np.asarray(values_by_event, float)
    x = np.asarray(excess_by_event, float)
    keep = np.isfinite(v) & np.isfinite(x)
    v, x = v[keep], x[keep]
    if v.size == 0:
        return {"edges": [], "mean_excess_bp": [], "counts": []}
    lo, hi = (float(e) for e in np.quantile(v, [1 / 3, 2 / 3]))
    groups = [v <= lo, (v > lo) & (v <= hi), v > hi]
    return {
        "edges": [lo, hi],
        "mean_excess_bp": [float(x[g].mean() * 1e4) if g.any() else float("nan") for g in groups],
        "counts": [int(g.sum()) for g in groups],
    }

"""Net share issuance: shares-outstanding series from SEC companyfacts and the issuance score.

Implements docs/specs/2026-12-31-idea-sprint-2-preregistration.md, "Family D".

Source facts (companyfacts, unit ``shares``, forms exactly ``10-Q`` or ``10-K``; amendments
and every other form are ignored):

- primary: ``dei:EntityCommonStockSharesOutstanding`` (the cover-page count; its ``end`` is
  the cover date, shortly before the filing);
- fallback: ``us-gaap:CommonStockSharesOutstanding`` (balance-sheet date), added for a period
  only when no cover-page fact has an ``end`` within 45 days of it. The spec does not say
  whether the fallback is per name or per period; per period keeps coverage when a name's
  cover-page tagging starts late. Both choices are disclosed in the results.

First-filed rule: for each source and period ``end`` the value with the smallest
``(filed, accession)`` wins; restated or re-reported values in later filings are never used.

Split adjustment (`split_adjust`): walking the series by ``end``, a ratio of consecutive
values above 1.5 or below 0.67 is a split when the bars' adjustment factor (raw close over
adjusted close, `hft.ml.prices`) fell by a matching ratio between the two dates, i.e.
``factor(previous date) / factor(this date)`` is within 10% of the share ratio. "The dates"
are the period ends; when they do not match, the filing dates are tried (a split between a
balance-sheet date and its filing shows in the filing's restated count, e.g. GOOGL 2022). All earlier
values are then multiplied by that factor ratio. Any other large ratio is a real change and
is kept (and counted); one that cannot be checked (no factor on a date) is counted apart.

Point-in-time use (`issuance_matrix`): a fact is usable from the second session after its
``filed`` date (`hft.ml.fundamentals.usable_index`). The score at session d uses the latest
usable value (by ``end``) and the usable value whose ``end`` is 365 days earlier (+/- 45
days, the closest one):

    score = -(latest / year_ago - 1)

so repurchasers rank highest. A name without a year-ago value is NaN (unranked), and so is
one whose latest ``end`` is more than 548 days before the session (the fundamentals
staleness cap; the spec is silent, a name that stopped filing must not keep a score).
"""

import math
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import date
from typing import NamedTuple

import numpy as np

from hft.ml.fundamentals import usable_index

SINCE = date(2012, 1, 1)
FORMS = frozenset({"10-Q", "10-K"})
SPLIT_UP = 1.5
SPLIT_DOWN = 0.67
SPLIT_TOLERANCE = 0.10
YEAR_DAYS = 365
YEAR_WINDOW = 45
FALLBACK_WINDOW = 45
MAX_AGE_DAYS = 548


class SharesFact(NamedTuple):
    """One shares-outstanding count: period `end`, `filed` date, `val` and its source."""

    end: str
    filed: str
    val: float
    source: str  # "dei" or "gaap"
    accession: str = ""


def _day(text: str) -> date:
    return date.fromisoformat(text[:10])


def _first_filed(rows: list[dict], source: str, since: date) -> list[SharesFact]:
    """Qualifying rows reduced to the first-filed value per period end."""
    best: dict[str, SharesFact] = {}
    for row in rows:
        try:
            val = float(row["val"])
            end, filed, accn = row["end"], row["filed"], row["accn"]
        except (KeyError, TypeError, ValueError):
            continue
        if row.get("form") not in FORMS or not (math.isfinite(val) and val > 0):
            continue
        if not filed or not accn or _day(end) < since:
            continue
        fact = SharesFact(end, filed, val, source, accn)
        old = best.get(end)
        if old is None or (fact.filed, fact.accession) < (old.filed, old.accession):
            best[end] = fact
    return list(best.values())


def shares_facts(payload: dict, *, since: date = SINCE) -> list[SharesFact]:
    """Shares-outstanding facts of one companyfacts payload, sorted by `end`.

    Cover-page facts first; balance-sheet facts only where no cover-page `end` lies within
    `FALLBACK_WINDOW` days. See the module docstring for the first-filed rule.
    """
    facts = payload.get("facts") or {}

    def rows(taxonomy: str, concept: str) -> list[dict]:
        return ((facts.get(taxonomy) or {}).get(concept) or {}).get("units", {}).get("shares", [])

    primary = _first_filed(rows("dei", "EntityCommonStockSharesOutstanding"), "dei", since)
    ends = [_day(f.end).toordinal() for f in primary]
    out = list(primary)
    for fact in _first_filed(rows("us-gaap", "CommonStockSharesOutstanding"), "gaap", since):
        ordinal = _day(fact.end).toordinal()
        if not any(abs(ordinal - e) <= FALLBACK_WINDOW for e in ends):
            out.append(fact)
    return sorted(out, key=lambda f: (f.end, f.filed, f.accession))


class SplitStats(NamedTuple):
    """Large consecutive ratios met by `split_adjust`."""

    adjusted: int  # matched a factor change: earlier values rescaled
    kept: int  # large ratio, factor did not match: kept as a real change
    unverified: int  # large ratio, a factor was missing: kept
    extreme: int = 0  # of `kept`: ratio above 20 or below 0.05 (almost surely unit errors)


def split_adjust(
    facts: list[SharesFact], factor_at: Callable[[str], float]
) -> tuple[list[SharesFact], SplitStats]:
    """Rescale values before a verified split; `factor_at(date)` is the bars' factor or NaN.

    Facts must be sorted by `end`. Returns new facts (same order) and the event counts.
    """
    scale = [1.0] * len(facts)
    adjusted = kept = unverified = extreme = 0
    running = 1.0
    # Walk from the newest pair back so an early value carries every later split.
    for i in range(len(facts) - 1, 0, -1):
        ratio = facts[i].val / facts[i - 1].val
        scale[i] = running
        if SPLIT_DOWN <= ratio <= SPLIT_UP:
            continue
        changes = []
        for first, second in (
            (facts[i - 1].end, facts[i].end),
            (facts[i - 1].filed, facts[i].filed),
        ):
            before, after = factor_at(first), factor_at(second)
            if math.isfinite(before) and math.isfinite(after) and before > 0 and after > 0:
                changes.append(before / after)
        if not changes:
            unverified += 1
            continue
        match = [c for c in changes if abs(ratio / c - 1.0) <= SPLIT_TOLERANCE]
        if match:
            running *= match[0]
            adjusted += 1
        else:
            kept += 1
            extreme += ratio > 20 or ratio < 0.05
    if facts:
        scale[0] = running
    out = [f._replace(val=f.val * s) for f, s in zip(facts, scale, strict=True)]
    return out, SplitStats(adjusted, kept, unverified, extreme)


def has_year_pair(facts: list[SharesFact]) -> bool:
    """True when some fact has an earlier one 365 +/- 45 days before it."""
    ends = [_day(f.end).toordinal() for f in facts]
    return any(
        any(abs(e - o - YEAR_DAYS) <= YEAR_WINDOW for o in ends[:i]) for i, e in enumerate(ends)
    )


def symbol_ciks(filings) -> dict[str, list[int]]:
    """CIKs seen per symbol in a filings table, most frequent first."""
    seen: dict[str, Counter] = defaultdict(Counter)
    rows = filings.select(["symbol", "cik"]).to_pydict()
    for symbol, cik in zip(rows["symbol"], rows["cik"], strict=True):
        seen[symbol][cik] += 1
    return {s: [c for c, _ in n.most_common()] for s, n in seen.items()}


def issuance_matrix(
    series: dict[str, list[SharesFact]],
    symbols: tuple[str, ...],
    dates: np.ndarray,
    *,
    max_age_days: int = MAX_AGE_DAYS,
) -> np.ndarray:
    """(D, S) point-in-time issuance score (higher = more buyback); NaN when unranked."""
    out = np.full((len(dates), len(symbols)), np.nan)
    session_days = np.array([_day(str(d)).toordinal() for d in dates])
    for col, symbol in enumerate(symbols):
        entries = []  # (usable index, end ordinal, value)
        for fact in series.get(symbol, []):
            index = usable_index(fact.filed, dates)
            if index is not None:
                entries.append((index, _day(fact.end).toordinal(), fact.val))
        starts = sorted({e[0] for e in entries})
        for pos, start in enumerate(starts):
            stop = starts[pos + 1] if pos + 1 < len(starts) else len(dates)
            usable = [e for e in entries if e[0] <= start]
            _, end_ord, latest = max(usable, key=lambda e: e[1])
            cands = [
                e
                for e in usable
                if abs((end_ord - e[1]) - YEAR_DAYS) <= YEAR_WINDOW and e[1] < end_ord
            ]
            if not cands:
                continue
            _, _, ago = min(cands, key=lambda e: (abs((end_ord - e[1]) - YEAR_DAYS), e[1]))
            score = -(latest / ago - 1.0)
            fresh = session_days[start:stop] - end_ord <= max_age_days
            out[start:stop, col] = np.where(fresh, score, np.nan)
    return out

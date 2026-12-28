"""Annual 10-K facts and a fiscal-year table built from SEC companyfacts payloads.

Rules (pre-registered in docs/specs/2026-12-28-fundamentals-factors-preregistration.md):

- Only rows with form exactly ``10-K`` and unit ``USD`` count (no 10-K/A, 10-Q, 20-F, S-1).
- Flows (revenue, cost of revenue, gross profit, net income, operating cash flow) need a
  350-380 day span; instants (assets) carry no ``start``. Facts are keyed on their period
  ``end`` date, never on ``fy``/``fp``. Rows with ``end`` before ``since`` are dropped.
- Alias order: per concept the aliases in ``CONCEPTS`` are tried in order, resolved per
  representative filing: each fiscal year takes the first alias that has a qualifying fact for
  that fiscal end in its own accession (filers switched revenue tags in 2018).
- Fiscal ends within 10 days of each other (52/53-week calendars) are one fiscal year.
- The representative filing of a fiscal year is the earliest 10-K (by ``filed``, then
  accession) whose latest annual period end, across all concepts in that accession, falls in
  that fiscal year. Every concept value comes from that accession only. A concept absent from
  it is NaN: no imputation from other filings, and restatements are never used.
- ``prior_assets`` is the same accession's assets instant about 365 days earlier, else the
  previous fiscal year's assets when that year ended about 365 days earlier, else NaN.
- Rows missing ``filed`` or ``accn`` are skipped.
"""

import math
from datetime import date, timedelta
from typing import NamedTuple

CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "SalesRevenueNet",
        "RevenuesNetOfInterestExpense",
    ),
    "cogs": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices"),
    "gross_profit": ("GrossProfit",),
    "assets": ("Assets",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),
    "cfo": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
}
FLOW = frozenset({"revenue", "cogs", "gross_profit", "net_income", "cfo"})
INSTANT = frozenset({"assets"})
MERGE_DAYS = 10
MIN_YEARS = 8


class AnnualFact(NamedTuple):
    """One qualifying 10-K fact under its canonical concept name."""

    concept: str
    end: str
    val: float
    filed: str
    accession: str
    rank: int = 0  # position of the source alias in CONCEPTS[concept] (0 = preferred)


class FiscalYear(NamedTuple):
    """One fiscal year taken from its representative 10-K (NaN for a missing concept)."""

    end: str
    filed: str
    accession: str
    values: dict[str, float]
    prior_assets: float


def _day(text: str) -> date:
    return date.fromisoformat(text[:10])


def _qualifies(row: dict, flow: bool, since: date) -> bool:
    if row.get("form") != "10-K" or "end" not in row or "val" not in row:
        return False
    if not row.get("filed") or not row.get("accn"):
        return False
    if _day(row["end"]) < since:
        return False
    if flow:
        if "start" not in row:
            return False
        return 350 <= (_day(row["end"]) - _day(row["start"])).days <= 380
    return "start" not in row


def annual_facts(payload: dict, *, since: date = date(2013, 1, 1)) -> list[AnnualFact]:
    """Return qualifying annual facts from every alias, tagged with the alias rank."""
    gaap = (payload.get("facts") or {}).get("us-gaap") or {}
    out: list[AnnualFact] = []
    for concept, aliases in CONCEPTS.items():
        flow = concept in FLOW
        for rank, alias in enumerate(aliases):
            rows = ((gaap.get(alias) or {}).get("units") or {}).get("USD") or []
            out.extend(
                AnnualFact(concept, row["end"], float(row["val"]), row["filed"], row["accn"], rank)
                for row in rows
                if _qualifies(row, flow, since)
            )
    return out


def _neg(text: str) -> int:
    return -_day(text).toordinal()


def _near(a: str, b: date, days: int = MERGE_DAYS) -> bool:
    return abs((_day(a) - b).days) <= days


def fiscal_table(facts: list[AnnualFact]) -> list[FiscalYear]:
    """Build the fiscal-year table, one representative 10-K per fiscal year, sorted by end."""
    by_acc: dict[str, list[AnnualFact]] = {}
    for fact in facts:
        by_acc.setdefault(fact.accession, []).append(fact)
    # accession -> (latest end, filed)
    heads = sorted(
        (max(f.end for f in fs), min(f.filed for f in fs), acc) for acc, fs in by_acc.items()
    )
    clusters: list[list[tuple[str, str, str]]] = []
    for head in heads:
        if clusters and (_day(head[0]) - _day(clusters[-1][0][0])).days <= MERGE_DAYS:
            clusters[-1].append(head)
        else:
            clusters.append([head])
    table: list[FiscalYear] = []
    for cluster in clusters:
        _, filed, acc = min(cluster, key=lambda h: (h[1], h[2]))
        rows = by_acc[acc]
        end = max(f.end for f in rows)
        end_day = _day(end)
        values: dict[str, float] = {}
        for concept in CONCEPTS:
            cands = [f for f in rows if f.concept == concept and _near(f.end, end_day)]
            best = min(cands, key=lambda f: (f.rank, _neg(f.end))) if cands else None
            values[concept] = best.val if best else math.nan
        prior_day = end_day - timedelta(days=365)
        prior = [f for f in rows if f.concept == "assets" and _near(f.end, prior_day)]
        if prior:
            prior_assets = min(prior, key=lambda f: abs((_day(f.end) - prior_day).days)).val
        elif table and _near(table[-1].end, prior_day):
            prior_assets = table[-1].values["assets"]
        else:
            prior_assets = math.nan
        table.append(FiscalYear(end, filed, acc, values, prior_assets))
    table.sort(key=lambda y: y.end)
    return table


def extraction_counts(tables: dict[str, list[FiscalYear]]) -> dict:
    """Count names with at least eight fiscal years per concept and names with no 10-K."""
    with_min = {
        concept: sorted(
            name
            for name, years in tables.items()
            if sum(not math.isnan(y.values[concept]) for y in years) >= MIN_YEARS
        )
        for concept in CONCEPTS
    }
    return {
        "min_years": MIN_YEARS,
        "names_with_min_years": with_min,
        "counts": {c: len(v) for c, v in with_min.items()},
        "no_10k": sorted(name for name, years in tables.items() if not years),
    }

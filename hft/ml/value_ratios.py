"""Value ratios (book-to-market, earnings yield, free-cash-flow yield) for sprint 2 family F.

Pre-registered in docs/specs/2026-12-31-idea-sprint-2-preregistration.md ("Family F") and
built on the fundamentals pipeline (`hft.ml.fundamentals`) WITHOUT changing its tables or
factor outputs: the representative 10-K of each fiscal year, its accession, filing date, net
income and operating cash flow all come from `fiscal_table`; this module adds three more
facts read from the SAME accession only (no imputation from other filings):

- ``equity``: instant ``StockholdersEquity``, fallback
  ``StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest`` (per filing,
  first alias with a fact at the fiscal end, +-10 days).
- ``capex``: 350-380 day flow ``PaymentsToAcquirePropertyPlantAndEquipment``.
- ``shares``: ``dei:EntityCommonStockSharesOutstanding`` (unit ``shares``, 10-K cover, dated
  at the cover date, which may be after the fiscal end: latest end within -10..+200 days of
  the fiscal end, the largest value on that date), fallback ``us-gaap:CommonStockSharesOutstanding``
  (instant at the fiscal end). A share count must be positive.

Daily ratios (`value_matrices`): numerator over market cap, where market cap at session d is
shares x the price at close[d-1] (no look-ahead: the session-d open never sees close[d]).
The numerator and shares of the latest usable fiscal year (same usable/staleness rules as
`factor_matrix`) are held; only the price part moves daily. Reported share counts are in the
units at filing time, so a later split would break shares x raw close; the price is therefore
the traded price at the filing's reference session carried forward by the adjusted-close ratio:
``cap[d] = shares x raw[ref] x adj[d-1] / adj[ref]`` with ``ref`` = the session before the
year became usable. That equals shares x raw close[d-1] when no split or dividend occurs
(dividends shift it by their cumulative yield: a disclosed, small deviation).
"""

from __future__ import annotations

import math

import numpy as np

from hft.ml.fundamentals import (
    MAX_AGE_DAYS,
    FiscalYear,
    _day,
    _near,
    _qualifies,
    annual_facts,
    fiscal_table,
    usable_index,
)

EQUITY_ALIASES = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
CAPEX_ALIASES = ("PaymentsToAcquirePropertyPlantAndEquipment",)
SHARES_FALLBACK = "CommonStockSharesOutstanding"
COVER_MAX_DAYS = 200
VALUE_KEYS = ("net_income", "cfo", "equity", "capex", "shares")
VALUE_FACTORS = ("btm", "ep", "fcfp")


def _usd_rows(gaap: dict, alias: str, unit: str = "USD") -> list[dict]:
    """Rows of a us-gaap alias in ``unit``."""
    return ((gaap.get(alias) or {}).get("units") or {}).get(unit) or []


def _first_alias(gaap: dict, aliases: tuple[str, ...], accession: str, end, *, flow: bool) -> float:
    """Value of the first alias with a qualifying fact in ``accession`` near ``end``."""
    since = _day("2000-01-01")
    for alias in aliases:
        cands = [
            row
            for row in _usd_rows(gaap, alias)
            if row.get("accn") == accession
            and _qualifies(row, flow, since)
            and _near(row["end"], end)
        ]
        if cands:
            best = max(cands, key=lambda r: r["end"])
            return float(best["val"])
    return math.nan


def _shares(payload: dict, accession: str, end) -> float:
    """Cover-page shares (dei) of the accession, else the us-gaap balance-sheet count."""
    facts = payload.get("facts") or {}
    dei = ((facts.get("dei") or {}).get("EntityCommonStockSharesOutstanding") or {}).get(
        "units"
    ) or {}
    cover = [
        row
        for row in dei.get("shares") or []
        if row.get("form") == "10-K"
        and row.get("accn") == accession
        and row.get("end")
        and -10 <= (_day(row["end"]) - end).days <= COVER_MAX_DAYS
        and float(row.get("val", 0)) > 0
    ]
    if cover:
        latest = max(r["end"] for r in cover)
        return max(float(r["val"]) for r in cover if r["end"] == latest)
    gaap = facts.get("us-gaap") or {}
    rows = [
        row
        for row in _usd_rows(gaap, SHARES_FALLBACK, "shares")
        if row.get("form") == "10-K"
        and row.get("accn") == accession
        and row.get("end")
        and "start" not in row
        and _near(row["end"], end)
        and float(row.get("val", 0)) > 0
    ]
    return max(float(r["val"]) for r in rows) if rows else math.nan


def value_table(payload: dict) -> list[FiscalYear]:
    """Fiscal years (same representative filings as `fiscal_table`) with the value inputs.

    ``values`` holds ``net_income``, ``cfo``, ``equity``, ``capex`` and ``shares`` (NaN when
    absent from the representative accession); ``prior_assets`` is NaN (unused here).
    """
    gaap = (payload.get("facts") or {}).get("us-gaap") or {}
    out: list[FiscalYear] = []
    for year in fiscal_table(annual_facts(payload)):
        end = _day(year.end)
        values = {
            "net_income": year.values["net_income"],
            "cfo": year.values["cfo"],
            "equity": _first_alias(gaap, EQUITY_ALIASES, year.accession, end, flow=False),
            "capex": _first_alias(gaap, CAPEX_ALIASES, year.accession, end, flow=True),
            "shares": _shares(payload, year.accession, end),
        }
        out.append(FiscalYear(year.end, year.filed, year.accession, values, math.nan))
    return out


def value_counts(tables: dict[str, list[FiscalYear]], min_years: int = 8) -> dict:
    """Names with at least ``min_years`` finite years per input, plus fiscal-year totals."""
    out: dict = {"min_years": min_years, "names": len(tables)}
    for key in VALUE_KEYS:
        out[f"names_{key}"] = sum(
            sum(math.isfinite(y.values[key]) for y in years) >= min_years
            for years in tables.values()
        )
        out[f"years_{key}"] = sum(
            math.isfinite(y.values[key]) for years in tables.values() for y in years
        )
    out["years_total"] = sum(len(years) for years in tables.values())
    return out


def _numerators(values: dict[str, float]) -> dict[str, float]:
    """Numerator per factor; NaN when an input is missing (free cash flow needs both)."""
    return {
        "btm": values["equity"],
        "ep": values["net_income"],
        "fcfp": values["cfo"] - values["capex"],
    }


def value_matrices(
    tables: dict[str, list[FiscalYear]],
    symbols: tuple[str, ...],
    dates: np.ndarray,
    raw_close: np.ndarray,
    adj_close: np.ndarray,
    *,
    max_age_days: int = MAX_AGE_DAYS,
) -> dict[str, np.ndarray]:
    """(D, S) btm, ep and fcfp, numerator / (shares x close[d-1]) with daily denominators.

    Fiscal-year selection is identical to `fundamentals.factor_matrix`. Cells are NaN with
    no usable fresh year, a non-finite numerator, a non-positive share count, or no finite
    positive price on the reference or previous session. Rows d < 1 are NaN.
    """
    out = {f: np.full((len(dates), len(symbols)), np.nan) for f in VALUE_FACTORS}
    session_days = np.array([_day(str(d)).toordinal() for d in dates])
    for col, symbol in enumerate(symbols):
        entries = []  # (usable index, end ordinal, numerators, shares)
        for year in sorted(tables.get(symbol, []), key=lambda y: y.end):
            index = usable_index(year.filed, dates)
            if index is not None:
                entries.append(
                    (
                        index,
                        _day(year.end).toordinal(),
                        _numerators(year.values),
                        year.values["shares"],
                    )
                )
        for pos, (index, end_ord, nums, shares) in enumerate(entries):
            stop = min([len(dates)] + [e[0] for e in entries[pos + 1 :]])
            if stop <= index or not (math.isfinite(shares) and shares > 0):
                continue
            ref = index - 1  # last close known when the year became usable
            raw_ref, adj_ref = raw_close[ref, col], adj_close[ref, col]
            if not (np.isfinite(raw_ref) and np.isfinite(adj_ref) and raw_ref > 0 and adj_ref > 0):
                continue
            rows = np.arange(index, stop)
            fresh = session_days[rows] - end_ord <= max_age_days
            adj_prev = adj_close[rows - 1, col]
            cap = shares * raw_ref * adj_prev / adj_ref
            ok = fresh & np.isfinite(cap) & (cap > 0)
            for factor, num in nums.items():
                if math.isfinite(num):
                    out[factor][rows[ok], col] = num / cap[ok]
    return out

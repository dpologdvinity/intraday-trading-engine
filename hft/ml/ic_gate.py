"""Rank-IC gate for rankers (evaluation conventions v2).

Harvey, Liu and Zhu (2016) ask a new factor for a t-ratio above 3.0. For a ranker the
signal itself is tested before any portfolio is built:

1. per date, the rank IC is the Spearman correlation between the predictions and the
   forward excess returns of the names scored that date (`rank_ic_by_date`). Spearman is
   invariant to subtracting the date's mean, so raw forward returns give the same IC;
2. per calendar year, the rank IC is the mean of that year's dates (`yearly_rank_ic`);
3. the year-block t-statistic is `mean / (sd / sqrt(years))` over the yearly values
   (`year_block_t`, sample standard deviation). Years, not dates, are the independent
   units: monthly cross-sections with 21- or 63-session labels overlap and are serially
   correlated inside a year;
4. the gate passes when the t-statistic exceeds `t_threshold` (default 3.0) over at least
   `min_years` years (default 3) (`passes_ic_gate`, `rank_ic_report`).

A date is scored when at least `min_names` rows (default 3) have both values finite and
neither side is constant. Families pre-registered from 2027-01-03 onward report this gate
next to the portfolio statistics (docs/research/loop-playbook.md).

Usage::

    report = rank_ic_report(predictions, forward_excess, dates)
    report.passed, report.t_stat, report.by_year      # or report.as_dict() for JSON
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import rankdata

T_THRESHOLD = 3.0
MIN_YEARS = 3
MIN_NAMES = 3


@dataclass(frozen=True)
class RankICReport:
    """Per-year rank IC, the year-block t-statistic and the gate verdict."""

    by_year: dict[str, float]  # year -> mean per-date rank IC
    dates_per_year: dict[str, int]  # year -> dates scored
    mean: float  # mean of the yearly ICs
    t_stat: float  # year-block t-statistic
    years: int
    t_threshold: float
    min_years: int
    passed: bool

    def as_dict(self) -> dict:
        """JSON-ready dict (infinite or NaN t-statistics become strings)."""
        out = asdict(self)
        for key in ("mean", "t_stat"):
            if not math.isfinite(out[key]):
                out[key] = str(out[key])
        return out


def rank_ic_by_date(
    predictions: np.ndarray,
    target: np.ndarray,
    dates: Sequence[str],
    *,
    min_names: int = MIN_NAMES,
) -> dict[str, float]:
    """Date -> Spearman correlation of `predictions` with `target` over that date's rows.

    Rows need not be sorted. Dates with fewer than `min_names` rows having both values
    finite, or with a constant side, are absent. Raises ValueError on length mismatch.
    """
    p = np.asarray(predictions, float)
    t = np.asarray(target, float)
    d = np.asarray(dates).astype(str)
    if not (p.shape == t.shape == d.shape):
        raise ValueError("predictions, target and dates must have the same length")
    ok = np.isfinite(p) & np.isfinite(t)
    p, t, d = p[ok], t[ok], d[ok]
    order = np.argsort(d, kind="stable")
    p, t, d = p[order], t[order], d[order]
    out: dict[str, float] = {}
    if not d.size:
        return out
    starts = np.flatnonzero(np.r_[True, d[1:] != d[:-1]])
    ends = np.r_[starts[1:], d.size]
    for a, b in zip(starts, ends, strict=True):
        if b - a < min_names:
            continue
        ra, rb = rankdata(p[a:b]), rankdata(t[a:b])
        if ra.std() == 0 or rb.std() == 0:
            continue
        out[str(d[a])] = float(np.corrcoef(ra, rb)[0, 1])
    return out


def yearly_rank_ic(
    predictions: np.ndarray,
    target: np.ndarray,
    dates: Sequence[str],
    *,
    min_names: int = MIN_NAMES,
) -> tuple[dict[str, float], dict[str, int]]:
    """`(year -> mean per-date rank IC, year -> dates scored)`, years in order."""
    by_year: dict[str, list[float]] = {}
    for day, ic in rank_ic_by_date(predictions, target, dates, min_names=min_names).items():
        by_year.setdefault(day[:4], []).append(ic)
    years = sorted(by_year)
    return (
        {y: float(np.mean(by_year[y])) for y in years},
        {y: len(by_year[y]) for y in years},
    )


def year_block_t(by_year: Mapping[str, float]) -> float:
    """`mean / (sd / sqrt(n))` of the yearly ICs (sample sd); NaN below 2 years.

    Identical yearly values give +inf or -inf by the sign of the mean (NaN at 0).
    """
    values = np.array([v for v in by_year.values() if math.isfinite(v)], float)
    if values.size < 2:
        return float("nan")
    mean, sd = float(values.mean()), float(values.std(ddof=1))
    if sd == 0:
        return math.copysign(math.inf, mean) if mean else float("nan")
    return mean / (sd / math.sqrt(values.size))


def passes_ic_gate(
    report: RankICReport | Mapping[str, float],
    *,
    t_threshold: float = T_THRESHOLD,
    min_years: int = MIN_YEARS,
) -> bool:
    """True when the year-block t-statistic exceeds `t_threshold` over at least
    `min_years` finite yearly ICs. Accepts a `RankICReport` or a year -> IC mapping."""
    by_year = report.by_year if isinstance(report, RankICReport) else report
    years = sum(1 for v in by_year.values() if math.isfinite(v))
    # NaN compares False and +inf True, so no special cases are needed.
    return bool(years >= min_years and year_block_t(by_year) > t_threshold)


def rank_ic_report(
    predictions: np.ndarray,
    target: np.ndarray,
    dates: Sequence[str],
    *,
    t_threshold: float = T_THRESHOLD,
    min_years: int = MIN_YEARS,
    min_names: int = MIN_NAMES,
) -> RankICReport:
    """The full gate: yearly rank IC, year-block t-statistic and verdict."""
    by_year, counts = yearly_rank_ic(predictions, target, dates, min_names=min_names)
    values = list(by_year.values())
    return RankICReport(
        by_year=by_year,
        dates_per_year=counts,
        mean=float(np.mean(values)) if values else float("nan"),
        t_stat=year_block_t(by_year),
        years=len(values),
        t_threshold=float(t_threshold),
        min_years=int(min_years),
        passed=passes_ic_gate(by_year, t_threshold=t_threshold, min_years=min_years),
    )

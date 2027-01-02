"""Market-neutral long/short scorer for idea-sprint Family C (research only).

Implements the "Family C" section of docs/specs/2026-12-31-idea-sprint-preregistration.md.
Nothing here trades: the owner's constraints are long-only, and this family only asks
whether the two ledger-passing signals (momentum 126/21 and low accruals) carry a
market-neutral spread on development bars.

Trade and series convention (the long-only scorer `hft.ml.earnings_broad.evaluate_variant`,
generalised to two legs):

* Each leg enters at `opens[d]` and exits at `opens[d + hold]` (`hft.ml.hold21`).
* Long position net = gross - entry cost - exit cost (`hold_matrices(...).net`).
* Short position net = -gross - entry cost - exit cost: the short sale at the entry open
  and the buy-to-cover at the exit open pay the same per-side costs as a long position
  (`per_row_costs`: half-spread with the half-cent floor, plus slippage). Borrow cost is
  0 (disclosed; general-collateral S&P 500 names borrow cheaply, but not for free).
* Cohort value on row d = equal-weight mean return of the long names minus equal-weight
  mean return of the short names, minus the round-trip costs of both legs; that is the
  mean long position net PLUS the mean short position net (each over the leg's picks
  with a finite net). A zero-return world therefore loses both legs' round trips. A row is `active` only when BOTH legs have at
  least one finite pick; idle rows are 0 in the series and excluded from statistics.
* The benchmark is zero (absolute return): `FoldResult.holding` is all zeros, so the
  wave-2 "excess" equals the cohort net and the pass rule becomes bootstrap CI low > 0,
  pooled 3x mean > 0 and mean > 0 (`per_fold_3x=False`).

Signals decide from closes through row d - 1 and the fundamentals visible at row d
(`hft.portfolio.factors.FactorSource`, a filing becomes visible on the second session
after its filing date); see `leg_picks` for the eligibility and disjointness rule.
"""

from __future__ import annotations

import numpy as np

from ..ideas.signals import Bars, _lookback_return, _pick
from .earnings_broad import DEV_END, DEV_YEARS
from .fundamentals_rank import combined_score, factor_percentile, momentum_percentile
from .hold21 import Hold21, cohort_series, hold_matrices
from .wave2 import FoldResult

MOMENTUM_LOOKBACK = 126
MOMENTUM_SKIP = 21
RULES = ("ls_momentum", "ls_accruals", "ls_composite")


def short_net(h: Hold21) -> np.ndarray:
    """(D, S) net return of a short position: -gross minus both per-side costs (NaN invalid)."""
    return -h.gross - h.cost_entry - h.cost_exit


def leg_picks(
    score: np.ndarray, opens: np.ndarray, long: int, short: int
) -> tuple[np.ndarray, np.ndarray]:
    """`(long_picks, short_picks)`: the `long` highest and `short` lowest scores per row.

    Eligible names have a finite score and a finite open on the row (`_pick`). A row picks
    nothing on either leg unless it has at least `long + short` eligible names; the short
    leg is drawn from the names left after the long leg, so the legs are always disjoint
    and each holds exactly its count. Ties keep the lower column first (`_pick`).
    """
    score = np.asarray(score, float)
    opens = np.asarray(opens, float)
    eligible = np.isfinite(score) & np.isfinite(opens)
    enough = eligible.sum(axis=1) >= long + short
    top = _pick(score, opens, long, largest=True) & enough[:, None]
    # The short leg ranks only names outside the long leg, so tied scores (equal
    # percentiles) can never put one name in both legs.
    rest = np.where(top, np.nan, score)
    bottom = _pick(rest, opens, short, largest=False) & enough[:, None]
    return top, bottom


def momentum_score(bars: Bars) -> np.ndarray:
    """(D, S) momentum 126/21 score: close[d-22] / close[d-148] - 1 (closes through d-1)."""
    return _lookback_return(np.asarray(bars.closes, float), MOMENTUM_LOOKBACK, MOMENTUM_SKIP)


def accruals_score(accruals: np.ndarray) -> np.ndarray:
    """(D, S) low-accruals percentile (1 = lowest accruals) of a point-in-time factor matrix."""
    return factor_percentile(accruals, "accruals")


def composite_score(bars: Bars, accruals: np.ndarray) -> np.ndarray:
    """Mean of the momentum 126/21 percentile and the low-accruals percentile (both finite)."""
    return combined_score(accruals_score(accruals), momentum_percentile(bars))


def rule_score(rule: str, bars: Bars, accruals: np.ndarray | None) -> np.ndarray:
    """Score matrix of one Family C rule; accruals rules need the factor matrix."""
    if rule == "ls_momentum":
        return momentum_score(bars)
    if accruals is None:
        raise ValueError(f"rule {rule!r} needs the accruals factor matrix")
    if rule == "ls_accruals":
        return accruals_score(accruals)
    if rule == "ls_composite":
        return composite_score(bars, accruals)
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}")


def _leg_series(net: np.ndarray, picks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(D,) equal-weight mean net over finite picks and (D,) flags of rows with one."""
    used = picks & np.isfinite(net)
    return cohort_series(net, picks), used.any(axis=1)


def evaluate_long_short(
    bars: Bars,
    half_spreads: np.ndarray,
    long_picks: np.ndarray,
    short_picks: np.ndarray,
    *,
    hold: int,
) -> tuple[dict[int, FoldResult], np.ndarray, np.ndarray]:
    """One `FoldResult` per development year (years with sessions), pooled series and dates.

    Cohort value = long-leg mean position net + short-leg mean position net, i.e. long
    names' return minus short names' return minus both legs' costs; `holding` is
    zero (benchmark 0); `trades` are the per-position nets of both legs (long nets, then
    short nets, of the active rows). `extra` counts long and short positions, active
    cohorts and picks without a finite net (missing open or exit past the data).

    Raises ValueError unless `bars` end by 2022-12-31 (no exit may read a reserved open)
    or when the two pick matrices overlap.
    """
    if len(bars.dates) and str(bars.dates[-1]) > DEV_END:
        raise ValueError(
            f"development bars only: last date {bars.dates[-1]} is after {DEV_END}; "
            "later opens are reserved and must not price a development exit"
        )
    long_picks = np.asarray(long_picks, bool)
    short_picks = np.asarray(short_picks, bool)
    if (long_picks & short_picks).any():
        raise ValueError("a name cannot sit in both legs on the same row")
    h1 = hold_matrices(bars, half_spreads, hold=hold)
    h3 = hold_matrices(bars, half_spreads, hold=hold, multiple=3.0)
    long1, long_on = _leg_series(h1.net, long_picks)
    short1, short_on = _leg_series(short_net(h1), short_picks)
    long3, _ = _leg_series(h3.net, long_picks)
    short3, _ = _leg_series(short_net(h3), short_picks)
    active_all = long_on & short_on
    # short1/short3 are short POSITION nets (-gross - costs), so the market-neutral value
    # is their sum with the long leg, not a difference.
    daily_all = np.where(active_all, long1 + short1, 0.0)
    net3_all = np.where(active_all, long3 + short3, 0.0)
    shorts = short_net(h1)
    years = np.array([int(str(d)[:4]) for d in bars.dates])
    folds: dict[int, FoldResult] = {}
    for year in DEV_YEARS:
        rows = np.flatnonzero(years == year)
        if rows.size == 0:
            continue
        on = active_all[rows]
        live = rows[on]
        long_used = long_picks[live] & np.isfinite(h1.net[live])
        short_used = short_picks[live] & np.isfinite(shorts[live])
        missing = (long_picks[rows] & ~np.isfinite(h1.net[rows])).sum() + (
            short_picks[rows] & ~np.isfinite(shorts[rows])
        ).sum()
        folds[year] = FoldResult(
            daily=daily_all[rows],
            holding=np.zeros(rows.size),
            trades=np.concatenate([h1.net[live][long_used], shorts[live][short_used]]),
            net_3x=net3_all[rows],
            active=on,
            extra={
                "benchmark": "zero",
                "borrow_cost_bp": 0.0,
                "long_trades": int(long_used.sum()),
                "short_trades": int(short_used.sum()),
                "cohorts": int(on.sum()),
                "picks_without_net": int(missing),
            },
        )
    dates = (
        np.concatenate([np.asarray(bars.dates)[years == y] for y in folds])
        if folds
        else np.empty(0, str)
    )
    daily = np.concatenate([f.daily for f in folds.values()]) if folds else np.empty(0)
    return folds, daily, dates
